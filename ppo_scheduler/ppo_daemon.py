#!/usr/bin/env python3
"""
ppo_daemon.py – Synchronous Production PPO Learning Daemon for AFL++.

Implements:
  - PPO-5 & PPO-6: Synchronous on-policy rollout collection (N=128) with frozen
    policy/normalizer snapshots and zero queue-overflow rollout dropping.
  - PPO-7: KL-based early stopping telemetry logging.
  - PPO-8: Validated loss logging and structured CSV persistence
    (ppo_epoch_metrics.csv and ppo_rollout_metrics.csv).
  - PPO-9: Sampled vs. confirmed-executed 14-operator histograms, collection
    probabilities/entropy, and disaggregated per-operator outcome monitoring.
  - PPO-11: Separated --load-checkpoint / --save-checkpoint CLI flags, atomic
    5-minute periodic checkpointing with 3-file retention, and deferred
    signal-safe shutdown checkpointing.
  - PPO-12: Live environment provenance enforcement ('live_afl').
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import signal
import socket
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Ensure adaptive-fuzzer/ipc_bridge and Research are in sys.path
_PPO_DIR = os.path.dirname(os.path.abspath(__file__))
_RESEARCH_DIR = os.path.dirname(_PPO_DIR)
_IPC_DIR = os.path.join(_RESEARCH_DIR, "adaptive-fuzzer", "ipc_bridge")

for p in [_RESEARCH_DIR, _IPC_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)

from ppo_scheduler.agent import PPOAgent
from ppo_scheduler.buffer import RolloutBuffer
from ppo_scheduler.config import (
    DEFAULT_STATE_DIM,
    OPERATOR_NAMES,
    PPO_STATE_SCHEMA_VERSION,
    VALID_REWARD_MODES,
    PPOConfig,
)
from ppo_scheduler.state_preprocessor import NUM_OPERATOR_SLOTS
from server_python.socket_server import (
    DEFAULT_SOCKET_PATH,
    HISTORY_FLOATS,
    MSG_MUT_REQ,
    MSG_SEED_QUERY,
    TOTAL_OPERATORS,
    IPCServer,
    pack_mut_resp,
    pack_seed_verd,
    unpack_mut_req,
)

logger = logging.getLogger("ppo_daemon")

MONITOR_WINDOW_DECISIONS: int = 1280
REQUIRED_UPDATE_METRIC_KEYS: Tuple[str, ...] = (
    "policy_loss",
    "value_loss",
    "entropy",
    "total_loss",
)


def validate_update_metrics(metrics: Dict[str, Any]) -> None:
    """Ensure required scalar PPO metrics exist and are finite (PPO-8 Step 2)."""
    if not isinstance(metrics, dict):
        raise TypeError(f"Expected metrics dict from PPOAgent.update(), got {type(metrics)}")

    for key in REQUIRED_UPDATE_METRIC_KEYS:
        if key not in metrics:
            raise KeyError(f"Missing required PPO update metric '{key}'")
        val = metrics[key]
        if not isinstance(val, (int, float, np.floating)) or isinstance(val, bool):
            raise TypeError(f"Metric '{key}' has non-numeric value {val!r}")
        if not math.isfinite(float(val)):
            raise ValueError(f"Metric '{key}' is non-finite: {val}")


def decode_state(
    coverage_vec_bytes: bytes,
    history_vec_floats: Tuple[float, ...],
    action_dim: int = TOTAL_OPERATORS,
) -> np.ndarray:
    """Decode Schema v3 MSG_MUT_REQ binary fields into a 198-D numpy state vector.

    history_vec[70] layout:
      [0:18]  operator usage EMA       (state[128:146])
      [18:36] operator success EMA     (state[146:164])
      [36:54] last-op one-hot          (state[164:182])
      [54:70] campaign/seed telemetry  (state[182:198])
    """
    if len(coverage_vec_bytes) != 16:
        raise ValueError(f"Expected 16 coverage bytes, got {len(coverage_vec_bytes)}")
    if len(history_vec_floats) != HISTORY_FLOATS:
        raise ValueError(
            f"Expected {HISTORY_FLOATS} history floats for Schema v{PPO_STATE_SCHEMA_VERSION}, "
            f"got {len(history_vec_floats)}"
        )

    cov_bits = np.unpackbits(np.frombuffer(coverage_vec_bytes, dtype=np.uint8)).astype(np.float32)
    hist = np.array(history_vec_floats, dtype=np.float32)

    # Last confirmed operator slice occupies history[36:54] under Schema v3
    last_op_start = 2 * NUM_OPERATOR_SLOTS
    last_op_end = 3 * NUM_OPERATOR_SLOTS
    last_op = hist[last_op_start:last_op_end]
    ones = np.where(last_op == 1.0)[0]
    if not (
        np.all(last_op == 0.0)
        or (len(ones) == 1 and ones[0] < action_dim and np.sum(last_op) == 1.0)
    ):
        hist[last_op_start:last_op_end] = 0.0

    state = np.concatenate([cov_bits, hist])
    if state.shape != (DEFAULT_STATE_DIM,):
        raise ValueError(f"Decoded state shape {state.shape} != ({DEFAULT_STATE_DIM},)")
    return state


def decode_192d_state(
    coverage_vec_bytes: bytes,
    history_vec_floats: Tuple[float, ...],
    action_dim: int = TOTAL_OPERATORS,
) -> np.ndarray:
    """Compatibility alias forwarding to Schema v3 `decode_state()`."""
    return decode_state(coverage_vec_bytes, history_vec_floats, action_dim=action_dim)


class PPOMetricsRecorder:
    """Persists epoch CSV, rollout CSV, and 1,280-decision operator JSONL telemetry (PPO-8 & PPO-9)."""

    EPOCH_HEADERS = [
        "rollout_id",
        "local_epoch",
        "global_epoch",
        "policy_loss",
        "value_loss",
        "total_loss",
        "entropy",
        "optimizer_steps",
        "approx_kl",
    ]

    ROLLOUT_HEADERS = [
        "rollout_id",
        "policy_loss",
        "value_loss",
        "total_loss",
        "entropy",
        "epochs_completed",
        "optimizer_steps",
        "update_duration_ms",
        "initial_kl",
        "final_kl",
        "early_stopped",
        "stop_reason",
    ]

    def __init__(self, metrics_dir: str = "") -> None:
        self.metrics_dir = metrics_dir
        self.epoch_csv_path = ""
        self.rollout_csv_path = ""
        self.action_jsonl_path = ""

        if self.metrics_dir:
            os.makedirs(self.metrics_dir, exist_ok=True)
            self.epoch_csv_path = os.path.join(self.metrics_dir, "ppo_epoch_metrics.csv")
            self.rollout_csv_path = os.path.join(self.metrics_dir, "ppo_rollout_metrics.csv")
            self.action_jsonl_path = os.path.join(self.metrics_dir, "ppo_action_monitoring.jsonl")
            self._ensure_csv_header(self.epoch_csv_path, self.EPOCH_HEADERS)
            self._ensure_csv_header(self.rollout_csv_path, self.ROLLOUT_HEADERS)

    @staticmethod
    def _ensure_csv_header(path: str, headers: List[str]) -> None:
        if not os.path.exists(path) or os.path.getsize(path) == 0:
            with open(path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(headers)

    def record_update(self, metrics: Dict[str, Any], duration_ms: float) -> None:
        """Append epoch-level and rollout-level CSV records for a completed PPO update."""
        if not self.metrics_dir:
            return

        epoch_history = metrics.get("epoch_history", [])
        with open(self.epoch_csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            for ep in epoch_history:
                if not ep.get("completed", True):
                    continue
                writer.writerow([
                    ep["rollout_id"],
                    ep["local_epoch"],
                    ep["global_epoch"],
                    f"{ep['policy_loss']:.8f}",
                    f"{ep['value_loss']:.8f}",
                    f"{ep['total_loss']:.8f}",
                    f"{ep['entropy']:.8f}",
                    ep["optimizer_steps"],
                    f"{ep['approx_kl']:.8f}",
                ])
            f.flush()

        with open(self.rollout_csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                metrics.get("rollout_id", 0),
                f"{metrics['policy_loss']:.8f}",
                f"{metrics['value_loss']:.8f}",
                f"{metrics['total_loss']:.8f}",
                f"{metrics['entropy']:.8f}",
                metrics.get("epochs_completed", len(epoch_history)),
                metrics.get("optimizer_steps", 0),
                f"{duration_ms:.3f}",
                f"{metrics.get('initial_kl', 0.0):.8f}",
                f"{metrics.get('final_kl', 0.0):.8f}",
                int(bool(metrics.get("early_stopped", False))),
                metrics.get("stop_reason", "max_epochs"),
            ])
            f.flush()

    def record_action_window(self, record: Dict[str, Any]) -> None:
        """Append one 1,280-decision (or shutdown-flush) action/outcome monitoring record."""
        if not self.metrics_dir:
            return
        with open(self.action_jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
            f.flush()


class ActionOutcomeMonitor:
    """Tracks sampled vs. confirmed-executed histograms & disaggregated outcomes (PPO-9 & ENV-2/3)."""

    def __init__(self, action_dim: int, reward_mode: str = "crash_only") -> None:
        self.action_dim = action_dim
        self.reward_mode = reward_mode
        self.window_index = 0
        self.reset_interval()

    def reset_interval(self) -> None:
        self.sampled_counts = np.zeros(self.action_dim, dtype=np.int64)
        self.executed_counts = np.zeros(self.action_dim, dtype=np.int64)
        self.reward_sums = np.zeros(self.action_dim, dtype=np.float64)
        self.new_cov_counts = np.zeros(self.action_dim, dtype=np.int64)
        self.crash_counts = np.zeros(self.action_dim, dtype=np.int64)
        self.new_bug_counts = np.zeros(self.action_dim, dtype=np.int64)
        self.fault_counts = np.zeros(self.action_dim, dtype=np.int64)
        self.outcome_available_counts = np.zeros(self.action_dim, dtype=np.int64)
        self.decisions_in_window = 0

    def record_sampled(self, action: int) -> None:
        if 0 <= action < self.action_dim:
            self.sampled_counts[action] += 1
            self.decisions_in_window += 1

    def record_confirmed_execution(
        self,
        action: int,
        reward: float,
        delta_edges: Optional[int],
        found_crash: Optional[int],
        found_new_bug: Optional[int] = None,
    ) -> None:
        if not (0 <= action < self.action_dim):
            return
        self.executed_counts[action] += 1
        self.reward_sums[action] += float(reward)
        if delta_edges is not None and found_crash is not None:
            self.outcome_available_counts[action] += 1
            if int(delta_edges) > 0:
                self.new_cov_counts[action] += 1
            has_crash = int(found_crash) > 0
            has_bug = int(found_new_bug) > 0 if found_new_bug is not None else False
            if has_crash:
                self.crash_counts[action] += 1
            if has_bug:
                self.new_bug_counts[action] += 1
            if has_crash or (self.reward_mode == "generalized_fault" and has_bug):
                self.fault_counts[action] += 1

    def has_data(self) -> bool:
        return bool(self.decisions_in_window > 0 or np.any(self.executed_counts > 0))

    def flush_window(
        self,
        agent: PPOAgent,
        elapsed_sec: float,
        latest_training_entropy: Optional[float],
        reason: str = "interval",
    ) -> Dict[str, Any]:
        self.window_index += 1
        col_mon = agent.pop_collection_monitoring()

        total_sampled = int(self.sampled_counts.sum())
        sampled_freqs = [
            float(c) / float(total_sampled) if total_sampled > 0 else 0.0
            for c in self.sampled_counts.tolist()
        ]

        per_operator: List[Dict[str, Any]] = []
        for op_id in range(self.action_dim):
            exec_cnt = int(self.executed_counts[op_id])
            out_cnt = int(self.outcome_available_counts[op_id])
            op_name = OPERATOR_NAMES[op_id] if op_id < len(OPERATOR_NAMES) else f"op_{op_id}"
            per_operator.append({
                "operator_id":      op_id,
                "operator_name":    op_name,
                "sampled_count":    int(self.sampled_counts[op_id]),
                "sampled_freq":     sampled_freqs[op_id],
                "executed_count":   exec_cnt,
                "mean_reward":      float(self.reward_sums[op_id] / exec_cnt) if exec_cnt > 0 else None,
                "new_cov_count":    int(self.new_cov_counts[op_id]) if out_cnt > 0 else None,
                "cov_success_rate": float(self.new_cov_counts[op_id] / out_cnt) if out_cnt > 0 else None,
                "crash_count":      int(self.crash_counts[op_id]) if out_cnt > 0 else None,
                "new_bug_count":    int(self.new_bug_counts[op_id]) if out_cnt > 0 else None,
                "fault_count":      int(self.fault_counts[op_id]) if out_cnt > 0 else None,
            })

        record = {
            "window_id":               self.window_index,
            "flush_reason":            reason,
            "state_schema_version":    int(agent._config.STATE_SCHEMA_VERSION),
            "state_dim":               int(agent._config.STATE_DIM),
            "action_dim":              self.action_dim,
            "reward_mode":             self.reward_mode,
            "elapsed_seconds":         round(float(elapsed_sec), 3),
            "completed_ppo_updates":   agent.policy_version,
            "global_epoch":            agent.global_epoch,
            "sampled_decisions":       total_sampled,
            "confirmed_executions":    int(self.executed_counts.sum()),
            "sampled_counts":          self.sampled_counts.tolist(),
            "sampled_frequencies":     sampled_freqs,
            "executed_counts":         self.executed_counts.tolist(),
            "mean_probabilities":      col_mon["mean_probs"],
            "collection_entropy":      col_mon["collection_entropy"],
            "latest_training_entropy": latest_training_entropy,
            "per_operator_outcomes":   per_operator,
        }
        self.reset_interval()
        return record


class PeriodicCheckpointManager:
    """Manages periodic atomic checkpoints, 3-file retention, and final saves (PPO-11 Steps 5–10)."""

    def __init__(self, save_checkpoint_path: str, config: PPOConfig) -> None:
        self.final_path = os.path.abspath(save_checkpoint_path) if save_checkpoint_path else ""
        self.ckpt_dir = os.path.dirname(self.final_path) if self.final_path else ""
        self.interval_sec = float(config.CHECKPOINT_INTERVAL_SECONDS)
        self.retention_count = int(config.CHECKPOINT_RETENTION_COUNT)
        self.last_save_time = time.monotonic()
        self.periodic_paths: List[str] = []

        if self.ckpt_dir:
            os.makedirs(self.ckpt_dir, exist_ok=True)

    def maybe_save_periodic(self, agent: PPOAgent, force: bool = False) -> Optional[str]:
        """Save ppo_update_XXXX.pt and ppo_latest.pt at a safe post-update boundary."""
        if not self.final_path:
            return None
        now = time.monotonic()
        if not force and (now - self.last_save_time) < self.interval_sec:
            return None

        versioned_path = os.path.join(self.ckpt_dir, f"ppo_update_{agent.policy_version:04d}.pt")
        latest_path = os.path.join(self.ckpt_dir, "ppo_latest.pt")

        try:
            t0 = time.monotonic()
            agent.save(versioned_path, environment="live_afl")
            agent.save(latest_path, environment="live_afl")
            dur_ms = (time.monotonic() - t0) * 1000.0
            self.last_save_time = time.monotonic()

            if versioned_path not in self.periodic_paths:
                self.periodic_paths.append(versioned_path)

            while len(self.periodic_paths) > self.retention_count:
                oldest = self.periodic_paths.pop(0)
                if os.path.exists(oldest) and oldest not in (latest_path, self.final_path):
                    try:
                        os.unlink(oldest)
                    except OSError as unlink_err:
                        logger.warning("Could not remove old periodic checkpoint %s: %s", oldest, unlink_err)

            logger.info(
                "Periodic PPO checkpoint saved -> %s & %s (step=%d, global_epoch=%d, %.1f ms)",
                versioned_path,
                latest_path,
                agent.policy_version,
                agent.global_epoch,
                dur_ms,
            )
            return versioned_path
        except Exception as exc:
            logger.error("Periodic PPO checkpoint save failed: %s", exc)
            return None

    def save_final(self, agent: PPOAgent) -> bool:
        """Save final campaign checkpoint atomically during orderly shutdown."""
        if not self.final_path:
            return False
        try:
            t0 = time.monotonic()
            agent.save(self.final_path, environment="live_afl")
            dur_ms = (time.monotonic() - t0) * 1000.0
            logger.info(
                "Saved final PPO checkpoint -> %s (step=%d, global_epoch=%d, %.1f ms)",
                self.final_path,
                agent.policy_version,
                agent.global_epoch,
                dur_ms,
            )
            return True
        except Exception as exc:
            logger.error("Failed to save final PPO checkpoint to %s: %s", self.final_path, exc)
            return False


class MetaEpisode:
    """First-order MAML task episode run inside one campaign (meta-learning extension).

    Phases:
      adapt   – normal synchronous PPO updates from the loaded initialisation theta
                until `inner_updates` updates have completed (theta -> theta').
      measure – theta' frozen; the next `meta_grad_rollouts` full rollouts are
                collected with it and the PPO-loss gradient at theta' is
                accumulated (no parameter or normalizer change).
      frozen  – gradient written to `out_path`; inference only until AFL++ stops.
    """

    def __init__(self, inner_updates: int, meta_grad_rollouts: int, out_path: str) -> None:
        self.inner_updates = int(inner_updates)
        self.meta_grad_rollouts = int(meta_grad_rollouts)
        self.out_path = out_path
        self.phase = "adapt" if self.inner_updates > 0 else "measure"
        self.updates_done = 0
        self.grad_sum: Optional[Dict[str, Dict[str, Any]]] = None
        self.grad_rollouts = 0
        self.diag: List[Dict[str, float]] = []

    def after_update(self) -> None:
        self.updates_done += 1
        if self.phase == "adapt" and self.updates_done >= self.inner_updates:
            self.phase = "measure"
            logger.info("[meta] adaptation finished after %d PPO updates; measuring theta' "
                        "on %d rollouts", self.updates_done, self.meta_grad_rollouts)

    def add_gradient(self, res: Dict[str, Any]) -> None:
        grads = res["grads"]
        if self.grad_sum is None:
            self.grad_sum = {k: {n: g.clone() for n, g in v.items()} for k, v in grads.items()}
        else:
            for k, v in grads.items():
                for n, g in v.items():
                    self.grad_sum[k][n] += g
        self.grad_rollouts += 1
        self.diag.append({k: res[k] for k in ("policy_loss", "value_loss", "entropy",
                                                 "mean_reward", "nonzero_reward_frac")})
        if self.grad_rollouts >= self.meta_grad_rollouts:
            self._write()
            self.phase = "frozen"

    def _write(self) -> None:
        import torch
        assert self.grad_sum is not None
        mean = {k: {n: g / float(self.grad_rollouts) for n, g in v.items()}
                for k, v in self.grad_sum.items()}
        payload = {
            "format": "fomaml_grad_v1",
            "grads": mean,
            "inner_updates": self.updates_done,
            "grad_rollouts": self.grad_rollouts,
            "diagnostics": self.diag,
        }
        os.makedirs(os.path.dirname(os.path.abspath(self.out_path)), exist_ok=True)
        tmp = f"{self.out_path}.tmp.{os.getpid()}"
        torch.save(payload, tmp)
        os.replace(tmp, self.out_path)
        logger.info("[meta] wrote meta-gradient (%d rollouts at theta') to %s",
                    self.grad_rollouts, self.out_path)


def handle_client(
    conn: Any,
    agent: PPOAgent,
    config: PPOConfig,
    enable_training: bool = True,
    verbose: bool = False,
    metrics_recorder: Optional[PPOMetricsRecorder] = None,
    ckpt_manager: Optional[PeriodicCheckpointManager] = None,
    stop_event: Optional[threading.Event] = None,
    episode: Optional[MetaEpisode] = None,
    run_stats: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Handle one AFL++ client session with synchronous on-policy PPO updates.

    Execution order on each MSG_MUT_REQ (PPO-5 & PPO-6 Steps 3–6):
      1. Decode raw 192-D state.
      2. Finalize preceding action's feedback & append transition #k to RolloutBuffer.
      3. If RolloutBuffer reaches capacity (128): pause fuzzing (withhold MSG_MUT_RESP),
         run synchronous `agent.update(buffer)`, validate/persist metrics, activate
         next rollout's normalizer snapshot & policy version, clear buffer, and run
         periodic checkpoint check.
      4. Normalize current state under active normalizer, select next action with
         active policy, send MSG_MUT_RESP, and record pending decision.
    """
    n_mut_reqs = 0
    n_seed_queries = 0
    completed_rollouts = 0
    successful_updates = 0
    failed_updates = 0
    total_train_ms = 0.0
    latest_training_entropy: Optional[float] = None
    session_start = time.monotonic()

    if hasattr(conn, "settimeout"):
        try:
            conn.settimeout(0.5)
        except OSError:
            pass

    if enable_training:
        agent._preprocessor.train_mode()
        buffer: Optional[RolloutBuffer] = RolloutBuffer(
            config, device=agent._device, states_normalized=True
        )
    else:
        agent._preprocessor.eval_mode()
        buffer = None

    monitor = ActionOutcomeMonitor(config.ACTION_DIM, reward_mode=config.REWARD_MODE)

    # Pending decision awaiting feedback on the next MSG_MUT_REQ
    last_norm_state: Optional[np.ndarray] = None
    last_action: Optional[int] = None
    last_log_prob: Optional[float] = None
    last_value: Optional[float] = None

    try:
        while not (stop_event is not None and stop_event.is_set()):
            try:
                data = conn.recv(4096)
            except socket.timeout:
                continue
            except OSError as e:
                if verbose:
                    logger.debug("recv() error: %s", e)
                break

            if not data:
                break

            msg_type = data[0]

            if msg_type == MSG_MUT_REQ:
                n_mut_reqs += 1
                req = unpack_mut_req(data)
                deferred_reward = req["deferred_reward"]
                queue_cur_changed = req["queue_cur_changed"]
                if run_stats is not None and last_action is not None:
                    run_stats["rewarded_decisions"] += 1
                    if deferred_reward != 0.0:
                        run_stats["nonzero_rewards"] += 1
                delta_edges = req.get("delta_edges")
                found_crash = req.get("found_crash")
                found_new_bug = req.get("found_new_bug")

                # 1. Decode current raw 198-D Schema v3 state
                raw_state = decode_state(
                    req["coverage_vec"], req["history_vec"], config.ACTION_DIM
                )

                # Normalize once: s_{t+1} of the pending transition and the state the next
                # operator is chosen from are the same vector under the same frozen normalizer
                # (re-done below only if an update commits a new normalizer snapshot).
                record = enable_training and not (episode is not None and episode.phase != "adapt")
                norm_state = agent.normalize_state(raw_state, record_stats=record)
                norm_version = agent.normalizer_version

                # 2. Credit preceding action & finalize rollout transition BEFORE next action
                if last_action is not None:
                    monitor.record_confirmed_execution(
                        action=last_action,
                        reward=deferred_reward,
                        delta_edges=delta_edges,
                        found_crash=found_crash,
                        found_new_bug=found_new_bug,
                    )

                    collecting = not (episode is not None and episode.phase == "frozen")
                    if (enable_training and collecting and buffer is not None
                            and last_norm_state is not None):
                        next_norm_state = norm_state
                        buffer.add(
                            state=last_norm_state,
                            action=last_action,
                            reward=deferred_reward,
                            done=(queue_cur_changed == 1),
                            value=last_value,
                            log_prob=last_log_prob,
                            next_state=next_norm_state,
                            policy_version=agent.policy_version,
                            normalizer_version=agent.normalizer_version,
                        )

                        # 3. Synchronous rollout boundary: pause fuzzing until PPO optimization finishes
                        if buffer.is_full() and episode is not None and episode.phase == "measure":
                            completed_rollouts += 1
                            try:
                                episode.add_gradient(agent.compute_meta_gradient(buffer))
                            except Exception as exc:
                                failed_updates += 1
                                logger.error("Meta-gradient computation failed: %s", exc)
                                break
                            buffer.clear()
                        elif buffer.is_full():
                            completed_rollouts += 1
                            try:
                                t_upd = time.monotonic()
                                metrics = agent.update(buffer)
                                upd_ms = (time.monotonic() - t_upd) * 1000.0
                                validate_update_metrics(metrics)
                            except Exception as exc:
                                failed_updates += 1
                                logger.error(
                                    "Synchronous PPO update #%d failed (retaining rollout buffer & stopping): %s",
                                    completed_rollouts,
                                    exc,
                                )
                                break

                            successful_updates += 1
                            total_train_ms += upd_ms
                            if run_stats is not None:
                                run_stats["ppo_updates"] += 1
                                run_stats["train_ms"] += upd_ms
                                run_stats["last_entropy"] = float(metrics["entropy"])
                                run_stats["last_entropy_coef"] = float(metrics.get("entropy_coef", config.ENTROPY_COEF))
                                if abs(float(metrics["policy_loss"])) > 0.0:
                                    run_stats["updates_with_signal"] += 1
                            if episode is not None:
                                episode.after_update()
                            latest_training_entropy = float(metrics["entropy"])

                            logger.info(
                                "PPO update #%d completed in %.1f ms | Total Loss: %.4f | "
                                "Policy Loss: %.4f | Value Loss: %.4f | Entropy: %.4f | "
                                "Epochs: %d/%d | KL: %.5f (%s)",
                                metrics["rollout_id"],
                                upd_ms,
                                metrics["total_loss"],
                                metrics["policy_loss"],
                                metrics["value_loss"],
                                metrics["entropy"],
                                metrics["epochs_completed"],
                                config.PPO_EPOCHS,
                                metrics["final_kl"],
                                metrics["stop_reason"],
                            )

                            if metrics_recorder is not None:
                                metrics_recorder.record_update(metrics, upd_ms)

                            buffer.clear()

                            if ckpt_manager is not None:
                                ckpt_manager.maybe_save_periodic(agent)

                # 4. Select next operator under the active normalizer
                if agent.normalizer_version != norm_version:
                    norm_state = agent.normalize_state(raw_state, record_stats=False)
                action, log_prob, value = agent.select_action(
                    norm_state, deterministic=False, already_normalized=True
                )
                monitor.record_sampled(action)

                if n_mut_reqs % MONITOR_WINDOW_DECISIONS == 0:
                    win_rec = monitor.flush_window(
                        agent=agent,
                        elapsed_sec=time.monotonic() - session_start,
                        latest_training_entropy=latest_training_entropy,
                        reason="interval_1280",
                    )
                    logger.info(
                        "Operator histogram (window #%d, %d decisions, col_entropy=%s): sampled=%s executed=%s",
                        win_rec["window_id"],
                        win_rec["sampled_decisions"],
                        f"{win_rec['collection_entropy']:.4f}"
                        if win_rec["collection_entropy"] is not None
                        else "N/A",
                        win_rec["sampled_counts"],
                        win_rec["executed_counts"],
                    )
                    if metrics_recorder is not None:
                        metrics_recorder.record_action_window(win_rec)

                # 5. Transmit MSG_MUT_RESP to resume AFL++ execution
                resp = pack_mut_resp(action)
                conn.send(resp)

                # Update pending state tracking for next request's credit assignment
                last_norm_state = norm_state
                last_action = action
                last_log_prob = log_prob
                last_value = value

            elif msg_type == MSG_SEED_QUERY:
                n_seed_queries += 1
                resp = pack_seed_verd(q_value=0.85, accept=1)
                conn.send(resp)

            else:
                logger.warning("Unknown message type: 0x%02x (%d bytes)", msg_type, len(data))

    finally:
        elapsed_total = max(time.monotonic() - session_start, 1e-6)
        if monitor.has_data():
            flush_rec = monitor.flush_window(
                agent=agent,
                elapsed_sec=elapsed_total,
                latest_training_entropy=latest_training_entropy,
                reason="session_end_flush",
            )
            if metrics_recorder is not None:
                metrics_recorder.record_action_window(flush_rec)

        conn.close()
        logger.info(
            "Session closed. mut_reqs=%d | seed_queries=%d | completed_rollouts=%d | "
            "successful_updates=%d | failed_updates=%d | train_time=%.1f ms | throughput=%.1f req/s",
            n_mut_reqs,
            n_seed_queries,
            completed_rollouts,
            successful_updates,
            failed_updates,
            total_train_ms,
            float(n_mut_reqs) / elapsed_total,
        )

    return {
        "n_mut_reqs":          n_mut_reqs,
        "n_seed_queries":      n_seed_queries,
        "completed_rollouts":  completed_rollouts,
        "successful_updates":  successful_updates,
        "failed_updates":      failed_updates,
        "retained_buffer":     buffer,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Synchronous PPO Scheduler Daemon for AFL++ Custom Mutator")
    parser.add_argument("--sock", default=DEFAULT_SOCKET_PATH, help="UNIX domain socket path")
    parser.add_argument("--batch-size", type=int, default=1, help=argparse.SUPPRESS)
    parser.add_argument(
        "--load-checkpoint",
        type=str,
        default="",
        help="Existing live_afl v2 checkpoint path to restore at startup (PPO-11)",
    )
    parser.add_argument(
        "--save-checkpoint",
        type=str,
        default="",
        help="Destination path for final PPO checkpoint & periodic sibling checkpoints (PPO-11)",
    )
    parser.add_argument(
        "--metrics-dir",
        type=str,
        default="",
        help="Directory for ppo_epoch_metrics.csv, ppo_rollout_metrics.csv, and action monitoring JSONL",
    )
    parser.add_argument(
        "--entropy-coef",
        type=float,
        default=None,
        help="Entropy bonus coefficient (default: 0.01, or the --update-preset value; PPO-9)",
    )
    # Phase 2 update fixes. --update-preset v2 sets all of them; explicit flags override.
    parser.add_argument("--update-preset", choices=["exp2", "v2"], default="exp2",
                        help="exp2 = Experiment 1/2 update (default). v2 = gamma=lambda=0, "
                             "rollout 1024, 4 epochs, minibatch 256, entropy 0.001, separate "
                             "actor/critic clipping, no actor step on reward-free rollouts")
    parser.add_argument("--gamma", type=float, default=None, help="Discount (exp2: 0.95)")
    parser.add_argument("--gae-lambda", type=float, default=None, help="GAE lambda (exp2: 0.95)")
    parser.add_argument("--rollout-length", type=int, default=None, help="Rollout size (exp2: 128)")
    parser.add_argument("--ppo-epochs", type=int, default=None, help="Epochs per update (exp2: 10)")
    parser.add_argument("--minibatch-size", type=int, default=None, help="Minibatch (exp2: 32)")
    parser.add_argument("--separate-clip", action="store_true", default=None,
                        help="Clip actor and critic gradients separately")
    parser.add_argument("--skip-no-signal", action="store_true", default=None,
                        help="No actor update on rollouts with only zero rewards")
    parser.add_argument("--target-entropy", type=float, default=None,
                        help="Adapt the entropy coefficient to hold policy entropy near this "
                             "value in nats (uniform over 18 operators = 2.89)")
    parser.add_argument("--fast-inference", action="store_true", default=None,
                        help="numpy operator selection (same distribution, much faster; v2 default)")
    parser.add_argument("--torch-threads", type=int, default=None,
                        help="torch.set_num_threads (v2 default 1: parallel campaigns "
                             "otherwise oversubscribe the cores)")
    parser.add_argument("--zero-state", action="store_true",
                        help="Ablation: all-zero state (state-independent policy)")
    parser.add_argument(
        "--checkpoint-interval",
        type=float,
        default=300.0,
        help="Periodic checkpoint save interval in seconds (default: 300s; PPO-11)",
    )
    parser.add_argument(
        "--reward-mode",
        type=str,
        choices=list(VALID_REWARD_MODES),
        default="crash_only",
        help="Fault reward mode ('crash_only' or 'generalized_fault'; ENV-3)",
    )
    parser.add_argument("--no-train", action="store_true", help="Inference-only mode (disable online training)")
    # ---- Meta-learning extension -------------------------------------------------
    parser.add_argument("--mask-coverage", action="store_true",
                        help="Zero the 128 target-specific coverage bits of the state")
    parser.add_argument("--reset-normalizer", action="store_true",
                        help="After --load-checkpoint, discard the loaded state-normalizer statistics")
    parser.add_argument("--fresh-optimizer", action="store_true",
                        help="After --load-checkpoint, start with fresh Adam optimizers")
    parser.add_argument("--actor-lr", type=float, default=None, help="Actor learning rate (default: config)")
    parser.add_argument("--critic-lr", type=float, default=None, help="Critic learning rate (default: config)")
    parser.add_argument("--seed", type=int, default=None, help="Seed torch/numpy (fresh weights, sampling)")
    parser.add_argument("--inner-updates", type=int, default=0,
                        help="FOMAML episode: PPO updates before theta' is frozen (0 = off)")
    parser.add_argument("--meta-grad-rollouts", type=int, default=0,
                        help="FOMAML episode: rollouts at theta' used for the meta-gradient")
    parser.add_argument("--meta-grad-out", type=str, default="",
                        help="FOMAML episode: output path of the meta-gradient file")
    parser.add_argument("--init-only", type=str, default="",
                        help="Write a freshly initialised checkpoint to this path and exit")
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose debug logging")
    args = parser.parse_args()

    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        format="[ppo_daemon %(asctime)s] %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
        level=log_level,
        stream=sys.stderr,
    )

    if args.seed is not None:
        import random as _random
        import torch as _torch
        _random.seed(args.seed)
        np.random.seed(args.seed)
        _torch.manual_seed(args.seed)

    preset: Dict[str, Any] = dict(GAMMA=0.95, GAE_LAMBDA=0.95, ROLLOUT_LENGTH=128, PPO_EPOCHS=10,
                                  MINIBATCH_SIZE=32, ENTROPY_COEF=0.01, SEPARATE_GRAD_CLIP=False,
                                  SKIP_NO_SIGNAL_ACTOR=False, FAST_INFERENCE=False)
    torch_threads = args.torch_threads
    if args.update_preset == "v2":
        preset.update(GAMMA=0.0, GAE_LAMBDA=0.0, ROLLOUT_LENGTH=1024, PPO_EPOCHS=4,
                      MINIBATCH_SIZE=256, ENTROPY_COEF=0.001, SEPARATE_GRAD_CLIP=True,
                      SKIP_NO_SIGNAL_ACTOR=True, FAST_INFERENCE=True)
        if torch_threads is None:
            torch_threads = 1
    for key, val in (("GAMMA", args.gamma), ("GAE_LAMBDA", args.gae_lambda),
                     ("ROLLOUT_LENGTH", args.rollout_length), ("PPO_EPOCHS", args.ppo_epochs),
                     ("MINIBATCH_SIZE", args.minibatch_size), ("ENTROPY_COEF", args.entropy_coef),
                     ("SEPARATE_GRAD_CLIP", args.separate_clip),
                     ("SKIP_NO_SIGNAL_ACTOR", args.skip_no_signal),
                     ("FAST_INFERENCE", args.fast_inference)):
        if val is not None:
            preset[key] = val
    cfg_kwargs: Dict[str, Any] = dict(
        ACTION_DIM=TOTAL_OPERATORS,
        REWARD_MODE=args.reward_mode,
        CHECKPOINT_INTERVAL_SECONDS=args.checkpoint_interval,
        MASK_COVERAGE=bool(args.mask_coverage),
        ZERO_STATE=bool(args.zero_state),
        TARGET_ENTROPY=args.target_entropy,
        **preset,
    )
    if torch_threads:
        import torch as _torch_t
        _torch_t.set_num_threads(int(torch_threads))
    if args.actor_lr is not None:
        cfg_kwargs["ACTOR_LR"] = args.actor_lr
    if args.critic_lr is not None:
        cfg_kwargs["CRITIC_LR"] = args.critic_lr
    config = PPOConfig(**cfg_kwargs)
    agent = PPOAgent(config)
    logger.info("Update config (preset=%s): %s", args.update_preset,
                {**{k: getattr(config, k) for k in (*preset.keys(), "ZERO_STATE", "MASK_COVERAGE",
                                                   "TARGET_ENTROPY")}, "torch_threads": torch_threads})

    if args.init_only:
        agent.save(args.init_only, environment="live_afl")
        logger.info("Wrote freshly initialised checkpoint to %s", args.init_only)
        return

    episode: Optional[MetaEpisode] = None
    if args.inner_updates > 0 or args.meta_grad_rollouts > 0:
        if args.meta_grad_rollouts <= 0 or not args.meta_grad_out or args.no_train:
            logger.error("FOMAML episode needs --meta-grad-rollouts > 0, --meta-grad-out and training on")
            sys.exit(2)
        episode = MetaEpisode(args.inner_updates, args.meta_grad_rollouts, args.meta_grad_out)

    # PPO-11 Step 2: Explicit initialization behaviour (fail fast on invalid load checkpoint)
    if args.load_checkpoint:
        if not os.path.isfile(args.load_checkpoint):
            logger.error("Load checkpoint file does not exist: %s", args.load_checkpoint)
            sys.exit(1)
        try:
            t_load = time.monotonic()
            agent.load(args.load_checkpoint, expected_environment="live_afl")
            load_ms = (time.monotonic() - t_load) * 1000.0
            logger.info(
                "Restored live PPOAgent from %s (step=%d, global_epoch=%d, %.1f ms)",
                args.load_checkpoint,
                agent.policy_version,
                agent.global_epoch,
                load_ms,
            )
        except Exception as exc:
            logger.error("Failed to restore PPO checkpoint %s: %s", args.load_checkpoint, exc)
            sys.exit(1)
        if args.reset_normalizer:
            agent.reset_normalizer()
            logger.info("Loaded normalizer statistics discarded (--reset-normalizer)")
        if args.fresh_optimizer:
            agent.reset_optimizers(args.actor_lr, args.critic_lr)
            logger.info("Fresh Adam optimizers (--fresh-optimizer)")
    else:
        logger.info(
            "Initialized fresh PPOAgent (state_dim=%d, schema_v=%d, action_dim=%d, "
            "reward_mode=%s, entropy_coef=%.4f, target_kl=%.4f)",
            config.STATE_DIM,
            config.STATE_SCHEMA_VERSION,
            config.ACTION_DIM,
            config.REWARD_MODE,
            config.ENTROPY_COEF,
            config.TARGET_KL,
        )

    metrics_dir = args.metrics_dir
    if not metrics_dir and args.save_checkpoint:
        metrics_dir = os.path.join(os.path.dirname(os.path.abspath(args.save_checkpoint)), "..", "metrics")
        metrics_dir = os.path.abspath(metrics_dir)

    metrics_recorder = PPOMetricsRecorder(metrics_dir=metrics_dir) if metrics_dir else None
    ckpt_manager = (
        PeriodicCheckpointManager(args.save_checkpoint, config)
        if args.save_checkpoint and not args.no_train
        else None
    )

    # Warm up PyTorch policy network without mutating normalizer or action monitoring stats
    dummy_state = np.zeros(config.STATE_DIM, dtype=np.float32)
    agent.select_action(dummy_state, deterministic=False, record_stats=False)
    agent.pop_collection_monitoring()
    logger.info("PyTorch policy network warmed up.")

    run_stats: Dict[str, Any] = {
        "rewarded_decisions": 0, "nonzero_rewards": 0, "ppo_updates": 0,
        "updates_with_signal": 0, "train_ms": 0.0, "last_entropy": None,
    }
    run_t0 = time.monotonic()

    server = IPCServer(socket_path=args.sock)
    stop_event = threading.Event()

    # PPO-11 Step 6 & 8: Deferred signal handler so in-flight synchronous updates finish cleanly
    def _request_shutdown(signum: int, _frame: Any) -> None:
        logger.info("Received signal %d; requesting orderly shutdown after active boundary...", signum)
        stop_event.set()

    signal.signal(signal.SIGINT, _request_shutdown)
    signal.signal(signal.SIGTERM, _request_shutdown)

    server.start()
    logger.info(
        "PPO Learning Daemon ready on %s (mode=%s, save_ckpt=%s, metrics_dir=%s)",
        args.sock,
        "inference-only" if args.no_train else "synchronous-train",
        args.save_checkpoint or "none",
        metrics_dir or "none",
    )

    try:
        while not stop_event.is_set():
            client_res = server.accept(timeout=0.5)
            if client_res is None:
                continue
            conn, _addr = client_res
            res = handle_client(
                conn=conn,
                agent=agent,
                config=config,
                enable_training=not args.no_train,
                verbose=args.verbose,
                metrics_recorder=metrics_recorder,
                ckpt_manager=ckpt_manager,
                stop_event=stop_event,
                episode=episode,
                run_stats=run_stats,
            )
            if res["failed_updates"] > 0:
                logger.error("Stopping daemon due to unrecoverable PPO training failure.")
                break
    finally:
        if ckpt_manager is not None:
            ckpt_manager.save_final(agent)
        if metrics_dir:
            summary = dict(run_stats)
            n = max(summary["rewarded_decisions"], 1)
            summary["nonzero_reward_frac"] = summary["nonzero_rewards"] / n
            summary["update_signal_frac"] = (summary["updates_with_signal"]
                                             / max(summary["ppo_updates"], 1))
            summary["wall_s"] = time.monotonic() - run_t0
            summary["mask_coverage"] = bool(args.mask_coverage)
            summary["loaded_checkpoint"] = args.load_checkpoint or None
            if episode is not None:
                summary["meta_phase"] = episode.phase
                summary["meta_inner_updates"] = episode.updates_done
                summary["meta_grad_rollouts"] = episode.grad_rollouts
                summary["meta_grad_written"] = episode.phase == "frozen"
            try:
                os.makedirs(metrics_dir, exist_ok=True)
                with open(os.path.join(metrics_dir, "ppo_run_summary.json"), "w") as fh:
                    json.dump(summary, fh, indent=2)
            except OSError as exc:
                logger.warning("Could not write run summary: %s", exc)
        server.close()
        logger.info("PPO Learning Daemon shut down cleanly.")


if __name__ == "__main__":
    main()
