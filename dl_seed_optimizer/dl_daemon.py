#!/usr/bin/env python3
"""
dl_daemon.py – Production DL Seed Prioritization Daemon for AFL++.

Architecture:
  - Listens on UNIX domain socket: DL_SOCKET_PATH (/tmp/afl_dl_bridge.sock)
  - IPC handler thread:
      1. Receives MSG_TRACE_SUBMIT (seed_id, trace_path) from AFL++ mutator.
      2. Reads execution trace from /dev/shm.
      3. Scores seed via SeedQNetwork forward pass (or cache).
      4. Decides accept/skip based on Q-ranking & ε-greedy exploration.
      5. Responds with MSG_TRACE_SCORE (q_value, accept) in < 2ms.
      6. Receives MSG_DL_REWARD and queues experiences into ReplayBuffer.
  - Background training thread:
      Runs DQNTrainer.train_step() asynchronously so PyTorch gradient
      updates never block the AFL++ forkserver or IPC responses.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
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
import torch

# Ensure adaptive-fuzzer/ipc_bridge and Research are in sys.path
_DL_DIR = os.path.dirname(os.path.abspath(__file__))
_RESEARCH_DIR = os.path.dirname(_DL_DIR)
_IPC_DIR = os.path.join(_RESEARCH_DIR, "adaptive-fuzzer", "ipc_bridge")

for p in [_RESEARCH_DIR, _IPC_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)

from dl_seed_optimizer.config import DLConfig
from dl_seed_optimizer.models import SeedQNetwork
from dl_seed_optimizer.replay_buffer import Transition
from dl_seed_optimizer.reward import compute_dl_reward
from dl_seed_optimizer.tokenizer import tokenize_fixed
from dl_seed_optimizer.trace_reader import read_trace
from dl_seed_optimizer.trainer import DQNTrainer
from server_python.socket_server import (
    DL_SOCKET_PATH,
    MSG_DL_REWARD,
    MSG_TRACE_SUBMIT,
    IPCServer,
    pack_trace_score,
    unpack_dl_reward,
    unpack_trace_submit,
)

logger = logging.getLogger("dl_daemon")


class ActiveSeedRound:
    """Tracks feedback and accumulated metrics for a seed's active fuzzing round (DL-7 Option C)."""

    def __init__(
        self,
        seed_id: int,
        tokens: torch.LongTensor,
        length: int,
        reward_mode: str = "crash_only",
    ) -> None:
        self.seed_id: int = seed_id
        self.tokens: torch.LongTensor = tokens
        self.length: int = length
        self.reward_mode: str = reward_mode
        self.accumulated_edges: int = 0
        self.found_crash: int = 0
        self.found_new_bug: int = 0
        self.exec_count: int = 0

    def add_feedback(self, delta_edges: int, crash: int, new_bug: int = 0) -> None:
        """Accumulate feedback from one mutation execution during this round."""
        self.accumulated_edges += max(0, int(delta_edges))
        if crash:
            self.found_crash = 1
        if new_bug:
            self.found_new_bug = 1
        self.exec_count += 1

    def has_qualifying_fault(self) -> bool:
        """True if this round triggered a fault eligible under the active reward mode (ENV-3)."""
        if self.found_crash:
            return True
        if self.reward_mode == "generalized_fault" and self.found_new_bug:
            return True
        return False

    def compute_total_reward(self) -> float:
        """Compute the total scalar reward for the completed seed round (Eq. 1 + ENV-3)."""
        return compute_dl_reward(
            prev_total_edges=0,
            curr_total_edges=self.accumulated_edges,
            prev_crashes=0,
            curr_crashes=self.found_crash,
            total_execs=self.exec_count,
            found_new_bug=self.found_new_bug,
            reward_mode=self.reward_mode,
        )


class BackgroundDQNWorker:
    """Asynchronous background worker paced by DLConfig.TRAIN_INTERVAL new transitions."""

    def __init__(
        self,
        trainer: DQNTrainer,
        on_sync_callback: Optional[Any] = None,
        checkpoint_path: str = "",
    ) -> None:
        self.trainer = trainer
        self.on_sync_callback = on_sync_callback
        self.checkpoint_path = checkpoint_path
        self.running = True
        self._last_model_version = trainer.model_version
        self._last_trained_pushed = 0
        self._last_ckpt_mono = time.monotonic()
        self._versioned_ckpts: List[str] = []
        self.thread = threading.Thread(target=self._worker_loop, daemon=True)
        self.thread.start()

    def _maybe_save_periodic(self) -> None:
        if not self.checkpoint_path:
            return
        interval = float(getattr(self.trainer.config, "CHECKPOINT_INTERVAL_SECONDS", 300.0))
        retention = max(1, int(getattr(self.trainer.config, "CHECKPOINT_RETENTION_COUNT", 3)))
        now = time.monotonic()
        if (now - self._last_ckpt_mono) < interval:
            return
        self._last_ckpt_mono = now
        ckpt_dir = os.path.dirname(os.path.abspath(self.checkpoint_path))
        latest_path = os.path.join(ckpt_dir, "dl_latest.pt")
        step_path = os.path.join(ckpt_dir, f"dl_step_{self.trainer.gradient_steps:06d}.pt")
        self.trainer.save_checkpoint(latest_path)
        self.trainer.save_checkpoint(step_path)
        if step_path not in self._versioned_ckpts:
            self._versioned_ckpts.append(step_path)
        while len(self._versioned_ckpts) > retention:
            old = self._versioned_ckpts.pop(0)
            try:
                if os.path.exists(old):
                    os.remove(old)
            except OSError:
                pass

    def _worker_loop(self) -> None:
        interval = max(1, int(getattr(self.trainer.config, "TRAIN_INTERVAL", 4)))
        min_buf = int(getattr(self.trainer.config, "MIN_BUFFER_SIZE", 128))
        while self.running:
            try:
                pushed = self.trainer.buffer.total_pushed
                if (
                    len(self.trainer.buffer) >= min_buf
                    and (pushed - self._last_trained_pushed) >= interval
                ):
                    metrics = self.trainer.train_step()
                    self._last_trained_pushed += interval
                    if metrics:
                        if self.trainer.model_version > self._last_model_version:
                            self._last_model_version = self.trainer.model_version
                            if self.on_sync_callback:
                                self.on_sync_callback()
                        self._maybe_save_periodic()
                        time.sleep(0.001)
                        continue
                time.sleep(0.02)
            except Exception as e:
                logger.error("Error during background DQN update: %s", e)
                time.sleep(0.05)

    def stop(self) -> None:
        self.running = False
        if self.thread.is_alive():
            self.thread.join(timeout=1.0)


class DLDaemon:
    """Production server managing IPC inference and asynchronous training."""

    def __init__(
        self,
        config: Optional[DLConfig] = None,
        socket_path: str = DL_SOCKET_PATH,
        enable_training: bool = True,
        checkpoint_path: str = "",
    ) -> None:
        self.config = config or DLConfig()
        self.socket_path = socket_path
        self.trainer = DQNTrainer(self.config)
        self.checkpoint_path = checkpoint_path
        self.enable_training = enable_training

        # Q-value Cache (DL-11): seed_id -> (q_val, timestamp, step_at_eval)
        self.q_cache: Dict[int, Tuple[float, float, int]] = {}
        self.cache_ttl: float = getattr(self.config, "CACHE_TTL_SECONDS", 30.0)
        self.cache_max_steps: int = getattr(self.config, "CACHE_MAX_STEPS", 100)
        self.cache_lock = threading.Lock()

        # Ranking state: recent Q-values for percentile thresholding
        self.recent_q_values: List[float] = []
        self.ranking_lock = threading.Lock()

        # Bounded LRU seed trace memory for replay transitions: seed_id -> (tokens, length)
        self.seed_traces: OrderedDict[int, Tuple[torch.LongTensor, int]] = OrderedDict()
        self.max_seed_traces: int = int(getattr(self.config, "MAX_CACHED_SEED_TRACES", 10_000))
        self.last_seed_id: Optional[int] = None
        self.seed_traces_lock = threading.Lock()

        # Seed round state tracking for DL-7 Option C (Episodic MDP)
        self.active_round: Optional[ActiveSeedRound] = None
        self.prev_round: Optional[ActiveSeedRound] = None
        self.active_round_lock = threading.Lock()

        # IPC Server & idempotent shutdown guard
        self.server = IPCServer(socket_path=self.socket_path)
        self.running = False
        self._stop_lock = threading.Lock()
        self._stopped = False

        # Load checkpoint if provided
        if self.checkpoint_path and os.path.exists(self.checkpoint_path):
            logger.info("Loading checkpoint from %s", self.checkpoint_path)
            self.trainer.load_checkpoint(self.checkpoint_path)

        # Warm up neural network BEFORE starting background worker to avoid init race
        self._warmup()

        # Background trainer
        self.worker: Optional[BackgroundDQNWorker] = None
        if self.enable_training:
            self.worker = BackgroundDQNWorker(
                self.trainer,
                on_sync_callback=self._on_target_sync,
                checkpoint_path=self.checkpoint_path,
            )
            logger.info("Asynchronous DQN live training enabled.")

    def _warmup(self) -> None:
        """Warm up the neural network so the first query runs with zero JIT lag."""
        dummy_tokens = torch.randint(1, 100, (1, 16), dtype=torch.long, device=self.trainer.device)
        dummy_lens = torch.tensor([16], dtype=torch.long, device=self.trainer.device)
        with self.trainer.model_lock, torch.no_grad():
            self.trainer.online_net.eval()
            _ = self.trainer.online_net(dummy_tokens, dummy_lens)
        logger.info("SeedQNetwork warmed up.")

    def _on_target_sync(self) -> None:
        """Called when target network syncs and model_version bumps."""
        with self.cache_lock:
            self.q_cache.clear()
        logger.debug("Target network synced: cleared Q-value cache.")

    def model_ready(self) -> bool:
        """True once the Q-network has trained enough to be trusted with energy."""
        need = int(getattr(self.config, "MIN_GRAD_STEPS_FOR_ENERGY", 0))
        return self.trainer.gradient_steps >= need

    def should_accept(self, q_value: float) -> int:
        """Determine whether to accept or skip a seed based on Q-ranking / exploration.

        When config.USE_CONTINUOUS_ENERGY is True (DL-5 Option A, default), all seeds
        are accepted (returns 1) to eliminate corpus starvation deadlock, and mutation
        budget is scaled continuously via compute_energy_scale().

        When config.USE_CONTINUOUS_ENERGY is False (DL-5 Option B fallback), smooth
        probabilistic gating is applied with a guaranteed exploration floor (P_min = 0.20).
        """
        if not math.isfinite(q_value):
            return 1
        with self.ranking_lock:
            self.recent_q_values.append(q_value)
            if len(self.recent_q_values) > 500:
                self.recent_q_values.pop(0)

        if getattr(self.config, "USE_CONTINUOUS_ENERGY", True):
            # Option A: Continuous energy scheduling - accept all seeds, no starvation
            return 1

        return self.should_accept_probabilistic(q_value)

    def should_accept_probabilistic(self, q_value: float) -> int:
        """Probabilistic acceptance with guaranteed 20% exploration floor (DL-5 Option B).

        Replaces the hard binary median cutoff with a temperature-scaled logistic
        probability clamped to [0.20, 1.0], preventing starvation of novel seeds.
        """
        with self.ranking_lock:
            if len(self.recent_q_values) < 10:
                return 1
            q_median = float(np.median(self.recent_q_values))
            q_iqr = float(np.percentile(self.recent_q_values, 75) - np.percentile(self.recent_q_values, 25)) + 1e-6

        # Temperature-scaled sigmoid
        x = (q_value - q_median) / q_iqr
        prob = 1.0 / (1.0 + np.exp(-x))

        # Clamp probability to range [0.20, 1.0] (prevents total starvation)
        prob_clamped = max(0.20, min(1.0, float(prob)))

        # Exploration check (floor is max(prob_clamped, epsilon))
        if np.random.rand() < max(prob_clamped, self.trainer.epsilon):
            return 1

        return 0

    def compute_energy_scale(self, q_value: float) -> float:
        """Compute continuous mutation energy scaling factor from Q-value (DL-4).

        Maps predicted expected yield Q(S) to an energy multiplier in [0.2, 4.0]
        based on running z-score statistics over recent candidate seeds.
        """
        if not math.isfinite(q_value):
            return 1.0
        with self.ranking_lock:
            if len(self.recent_q_values) < 10:
                return 1.0
            mean = float(np.mean(self.recent_q_values))
            std = float(np.std(self.recent_q_values))
            z_score = (q_value - mean) / (std + 1e-6)
            return float(np.clip(1.0 + 0.5 * z_score, 0.2, 4.0))

    def _flush_round_unlocked(self, round_obj: Optional[ActiveSeedRound]) -> None:
        """Flush a completed seed round into the replay buffer (DL-7 Option C & DL-10)."""
        if round_obj is None:
            return

        total_reward = round_obj.compute_total_reward()
        # DL-10 & ENV-3 Step 9: Replay buffer curation
        # Store when positive reward or qualifying fault occurred; in 'crash_only'
        # mode, non-crashing bug activations remain evaluation-only events.
        if (total_reward > 0.0 or round_obj.has_qualifying_fault()) and round_obj.length > 0:
            transition = Transition(
                seed_id=round_obj.seed_id,
                trace_tokens=round_obj.tokens,
                trace_len=round_obj.length,
                reward=total_reward,
                next_trace_tokens=round_obj.tokens,  # Masked out by done=True
                next_trace_len=round_obj.length,
                done=True,  # EPISODE BOUNDARY: Cancels bootstrap term in trainer!
            )
            self.trainer.buffer.push(transition)
            logger.debug(
                "Flushed seed round %d: reward=%.2f, execs=%d, crash=%d",
                round_obj.seed_id,
                total_reward,
                round_obj.exec_count,
                round_obj.found_crash,
            )

    def _flush_all_rounds(self) -> None:
        """Thread-safe flush of all active/pending rounds (e.g. on shutdown/client disconnect)."""
        with self.active_round_lock:
            if self.prev_round is not None:
                self._flush_round_unlocked(self.prev_round)
                self.prev_round = None
            if self.active_round is not None:
                self._flush_round_unlocked(self.active_round)
                self.active_round = None

    def score_trace(self, seed_id: int, edges: np.ndarray) -> float:
        """Score an execution trace and cache the result with TTL & step limits (DL-11)."""
        now = time.time()
        curr_step = self.trainer.gradient_steps

        with self.cache_lock:
            if seed_id in self.q_cache:
                q_val, cached_time, cached_step = self.q_cache[seed_id]
                # Valid only if within TTL and within gradient step tolerance (DL-11)
                if (now - cached_time < self.cache_ttl) and (curr_step - cached_step < self.cache_max_steps):
                    return q_val

        if len(edges) == 0:
            q_val = 0.0
        else:
            tokens = tokenize_fixed(edges)
            q_val = self.trainer.score_tokens(tokens)

        with self.cache_lock:
            self.q_cache[seed_id] = (q_val, now, curr_step)

        return q_val

    def handle_client(self, conn: Any) -> None:
        """Handle IPC connection with bounded-timeout message processing."""
        n_queries = 0
        n_rewards = 0

        if hasattr(conn, "settimeout"):
            try:
                conn.settimeout(0.5)
            except OSError:
                pass

        try:
            while self.running:
                try:
                    data = conn.recv(4096)
                except socket.timeout:
                    continue
                except OSError:
                    break

                if not data:
                    break

                msg_type = data[0]

                if msg_type == MSG_TRACE_SUBMIT:
                    n_queries += 1
                    req = unpack_trace_submit(data)
                    seed_id = req["seed_id"]
                    trace_path = req["trace_path"]

                    # Read trace from /dev/shm
                    edges: np.ndarray = np.zeros(0, dtype=np.uint16)
                    try:
                        _, edges = read_trace(trace_path)
                    except Exception as e:
                        logger.debug("Could not read trace at %s: %s", trace_path, e)

                    # DL-13: Ingestion gating – discard empty/unreadable traces before replay insertion
                    if len(edges) == 0:
                        logger.warning(
                            "Seed %d produced empty/unreadable trace (%s); skipping replay insertion",
                            seed_id,
                            trace_path,
                        )
                        q_val = 0.0
                        verdict = 1  # Default to accept
                        resp = pack_trace_score(q_val, verdict)
                        conn.send(resp)
                        continue

                    # Store valid non-empty trace for potential replay transition (bounded LRU)
                    tokens = tokenize_fixed(edges)
                    trace_len = len(edges)
                    with self.seed_traces_lock:
                        self.seed_traces[seed_id] = (tokens, trace_len)
                        self.seed_traces.move_to_end(seed_id)
                        while len(self.seed_traces) > self.max_seed_traces:
                            self.seed_traces.popitem(last=False)
                        self.last_seed_id = seed_id

                    # Manage episodic active seed round (DL-7 Option C)
                    with self.active_round_lock:
                        if self.prev_round is not None:
                            self._flush_round_unlocked(self.prev_round)
                            self.prev_round = None

                        if self.active_round is not None:
                            if self.active_round.seed_id != seed_id:
                                # Save as prev_round in case deferred tail reward arrives for it (REW-4 / DL-8)
                                self.prev_round = self.active_round
                                self.active_round = ActiveSeedRound(
                                    seed_id, tokens, trace_len, reward_mode=self.config.REWARD_MODE
                                )
                            else:
                                if self.active_round.exec_count > 0:
                                    self._flush_round_unlocked(self.active_round)
                                self.active_round = ActiveSeedRound(
                                    seed_id, tokens, trace_len, reward_mode=self.config.REWARD_MODE
                                )
                        else:
                            self.active_round = ActiveSeedRound(
                                seed_id, tokens, trace_len, reward_mode=self.config.REWARD_MODE
                            )

                    # Inference scoring & continuous energy telemetry
                    q_val = self.score_trace(seed_id, edges)
                    if not self.model_ready():
                        # Untrained network: neutral energy (NaN -> 1.0x in the mutator)
                        q_val = float("nan")
                    verdict = self.should_accept(q_val)
                    energy_scale = self.compute_energy_scale(q_val)
                    logger.debug(
                        "Scored seed %d (len=%d): Q=%.4f accept=%d energy=%.2fx",
                        seed_id, trace_len, q_val, verdict, energy_scale,
                    )

                    # Immediate response
                    resp = pack_trace_score(q_val, verdict)
                    conn.send(resp)

                elif msg_type == MSG_DL_REWARD:
                    n_rewards += 1
                    rew_msg = unpack_dl_reward(data)
                    seed_id = rew_msg["seed_id"]
                    delta_edges = rew_msg["delta_edges"]
                    found_crash = rew_msg["found_crash"]
                    found_new_bug = rew_msg.get("found_new_bug", 0)
                    total_execs = rew_msg["total_execs"]

                    # Accumulate reward feedback into active seed round (DL-7 Option C & ENV-3)
                    with self.active_round_lock:
                        if self.active_round is not None and self.active_round.seed_id == seed_id:
                            # If prev_round was still lingering, flush it now
                            if self.prev_round is not None:
                                self._flush_round_unlocked(self.prev_round)
                                self.prev_round = None
                            self.active_round.add_feedback(delta_edges, found_crash, found_new_bug)
                        elif self.prev_round is not None and self.prev_round.seed_id == seed_id:
                            # Tail execution feedback belonging to prev_round (REW-4 / DL-8)
                            self.prev_round.add_feedback(delta_edges, found_crash, found_new_bug)
                            self._flush_round_unlocked(self.prev_round)
                            self.prev_round = None
                        else:
                            # Seed ID doesn't match active or prev round (e.g. cold start / skipped trace)
                            if self.prev_round is not None:
                                self._flush_round_unlocked(self.prev_round)
                                self.prev_round = None
                            if self.active_round is not None:
                                self._flush_round_unlocked(self.active_round)
                                self.active_round = None

                            with self.seed_traces_lock:
                                trace_info = self.seed_traces.get(seed_id)

                            if trace_info is not None:
                                tok, l = trace_info
                                self.active_round = ActiveSeedRound(
                                    seed_id, tok, l, reward_mode=self.config.REWARD_MODE
                                )
                                self.active_round.add_feedback(delta_edges, found_crash, found_new_bug)
                else:
                    logger.warning("Unknown message type: 0x%02x (%d bytes)", msg_type, len(data))

        finally:
            conn.close()
            self._flush_all_rounds()
            logger.info("Client session ended. Handled %d trace queries, %d rewards.", n_queries, n_rewards)

    def serve_forever(self) -> None:
        """Start server and accept client connections."""
        self.server.start()
        self.running = True
        logger.info("DLDaemon listening on %s", self.socket_path)

        try:
            while self.running:
                try:
                    client_res = self.server.accept(timeout=0.5)
                except Exception:
                    break
                if client_res is None:
                    continue
                conn, _ = client_res
                logger.info("AFL++ instance connected to DL bridge.")
                self.handle_client(conn)
        finally:
            self.stop()

    def stop(self) -> None:
        """Idempotent clean shutdown."""
        self.running = False
        with self._stop_lock:
            if self._stopped:
                return
            self._stopped = True
        self._flush_all_rounds()
        if self.worker:
            self.worker.stop()
        if self.checkpoint_path:
            self.trainer.save_checkpoint(self.checkpoint_path)
        self.server.close()
        logger.info("DLDaemon stopped cleanly.")


def main() -> None:
    parser = argparse.ArgumentParser(description="DL Seed Prioritization Daemon for AFL++")
    parser.add_argument("--sock", default=DL_SOCKET_PATH, help="UNIX domain socket path")
    parser.add_argument("--checkpoint", type=str, default="", help="Path to checkpoint file")
    parser.add_argument(
        "--reward-mode",
        type=str,
        choices=["crash_only", "generalized_fault"],
        default="crash_only",
        help="Fault reward mode ('crash_only' or 'generalized_fault'; ENV-3)",
    )
    parser.add_argument("--no-train", action="store_true", help="Disable online training (inference only)")
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable verbose debug logging")
    args = parser.parse_args()

    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        format="[dl_daemon %(asctime)s] %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
        level=log_level,
        stream=sys.stderr,
    )

    cfg = DLConfig(REWARD_MODE=args.reward_mode)
    daemon = DLDaemon(
        config=cfg,
        socket_path=args.sock,
        enable_training=(not args.no_train),
        checkpoint_path=args.checkpoint,
    )

    def _shutdown(signum, frame):
        logger.info("Caught signal %d; requesting orderly shutdown...", signum)
        daemon.running = False

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    daemon.serve_forever()


if __name__ == "__main__":
    main()
