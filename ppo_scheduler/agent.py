"""
agent.py – PPO agent: action selection, synchronous rollout updates,
           KL early stopping, epoch telemetry, and safe v2 checkpointing.

Public interface
----------------
    agent = PPOAgent(config)
    action, log_prob, value = agent.select_action(state)
    metrics = agent.update(rollout_buffer)
    agent.save("checkpoints/ppo_final.pt", environment="live_afl")
    agent.load("checkpoints/ppo_final.pt", expected_environment="live_afl")
"""

from __future__ import annotations

import copy
import dataclasses
import logging
import math
import os
import threading
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from ppo_scheduler.buffer import RolloutBuffer
from ppo_scheduler.config import PPOConfig
from ppo_scheduler.losses import (
    combined_loss,
    entropy_loss,
    ppo_policy_loss,
    value_loss,
)
from ppo_scheduler.networks import Actor, Critic
from ppo_scheduler.state_preprocessor import StatePreprocessor

logger = logging.getLogger("ppo_scheduler.agent")

CHECKPOINT_VERSION: int = 2
VALID_ENVIRONMENTS: Tuple[str, ...] = ("live_afl", "mock")

_REQUIRED_CHECKPOINT_KEYS: Tuple[str, ...] = (
    "checkpoint_version",
    "state_schema_version",
    "environment",
    "state_dim",
    "action_dim",
    "step",
    "global_epoch",
    "actor_state",
    "critic_state",
    "actor_opt",
    "critic_opt",
    "normalizer",
    "config",
)


def _encode_config_primitives(cfg: PPOConfig) -> Dict[str, Any]:
    """Convert PPOConfig fields strictly into weights_only-safe Python primitives."""
    raw = dataclasses.asdict(cfg)
    encoded: Dict[str, Any] = {}
    for key, val in raw.items():
        if isinstance(val, np.generic):
            val = val.item()
        if not isinstance(val, (int, float, bool, str, type(None))):
            raise TypeError(
                f"Unsupported config field type for safe serialization: {key}={type(val)}"
            )
        encoded[str(key)] = val
    return encoded


def _encode_normalizer_tensors(norm_state: Dict[str, Any]) -> Dict[str, Any]:
    """Convert RunningNormalizer NumPy arrays/scalars into PyTorch tensors & ints (PPO-10)."""
    mean_arr = np.asarray(norm_state["mean"], dtype=np.float64).copy()
    m2_arr   = np.asarray(norm_state["M2"],   dtype=np.float64).copy()
    n_val    = int(norm_state["n"].item() if isinstance(norm_state["n"], np.generic) else norm_state["n"])
    dim_val  = int(norm_state["dim"].item() if isinstance(norm_state["dim"], np.generic) else norm_state["dim"])
    return {
        "n":    n_val,
        "dim":  dim_val,
        "mean": torch.from_numpy(mean_arr),
        "M2":   torch.from_numpy(m2_arr),
    }


def _validate_and_decode_normalizer(
    norm_obj: Any, expected_dim: int
) -> Dict[str, Any]:
    """Validate tensor-encoded normalizer state and restore float64 NumPy arrays (PPO-10)."""
    if not isinstance(norm_obj, dict):
        raise ValueError(f"Checkpoint normalizer must be a dict, got {type(norm_obj)}")
    for req_k in ("n", "dim", "mean", "M2"):
        if req_k not in norm_obj:
            raise ValueError(f"Checkpoint normalizer missing key '{req_k}'")

    n_val = norm_obj["n"]
    dim_val = norm_obj["dim"]
    if not isinstance(n_val, int) or isinstance(n_val, bool) or n_val < 0:
        raise ValueError(f"Invalid normalizer count n={n_val}")
    if not isinstance(dim_val, int) or isinstance(dim_val, bool) or dim_val != expected_dim:
        raise ValueError(f"Normalizer dim={dim_val} != expected {expected_dim}")

    mean_t = norm_obj["mean"]
    m2_t   = norm_obj["M2"]
    if not isinstance(mean_t, torch.Tensor) or not isinstance(m2_t, torch.Tensor):
        raise ValueError("Checkpoint normalizer 'mean' and 'M2' must be torch.Tensor")
    if tuple(mean_t.shape) != (expected_dim,) or tuple(m2_t.shape) != (expected_dim,):
        raise ValueError(
            f"Invalid normalizer tensor shapes: mean={tuple(mean_t.shape)}, M2={tuple(m2_t.shape)}"
        )
    if not torch.all(torch.isfinite(mean_t)) or not torch.all(torch.isfinite(m2_t)):
        raise ValueError("Checkpoint normalizer contains non-finite values")
    if torch.any(m2_t < 0):
        raise ValueError("Checkpoint normalizer 'M2' contains negative variance accumulators")

    return {
        "n":    int(n_val),
        "dim":  int(dim_val),
        "mean": mean_t.detach().cpu().numpy().astype(np.float64, copy=True),
        "M2":   m2_t.detach().cpu().numpy().astype(np.float64, copy=True),
    }


class PPOAgent:
    """PPO mutation-strategy scheduler agent.

    Maintains actor/critic networks with separate optimizers, frozen per-rollout
    state normalization, KL-based early stopping, epoch-level training telemetry,
    detached collection-time probability/entropy monitoring, and PyTorch 2.6+
    `weights_only=True` atomic checkpoint persistence.

    Args:
        config:       PPOConfig instance.
        preprocessor: StatePreprocessor (shared with the training loop so
                      normalization snapshots advance cleanly per rollout).
    """

    def __init__(
        self,
        config: PPOConfig,
        preprocessor: Optional[StatePreprocessor] = None,
    ) -> None:
        self._config = config
        self._device = config.resolve_device()

        self._preprocessor = preprocessor or StatePreprocessor(config)

        # Networks (§12)
        self.actor  = Actor(config).to(self._device)
        self.critic = Critic(config).to(self._device)

        # Separate optimizers with different learning rates (§19)
        self._actor_opt  = torch.optim.Adam(
            self.actor.parameters(), lr=config.ACTOR_LR
        )
        self._critic_opt = torch.optim.Adam(
            self.critic.parameters(), lr=config.CRITIC_LR
        )

        # Monotonic training identifiers (PPO-5/6 Step 6 & PPO-8 Step 5)
        self._step: int = 0          # completed rollout updates / policy_version
        self._global_epoch: int = 0  # completed gradient epochs across campaign

        # Cached exact normalized observation from most recent select_action()
        self.last_normalized_state: Optional[np.ndarray] = None

        # Detached device-resident collection monitoring accumulators (PPO-9 Step 4)
        self._mon_prob_sum = torch.zeros(config.ACTION_DIM, dtype=torch.float64, device=self._device)
        self._mon_ent_sum  = torch.zeros(1, dtype=torch.float64, device=self._device)
        self._mon_count: int = 0
        # numpy fast path (FAST_INFERENCE): weights cached until a parameter changes
        self._np_key: Optional[tuple] = None
        self._np_actor: Optional[list] = None
        self._np_critic: Optional[list] = None
        self._mon_prob_np = np.zeros(config.ACTION_DIM, dtype=np.float64)
        self._mon_ent_np = 0.0
        self._np_rng = np.random.default_rng(int(torch.initial_seed()) % (2 ** 63))
        # adaptive entropy coefficient (TARGET_ENTROPY)
        self._log_ent_coef = math.log(max(config.ENTROPY_COEF, config.ENTROPY_COEF_MIN))

    @property
    def policy_version(self) -> int:
        """Current policy parameter version (increments once per completed rollout update)."""
        return self._step

    @property
    def normalizer_version(self) -> int:
        """Current committed state-normalizer snapshot version."""
        return self._preprocessor.normalizer_version

    @property
    def global_epoch(self) -> int:
        """Cumulative completed PPO epochs across all rollout updates."""
        return self._global_epoch

    # ------------------------------------------------------------------
    # Observation normalization & Action selection (§13, PPO-5/6, PPO-9)
    # ------------------------------------------------------------------

    def normalize_state(
        self,
        state: np.ndarray,
        record_stats: Optional[bool] = None,
    ) -> np.ndarray:
        """Validate a raw 192-D state and normalize using the frozen rollout normalizer."""
        self._preprocessor.validate(state)
        return self._preprocessor.normalize(state, record_stats=record_stats)

    def select_action(
        self,
        state: np.ndarray,
        deterministic: bool = False,
        already_normalized: bool = False,
        record_stats: Optional[bool] = None,
    ) -> Tuple[int, float, float]:
        """Select a mutation strategy given the current observation.

        Args:
            state:              Raw 192-D numpy state (or normalized if already_normalized=True).
            deterministic:      If True, select argmax action (used during evaluation).
            already_normalized: Set True if caller already ran normalize_state() on `state`.
            record_stats:       Override whether staging normalizer records `state`.

        Returns:
            (action: int, log_prob: float, value: float)
        """
        if getattr(self._config, "FAST_INFERENCE", False) and not deterministic:
            return self._select_action_np(state, already_normalized, record_stats)

        if already_normalized:
            norm_np = np.asarray(state, dtype=np.float32).copy()
            processed = torch.from_numpy(norm_np)
        else:
            processed = self._preprocessor.process(state, record_stats=record_stats)
            norm_np = processed.detach().cpu().numpy().copy()

        self.last_normalized_state = norm_np
        tensor = processed.unsqueeze(0).to(self._device)  # (1, 192)

        self.actor.eval()
        self.critic.eval()
        with torch.no_grad():
            dist = self.actor.get_distribution(tensor)
            if deterministic:
                action_t = torch.argmax(dist.probs, dim=-1)
            else:
                action_t = dist.sample()
            log_prob_t = dist.log_prob(action_t)
            value_t    = self.critic(tensor)

            # Detached collection-time probability & entropy monitoring (PPO-9 Step 4)
            self._mon_prob_sum += dist.probs.squeeze(0).to(dtype=torch.float64)
            self._mon_ent_sum  += dist.entropy().squeeze(0).to(dtype=torch.float64)
            self._mon_count    += 1

        action   = int(action_t.item())
        log_prob = float(log_prob_t.item())
        value    = float(value_t.item())

        self.actor.train()
        self.critic.train()
        return action, log_prob, value

    # ------------------------------------------------------------------
    # numpy inference fast path
    # ------------------------------------------------------------------

    def _np_weights(self):
        mods = (id(self.actor), id(self.critic))
        if getattr(self, "_np_mods", None) != mods:      # load() swaps in new modules
            self._np_params = list(self.actor.parameters()) + list(self.critic.parameters())
            self._np_mods = mods
        key = (mods, tuple((p.data_ptr(), p._version) for p in self._np_params))
        if key != self._np_key:
            def layers(net):
                return [(m.weight.detach().cpu().numpy().astype(np.float32).T.copy(),
                         m.bias.detach().cpu().numpy().astype(np.float32).copy())
                        for m in net.net if isinstance(m, nn.Linear)]
            self._np_actor, self._np_critic, self._np_key = layers(self.actor), layers(self.critic), key
        return self._np_actor, self._np_critic

    @staticmethod
    def _mlp_np(x, layers):
        for i, (w, b) in enumerate(layers):
            x = x @ w + b
            if i < len(layers) - 1:
                x = np.tanh(x)
        return x

    def policy_np(self, norm_state: np.ndarray):
        """(probabilities, log-probabilities, value) for one normalized state."""
        actor_l, critic_l = self._np_weights()
        x = np.asarray(norm_state, dtype=np.float32)
        bound = self.actor.LOGIT_BOUND
        logits = (bound * np.tanh(self._mlp_np(x, actor_l) / bound)).astype(np.float64)
        logits -= logits.max()
        logp = logits - math.log(np.exp(logits).sum())
        value = float(self._mlp_np(x, critic_l)[0])
        return np.exp(logp), logp, value

    def _select_action_np(self, state, already_normalized, record_stats):
        if already_normalized:
            norm_np = np.asarray(state, dtype=np.float32).copy()
        else:
            norm_np = self._preprocessor.normalize(state, record_stats=record_stats).astype(np.float32)
        self.last_normalized_state = norm_np
        probs, logp, value = self.policy_np(norm_np)
        action = int(np.searchsorted(np.cumsum(probs), self._np_rng.random() * probs.sum(), side="right"))
        action = min(action, len(probs) - 1)
        self._mon_prob_np += probs
        self._mon_ent_np += float(-(probs * logp).sum())
        self._mon_count += 1
        return action, float(logp[action]), value

    @property
    def entropy_coef(self) -> float:
        """Entropy coefficient in use (adaptive when TARGET_ENTROPY is set)."""
        if getattr(self._config, "TARGET_ENTROPY", None) is None:
            return self._config.ENTROPY_COEF
        return math.exp(self._log_ent_coef)

    def pop_collection_monitoring(self) -> Dict[str, Any]:
        """Transfer accumulated collection probabilities/entropy to CPU and reset (PPO-9 Step 4)."""
        count = self._mon_count
        if count == 0:
            return {
                "decision_count": 0,
                "mean_probs": None,
                "collection_entropy": None,
            }

        with torch.no_grad():
            prob_sum = self._mon_prob_sum.detach().cpu().numpy() + self._mon_prob_np
            ent_sum = float(self._mon_ent_sum.item()) + self._mon_ent_np
            mean_probs = (prob_sum / float(count)).tolist()
            mean_ent   = ent_sum / float(count)
            self._mon_prob_sum.zero_()
            self._mon_ent_sum.zero_()
            self._mon_prob_np[:] = 0.0
            self._mon_ent_np = 0.0
            self._mon_count = 0

        return {
            "decision_count": count,
            "mean_probs": [float(p) for p in mean_probs],
            "collection_entropy": mean_ent,
        }

    # ------------------------------------------------------------------
    # Approximate KL Divergence & Synchronous PPO Update (PPO-5..8)
    # ------------------------------------------------------------------

    def calculate_approx_kl(
        self,
        all_states_t: torch.Tensor,
        all_actions_t: torch.Tensor,
        all_log_probs_t: torch.Tensor,
    ) -> float:
        """Compute non-negative sampled approximate KL across the full rollout (PPO-7 Step 3).

        Uses Schulman's k3 estimator: E[ (pi_new / pi_old - 1) - log(pi_new / pi_old) ] >= 0.
        """
        was_training = self.actor.training
        self.actor.eval()
        try:
            with torch.no_grad():
                dist = self.actor.get_distribution(all_states_t)
                new_lp = dist.log_prob(all_actions_t)
                if new_lp.shape != all_log_probs_t.shape:
                    raise ValueError(
                        f"Log-prob shape mismatch in KL calculation: "
                        f"{new_lp.shape} vs {all_log_probs_t.shape}"
                    )
                log_ratio = new_lp - all_log_probs_t
                approx_kl = float((torch.expm1(log_ratio) - log_ratio).mean().item())
        finally:
            if was_training:
                self.actor.train()
        return approx_kl

    def _prepare_rollout(self, buffer: RolloutBuffer):
        """Normalize rollout states, bootstrap V(s_T), compute GAE and return tensors.

        Shared by update() and compute_meta_gradient() so both optimise the
        identical PPO objective on identically prepared data.
        """
        cfg = self._config
        if getattr(buffer, "states_normalized", True):
            states_arr = np.stack(buffer._states, axis=0).astype(np.float32)
            last_next_arr = np.asarray(buffer._next_states[-1], dtype=np.float32)
        else:
            states_arr = np.stack(
                [self._preprocessor.normalize(s, record_stats=False) for s in buffer._states],
                axis=0,
            ).astype(np.float32)
            last_next_arr = self._preprocessor.normalize(
                buffer._next_states[-1], record_stats=False
            ).astype(np.float32)

        # Bootstrap value using collection critic & frozen rollout normalizer (PPO-5/6 Step 3)
        last_tensor = torch.tensor(
            last_next_arr, dtype=torch.float32
        ).unsqueeze(0).to(self._device)

        self.critic.eval()
        with torch.no_grad():
            next_value = float(self.critic(last_tensor).item())
        self.critic.train()

        if buffer._dones[-1]:
            next_value = 0.0

        buffer.compute_returns_and_advantages(
            next_value=next_value,
            gamma=cfg.GAMMA,
            gae_lambda=cfg.GAE_LAMBDA,
        )

        all_states_t     = torch.tensor(states_arr, dtype=torch.float32).to(self._device)
        all_actions_t    = torch.tensor(buffer._actions, dtype=torch.long).to(self._device)
        all_log_probs_t  = torch.tensor(buffer._old_log_probs, dtype=torch.float32).to(self._device)
        all_advantages_t = buffer._advantages.to(self._device)
        all_returns_t    = buffer._returns.to(self._device)
        return (all_states_t, all_actions_t, all_log_probs_t,
                all_advantages_t, all_returns_t)

    def update(self, buffer: RolloutBuffer) -> Dict[str, Any]:
        """Perform up to PPO_EPOCHS × minibatch updates on a completed synchronous rollout.

        Implements:
          - PPO-5 & PPO-6: Exact normalized observation training, collection critic
            bootstrap, failure rollback atomicity, and post-update normalizer commit.
          - PPO-7: Initial KL sanity check and epoch-end KL early stopping (TARGET_KL).
          - PPO-8: Minibatch-weighted epoch-level telemetry and global epoch tracking.
        """
        if len(buffer) == 0:
            raise ValueError("Cannot update PPOAgent from an empty RolloutBuffer.")

        cfg = self._config
        was_prep_training = self._preprocessor._training

        # Snapshot parameters & optimizers so mid-update numerical failures roll back cleanly
        actor_backup     = copy.deepcopy(self.actor.state_dict())
        critic_backup    = copy.deepcopy(self.critic.state_dict())
        actor_opt_backup = copy.deepcopy(self._actor_opt.state_dict())
        critic_opt_backup = copy.deepcopy(self._critic_opt.state_dict())
        saved_global_epoch = self._global_epoch
        saved_log_ent_coef = self._log_ent_coef

        try:
            (all_states_t, all_actions_t, all_log_probs_t,
             all_advantages_t, all_returns_t) = self._prepare_rollout(buffer)

            # PPO-7 Step 4: Verify initial KL ≈ 0 before optimizer step 1
            initial_kl = self.calculate_approx_kl(all_states_t, all_actions_t, all_log_probs_t)
            if not math.isfinite(initial_kl):
                raise RuntimeError(f"Non-finite initial KL divergence before update: {initial_kl}")
            if abs(initial_kl) > 1e-4:
                logger.warning(
                    "Unexpected pre-update KL divergence %.6f (> 1e-4); check policy/normalizer consistency.",
                    initial_kl,
                )

            rollout_id = self._step + 1
            n = len(buffer._states)

            epoch_history: List[Dict[str, Any]] = []
            epoch_kls: List[float] = []
            total_opt_steps = 0
            early_stopped = False
            stop_reason = "max_epochs"
            final_kl = initial_kl

            all_p_weighted = 0.0
            all_v_weighted = 0.0
            all_e_weighted = 0.0
            all_t_weighted = 0.0
            all_samples_processed = 0

            self.actor.train()
            self.critic.train()

            # No reward at all in this rollout: advantages are zero, so an actor step
            # would only apply the entropy bonus. Train the critic alone instead.
            actor_skipped = bool(
                getattr(cfg, "SKIP_NO_SIGNAL_ACTOR", False)
                and not any(r != 0.0 for r in buffer._rewards)
            )
            separate_clip = bool(getattr(cfg, "SEPARATE_GRAD_CLIP", False))

            for local_epoch in range(cfg.PPO_EPOCHS):
                indices = np.random.permutation(n)
                ep_p_sum = 0.0
                ep_v_sum = 0.0
                ep_e_sum = 0.0
                ep_t_sum = 0.0
                ep_samples = 0
                ep_opt_steps = 0

                for start in range(0, n, cfg.MINIBATCH_SIZE):
                    idx = indices[start: start + cfg.MINIBATCH_SIZE]
                    batch_len = len(idx)
                    if batch_len == 0:
                        continue

                    states_b  = all_states_t[idx]
                    actions_b = all_actions_t[idx]
                    old_lp_b  = all_log_probs_t[idx]
                    adv_b     = all_advantages_t[idx]
                    ret_b     = all_returns_t[idx]

                    dist_b   = self.actor.get_distribution(states_b)
                    new_lp_b = dist_b.log_prob(actions_b)
                    ent_b    = entropy_loss(dist_b)
                    values_b = self.critic(states_b)

                    p_loss = ppo_policy_loss(new_lp_b, old_lp_b, adv_b, cfg.CLIP_EPSILON)
                    v_loss = value_loss(values_b, ret_b)
                    total  = combined_loss(
                        p_loss, v_loss, ent_b, cfg.VALUE_COEF, self.entropy_coef
                    )

                    if not torch.isfinite(total):
                        raise RuntimeError(f"Non-finite total loss: {total.item()}")

                    self._actor_opt.zero_grad()
                    self._critic_opt.zero_grad()
                    if actor_skipped:
                        (cfg.VALUE_COEF * v_loss).backward()
                    else:
                        total.backward()
                    if separate_clip:
                        if not actor_skipped:
                            nn.utils.clip_grad_norm_(self.actor.parameters(), cfg.MAX_GRAD_NORM)
                        nn.utils.clip_grad_norm_(self.critic.parameters(),
                                                 getattr(cfg, "CRITIC_MAX_GRAD_NORM", cfg.MAX_GRAD_NORM))
                    else:
                        nn.utils.clip_grad_norm_(
                            list(self.actor.parameters()) + list(self.critic.parameters()),
                            cfg.MAX_GRAD_NORM,
                        )
                    if not actor_skipped:
                        self._actor_opt.step()
                        target_h = getattr(cfg, "TARGET_ENTROPY", None)
                        if target_h is not None:
                            # entropy below target -> raise the coefficient, above -> lower it
                            self._log_ent_coef = min(max(
                                self._log_ent_coef + cfg.ENTROPY_COEF_LR * (target_h - float(ent_b.item())),
                                math.log(cfg.ENTROPY_COEF_MIN)), math.log(cfg.ENTROPY_COEF_MAX))
                    self._critic_opt.step()

                    p_val = float(p_loss.item())
                    v_val = float(v_loss.item())
                    e_val = float(ent_b.item())
                    t_val = float(total.item())

                    ep_p_sum += p_val * batch_len
                    ep_v_sum += v_val * batch_len
                    ep_e_sum += e_val * batch_len
                    ep_t_sum += t_val * batch_len
                    ep_samples += batch_len
                    ep_opt_steps += 1
                    total_opt_steps += 1

                # PPO-7 Step 6: Full-rollout KL evaluation after completed epoch
                approx_kl = self.calculate_approx_kl(
                    all_states_t, all_actions_t, all_log_probs_t
                )
                if not math.isfinite(approx_kl):
                    raise RuntimeError(f"Non-finite post-epoch KL divergence: {approx_kl}")

                final_kl = approx_kl
                epoch_kls.append(approx_kl)
                self._global_epoch += 1

                denom = float(max(ep_samples, 1))
                ep_record = {
                    "rollout_id":      rollout_id,
                    "local_epoch":     local_epoch,
                    "global_epoch":    self._global_epoch,
                    "policy_loss":     ep_p_sum / denom,
                    "value_loss":      ep_v_sum / denom,
                    "total_loss":      ep_t_sum / denom,
                    "entropy":         ep_e_sum / denom,
                    "optimizer_steps": ep_opt_steps,
                    "approx_kl":       approx_kl,
                    "completed":       True,
                }
                epoch_history.append(ep_record)

                all_p_weighted += ep_p_sum
                all_v_weighted += ep_v_sum
                all_e_weighted += ep_e_sum
                all_t_weighted += ep_t_sum
                all_samples_processed += ep_samples

                if cfg.ENABLE_KL_EARLY_STOPPING and approx_kl > cfg.TARGET_KL:
                    early_stopped = True
                    stop_reason = "kl_exceeded"
                    break

        except Exception:
            # Roll back weights, optimizers, and epoch counter on failure (PPO-5/6 Step 6)
            self.actor.load_state_dict(actor_backup)
            self.critic.load_state_dict(critic_backup)
            self._actor_opt.load_state_dict(actor_opt_backup)
            self._critic_opt.load_state_dict(critic_opt_backup)
            self._global_epoch = saved_global_epoch
            self._log_ent_coef = saved_log_ent_coef
            if was_prep_training:
                self._preprocessor.train_mode()
            else:
                self._preprocessor.eval_mode()
            raise

        # Activate next rollout's normalization snapshot & policy version (PPO-5/6 Step 6)
        if was_prep_training:
            self._preprocessor.commit_normalizer_snapshot()
            self._preprocessor.train_mode()
        else:
            self._preprocessor.eval_mode()

        self._step = rollout_id
        total_denom = float(max(all_samples_processed, 1))

        return {
            "policy_loss":        all_p_weighted / total_denom,
            "value_loss":         all_v_weighted / total_denom,
            "entropy":            all_e_weighted / total_denom,
            "total_loss":         all_t_weighted / total_denom,
            "rollout_id":         self._step,
            "policy_version":     self._step,
            "normalizer_version": self._preprocessor.normalizer_version,
            "global_epoch":       self._global_epoch,
            "epochs_completed":   len(epoch_history),
            "optimizer_steps":    total_opt_steps,
            "initial_kl":         initial_kl,
            "final_kl":           final_kl,
            "early_stopped":      early_stopped,
            "stop_reason":        stop_reason,
            "actor_skipped":      actor_skipped,
            "entropy_coef":       self.entropy_coef,
            "epoch_kls":          epoch_kls,
            "epoch_history":      epoch_history,
        }

    # ------------------------------------------------------------------
    # Safe Atomic Checkpointing (PPO-10, PPO-11, PPO-12, DOC-1)
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Meta-learning support (first-order MAML)
    # ------------------------------------------------------------------

    def reset_normalizer(self) -> None:
        """Discard loaded running statistics: start normalization as on a fresh agent."""
        fresh = StatePreprocessor(self._config)
        self._preprocessor.load_state_dict(fresh.state_dict())
        self.last_normalized_state = None

    def reset_optimizers(self, actor_lr: Optional[float] = None,
                         critic_lr: Optional[float] = None) -> None:
        """Fresh Adam optimizers (no moments carried over from another target)."""
        self._actor_opt = torch.optim.Adam(
            self.actor.parameters(), lr=actor_lr or self._config.ACTOR_LR)
        self._critic_opt = torch.optim.Adam(
            self.critic.parameters(), lr=critic_lr or self._config.CRITIC_LR)

    def compute_meta_gradient(self, buffer: RolloutBuffer) -> Dict[str, Any]:
        """Gradient of the PPO loss on `buffer` at the current parameters, WITHOUT stepping.

        Used for the first-order MAML outer update: the rollout was collected
        with the adapted parameters theta' frozen, so the PPO ratio is 1 and the
        clipped surrogate reduces to the policy-gradient loss at theta'. The
        same loss terms (policy, value, entropy) as update() are used.

        Returns a dict with "actor"/"critic" name->gradient tensors (CPU) and
        scalar diagnostics.
        """
        if len(buffer) == 0:
            raise ValueError("Cannot compute a meta-gradient from an empty RolloutBuffer.")
        cfg = self._config
        (states_t, actions_t, old_lp_t, adv_t, ret_t) = self._prepare_rollout(buffer)

        self.actor.train()
        self.critic.train()
        dist = self.actor.get_distribution(states_t)
        new_lp = dist.log_prob(actions_t)
        ent = entropy_loss(dist)
        values = self.critic(states_t)
        p_loss = ppo_policy_loss(new_lp, old_lp_t, adv_t, cfg.CLIP_EPSILON)
        v_loss = value_loss(values, ret_t)
        total = combined_loss(p_loss, v_loss, ent, cfg.VALUE_COEF, cfg.ENTROPY_COEF)
        if not torch.isfinite(total):
            raise RuntimeError(f"Non-finite meta loss: {total.item()}")

        self._actor_opt.zero_grad()
        self._critic_opt.zero_grad()
        total.backward()
        grads = {
            "actor": {n: (p.grad.detach().cpu().clone() if p.grad is not None
                          else torch.zeros_like(p, device="cpu"))
                      for n, p in self.actor.named_parameters()},
            "critic": {n: (p.grad.detach().cpu().clone() if p.grad is not None
                           else torch.zeros_like(p, device="cpu"))
                       for n, p in self.critic.named_parameters()},
        }
        self._actor_opt.zero_grad()
        self._critic_opt.zero_grad()

        rewards = np.asarray(buffer._rewards, dtype=np.float32)
        return {
            "grads": grads,
            "policy_loss": float(p_loss.item()),
            "value_loss": float(v_loss.item()),
            "entropy": float(ent.item()),
            "mean_reward": float(rewards.mean()),
            "nonzero_reward_frac": float((rewards != 0).mean()),
            "n": int(len(buffer)),
        }

    def save(self, path: str, environment: str = "live_afl") -> None:
        """Atomically save actor, critic, optimizers, config, and tensor-encoded normalizer.

        Uses a temporary file in the target directory followed by `os.replace()`
        so interrupted writes never corrupt a previous valid checkpoint (PPO-11 Step 7).

        Args:
            path:        Destination checkpoint file path.
            environment: Provenance tag ('live_afl' or 'mock'; PPO-12 Step 5).
        """
        if environment not in VALID_ENVIRONMENTS:
            raise ValueError(
                f"Invalid checkpoint environment '{environment}'; expected one of {VALID_ENVIRONMENTS}"
            )

        abs_path = os.path.abspath(path)
        dir_name = os.path.dirname(abs_path)
        os.makedirs(dir_name, exist_ok=True)

        checkpoint = {
            "checkpoint_version":   CHECKPOINT_VERSION,
            "version":              CHECKPOINT_VERSION,
            "state_schema_version": int(self._config.STATE_SCHEMA_VERSION),
            "environment":          str(environment),
            "state_dim":            int(self._config.STATE_DIM),
            "action_dim":           int(self._config.ACTION_DIM),
            "reward_mode":          str(self._config.REWARD_MODE),
            "step":                 int(self._step),
            "policy_version":       int(self._step),
            "global_epoch":         int(self._global_epoch),
            "actor_state":          self.actor.state_dict(),
            "critic_state":         self.critic.state_dict(),
            "actor_opt":            self._actor_opt.state_dict(),
            "critic_opt":           self._critic_opt.state_dict(),
            "normalizer":           _encode_normalizer_tensors(self._preprocessor.state_dict()),
            "config":               _encode_config_primitives(self._config),
        }

        tmp_path = f"{abs_path}.tmp.{os.getpid()}.{threading.get_ident()}"
        try:
            torch.save(checkpoint, tmp_path)
            os.replace(tmp_path, abs_path)
        except Exception:
            if os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
            raise

    def load(
        self,
        path: str,
        expected_environment: Optional[str] = None,
    ) -> None:
        """Restore complete training state using PyTorch restricted loader (`weights_only=True`).

        Validates checkpoint format version, state schema version, dimensions,
        environment provenance, normalizer tensors, and network state dicts
        BEFORE modifying the active agent (PPO-10, PPO-12, DOC-1).

        Args:
            path:                 Path to the saved v2 checkpoint file.
            expected_environment: Optional required environment tag (e.g. 'live_afl').
        """
        ckpt = torch.load(path, map_location=self._device, weights_only=True)
        if not isinstance(ckpt, dict):
            raise ValueError(f"Invalid checkpoint container type: {type(ckpt)}")

        version = ckpt.get("checkpoint_version", ckpt.get("version"))
        if version != CHECKPOINT_VERSION:
            raise ValueError(
                f"Unsupported checkpoint_version={version}; expected {CHECKPOINT_VERSION}. "
                f"Use ppo_scheduler/migrate_checkpoint.py for trusted legacy v1 files."
            )

        for req_key in _REQUIRED_CHECKPOINT_KEYS:
            if req_key not in ckpt:
                raise ValueError(f"Checkpoint missing required key '{req_key}'")

        if ckpt.get("state_dim") != self._config.STATE_DIM:
            raise ValueError(
                f"Checkpoint STATE_DIM={ckpt.get('state_dim')} != {self._config.STATE_DIM} "
                f"(Schema v{self._config.STATE_SCHEMA_VERSION}; start with fresh weights after ENV-2)."
            )
        if ckpt.get("action_dim") != self._config.ACTION_DIM:
            raise ValueError(
                f"Checkpoint ACTION_DIM={ckpt.get('action_dim')} != "
                f"{self._config.ACTION_DIM}."
            )
        if ckpt.get("state_schema_version") != self._config.STATE_SCHEMA_VERSION:
            raise ValueError(
                f"Checkpoint STATE_SCHEMA_VERSION={ckpt.get('state_schema_version')} != "
                f"{self._config.STATE_SCHEMA_VERSION}."
            )

        ckpt_env = ckpt.get("environment")
        if ckpt_env not in VALID_ENVIRONMENTS:
            raise ValueError(
                f"Checkpoint has invalid environment tag '{ckpt_env}'; expected {VALID_ENVIRONMENTS}."
            )
        if expected_environment is not None and ckpt_env != expected_environment:
            raise ValueError(
                f"Checkpoint environment='{ckpt_env}' rejected by '{expected_environment}' loader (PPO-12)."
            )

        cfg_meta = ckpt.get("config")
        if not isinstance(cfg_meta, dict):
            raise ValueError("Checkpoint 'config' metadata must be a dictionary.")
        if (
            cfg_meta.get("STATE_DIM") != self._config.STATE_DIM
            or cfg_meta.get("ACTION_DIM") != self._config.ACTION_DIM
            or cfg_meta.get("STATE_SCHEMA_VERSION") != self._config.STATE_SCHEMA_VERSION
        ):
            raise ValueError("Checkpoint 'config' dimensions/schema conflict with active config.")

        step_val = ckpt.get("step")
        global_ep_val = ckpt.get("global_epoch")
        if not isinstance(step_val, int) or isinstance(step_val, bool) or step_val < 0:
            raise ValueError(f"Invalid checkpoint step={step_val}")
        if not isinstance(global_ep_val, int) or isinstance(global_ep_val, bool) or global_ep_val < 0:
            raise ValueError(f"Invalid checkpoint global_epoch={global_ep_val}")

        decoded_norm = _validate_and_decode_normalizer(
            ckpt["normalizer"], expected_dim=StatePreprocessor.CONTINUOUS_DIM
        )

        # Stage into temporary networks/optimizers first so invalid state_dicts never corrupt `self`
        staged_actor  = Actor(self._config).to(self._device)
        staged_critic = Critic(self._config).to(self._device)
        staged_actor.load_state_dict(ckpt["actor_state"])
        staged_critic.load_state_dict(ckpt["critic_state"])

        staged_actor_opt  = torch.optim.Adam(staged_actor.parameters(), lr=self._config.ACTOR_LR)
        staged_critic_opt = torch.optim.Adam(staged_critic.parameters(), lr=self._config.CRITIC_LR)
        staged_actor_opt.load_state_dict(ckpt["actor_opt"])
        staged_critic_opt.load_state_dict(ckpt["critic_opt"])

        # Commit validated state atomically onto `self`
        self.actor = staged_actor
        self.critic = staged_critic
        self._actor_opt = staged_actor_opt
        self._critic_opt = staged_critic_opt
        self._preprocessor.load_state_dict(decoded_norm)
        self._step = int(step_val)
        self._global_epoch = int(global_ep_val)
        self.last_normalized_state = None
        self._mon_prob_sum.zero_()
        self._mon_ent_sum.zero_()
        self._mon_count = 0
