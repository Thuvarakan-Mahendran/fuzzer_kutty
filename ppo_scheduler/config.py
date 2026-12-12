"""
config.py – Central configuration for the PPO mutation-strategy scheduler.

Schema v3 (ENV-2 + ENV-3):
  - DEFAULT_STATE_DIM  = 198 (128 coverage bits + 70 history/telemetry floats)
  - DEFAULT_ACTION_DIM = 18  (matching TOTAL_OPERATORS in c_mutator/operators.h)
  - PPO_STATE_SCHEMA_VERSION = 3
"""

from __future__ import annotations

import dataclasses
from typing import Optional, Tuple

DEFAULT_STATE_DIM: int = 198
"""Total PPO state dimension (128 coverage + 3*18 operator history + 16 telemetry)."""

DEFAULT_ACTION_DIM: int = 18
"""Shared operator action-space size matching TOTAL_OPERATORS in operators.h."""

PPO_STATE_SCHEMA_VERSION: int = 3
"""Live 198-D PPO state schema version (ENV-2 3x18 operator blocks + 16 telemetry)."""

OPERATOR_NAMES: Tuple[str, ...] = (
    "bitflip_1",
    "bitflip_2",
    "bitflip_4",
    "byteflip_1",
    "byteflip_2",
    "byteflip_4",
    "arith_inc_8",
    "arith_dec_8",
    "arith_inc_16",
    "arith_dec_16",
    "interesting_8",
    "block_del",
    "block_ins",
    "splice",
    "arith_inc_32",
    "arith_dec_32",
    "interesting_16",
    "interesting_32",
)

VALID_REWARD_MODES: Tuple[str, ...] = ("crash_only", "generalized_fault")


@dataclasses.dataclass
class PPOConfig:
    """Validated PPO + state configuration (Schema v3: 198-D state, 18 operators).

    Note: The base paper (§III-B.1) describes 128 coverage + 64 mutation-history
    features (192-D). Expanding the operator pool from 14 to 18 actions (ENV-2)
    expands each of the three operator-history blocks from 16 to 18 entries,
    producing an explicit 198-D implementation representation.
    """

    # ---- State layout (Schema v3) -------------------------------------------
    STATE_DIM: int = DEFAULT_STATE_DIM
    """Total state dimension (must equal 198 under Schema v3)."""

    STATE_SCHEMA_VERSION: int = PPO_STATE_SCHEMA_VERSION
    """State feature layout schema version (3 = 3x18 operator blocks + 16 telemetry)."""

    # ---- Action space -------------------------------------------------------
    ACTION_DIM: int = DEFAULT_ACTION_DIM
    """Number of mutation strategies (K). Must satisfy 2 <= K <= 18."""

    REWARD_MODE: str = "crash_only"
    """Fault reward semantics ('crash_only' or 'generalized_fault'; ENV-3)."""

    # Meta-learning extension: zero the 128 hashed coverage bits (state[0:128]).
    # Their meaning is target-specific (edge IDs hashed into bins), so weights
    # learned on them cannot transfer between firmware targets.
    MASK_COVERAGE: bool = False
    """Zero state[0:128] after normalization (meta-learning experiments)."""

    # ---- Discount and GAE ---------------------------------------------------
    GAMMA: float = 0.95
    GAE_LAMBDA: float = 0.95

    # ---- PPO clipping & KL early stopping -----------------------------------
    CLIP_EPSILON: float = 0.2
    ENABLE_KL_EARLY_STOPPING: bool = True
    TARGET_KL: float = 0.02

    # ---- Learning rates -----------------------------------------------------
    ACTOR_LR: float = 3e-4
    CRITIC_LR: float = 1e-3

    # ---- Rollout / update schedule -----------------------------------------
    ROLLOUT_LENGTH: int = 128
    PPO_EPOCHS: int = 10
    MINIBATCH_SIZE: int = 32

    # ---- Loss coefficients --------------------------------------------------
    VALUE_COEF: float = 0.5
    ENTROPY_COEF: float = 0.01
    MAX_GRAD_NORM: float = 0.5

    # ---- Update fixes (Phase 2; all off by default = Experiment 1/2 behaviour) ----
    SEPARATE_GRAD_CLIP: bool = False
    """Clip actor and critic gradients separately. Clipped jointly, the critic's
    gradient (about 100x the actor's with a heavy-tailed reward) used up the whole
    norm budget and scaled the policy gradient to almost nothing."""
    CRITIC_MAX_GRAD_NORM: float = 1.0
    SKIP_NO_SIGNAL_ACTOR: bool = False
    """Do not update the actor on a rollout whose rewards are all zero. Such an
    update has zero advantages, so only the entropy bonus acts, and Adam rescales
    it to a full-size step towards the uniform policy, undoing what was learned."""
    TARGET_ENTROPY: Optional[float] = None
    """If set, the entropy coefficient adapts (starting from ENTROPY_COEF) to hold
    the policy entropy near this value in nats, instead of staying fixed. The
    reward credits one mutation's immediate result, and maximising it makes PPO
    concentrate on one operator (splice: 56-67% of CMUX decisions), which costs
    coverage; the Thompson-sampling bandit keeps about 2.6-2.8 nats."""
    ENTROPY_COEF_LR: float = 0.05
    """Step size of the log entropy coefficient per minibatch."""
    ENTROPY_COEF_MIN: float = 1e-4
    ENTROPY_COEF_MAX: float = 1.0
    FAST_INFERENCE: bool = False
    """Choose operators with a numpy copy of the actor and critic: the same
    distribution, without PyTorch's per-call overhead (3.5 ms per decision)."""
    ZERO_STATE: bool = False
    """Ablation: feed an all-zero state, so the policy is one state-independent
    softmax over operators (a bandit trained by PPO)."""

    # ---- Reward weights -----------------------------------------------------
    LAMBDA_CRASH: float = 10.0
    LAMBDA_NOVELTY: float = 1.0

    # ---- Coverage window (mock environment) ---------------------------------
    COVERAGE_WINDOW: int = 100

    # ---- Checkpointing & Misc -----------------------------------------------
    DEVICE: Optional[str] = None
    LOG_INTERVAL: int = 10
    SEED: int = 42
    CHECKPOINT_DIR: str = "mock_checkpoints"
    CHECKPOINT_INTERVAL_SECONDS: float = 300.0
    CHECKPOINT_RETENTION_COUNT: int = 3

    def __post_init__(self) -> None:
        self._validate()

    def _validate(self) -> None:
        """Raise ValueError for invalid hyperparameter combinations."""
        if self.STATE_DIM != DEFAULT_STATE_DIM:
            raise ValueError(
                f"STATE_DIM must be {DEFAULT_STATE_DIM} (Schema v3), got {self.STATE_DIM}"
            )

        if self.STATE_SCHEMA_VERSION != PPO_STATE_SCHEMA_VERSION:
            raise ValueError(
                f"STATE_SCHEMA_VERSION must be {PPO_STATE_SCHEMA_VERSION}, "
                f"got {self.STATE_SCHEMA_VERSION}"
            )

        if self.ACTION_DIM <= 1:
            raise ValueError(f"ACTION_DIM must be > 1, got {self.ACTION_DIM}")
        if self.ACTION_DIM > DEFAULT_ACTION_DIM:
            raise ValueError(
                f"ACTION_DIM must be <= {DEFAULT_ACTION_DIM} (state layout reserves "
                f"{DEFAULT_ACTION_DIM} operator slots), got {self.ACTION_DIM}"
            )

        if self.REWARD_MODE not in VALID_REWARD_MODES:
            raise ValueError(
                f"REWARD_MODE must be one of {VALID_REWARD_MODES}, got {self.REWARD_MODE!r}"
            )

        if not (0.0 <= self.GAMMA <= 1.0):
            raise ValueError(f"GAMMA must be in [0, 1], got {self.GAMMA}")
        if not (0.0 <= self.GAE_LAMBDA <= 1.0):
            raise ValueError(f"GAE_LAMBDA must be in [0, 1], got {self.GAE_LAMBDA}")
        if self.CLIP_EPSILON <= 0:
            raise ValueError(f"CLIP_EPSILON must be > 0, got {self.CLIP_EPSILON}")
        if self.TARGET_KL <= 0:
            raise ValueError(f"TARGET_KL must be > 0, got {self.TARGET_KL}")
        if self.ENTROPY_COEF < 0:
            raise ValueError(f"ENTROPY_COEF must be >= 0, got {self.ENTROPY_COEF}")
        if self.ROLLOUT_LENGTH <= 0:
            raise ValueError(f"ROLLOUT_LENGTH must be > 0, got {self.ROLLOUT_LENGTH}")
        if self.PPO_EPOCHS <= 0:
            raise ValueError(f"PPO_EPOCHS must be > 0, got {self.PPO_EPOCHS}")
        if self.MINIBATCH_SIZE <= 0:
            raise ValueError(f"MINIBATCH_SIZE must be > 0, got {self.MINIBATCH_SIZE}")
        if self.CHECKPOINT_INTERVAL_SECONDS <= 0:
            raise ValueError(
                f"CHECKPOINT_INTERVAL_SECONDS must be > 0, got {self.CHECKPOINT_INTERVAL_SECONDS}"
            )
        if self.CHECKPOINT_RETENTION_COUNT < 1:
            raise ValueError(
                f"CHECKPOINT_RETENTION_COUNT must be >= 1, got {self.CHECKPOINT_RETENTION_COUNT}"
            )

    def resolve_device(self) -> str:
        """Return the device string to use (auto-detects CUDA)."""
        import torch

        if self.DEVICE is not None:
            return self.DEVICE
        return "cuda" if torch.cuda.is_available() else "cpu"
