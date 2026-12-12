"""
tests/test_ppo_update.py – PPO action selection, synchronous update, KL early stopping,
                           epoch telemetry, and safe v2 checkpointing tests.
"""

import math
import os

import numpy as np
import pytest
import torch
from torch.distributions import Categorical

from ppo_scheduler.agent import CHECKPOINT_VERSION, PPOAgent
from ppo_scheduler.buffer import RolloutBuffer
from ppo_scheduler.config import DEFAULT_ACTION_DIM, PPOConfig
from ppo_scheduler.losses import entropy_loss
from ppo_scheduler.migrate_checkpoint import migrate_legacy_checkpoint
from ppo_scheduler.state_preprocessor import StatePreprocessor


@pytest.fixture
def cfg():
    return PPOConfig(
        ACTION_DIM=4,
        ROLLOUT_LENGTH=32,
        PPO_EPOCHS=4,
        MINIBATCH_SIZE=8,
        ENABLE_KL_EARLY_STOPPING=True,
        TARGET_KL=0.5,  # permissive default for general update tests
        DEVICE="cpu",
    )


def make_valid_state(seed_offset: int = 0) -> np.ndarray:
    s = np.zeros(198, dtype=np.float32)
    s[0:10] = 1.0
    s[128:130] = 0.05 + 0.01 * float(seed_offset % 5)
    s[166] = 1.0
    s[182:197] = 0.3
    s[197] = 0.0
    return s


def fill_buffer(
    buf: RolloutBuffer,
    cfg: PPOConfig,
    agent: PPOAgent,
) -> None:
    state = make_valid_state(0)
    for step_idx in range(cfg.ROLLOUT_LENGTH):
        action, log_prob, value = agent.select_action(state)
        norm_state = agent.last_normalized_state
        next_state = make_valid_state(step_idx + 1)
        norm_next = agent.normalize_state(next_state, record_stats=False)
        buf.add(
            norm_state,
            action,
            float(1.0 + (step_idx % 3)),
            False,
            value,
            log_prob,
            norm_next,
            policy_version=agent.policy_version,
            normalizer_version=agent.normalizer_version,
        )
        state = next_state


# ---------------------------------------------------------------------------
# Action selection & ENV-2 Schema v3 18-operator default dimension
# ---------------------------------------------------------------------------

def test_default_action_dim_is_18():
    default_cfg = PPOConfig(DEVICE="cpu")
    assert default_cfg.ACTION_DIM == DEFAULT_ACTION_DIM == 18


def test_action_in_valid_range(cfg):
    preprocessor = StatePreprocessor(cfg)
    agent = PPOAgent(cfg, preprocessor)
    state = make_valid_state()
    for _ in range(20):
        action, _, _ = agent.select_action(state)
        assert 0 <= action < cfg.ACTION_DIM


def test_log_prob_and_value_finite(cfg):
    preprocessor = StatePreprocessor(cfg)
    agent = PPOAgent(cfg, preprocessor)
    state = make_valid_state()
    _, log_prob, value = agent.select_action(state)
    assert np.isfinite(log_prob)
    assert np.isfinite(value)


def test_deterministic_same_action(cfg):
    preprocessor = StatePreprocessor(cfg)
    agent = PPOAgent(cfg, preprocessor)
    state = make_valid_state()
    actions = {agent.select_action(state, deterministic=True)[0] for _ in range(5)}
    assert len(actions) == 1


def test_uniform_18_operator_entropy_matches_ln18():
    """Verify uniform 18-operator Categorical produces entropy ln(18) (ENV-2)."""
    logits = torch.zeros((4, 18), dtype=torch.float32, requires_grad=True)
    dist = Categorical(logits=logits)
    ent = entropy_loss(dist)
    assert float(ent.item()) == pytest.approx(math.log(18.0), abs=1e-5)
    ent.backward()
    assert logits.grad is not None and torch.all(torch.isfinite(logits.grad))


# ---------------------------------------------------------------------------
# Synchronous PPO update, initial KL == 0, and KL early stopping (PPO-5..8)
# ---------------------------------------------------------------------------

def test_ppo_update_changes_parameters_and_commits_normalizer(cfg):
    preprocessor = StatePreprocessor(cfg)
    agent = PPOAgent(cfg, preprocessor)
    buf = RolloutBuffer(cfg, device="cpu", states_normalized=True)
    fill_buffer(buf, cfg, agent)

    # All transitions in rollout 0 used frozen normalizer version 0 & policy version 0
    assert set(buf._policy_versions) == {0}
    assert set(buf._normalizer_versions) == {0}

    before = {n: p.data.clone() for n, p in agent.actor.named_parameters()}
    stats = agent.update(buf)

    # Initial KL before optimizer step 1 must be ~0 under synchronous PPO (PPO-7 Step 4)
    assert stats["initial_kl"] == pytest.approx(0.0, abs=1e-6)
    assert agent.policy_version == 1
    assert agent.normalizer_version == 1

    after = {n: p.data for n, p in agent.actor.named_parameters()}
    changed = any(not torch.equal(before[n], after[n]) for n in before)
    assert changed, "PPO update did not change any actor parameters"


def test_ppo_update_returns_finite_losses_and_epoch_history(cfg):
    preprocessor = StatePreprocessor(cfg)
    agent = PPOAgent(cfg, preprocessor)
    buf = RolloutBuffer(cfg, device="cpu", states_normalized=True)
    fill_buffer(buf, cfg, agent)

    stats = agent.update(buf)
    for k in ("policy_loss", "value_loss", "entropy", "total_loss", "initial_kl", "final_kl"):
        assert np.isfinite(stats[k]), f"Metric {k}={stats[k]} is non-finite"
    assert stats["entropy"] > 0.0
    assert len(stats["epoch_history"]) == stats["epochs_completed"] == cfg.PPO_EPOCHS
    assert stats["global_epoch"] == cfg.PPO_EPOCHS


def test_kl_early_stopping_triggers_on_large_step():
    """Verify KL threshold breach stops outer epoch loop early (PPO-7 Steps 6–9)."""
    tight_cfg = PPOConfig(
        ACTION_DIM=18,
        ROLLOUT_LENGTH=32,
        PPO_EPOCHS=10,
        MINIBATCH_SIZE=8,
        ACTOR_LR=5e-2,  # aggressive LR to exceed TARGET_KL=0.02 in 1 epoch
        ENABLE_KL_EARLY_STOPPING=True,
        TARGET_KL=0.02,
        DEVICE="cpu",
    )
    agent = PPOAgent(tight_cfg)
    buf = RolloutBuffer(tight_cfg, device="cpu", states_normalized=True)
    fill_buffer(buf, tight_cfg, agent)

    stats = agent.update(buf)
    assert stats["early_stopped"] is True
    assert stats["stop_reason"] == "kl_exceeded"
    assert 1 <= stats["epochs_completed"] < tight_cfg.PPO_EPOCHS
    assert stats["final_kl"] > tight_cfg.TARGET_KL


def test_kl_within_threshold_completes_all_epochs():
    """Verify all 10 epochs execute when KL stays below TARGET_KL (PPO-7 Step 9)."""
    gentle_cfg = PPOConfig(
        ACTION_DIM=18,
        ROLLOUT_LENGTH=32,
        PPO_EPOCHS=10,
        MINIBATCH_SIZE=16,
        ACTOR_LR=1e-6,
        ENABLE_KL_EARLY_STOPPING=True,
        TARGET_KL=0.02,
        DEVICE="cpu",
    )
    agent = PPOAgent(gentle_cfg)
    buf = RolloutBuffer(gentle_cfg, device="cpu", states_normalized=True)
    fill_buffer(buf, gentle_cfg, agent)

    stats = agent.update(buf)
    assert stats["early_stopped"] is False
    assert stats["stop_reason"] == "max_epochs"
    assert stats["epochs_completed"] == 10
    assert stats["optimizer_steps"] == 20


# ---------------------------------------------------------------------------
# Safe v2 Checkpointing, Environment Provenance & Legacy Migration (PPO-10..12)
# ---------------------------------------------------------------------------

def test_v2_checkpoint_round_trip_and_provenance_isolation(tmp_path):
    cfg18 = PPOConfig(ACTION_DIM=18, ROLLOUT_LENGTH=16, PPO_EPOCHS=2, MINIBATCH_SIZE=8, DEVICE="cpu")
    agent1 = PPOAgent(cfg18)
    buf = RolloutBuffer(cfg18, device="cpu", states_normalized=True)
    fill_buffer(buf, cfg18, agent1)
    agent1.update(buf)

    live_path = str(tmp_path / "live_v2.pt")
    mock_path = str(tmp_path / "mock_v2.pt")
    agent1.save(live_path, environment="live_afl")
    agent1.save(mock_path, environment="mock")

    # Verify restricted weights_only=True load works directly
    raw_ckpt = torch.load(live_path, map_location="cpu", weights_only=True)
    assert raw_ckpt["checkpoint_version"] == CHECKPOINT_VERSION == 2

    # Live loader MUST reject mock checkpoint even with matching 18 actions (PPO-12 Step 5)
    agent2 = PPOAgent(cfg18)
    before_w = {k: v.clone() for k, v in agent2.actor.state_dict().items()}
    with pytest.raises(ValueError, match="environment='mock' rejected"):
        agent2.load(mock_path, expected_environment="live_afl")
    # Failed load must not mutate active agent weights (PPO-10 Acceptance Criterion 3)
    for k, v in agent2.actor.state_dict().items():
        assert torch.equal(v, before_w[k])

    # Pre-ENV-2 legacy 192-D / 14-action checkpoint MUST be rejected by Schema v3 loader
    legacy_ckpt_path = str(tmp_path / "legacy_192d_14a.pt")
    legacy_payload = dict(raw_ckpt)
    legacy_payload["state_schema_version"] = 2
    legacy_payload["state_dim"] = 192
    legacy_payload["action_dim"] = 14
    torch.save(legacy_payload, legacy_ckpt_path)
    with pytest.raises(ValueError, match="STATE_DIM"):
        agent2.load(legacy_ckpt_path, expected_environment="live_afl")

    # Compatible live checkpoint restores parameters, float64 normalizer, counters & predictions
    agent2.load(live_path, expected_environment="live_afl")
    assert agent2.policy_version == agent1.policy_version
    assert agent2.global_epoch == agent1.global_epoch
    assert agent2._preprocessor.state_dict()["mean"].dtype == np.float64
    assert agent2._preprocessor.state_dict()["M2"].dtype == np.float64

    agent1._preprocessor.eval_mode()
    agent2._preprocessor.eval_mode()
    obs = make_valid_state(3)
    n1 = torch.from_numpy(agent1.normalize_state(obs, record_stats=False)).unsqueeze(0)
    n2 = torch.from_numpy(agent2.normalize_state(obs, record_stats=False)).unsqueeze(0)
    assert torch.allclose(n1, n2)
    with torch.no_grad():
        assert torch.allclose(
            agent1.actor.get_distribution(n1).probs,
            agent2.actor.get_distribution(n2).probs,
        )
        assert torch.allclose(agent1.critic(n1), agent2.critic(n2))


def test_legacy_v1_checkpoint_migration(tmp_path):
    """Verify v1 -> v2 migration validates Schema v3 dimensions and rejects 192-D/14-action."""
    cfg18 = PPOConfig(ACTION_DIM=18, DEVICE="cpu")
    agent = PPOAgent(cfg18)
    legacy_path = str(tmp_path / "legacy_v1.pt")
    migrated_path = str(tmp_path / "migrated_v2.pt")

    legacy_dict = {
        "version": 1,
        "state_dim": 198,
        "action_dim": 18,
        "step": 5,
        "actor_state": agent.actor.state_dict(),
        "critic_state": agent.critic.state_dict(),
        "actor_opt": agent._actor_opt.state_dict(),
        "critic_opt": agent._critic_opt.state_dict(),
        "normalizer": agent._preprocessor.state_dict(),  # contains NumPy float64 arrays
        "config": {"STATE_DIM": 198, "ACTION_DIM": 18, "PPO_EPOCHS": 10},
    }
    torch.save(legacy_dict, legacy_path)

    migrate_legacy_checkpoint(legacy_path, migrated_path, environment="live_afl")

    restored = PPOAgent(cfg18)
    restored.load(migrated_path, expected_environment="live_afl")
    assert restored.policy_version == 5
    assert restored.global_epoch == 50

    # Pre-ENV-2 192-D / 14-action legacy file must fail cleanly instead of silent corruption
    incompat_path = str(tmp_path / "legacy_192d.pt")
    incompat_out = str(tmp_path / "migrated_192d.pt")
    torch.save({"state_dim": 192, "action_dim": 14, "normalizer": {"n": 1, "dim": 64, "mean": np.zeros(64), "M2": np.zeros(64)}}, incompat_path)
    with pytest.raises(ValueError, match="Incompatible checkpoint dimensions"):
        migrate_legacy_checkpoint(incompat_path, incompat_out, environment="live_afl")


# ---------------------------------------------------------------------------
# Phase 2 update fixes
# ---------------------------------------------------------------------------

def _fill(buf, cfg, agent, reward_fn):
    state = make_valid_state(0)
    for i in range(cfg.ROLLOUT_LENGTH):
        a, lp, v = agent.select_action(state)
        ns = make_valid_state(i + 1)
        buf.add(agent.last_normalized_state, a, reward_fn(i), False, v, lp,
                agent.normalize_state(ns, record_stats=False),
                policy_version=agent.policy_version, normalizer_version=agent.normalizer_version)
        state = ns


def _params(net):
    return [p.detach().clone() for p in net.parameters()]


def test_skip_no_signal_freezes_actor_but_trains_critic():
    cfg = PPOConfig(ACTION_DIM=4, ROLLOUT_LENGTH=32, PPO_EPOCHS=2, MINIBATCH_SIZE=8,
                    TARGET_KL=0.5, DEVICE="cpu", ENTROPY_COEF=0.05, SKIP_NO_SIGNAL_ACTOR=True)
    agent = PPOAgent(cfg)
    buf = RolloutBuffer(cfg, device="cpu", states_normalized=True)
    _fill(buf, cfg, agent, lambda i: 0.0)
    a0, c0 = _params(agent.actor), _params(agent.critic)
    m = agent.update(buf)
    assert m["actor_skipped"] is True
    assert all(torch.equal(x, y) for x, y in zip(a0, _params(agent.actor)))
    assert any(not torch.equal(x, y) for x, y in zip(c0, _params(agent.critic)))


def test_without_skip_entropy_moves_actor_on_zero_rewards():
    """The defect the skip addresses: with zero rewards only entropy acts, yet the actor moves."""
    cfg = PPOConfig(ACTION_DIM=4, ROLLOUT_LENGTH=32, PPO_EPOCHS=2, MINIBATCH_SIZE=8,
                    TARGET_KL=0.5, DEVICE="cpu", ENTROPY_COEF=0.05)
    agent = PPOAgent(cfg)
    buf = RolloutBuffer(cfg, device="cpu", states_normalized=True)
    _fill(buf, cfg, agent, lambda i: 0.0)
    a0 = _params(agent.actor)
    m = agent.update(buf)
    assert m["actor_skipped"] is False
    assert any(not torch.equal(x, y) for x, y in zip(a0, _params(agent.actor)))


def test_gamma_zero_gives_one_step_advantages():
    cfg = PPOConfig(ACTION_DIM=4, ROLLOUT_LENGTH=8, GAMMA=0.0, GAE_LAMBDA=0.0, DEVICE="cpu")
    buf = RolloutBuffer(cfg, device="cpu", states_normalized=True)
    rewards = [0, 0, 5, 0, 0, 0, 1, 0]
    for i, r in enumerate(rewards):
        buf.add(np.zeros(198, np.float32), 0, float(r), False, 0.5, -1.0,
                np.zeros(198, np.float32), policy_version=0, normalizer_version=0)
    buf.compute_returns_and_advantages(10.0, cfg.GAMMA, cfg.GAE_LAMBDA)
    # returns = r exactly: no credit flows to earlier, unrelated mutations
    assert np.allclose(buf._returns.numpy(), np.array(rewards, np.float32))


def test_separate_clip_update_runs():
    cfg = PPOConfig(ACTION_DIM=4, ROLLOUT_LENGTH=32, PPO_EPOCHS=2, MINIBATCH_SIZE=8,
                    TARGET_KL=0.5, DEVICE="cpu", SEPARATE_GRAD_CLIP=True)
    agent = PPOAgent(cfg)
    buf = RolloutBuffer(cfg, device="cpu", states_normalized=True)
    _fill(buf, cfg, agent, lambda i: float(i % 7 == 0) * 3.0)
    a0 = _params(agent.actor)
    m = agent.update(buf)
    assert math.isfinite(m["total_loss"])
    assert any(not torch.equal(x, y) for x, y in zip(a0, _params(agent.actor)))


def test_zero_state_ablation():
    cfg = PPOConfig(ACTION_DIM=4, DEVICE="cpu", ZERO_STATE=True)
    agent = PPOAgent(cfg)
    out = agent.normalize_state(make_valid_state(3), record_stats=False)
    assert np.all(out == 0.0)


def test_fast_inference_matches_torch_distribution():
    cfg = PPOConfig(ACTION_DIM=18, DEVICE="cpu", FAST_INFERENCE=True)
    agent = PPOAgent(cfg)
    s = agent.normalize_state(make_valid_state(1), record_stats=False)
    with torch.no_grad():
        t = torch.from_numpy(s).unsqueeze(0)
        p_t = agent.actor.get_distribution(t).probs.squeeze(0).numpy()
        v_t = float(agent.critic(t).item())
    p_n, logp_n, v_n = agent.policy_np(s)
    assert np.allclose(p_n, p_t, atol=1e-5) and abs(v_n - v_t) < 1e-4
    a, lp, v = agent.select_action(s, already_normalized=True)
    assert 0 <= a < 18 and abs(lp - logp_n[a]) < 1e-9
    # weights refresh after an optimizer step
    buf = RolloutBuffer(cfg, device="cpu", states_normalized=True)
    cfg2 = cfg
    _fill(buf, cfg2, agent, lambda i: float(i % 5 == 0))
    agent.update(buf)
    with torch.no_grad():
        p_t2 = agent.actor.get_distribution(t).probs.squeeze(0).numpy()
    assert np.allclose(agent.policy_np(s)[0], p_t2, atol=1e-5)
    assert not np.allclose(p_t2, p_t, atol=1e-7)
    mon = agent.pop_collection_monitoring()
    assert mon["decision_count"] > 0 and abs(sum(mon["mean_probs"]) - 1.0) < 1e-6


def test_target_entropy_raises_coefficient_when_policy_collapses():
    cfg = PPOConfig(ACTION_DIM=4, ROLLOUT_LENGTH=32, PPO_EPOCHS=2, MINIBATCH_SIZE=8, TARGET_KL=0.5,
                    DEVICE="cpu", ENTROPY_COEF=0.001, TARGET_ENTROPY=1.5)
    agent = PPOAgent(cfg)
    with torch.no_grad():                       # force a near-deterministic policy
        agent.actor.net[-1].bias.copy_(torch.tensor([20.0, 0.0, 0.0, 0.0]))
    buf = RolloutBuffer(cfg, device="cpu", states_normalized=True)
    _fill(buf, cfg, agent, lambda i: float(i % 3 == 0))
    m = agent.update(buf)
    assert m["entropy_coef"] > 0.001
    assert PPOAgent(PPOConfig(ACTION_DIM=4, DEVICE="cpu", ENTROPY_COEF=0.01)).entropy_coef == 0.01
