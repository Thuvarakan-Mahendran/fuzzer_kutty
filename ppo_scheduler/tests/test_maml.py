"""
tests/test_maml.py – First-order MAML extension: coverage masking, normalizer/optimizer
resets, meta-gradient computation, daemon episode phases and the outer update.
"""

import numpy as np
import pytest
import torch

from ppo_scheduler import maml
from ppo_scheduler.agent import PPOAgent
from ppo_scheduler.buffer import RolloutBuffer
from ppo_scheduler.config import PPOConfig
from ppo_scheduler.ppo_daemon import MetaEpisode
from ppo_scheduler.tests.test_ppo_update import fill_buffer, make_valid_state


@pytest.fixture
def cfg():
    return PPOConfig(ACTION_DIM=4, ROLLOUT_LENGTH=32, PPO_EPOCHS=2, MINIBATCH_SIZE=8,
                     TARGET_KL=0.5, DEVICE="cpu", MASK_COVERAGE=True)


def _params(net):
    return torch.cat([p.detach().flatten().clone() for p in net.parameters()])


def test_mask_coverage_zeroes_coverage_bits(cfg):
    agent = PPOAgent(cfg)
    out = agent.normalize_state(make_valid_state(0), record_stats=False)
    assert np.all(out[0:128] == 0.0)
    unmasked = PPOAgent(PPOConfig(ACTION_DIM=4, ROLLOUT_LENGTH=32, DEVICE="cpu"))
    assert np.any(unmasked.normalize_state(make_valid_state(0), record_stats=False)[0:128] != 0.0)


def test_compute_meta_gradient_does_not_step(cfg):
    torch.manual_seed(0)
    agent = PPOAgent(cfg)
    buf = RolloutBuffer(cfg, device="cpu", states_normalized=True)
    fill_buffer(buf, cfg, agent)
    a0, c0 = _params(agent.actor), _params(agent.critic)

    res = agent.compute_meta_gradient(buf)

    assert torch.equal(a0, _params(agent.actor))
    assert torch.equal(c0, _params(agent.critic))
    names_a = {n for n, _ in agent.actor.named_parameters()}
    assert set(res["grads"]["actor"]) == names_a
    assert maml.grad_norm(res["grads"], "critic") > 0.0
    assert res["n"] == cfg.ROLLOUT_LENGTH
    assert res["nonzero_reward_frac"] == 1.0
    for p in agent.actor.parameters():
        assert p.grad is None or torch.count_nonzero(p.grad) == 0


def test_reset_normalizer_and_optimizers(cfg):
    agent = PPOAgent(cfg)
    buf = RolloutBuffer(cfg, device="cpu", states_normalized=True)
    fill_buffer(buf, cfg, agent)
    agent.update(buf)
    assert agent._actor_opt.state_dict()["state"]
    agent.reset_optimizers()
    assert not agent._actor_opt.state_dict()["state"]
    fresh = PPOAgent(cfg)
    agent.reset_normalizer()
    s = make_valid_state(3)
    assert np.allclose(agent.normalize_state(s, record_stats=False),
                       fresh.normalize_state(s, record_stats=False))


def test_meta_episode_phases_and_gradient_file(cfg, tmp_path):
    agent = PPOAgent(cfg)
    out = tmp_path / "g.pt"
    ep = MetaEpisode(inner_updates=2, meta_grad_rollouts=2, out_path=str(out))
    assert ep.phase == "adapt"
    ep.after_update()
    assert ep.phase == "adapt"
    ep.after_update()
    assert ep.phase == "measure"
    for _ in range(2):
        buf = RolloutBuffer(cfg, device="cpu", states_normalized=True)
        fill_buffer(buf, cfg, agent)
        ep.add_gradient(agent.compute_meta_gradient(buf))
    assert ep.phase == "frozen" and out.exists()
    data = maml.load_grad(str(out))
    assert data["grad_rollouts"] == 2 and data["inner_updates"] == 2
    assert len(data["diagnostics"]) == 2


def test_joint_episode_starts_in_measure_phase(tmp_path):
    ep = MetaEpisode(inner_updates=0, meta_grad_rollouts=3, out_path=str(tmp_path / "g.pt"))
    assert ep.phase == "measure"


def test_outer_step_moves_against_gradient_and_persists_state(tmp_path):
    theta0 = tmp_path / "theta0.pt"
    maml.init_checkpoint(str(theta0), seed=1)
    ref = PPOAgent(maml.daemon_config())
    ref.load(str(theta0))
    grads = {
        "actor": {n: torch.ones_like(p) for n, p in ref.actor.named_parameters()},
        "critic": {n: -torch.ones_like(p) for n, p in ref.critic.named_parameters()},
    }
    avg = maml.average_grads([grads, grads])
    theta1, state = tmp_path / "theta1.pt", tmp_path / "outer.pt"
    stats = maml.outer_step(str(theta0), avg, str(theta1), str(state), lr=1e-2, max_grad_norm=0)

    new = PPOAgent(maml.daemon_config())
    new.load(str(theta1))
    da = _params(new.actor) - _params(ref.actor)
    dc = _params(new.critic) - _params(ref.critic)
    assert torch.allclose(da, torch.full_like(da, -1e-2), atol=1e-5)   # Adam step 1 = -lr*sign(g)
    assert torch.allclose(dc, torch.full_like(dc, 1e-2), atol=1e-5)
    assert state.exists() and stats["actor_param_change"] > 0
    # second step reuses the persisted Adam moments
    maml.outer_step(str(theta1), avg, str(tmp_path / "theta2.pt"), str(state), lr=1e-2, max_grad_norm=0)
    saved = torch.load(str(state), weights_only=False)
    assert all(int(v["step"]) == 2 for v in saved["state"].values())


def test_outer_step_rejects_mismatched_gradients(tmp_path):
    theta0 = tmp_path / "theta0.pt"
    maml.init_checkpoint(str(theta0), seed=2)
    with pytest.raises(ValueError):
        maml.outer_step(str(theta0), {"actor": {}, "critic": {}}, str(tmp_path / "t1.pt"),
                        str(tmp_path / "o.pt"), lr=1e-3)
