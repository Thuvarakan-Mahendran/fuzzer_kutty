"""
maml.py – First-order MAML (FOMAML) outer-loop utilities for the PPO scheduler.

Meta-learning extension of the reproduction (Finn et al., 2017, Alg. 3, first-order
approximation). One meta-iteration:

    for each training task tau (firmware target x architecture):
        theta'_tau = K synchronous PPO updates starting from theta      (inner loop, daemon)
        g_tau      = grad of the PPO loss at theta' on fresh rollouts   (daemon, --meta-grad-out)
    theta <- OuterAdam(theta, mean_tau g_tau)                           (this module)

The first-order approximation uses the gradient evaluated at theta' directly as
the gradient for theta (no differentiation through the inner updates).

"Joint" multi-task pretraining, the standard MAML baseline, uses the same code
with K = 0: the gradient is taken at theta itself on rollouts collected with theta.

Checkpoints are ordinary PPOAgent v2 checkpoints, so a meta-learned theta is
loaded by the daemon exactly like any other (--load-checkpoint).
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import torch

from ppo_scheduler.agent import PPOAgent
from ppo_scheduler.config import PPOConfig

GRAD_FORMAT = "fomaml_grad_v1"


def daemon_config(mask_coverage: bool = True) -> PPOConfig:
    """PPOConfig matching what ppo_daemon.py builds for live campaigns."""
    return PPOConfig(ACTION_DIM=18, ROLLOUT_LENGTH=128, MASK_COVERAGE=mask_coverage)


def init_checkpoint(path: str, seed: int, mask_coverage: bool = True) -> None:
    """Write a freshly initialised (random) theta_0 checkpoint."""
    torch.manual_seed(seed)
    agent = PPOAgent(daemon_config(mask_coverage))
    agent.save(path, environment="live_afl")


def load_grad(path: str) -> Dict[str, Any]:
    data = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(data, dict) or data.get("format") != GRAD_FORMAT:
        raise ValueError(f"{path}: not a {GRAD_FORMAT} file")
    return data


def average_grads(grads: List[Dict[str, Dict[str, torch.Tensor]]]) -> Dict[str, Dict[str, torch.Tensor]]:
    if not grads:
        raise ValueError("no gradients to average")
    out = {k: {n: g.clone().float() for n, g in v.items()} for k, v in grads[0].items()}
    for gr in grads[1:]:
        for k, v in gr.items():
            for n, g in v.items():
                out[k][n] += g.float()
    for k in out:
        for n in out[k]:
            out[k][n] /= float(len(grads))
    return out


def grad_norm(grads: Dict[str, Dict[str, torch.Tensor]], net: Optional[str] = None) -> float:
    total = 0.0
    for k, v in grads.items():
        if net is not None and k != net:
            continue
        for g in v.values():
            total += float(g.pow(2).sum())
    return total ** 0.5


def outer_step(
    theta_in: str,
    grads: Dict[str, Dict[str, torch.Tensor]],
    theta_out: str,
    outer_state: str,
    lr: float,
    max_grad_norm: float = 1.0,
    mask_coverage: bool = True,
) -> Dict[str, float]:
    """One outer (meta) Adam step: theta_out = Adam(theta_in, grads).

    The Adam moments persist across meta-iterations in `outer_state`.
    The averaged gradient is clipped to `max_grad_norm` (per network) for stability.
    """
    agent = PPOAgent(daemon_config(mask_coverage))
    agent.load(theta_in, expected_environment="live_afl")

    nets = {"actor": agent.actor, "critic": agent.critic}
    params = [p for k in ("actor", "critic") for p in nets[k].parameters()]
    opt = torch.optim.Adam(params, lr=lr)
    if os.path.isfile(outer_state):
        opt.load_state_dict(torch.load(outer_state, map_location="cpu", weights_only=False))
        for group in opt.param_groups:
            group["lr"] = lr

    stats: Dict[str, float] = {}
    for k, net in nets.items():
        gk = grads[k]
        names = [n for n, _ in net.named_parameters()]
        missing = set(names) ^ set(gk.keys())
        if missing:
            raise ValueError(f"gradient/parameter mismatch for {k}: {sorted(missing)[:4]}")
        norm = sum(float(gk[n].pow(2).sum()) for n in names) ** 0.5
        scale = min(1.0, max_grad_norm / (norm + 1e-12)) if max_grad_norm > 0 else 1.0
        for n, p in net.named_parameters():
            p.grad = (gk[n] * scale).to(p.device, dtype=p.dtype)
        stats[f"{k}_grad_norm"] = norm
        stats[f"{k}_clip_scale"] = scale

    before = {k: torch.cat([p.detach().flatten().clone() for p in net.parameters()])
              for k, net in nets.items()}
    opt.step()
    opt.zero_grad()
    for k, net in nets.items():
        after = torch.cat([p.detach().flatten() for p in net.parameters()])
        stats[f"{k}_param_change"] = float((after - before[k]).norm())

    # Inner optimizers/normalizer are reset by every episode (--fresh-optimizer,
    # --reset-normalizer); only the network weights carry meaning in theta.
    agent.reset_optimizers()
    agent.reset_normalizer()
    agent.save(theta_out, environment="live_afl")
    tmp = f"{outer_state}.tmp.{os.getpid()}"
    torch.save(opt.state_dict(), tmp)
    os.replace(tmp, outer_state)
    return stats
