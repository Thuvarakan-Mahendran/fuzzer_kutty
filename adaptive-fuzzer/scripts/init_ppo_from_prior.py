#!/usr/bin/env python3
"""Give a PPO checkpoint a meta-learned starting preference over operators.

Sets the actor's output-layer bias so that its initial operator probabilities
are proportional to the prior's relative success rates (the "relative_rate"
field written by build_bandit_prior.py), i.e. probability matching on the
prior. Everything else in the checkpoint is kept.

The per-seed and zero-state checks showed that the 198-D state carries no
usable information on these targets, so a starting preference over operators
is all a meta-learned initialisation can encode for this policy; this sets it
directly instead of by FOMAML meta-training.
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from ppo_scheduler.agent import PPOAgent  # noqa: E402
from ppo_scheduler.config import PPOConfig  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="starting checkpoint (e.g. theta0.pt)")
    ap.add_argument("--prior", required=True, help="JSON from build_bandit_prior.py")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    rel = np.asarray(json.load(open(a.prior))["relative_rate"], dtype=np.float64)
    logits = np.log(rel / rel.sum())
    logits -= logits.mean()

    agent = PPOAgent(PPOConfig(ACTION_DIM=len(rel), ROLLOUT_LENGTH=128))
    agent.load(a.base, expected_environment="live_afl")
    bound = agent.actor.LOGIT_BOUND
    target = np.clip(logits, -0.95 * bound, 0.95 * bound)
    with torch.no_grad():
        last = agent.actor.net[-1]
        # forward(): logits = bound * tanh(raw / bound), raw = W h + b
        last.bias.copy_(torch.tensor(bound * np.arctanh(target / bound), dtype=last.bias.dtype))
    agent.save(a.out, environment="live_afl")

    probs, _, _ = agent.policy_np(np.zeros(198, dtype=np.float32))
    ent = float(-(probs * np.log(probs)).sum())
    print(f"wrote {a.out}: initial probabilities {np.round(probs, 3).tolist()} "
          f"(entropy {ent:.2f} nats, max {math.log(len(rel)):.2f})")


if __name__ == "__main__":
    main()
