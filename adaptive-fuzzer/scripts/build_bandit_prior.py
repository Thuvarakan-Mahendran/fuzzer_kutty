#!/usr/bin/env python3
"""Build a Beta prior over mutation operators for the Thompson-sampling
scheduler (ppo_scheduler/bandit_daemon.py --prior) from training targets.

Input: per-(seed, operator) logs written with FUZZ_OP_SEED_LOG during
uniform-random runs (columns seed,len,op,plays,wins,cov), one or more files
per training target. Per target, each operator's success rate (reward > 0)
is divided by the target's mean rate; the prior's relative rates are the mean
over training targets, so no single target's base rate dominates. The prior
mean of operator o is base_rate * relative_rate[o], with n0 pseudo-plays:

    alpha_o = 1 + n0 * m_o        beta_o = 1 + n0 * (1 - m_o)

n0 = 0 gives the uninformed Beta(1, 1) prior. With discounting (gamma < 1)
the sampler decays towards this prior, so n0 also sets how strongly the
prior keeps acting late in a campaign.

Example:
  build_bandit_prior.py --target modbus='fuzzing_out/x/modbus_arm/random_seedlog/*_seedops.csv' \\
      --target http='fuzzing_out/x/http_arm/random_seedlog/*_seedops.csv' --strength 200 --out prior.json
"""
import argparse
import csv
import glob
import json
import sys

import numpy as np

N_OPS = 18


def target_rates(pattern: str) -> np.ndarray:
    files = sorted(glob.glob(pattern))
    if not files:
        sys.exit(f"no files match {pattern!r}")
    plays = np.zeros(N_OPS)
    wins = np.zeros(N_OPS)
    for f in files:
        for r in csv.DictReader(open(f)):
            o = int(r["op"])
            plays[o] += int(r["plays"])
            wins[o] += int(r["wins"])
    if (plays == 0).any():
        sys.exit(f"{pattern}: some operators were never played")
    return wins / plays


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", action="append", required=True, metavar="NAME=GLOB",
                    help="training target and its FUZZ_OP_SEED_LOG files (repeatable)")
    ap.add_argument("--strength", type=float, required=True, help="pseudo-plays n0 (0 = uninformed)")
    ap.add_argument("--base-rate", type=float, default=None,
                    help="prior mean success rate (default: mean over training targets)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    rates = {}
    for spec in a.target:
        name, _, pattern = spec.partition("=")
        rates[name] = target_rates(pattern)
    rel = np.mean([q / q.mean() for q in rates.values()], axis=0)
    base = a.base_rate if a.base_rate is not None else float(np.mean([q.mean() for q in rates.values()]))
    m = np.clip(base * rel, 1e-4, 0.5)
    prior = {
        "alpha": (1.0 + a.strength * m).tolist(),
        "beta": (1.0 + a.strength * (1.0 - m)).tolist(),
        "training_targets": sorted(rates),
        "strength": a.strength,
        "base_rate": base,
        "relative_rate": rel.tolist(),
    }
    with open(a.out, "w") as fh:
        json.dump(prior, fh, indent=1)
    print(f"wrote {a.out}: {len(rates)} training targets, base rate {base:.4f}, strength {a.strength:g}")


if __name__ == "__main__":
    main()
