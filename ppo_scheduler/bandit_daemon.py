#!/usr/bin/env python3
"""
bandit_daemon.py – Thompson-sampling operator scheduler (Phase 2 reference).

A drop-in replacement for ppo_daemon.py on the same UNIX socket protocol: the
custom mutator asks for an operator before every mutation (MSG_MUT_REQ, with
the deferred reward of the previous one) and receives MSG_MUT_RESP. Because
the IPC path, reward, mutation engine and seed optimizer are identical, a
comparison with PPO isolates the learning algorithm.

Policy: discounted Bernoulli Thompson sampling. Operator k has a Beta(a_k, b_k)
posterior over "a mutation with k earns a reward > 0" (new coverage, a crash,
or, with --reward-shaping dense, a shaping term). Each decision samples
theta_k ~ Beta(a_k, b_k) for every operator and plays argmax theta_k. After
the reward r of the played operator j arrives, all posteriors decay towards
the prior (a_k <- gamma*a_k + (1-gamma)*a0_k, same for b) and
a_j += [r > 0], b_j += [r <= 0]. With gamma < 1 the bandit forgets old
evidence and can follow the non-stationary yield of a fuzzing campaign
(effective memory about 1/(1-gamma) decisions).

The state vector is ignored: a bandit learns which operators pay off on this
target, not when. If PPO cannot beat it, PPO's state-dependent policy is not
adding value.

--prior FILE loads per-operator prior pseudo-counts {"alpha": [...],
"beta": [...]} (e.g. success statistics pooled over training targets), the
meta-learned-prior baseline of the plan (M8).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import socket
import sys
import threading
import time
from typing import Any, Dict, List, Optional

import numpy as np

_PPO_DIR = os.path.dirname(os.path.abspath(__file__))
_RESEARCH_DIR = os.path.dirname(_PPO_DIR)
_IPC_DIR = os.path.join(_RESEARCH_DIR, "adaptive-fuzzer", "ipc_bridge")
for p in [_RESEARCH_DIR, _IPC_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)

from ppo_scheduler.config import OPERATOR_NAMES  # noqa: E402
from server_python.socket_server import (  # noqa: E402
    DEFAULT_SOCKET_PATH,
    MSG_MUT_REQ,
    MSG_SEED_QUERY,
    IPCServer,
    pack_mut_resp,
    pack_seed_verd,
    unpack_mut_req,
)

logger = logging.getLogger("bandit_daemon")

ACTION_DIM = 18
WINDOW_DECISIONS = 1280


class DiscountedThompsonSampler:
    """Discounted Bernoulli Thompson sampling over ACTION_DIM operators."""

    def __init__(self, n_arms: int, gamma: float, alpha0: np.ndarray, beta0: np.ndarray,
                 rng: np.random.Generator) -> None:
        if not 0.0 < gamma <= 1.0:
            raise ValueError(f"gamma must be in (0, 1], got {gamma}")
        self.n = n_arms
        self.gamma = gamma
        self.alpha0 = alpha0.astype(np.float64)
        self.beta0 = beta0.astype(np.float64)
        self.alpha = self.alpha0.copy()
        self.beta = self.beta0.copy()
        self.rng = rng
        self.plays = np.zeros(n_arms, dtype=np.int64)
        self.successes = np.zeros(n_arms, dtype=np.int64)

    def select(self) -> int:
        return int(np.argmax(self.rng.beta(self.alpha, self.beta)))

    def update(self, arm: int, reward: float) -> None:
        g = self.gamma
        if g < 1.0:
            self.alpha = g * self.alpha + (1.0 - g) * self.alpha0
            self.beta = g * self.beta + (1.0 - g) * self.beta0
        hit = 1.0 if reward > 0.0 else 0.0
        self.alpha[arm] += hit
        self.beta[arm] += 1.0 - hit
        self.plays[arm] += 1
        self.successes[arm] += int(hit)

    def posterior_mean(self) -> np.ndarray:
        return self.alpha / (self.alpha + self.beta)


def load_prior(path: str, n: int) -> tuple:
    if not path:
        return np.ones(n), np.ones(n)
    with open(path) as fh:
        d = json.load(fh)
    a, b = np.asarray(d["alpha"], dtype=np.float64), np.asarray(d["beta"], dtype=np.float64)
    if a.shape != (n,) or b.shape != (n,) or (a <= 0).any() or (b <= 0).any():
        raise ValueError(f"prior {path}: need {n} positive alpha and beta values")
    return a, b


def serve_client(conn: Any, ts: DiscountedThompsonSampler, stop: threading.Event,
                 stats: Dict[str, Any], windows_path: str) -> None:
    last_action: Optional[int] = None
    t0 = time.monotonic()
    win_counts = np.zeros(ts.n, dtype=np.int64)
    if hasattr(conn, "settimeout"):
        conn.settimeout(0.5)
    try:
        while not stop.is_set():
            try:
                data = conn.recv(4096)
            except socket.timeout:
                continue
            except OSError:
                break
            if not data:
                break
            if data[0] == MSG_MUT_REQ:
                req = unpack_mut_req(data)
                r = float(req["deferred_reward"])
                if last_action is not None:
                    ts.update(last_action, r)
                    stats["rewarded_decisions"] += 1
                    stats["nonzero_rewards"] += int(r != 0.0)
                action = ts.select()
                conn.send(pack_mut_resp(action))
                last_action = action
                win_counts[action] += 1
                stats["decisions"] += 1
                if stats["decisions"] % WINDOW_DECISIONS == 0 and windows_path:
                    freq = win_counts / max(win_counts.sum(), 1)
                    rec = {"decisions": stats["decisions"],
                           "elapsed_seconds": time.monotonic() - t0,
                           "sampled_frequencies": freq.tolist(),
                           "posterior_mean": ts.posterior_mean().tolist()}
                    with open(windows_path, "a") as fh:
                        fh.write(json.dumps(rec) + "\n")
                    win_counts[:] = 0
            elif data[0] == MSG_SEED_QUERY:
                conn.send(pack_seed_verd(q_value=0.85, accept=1))
            else:
                logger.warning("Unknown message type 0x%02x", data[0])
    finally:
        conn.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Thompson-sampling operator scheduler")
    ap.add_argument("--sock", default=DEFAULT_SOCKET_PATH)
    ap.add_argument("--metrics-dir", default="")
    ap.add_argument("--gamma", type=float, default=0.999,
                    help="Discount per decision (1 = stationary; default 0.999)")
    ap.add_argument("--prior", default="", help="JSON with per-operator alpha/beta prior")
    ap.add_argument("--seed", type=int, default=None)
    # Accepted and ignored so that run_campaign.sh can pass the PPO daemon's arguments
    ap.add_argument("--reward-mode", default="crash_only")
    ap.add_argument("--save-checkpoint", default="")
    ap.add_argument("--load-checkpoint", default="")
    args, unknown = ap.parse_known_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
    if unknown:
        logger.info("Ignoring PPO-only arguments: %s", " ".join(unknown))

    a0, b0 = load_prior(args.prior, ACTION_DIM)
    ts = DiscountedThompsonSampler(ACTION_DIM, args.gamma, a0, b0, np.random.default_rng(args.seed))
    stats: Dict[str, Any] = {"decisions": 0, "rewarded_decisions": 0, "nonzero_rewards": 0}
    windows_path = os.path.join(args.metrics_dir, "bandit_windows.jsonl") if args.metrics_dir else ""
    if args.metrics_dir:
        os.makedirs(args.metrics_dir, exist_ok=True)

    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    server = IPCServer(socket_path=args.sock)
    server.start()
    logger.info("Thompson-sampling scheduler ready on %s (gamma=%s, prior=%s)",
                args.sock, args.gamma, args.prior or "uniform")
    t0 = time.monotonic()
    try:
        while not stop.is_set():
            res = server.accept(timeout=0.5)
            if res is None:
                continue
            serve_client(res[0], ts, stop, stats, windows_path)
    finally:
        if args.metrics_dir:
            n = max(stats["rewarded_decisions"], 1)
            summary = dict(stats)
            summary.update(
                scheduler="thompson_sampling",
                gamma=args.gamma,
                prior=args.prior or None,
                nonzero_reward_frac=stats["nonzero_rewards"] / n,
                wall_s=time.monotonic() - t0,
                operators=OPERATOR_NAMES[:ACTION_DIM] if len(OPERATOR_NAMES) >= ACTION_DIM else None,
                plays=ts.plays.tolist(),
                successes=ts.successes.tolist(),
                posterior_mean=ts.posterior_mean().tolist(),
            )
            with open(os.path.join(args.metrics_dir, "bandit_run_summary.json"), "w") as fh:
                json.dump(summary, fh, indent=2)
        server.close()
        logger.info("Scheduler shut down (decisions=%d)", stats["decisions"])


if __name__ == "__main__":
    main()
