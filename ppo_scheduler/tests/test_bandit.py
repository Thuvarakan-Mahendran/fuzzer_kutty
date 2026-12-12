"""Tests for the Thompson-sampling operator scheduler (bandit_daemon.py)."""

import json
import os
import socket
import subprocess
import sys
import tempfile
import time

import numpy as np
import pytest

from ppo_scheduler.bandit_daemon import ACTION_DIM, DiscountedThompsonSampler, load_prior

_RESEARCH = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_RESEARCH, "adaptive-fuzzer", "ipc_bridge"))
from server_python.socket_server import HISTORY_FLOATS, pack_mut_req, unpack_mut_resp  # noqa: E402


def _sampler(gamma=1.0, seed=0):
    return DiscountedThompsonSampler(ACTION_DIM, gamma, np.ones(ACTION_DIM), np.ones(ACTION_DIM),
                                     np.random.default_rng(seed))


def test_concentrates_on_best_arm():
    ts = _sampler()
    rng = np.random.default_rng(1)
    p = np.full(ACTION_DIM, 0.01)
    p[7] = 0.2
    plays = np.zeros(ACTION_DIM)
    for _ in range(5000):
        a = ts.select()
        plays[a] += 1
        ts.update(a, 1.0 if rng.random() < p[a] else 0.0)
    assert plays.argmax() == 7
    assert plays[7] > 0.5 * plays.sum()


def test_reward_above_zero_counts_as_success():
    ts = _sampler()
    ts.update(3, 0.125)     # a small shaping reward is a success
    ts.update(3, 0.0)
    assert ts.alpha[3] == 2.0 and ts.beta[3] == 2.0
    assert ts.successes[3] == 1 and ts.plays[3] == 2


def test_discount_decays_towards_prior():
    ts = _sampler(gamma=0.5)
    ts.update(0, 1.0)                      # alpha[0] = 2
    for _ in range(30):
        ts.update(1, 0.0)                  # arm 0 not played: decays back
    assert abs(ts.alpha[0] - 1.0) < 1e-6
    assert ts.beta[1] < 3.0                # memory of about 1/(1-gamma) = 2 decisions


def test_load_prior(tmp_path):
    a, b = load_prior("", ACTION_DIM)
    assert (a == 1).all() and (b == 1).all()
    p = tmp_path / "prior.json"
    p.write_text(json.dumps({"alpha": [2.0] * ACTION_DIM, "beta": [50.0] * ACTION_DIM}))
    a, b = load_prior(str(p), ACTION_DIM)
    assert a[0] == 2.0 and b[0] == 50.0
    p.write_text(json.dumps({"alpha": [2.0] * 3, "beta": [50.0] * 3}))
    with pytest.raises(ValueError):
        load_prior(str(p), ACTION_DIM)


def test_daemon_socket_roundtrip():
    with tempfile.TemporaryDirectory() as d:
        sock_path = os.path.join(d, "b.sock")
        metrics = os.path.join(d, "metrics")
        proc = subprocess.Popen(
            [sys.executable, os.path.join(_RESEARCH, "ppo_scheduler", "bandit_daemon.py"),
             "--sock", sock_path, "--metrics-dir", metrics, "--seed", "3",
             "--mask-coverage", "--entropy-coef", "0.003"],   # PPO-only args are ignored
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for _ in range(100):
                if os.path.exists(sock_path):
                    break
                time.sleep(0.05)
            c = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
            c.connect(sock_path)
            for i in range(50):
                c.send(pack_mut_req(1.0 if i % 5 == 0 else 0.0, bytes(16), [0.0] * HISTORY_FLOATS))
                a = unpack_mut_resp(c.recv(64))["action"]
                assert 0 <= a < ACTION_DIM
            c.close()
        finally:
            proc.terminate()
            proc.wait(timeout=10)
        summ = json.load(open(os.path.join(metrics, "bandit_run_summary.json")))
        assert summ["decisions"] == 50
        assert summ["rewarded_decisions"] == 49
        assert summ["nonzero_rewards"] == 9
