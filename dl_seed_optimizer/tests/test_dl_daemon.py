"""
test_dl_daemon.py – Unit and IPC integration tests for DLDaemon (Step 11).

Tests:
  - DLDaemon initialization and warmup
  - Q-value cache hits and target sync invalidation
  - Acceptance thresholding (top-percentile and epsilon-greedy)
  - Full loopback IPC round-trip over UNIX domain socket
  - Replay buffer population via MSG_DL_REWARD
"""

from __future__ import annotations

import os
import socket
import sys
import tempfile
import threading
import time

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from dl_seed_optimizer.config import DLConfig
from dl_seed_optimizer.dl_daemon import BackgroundDQNWorker, DLDaemon
from dl_seed_optimizer.replay_buffer import Transition
from dl_seed_optimizer.trace_reader import write_trace
from server_python.socket_server import (
    pack_dl_reward,
    pack_trace_submit,
    unpack_trace_score,
)


@pytest.fixture
def test_socket_path(tmp_path):
    return str(tmp_path / "dl_test.sock")


@pytest.fixture
def fast_daemon(test_socket_path):
    cfg = DLConfig(
        BUFFER_CAPACITY=200,
        MIN_BUFFER_SIZE=16,
        BATCH_SIZE=8,
        TARGET_SYNC=10,
    )
    daemon = DLDaemon(
        config=cfg,
        socket_path=test_socket_path,
        enable_training=False,
    )
    yield daemon
    daemon.stop()


class TestDLDaemonCore:
    def test_init_and_warmup(self, fast_daemon):
        """Daemon initializes without error and online net is in eval mode."""
        assert fast_daemon.trainer.online_net is not None
        assert not fast_daemon.trainer.target_net.training

    def test_q_cache_and_invalidation(self, fast_daemon):
        """Q-value is cached with TTL/step limits and invalidated on target sync (DL-11)."""
        edges = np.array([1, 2, 3], dtype=np.uint16)
        seed_id = 42

        # First score computes and caches (seed_id -> (q_val, timestamp, step))
        q1 = fast_daemon.score_trace(seed_id, edges)
        assert seed_id in fast_daemon.q_cache
        cached_val, cached_time, cached_step = fast_daemon.q_cache[seed_id]
        assert cached_val == q1
        assert cached_step == fast_daemon.trainer.gradient_steps

        # Second score fetches from cache
        q2 = fast_daemon.score_trace(seed_id, edges)
        assert q1 == q2

        # Invalidate cache via sync callback
        fast_daemon._on_target_sync()
        assert len(fast_daemon.q_cache) == 0

    def test_q_cache_ttl_and_step_expiration(self, fast_daemon):
        """Cache entry expires when TTL or step-tolerance is exceeded (DL-11)."""
        edges = np.array([1, 2, 3], dtype=np.uint16)
        seed_id = 101

        fast_daemon.score_trace(seed_id, edges)
        assert seed_id in fast_daemon.q_cache
        orig_val, orig_time, orig_step = fast_daemon.q_cache[seed_id]

        # Simulate time aging beyond TTL (30s)
        fast_daemon.q_cache[seed_id] = (orig_val, orig_time - 35.0, orig_step)
        fast_daemon.score_trace(seed_id, edges)
        assert fast_daemon.q_cache[seed_id][1] > orig_time  # Refreshed timestamp

        # Simulate gradient step staleness beyond CACHE_MAX_STEPS (100)
        fast_daemon.trainer.gradient_steps += 105
        fast_daemon.score_trace(seed_id, edges)
        assert fast_daemon.q_cache[seed_id][2] == fast_daemon.trainer.gradient_steps

    def test_should_accept_continuous_and_probabilistic(self, fast_daemon):
        """Under continuous energy scheduling (DL-5 Option A), all seeds are accepted to avoid starvation.
        Under probabilistic mode (DL-5 Option B), minimum exploration floor is enforced."""
        # Option A (default): Continuous energy mode accepts all candidate seeds
        assert fast_daemon.config.USE_CONTINUOUS_ENERGY is True
        for i in range(20):
            fast_daemon.should_accept(float(i))
        assert fast_daemon.should_accept(-1000.0) == 1
        assert fast_daemon.should_accept(1000.0) == 1

        # Option B fallback: Probabilistic gating
        fast_daemon.config.USE_CONTINUOUS_ENERGY = False
        fast_daemon.trainer.epsilon = 0.0
        # High Q accepted
        assert fast_daemon.should_accept(100.0) == 1
        # Probabilistic acceptance enforces >= 20% floor
        trials = [fast_daemon.should_accept_probabilistic(-1000.0) for _ in range(500)]
        accept_rate = sum(trials) / len(trials)
        assert accept_rate >= 0.15, f"Expected >= 15% empirical floor, got {accept_rate}"

    def test_epsilon_greedy_exploration(self, fast_daemon):
        """When epsilon is 1.0, all seeds are accepted in probabilistic mode."""
        fast_daemon.config.USE_CONTINUOUS_ENERGY = False
        fast_daemon.trainer.epsilon = 1.0
        assert fast_daemon.should_accept(-1000.0) == 1

    def test_untrained_model_gives_neutral_energy(self, fast_daemon):
        """Until MIN_GRAD_STEPS_FOR_ENERGY gradient steps, scores are NaN -> energy 1.0."""
        fast_daemon.config.MIN_GRAD_STEPS_FOR_ENERGY = 200
        fast_daemon.trainer.gradient_steps = 0
        assert not fast_daemon.model_ready()
        nan = float("nan")
        n_before = len(fast_daemon.recent_q_values)
        assert fast_daemon.should_accept(nan) == 1
        assert fast_daemon.compute_energy_scale(nan) == 1.0
        assert len(fast_daemon.recent_q_values) == n_before  # NaN never enters the ranking
        fast_daemon.trainer.gradient_steps = 200
        assert fast_daemon.model_ready()

    def test_compute_energy_scale(self, fast_daemon):
        """Verify continuous mutation energy scaling factor computation (DL-4)."""
        # When fewer than 10 samples, returns default 1.0
        assert fast_daemon.compute_energy_scale(5.0) == 1.0

        # Populate recent_q_values: mean=10.0, std > 0
        for val in [8.0, 9.0, 10.0, 11.0, 12.0, 8.0, 9.0, 10.0, 11.0, 12.0]:
            fast_daemon.should_accept(val)

        # Higher expected yield Q(S) should yield higher energy multiplier
        scale_high = fast_daemon.compute_energy_scale(20.0)
        scale_mid = fast_daemon.compute_energy_scale(10.0)
        scale_low = fast_daemon.compute_energy_scale(-10.0)

        assert scale_high > scale_mid > scale_low
        assert 0.2 <= scale_low <= 4.0
        assert 0.2 <= scale_high <= 4.0
        assert scale_mid == pytest.approx(1.0, abs=0.1)


class TestDLDaemonIPC:
    def test_ipc_round_trip(self, test_socket_path, tmp_path):
        """Verify full MSG_TRACE_SUBMIT -> MSG_TRACE_SCORE round trip."""
        cfg = DLConfig(MIN_BUFFER_SIZE=10, BATCH_SIZE=4)
        daemon = DLDaemon(config=cfg, socket_path=test_socket_path, enable_training=False)

        server_thread = threading.Thread(target=daemon.serve_forever, daemon=True)
        server_thread.start()
        time.sleep(0.1)

        # Create a trace file on disk
        trace_file = str(tmp_path / "test_1.trace")
        write_trace(trace_file, seed_id=1, edge_ids=np.array([10, 20, 30], dtype=np.uint16))

        # Client connection
        client = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        client.connect(test_socket_path)

        # 1. Send MSG_TRACE_SUBMIT
        req = pack_trace_submit(seed_id=1, trace_path=trace_file)
        client.send(req)

        resp = client.recv(1024)
        assert len(resp) == 6
        score_data = unpack_trace_score(resp)
        assert isinstance(score_data["q_value"], float)
        assert score_data["accept"] in (0, 1)

        # 2. Send MSG_DL_REWARD
        rew = pack_dl_reward(seed_id=1, delta_edges=5, found_crash=0, total_execs=100)
        client.send(rew)

        time.sleep(0.05)
        client.close()
        time.sleep(0.05)
        daemon.stop()

        # Verify transition was flushed to replay buffer with done=True (DL-7 Option C)
        assert len(daemon.trainer.buffer) == 1
        t = daemon.trainer.buffer._buffer[0]
        assert t.seed_id == 1
        assert t.done is True
        assert t.reward == pytest.approx(6.0)  # 5 edges + 1 novel

    def test_active_seed_round_accumulation(self, test_socket_path, tmp_path):
        """Multiple MSG_DL_REWARD messages within a round accumulate feedback (DL-7)."""
        cfg = DLConfig(MIN_BUFFER_SIZE=10, BATCH_SIZE=4)
        daemon = DLDaemon(config=cfg, socket_path=test_socket_path, enable_training=False)

        server_thread = threading.Thread(target=daemon.serve_forever, daemon=True)
        server_thread.start()
        time.sleep(0.1)

        trace_file = str(tmp_path / "seed_10.trace")
        write_trace(trace_file, seed_id=10, edge_ids=np.array([1, 2, 3], dtype=np.uint16))

        client = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        client.connect(test_socket_path)

        # Submit trace for seed 10
        client.send(pack_trace_submit(seed_id=10, trace_path=trace_file))
        client.recv(1024)

        # Send two reward messages for the same active seed
        client.send(pack_dl_reward(seed_id=10, delta_edges=4, found_crash=0, total_execs=1))
        time.sleep(0.02)
        client.send(pack_dl_reward(seed_id=10, delta_edges=6, found_crash=1, total_execs=2))
        time.sleep(0.02)

        # Before seed boundary, no premature transition should be pushed
        assert len(daemon.trainer.buffer) == 0

        # Close client session which triggers round boundary flush
        client.close()
        time.sleep(0.05)
        daemon.stop()

        # Exactly 1 transition pushed with accumulated metrics
        assert len(daemon.trainer.buffer) == 1
        t = daemon.trainer.buffer._buffer[0]
        assert t.seed_id == 10
        assert t.done is True
        # Reward = 10 edges + 10.0 crash + 1.0 novel = 21.0
        assert t.reward == pytest.approx(21.0)

    def test_seed_round_flush_on_new_seed(self, test_socket_path, tmp_path):
        """Switching seeds via MSG_TRACE_SUBMIT flushes the previous seed round (DL-7 Option C)."""
        cfg = DLConfig(MIN_BUFFER_SIZE=10, BATCH_SIZE=4)
        daemon = DLDaemon(config=cfg, socket_path=test_socket_path, enable_training=False)

        server_thread = threading.Thread(target=daemon.serve_forever, daemon=True)
        server_thread.start()
        time.sleep(0.1)

        tf1 = str(tmp_path / "seed_1.trace")
        tf2 = str(tmp_path / "seed_2.trace")
        write_trace(tf1, seed_id=1, edge_ids=np.array([10, 20], dtype=np.uint16))
        write_trace(tf2, seed_id=2, edge_ids=np.array([30, 40], dtype=np.uint16))

        client = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        client.connect(test_socket_path)

        # Round 1: Seed 1
        client.send(pack_trace_submit(seed_id=1, trace_path=tf1))
        client.recv(1024)
        client.send(pack_dl_reward(seed_id=1, delta_edges=8, found_crash=0, total_execs=1))
        time.sleep(0.02)

        # Round 2: Seed 2 arrives (signals round 1 boundary)
        client.send(pack_trace_submit(seed_id=2, trace_path=tf2))
        client.recv(1024)
        client.send(pack_dl_reward(seed_id=2, delta_edges=3, found_crash=0, total_execs=2))
        time.sleep(0.02)

        client.close()
        time.sleep(0.05)
        daemon.stop()

        # Both seed 1 and seed 2 are stored as distinct episodic transitions with done=True
        assert len(daemon.trainer.buffer) == 2
        t1 = daemon.trainer.buffer._buffer[0]
        t2 = daemon.trainer.buffer._buffer[1]

        assert t1.seed_id == 1
        assert t1.done is True
        assert t1.reward == pytest.approx(9.0)  # 8 edges + 1 novel

        assert t2.seed_id == 2
        assert t2.done is True
        assert t2.reward == pytest.approx(4.0)  # 3 edges + 1 novel

    def test_zero_reward_round_curation(self, test_socket_path, tmp_path):
        """Zero-yield rounds (0 edges, 0 crashes) are curated out of replay buffer (DL-10)."""
        cfg = DLConfig(MIN_BUFFER_SIZE=10, BATCH_SIZE=4)
        daemon = DLDaemon(config=cfg, socket_path=test_socket_path, enable_training=False)

        server_thread = threading.Thread(target=daemon.serve_forever, daemon=True)
        server_thread.start()
        time.sleep(0.1)

        tf = str(tmp_path / "zero.trace")
        write_trace(tf, seed_id=5, edge_ids=np.array([10, 20], dtype=np.uint16))

        client = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        client.connect(test_socket_path)

        client.send(pack_trace_submit(seed_id=5, trace_path=tf))
        client.recv(1024)
        client.send(pack_dl_reward(seed_id=5, delta_edges=0, found_crash=0, total_execs=50))
        time.sleep(0.02)

        client.close()
        time.sleep(0.05)
        daemon.stop()

        # Gated out: 0 transitions in replay buffer
        assert len(daemon.trainer.buffer) == 0

    def test_empty_trace_ingestion_gating(self, test_socket_path, tmp_path):
        """Empty trace is gated out: receives q=0, accept=1, and is not stored in seed_traces (DL-13)."""
        cfg = DLConfig(MIN_BUFFER_SIZE=10, BATCH_SIZE=4)
        daemon = DLDaemon(config=cfg, socket_path=test_socket_path, enable_training=False)

        server_thread = threading.Thread(target=daemon.serve_forever, daemon=True)
        server_thread.start()
        time.sleep(0.1)

        empty_trace_file = str(tmp_path / "empty.trace")
        write_trace(empty_trace_file, seed_id=99, edge_ids=np.array([], dtype=np.uint16))

        client = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        client.connect(test_socket_path)

        req = pack_trace_submit(seed_id=99, trace_path=empty_trace_file)
        client.send(req)

        resp = client.recv(1024)
        score_data = unpack_trace_score(resp)
        assert score_data["q_value"] == 0.0
        assert score_data["accept"] == 1

        # Must not be stored in seed_traces memory for replay
        with daemon.seed_traces_lock:
            assert 99 not in daemon.seed_traces

        client.close()
        daemon.stop()

    def test_background_worker_lifecycle(self, fast_daemon):
        """Background worker thread starts and terminates cleanly."""
        worker = BackgroundDQNWorker(fast_daemon.trainer)
        assert worker.thread.is_alive()
        worker.stop()
        assert not worker.running

    def test_generalized_fault_round_flushes_bug_without_crash(self, test_socket_path, tmp_path):
        """ENV-3: found_new_bug=1 grants single +10 fault bonus in generalized_fault mode even with crashes=0."""
        cfg = DLConfig(MIN_BUFFER_SIZE=10, BATCH_SIZE=4, REWARD_MODE="generalized_fault")
        daemon = DLDaemon(config=cfg, socket_path=test_socket_path, enable_training=False)

        server_thread = threading.Thread(target=daemon.serve_forever, daemon=True)
        server_thread.start()
        time.sleep(0.1)

        tf = str(tmp_path / "bug_only.trace")
        write_trace(tf, seed_id=77, edge_ids=np.array([10, 20, 30], dtype=np.uint16))

        client = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        client.connect(test_socket_path)
        client.send(pack_trace_submit(seed_id=77, trace_path=tf))
        client.recv(1024)
        client.send(
            pack_dl_reward(seed_id=77, delta_edges=0, found_crash=0, found_new_bug=1, total_execs=10)
        )
        time.sleep(0.03)
        client.close()
        time.sleep(0.05)
        daemon.stop()

        assert len(daemon.trainer.buffer) == 1
        assert daemon.trainer.buffer._buffer[0].reward == pytest.approx(10.0)

    def test_background_worker_train_interval_pacing(self):
        """ENV-3 Step 9: BackgroundDQNWorker runs once per TRAIN_INTERVAL new pushes (no tight-loop)."""
        from dl_seed_optimizer.trainer import DQNTrainer

        cfg = DLConfig(
            BUFFER_CAPACITY=64,
            MIN_BUFFER_SIZE=4,
            BATCH_SIZE=2,
            TRAIN_INTERVAL=4,
            DEVICE="cpu",
        )
        trainer = DQNTrainer(cfg)
        tokens = torch.tensor([1, 2, 3], dtype=torch.long)

        def make_t(sid: int, rew: float) -> Transition:
            return Transition(
                seed_id=sid,
                trace_tokens=tokens,
                trace_len=3,
                reward=rew,
                next_trace_tokens=tokens,
                next_trace_len=3,
                done=True,
            )

        for sid in range(1, 5):
            trainer.buffer.push(make_t(sid, 1.0))

        worker = BackgroundDQNWorker(trainer)
        try:
            deadline = time.monotonic() + 2.0
            while trainer.gradient_steps < 1 and time.monotonic() < deadline:
                time.sleep(0.02)
            assert trainer.gradient_steps == 1

            # Pushing fewer than TRAIN_INTERVAL (2 < 4) must NOT trigger another step
            trainer.buffer.push(make_t(5, 2.0))
            trainer.buffer.push(make_t(6, 2.0))
            time.sleep(0.15)
            assert trainer.gradient_steps == 1

            # Reaching +4 total pushes triggers the second step
            trainer.buffer.push(make_t(7, 2.0))
            trainer.buffer.push(make_t(8, 2.0))
            deadline = time.monotonic() + 2.0
            while trainer.gradient_steps < 2 and time.monotonic() < deadline:
                time.sleep(0.02)
            assert trainer.gradient_steps == 2
        finally:
            worker.stop()

    def test_concurrent_scoring_and_training_thread_safety_and_periodic_ckpt(self, tmp_path):
        """Verify concurrent score_tokens() + train_step() lock safety, periodic ckpt retention, and idempotent stop()."""
        cfg = DLConfig(
            BUFFER_CAPACITY=128,
            MIN_BUFFER_SIZE=4,
            BATCH_SIZE=4,
            TRAIN_INTERVAL=1,
            CHECKPOINT_INTERVAL_SECONDS=1e-6,
            CHECKPOINT_RETENTION_COUNT=2,
            MAX_CACHED_SEED_TRACES=5,
            DEVICE="cpu",
        )
        ckpt_file = str(tmp_path / "dl_ckpts" / "dl_final.pt")
        daemon = DLDaemon(
            config=cfg,
            socket_path=str(tmp_path / "conc.sock"),
            enable_training=True,
            checkpoint_path=ckpt_file,
        )
        try:
            tokens = torch.tensor([1, 5, 9, 12], dtype=torch.long)
            for sid in range(1, 10):
                daemon.trainer.buffer.push(
                    Transition(
                        seed_id=sid,
                        trace_tokens=tokens,
                        trace_len=4,
                        reward=float(sid),
                        next_trace_tokens=tokens,
                        next_trace_len=4,
                        done=True,
                    )
                )
            for sid in range(20):
                q = daemon.score_trace(sid + 100, np.array([1, 2, 3, sid + 1], dtype=np.uint16))
                assert np.isfinite(q)

            deadline = time.monotonic() + 5.0
            while daemon.trainer.gradient_steps < 3 and time.monotonic() < deadline:
                time.sleep(0.02)
            assert daemon.trainer.gradient_steps >= 3
        finally:
            daemon.stop()
            daemon.stop()  # Idempotent second call must not fail or rewrite

        saved = sorted(os.listdir(tmp_path / "dl_ckpts"))
        assert "dl_final.pt" in saved
        assert "dl_latest.pt" in saved
        step_files = [f for f in saved if f.startswith("dl_step_")]
        assert 1 <= len(step_files) <= 2
