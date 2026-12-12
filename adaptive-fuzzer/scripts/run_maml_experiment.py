#!/usr/bin/env python3
"""
run_maml_experiment.py – First-order MAML experiment for the PPO mutation scheduler.

Meta-training tasks : modbus/uart x arm/riscv  (QEMU user mode)
Held-out targets    : cmux/arm, cmux/riscv     (never used for training)

Phases (each one resumable; finished work is skipped on restart):
  gate      Dense-reward check: one adaptive run per training target with the
            base reward and with dense shaping, from the same random init theta0.
  meta      FOMAML meta-training. Per iteration, every task runs E short episodes
            from the current theta: K PPO updates (theta -> theta'), then the PPO-loss
            gradient at theta' on J fresh rollouts. theta <- OuterAdam(theta, mean grad).
  joint     Baseline: joint multi-task pretraining with the identical machinery
            and budget, but K = 0 (gradient at theta itself on K+J rollouts).
  eval      Held-out evaluation on cmux/arm and cmux/riscv, T trials per arm:
              maml (theta_meta), scratch (theta0), joint (theta_joint),
              random_op (uniform operators), stock_afl.
            Diagnostic: maml vs scratch on two training targets (in-distribution).
  report    scripts/analyze_generalization.py -> <root>/report/report.md

All PPO arms use identical settings: dense reward shaping, coverage-bit mask,
normalizer reset, fresh inner optimizers, same entropy coefficient, same seeds
(minimal seed corpus), same execution budget.

Usage (inside the Docker image, from /research/adaptive-fuzzer):
  python3 scripts/run_maml_experiment.py --root fuzzing_out/maml_exp1 --dev-allow-host-bypasses
  python3 scripts/run_maml_experiment.py --root fuzzing_out/maml_smoke --profile smoke --dev-allow-host-bypasses
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
RESEARCH_DIR = os.path.dirname(PROJECT_DIR)
RUN_CAMPAIGN = os.path.join(SCRIPT_DIR, "run_campaign.sh")
sys.path.insert(0, RESEARCH_DIR)

from ppo_scheduler import maml  # noqa: E402

TRAIN_TASKS = [("modbus", "arm"), ("modbus", "riscv"), ("uart", "arm"), ("uart", "riscv")]
TEST_TASKS = [("cmux", "arm"), ("cmux", "riscv")]
DIAG_TASKS = [("modbus", "arm"), ("uart", "riscv")]
EVAL_ARMS = ["maml", "scratch", "joint", "random_op", "stock_afl"]
DIAG_ARMS = ["maml", "scratch"]

PROFILES: Dict[str, Dict[str, Any]] = {
    # Full experiment: about 8 h with --jobs 4 on a 12-core host (measured speeds:
    # meta/joint ~40 s per iteration each, PPO evaluation run ~15 min, AFL++ runs ~3 min).
    "full": dict(meta_iters=100, episodes=2, inner_updates=8, grad_rollouts=4,
                 outer_lr=1e-3, eval_trials=10, eval_execs=150_000,
                 diag_trials=5, gate_execs=30_000),
    # Pipeline check only (about 6 min). Results are NOT meaningful.
    "smoke": dict(meta_iters=2, episodes=1, inner_updates=2, grad_rollouts=1,
                  outer_lr=1e-3, eval_trials=2, eval_execs=8_000,
                  diag_trials=1, gate_execs=6_000),
}

_print_lock = threading.Lock()


def log(msg: str) -> None:
    with _print_lock:
        print(f"[maml {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Single campaign runner
# ---------------------------------------------------------------------------

def _find_afl_pids(out_dir: str) -> List[int]:
    """PIDs of afl-fuzz processes writing to out_dir (matched on '-o <out_dir>')."""
    pids = []
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        try:
            with open(f"/proc/{name}/cmdline", "rb") as fh:
                argv = fh.read().split(b"\0")
        except OSError:
            continue
        if not argv or not os.path.basename(argv[0].decode(errors="ignore")).startswith("afl-fuzz"):
            continue
        args = [a.decode(errors="ignore") for a in argv]
        for i, a in enumerate(args[:-1]):
            if a == "-o" and os.path.abspath(args[i + 1]) == out_dir:
                pids.append(int(name))
    return pids


def run_campaign(
    out_dir: str,
    target: str,
    arch: str,
    mode: str,
    exec_budget: int,
    cfg: argparse.Namespace,
    checkpoint: Optional[str] = None,
    daemon_args: str = "",
    stop_file: Optional[str] = None,
    wall_cap_s: int = 3600,
    shaping: str = "dense",
) -> Dict[str, Any]:
    """Run scripts/run_campaign.sh once. If stop_file is given, stop AFL++ as soon
    as that file appears (meta-gradient written). Returns a status dict."""
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    seed_dir = {"small": "small_seeds", "min": "min_seeds"}[getattr(cfg, "seed_set", "small")]
    corpus = os.path.join(PROJECT_DIR, "corpus", seed_dir, target)
    cmd = [
        "bash", RUN_CAMPAIGN, "--target", target, "--arch", arch, "--mode", mode,
        "--duration", str(wall_cap_s), "--exec-budget", str(exec_budget),
        "--corpus", corpus, "--reward-shaping", shaping,
        "--no-eval", "--no-triage", "--out-dir", out_dir,
    ]
    if cfg.dev_allow_host_bypasses:
        cmd.append("--dev-allow-host-bypasses")
    env = dict(os.environ)
    env.pop("PPO_LOAD_CHECKPOINT", None)
    env.pop("PPO_EXTRA_DAEMON_ARGS", None)
    if checkpoint:
        env["PPO_LOAD_CHECKPOINT"] = os.path.abspath(checkpoint)
    if daemon_args:
        env["PPO_EXTRA_DAEMON_ARGS"] = daemon_args
    if getattr(cfg, "shaping_weights", None):
        w_hit, w_local = cfg.shaping_weights.split(",")
        env["FUZZ_SHAPING_W_HITCOUNT"], env["FUZZ_SHAPING_W_LOCAL"] = w_hit, w_local

    t0 = time.monotonic()
    stopped_early = False
    with open(os.path.join(out_dir, "campaign.log"), "w") as logf:
        proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT,
                                cwd=PROJECT_DIR, env=env, start_new_session=True)
        deadline = t0 + wall_cap_s + 300
        stop_t = 0.0
        last_int = 0.0
        while proc.poll() is None:
            now = time.monotonic()
            if stop_file and not stopped_early and os.path.isfile(stop_file):
                stopped_early = True
                stop_t = now
            if stopped_early:
                # Only the gradient file is needed now. AFL++ can stay blocked inside
                # the custom mutator once the PPO daemon stops answering, so a single
                # SIGINT is not enough: repeat it, then end the whole campaign.
                waited = now - stop_t
                if waited < 30 and now - last_int >= 5:
                    for pid in _find_afl_pids(out_dir):
                        try:
                            os.kill(pid, signal.SIGINT)
                        except ProcessLookupError:
                            pass
                    last_int = now
                elif waited >= 30:
                    sig = signal.SIGTERM if waited < 60 else signal.SIGKILL
                    if sig != getattr(proc, "_afz_last_sig", None):
                        log(f"  AFL++ did not stop on SIGINT, sending {sig.name}: {out_dir}")
                        proc._afz_last_sig = sig
                    try:
                        os.killpg(proc.pid, sig)
                    except ProcessLookupError:
                        pass
                    if sig == signal.SIGKILL:
                        break
                    time.sleep(2)
                    continue
            if now > deadline:
                log(f"  timeout, killing {out_dir}")
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                break
            time.sleep(0.5)
        try:
            rc = proc.wait(timeout=120)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            rc = proc.wait()

    res: Dict[str, Any] = {"rc": rc, "wall_s": time.monotonic() - t0, "stopped_early": stopped_early}
    summ = os.path.join(out_dir, "metrics", "ppo_run_summary.json")
    if os.path.isfile(summ):
        with open(summ) as fh:
            res["ppo"] = json.load(fh)
    stats = os.path.join(out_dir, "default", "fuzzer_stats")
    if os.path.isfile(stats):
        with open(stats) as fh:
            kv = {k.strip(): v.strip() for k, v in (l.split(":", 1) for l in fh if ":" in l)}
        res["execs_done"] = int(kv.get("execs_done", "0") or 0)
        res["execs_per_sec"] = float(kv.get("execs_per_sec", "0") or 0)
    # Keep the daemon logs with the run (they are written to <project>/logs/ by run_campaign.sh)
    man = os.path.join(out_dir, "manifest.json")
    if os.path.isfile(man):
        with open(man) as fh:
            run_id = json.load(fh).get("run_id", "")
        for kind in ("ppo_daemon", "dl_daemon"):
            src = os.path.join(PROJECT_DIR, "logs", f"{kind}_{target}_{run_id}.log")
            if os.path.isfile(src):
                shutil.move(src, os.path.join(out_dir, f"{kind}.log"))
    return res


def drop_checkpoints(cfg: argparse.Namespace, out_dir: str) -> None:
    """A finished run's model checkpoints (~20 MB: DL 17 MB, PPO 3 MB) are not used by
    the analysis; keeping them for ~100 runs would need ~2 GB of disk."""
    if not cfg.keep_checkpoints:
        shutil.rmtree(os.path.join(out_dir, "checkpoints"), ignore_errors=True)


def common_daemon_args(cfg: argparse.Namespace, seed: int) -> List[str]:
    return ["--mask-coverage", "--reset-normalizer", "--fresh-optimizer",
            "--entropy-coef", str(cfg.entropy_coef), "--seed", str(seed)]


# ---------------------------------------------------------------------------
# Phases
# ---------------------------------------------------------------------------

def phase_init(cfg: argparse.Namespace) -> str:
    theta0 = os.path.join(cfg.root, "checkpoints", "theta0.pt")
    if not os.path.isfile(theta0):
        os.makedirs(os.path.dirname(theta0), exist_ok=True)
        maml.init_checkpoint(theta0, seed=cfg.seed)
        log(f"theta0 (random init, seed {cfg.seed}) -> {theta0}")
    return theta0


def phase_gate(cfg: argparse.Namespace, theta0: str) -> None:
    out_json = os.path.join(cfg.root, "gate", "gate.json")
    if os.path.isfile(out_json):
        log("gate: done (skipping)")
        return
    jobs = []
    for target, arch in [("modbus", "arm"), ("uart", "arm")]:
        for shaping in ("none", "dense"):
            jobs.append((target, arch, shaping))
    log(f"gate: {len(jobs)} runs x {cfg.gate_execs} execs (base reward vs dense shaping)")

    def one(job):
        target, arch, shaping = job
        d = os.path.join(cfg.root, "gate", f"{target}_{arch}_{shaping}")
        if os.path.isfile(os.path.join(d, "result.json")):
            with open(os.path.join(d, "result.json")) as fh:
                return json.load(fh)
        args = " ".join(common_daemon_args(cfg, cfg.seed + 7))
        r = run_campaign(d, target, arch, "adaptive", cfg.gate_execs, cfg, checkpoint=theta0,
                         daemon_args=args, wall_cap_s=cfg.wall_cap, shaping=shaping)
        r.update(target=target, arch=arch, shaping=shaping)
        drop_checkpoints(cfg, d)
        with open(os.path.join(d, "result.json"), "w") as fh:
            json.dump(r, fh, indent=2)
        return r

    with cf.ThreadPoolExecutor(max_workers=cfg.jobs) as ex:
        results = list(ex.map(one, jobs))
    for r in results:
        p = r.get("ppo", {})
        log(f"  gate {r['target']}/{r['arch']} {r['shaping']:5s}: non-zero reward "
            f"{100 * p.get('nonzero_reward_frac', 0):.1f}% of decisions, updates with signal "
            f"{100 * p.get('update_signal_frac', 0):.0f}%, final entropy {p.get('last_entropy')}")
    with open(out_json, "w") as fh:
        json.dump(results, fh, indent=2)


def phase_train(cfg: argparse.Namespace, theta0: str, kind: str) -> str:
    """kind='meta' (FOMAML, K inner updates) or 'joint' (K=0, same budget)."""
    root = os.path.join(cfg.root, kind)
    ck = os.path.join(root, "checkpoints")
    os.makedirs(ck, exist_ok=True)
    state_path = os.path.join(root, "state.json")
    log_path = os.path.join(root, f"{kind}_log.csv")
    outer_state = os.path.join(ck, "outer_adam.pt")
    final = os.path.join(cfg.root, "checkpoints", f"theta_{kind}.pt")

    state = {"iteration": 0, "theta": theta0}
    if os.path.isfile(state_path):
        with open(state_path) as fh:
            state = json.load(fh)
    if state["iteration"] >= cfg.meta_iters and os.path.isfile(final):
        log(f"{kind}: done ({state['iteration']} iterations, skipping)")
        return final

    if kind == "meta":
        k, j = cfg.inner_updates, cfg.grad_rollouts
    else:
        k, j = 0, cfg.inner_updates + cfg.grad_rollouts
    decisions = (k + j) * 128
    exec_cap = max(8_000, 6 * decisions)
    log(f"{kind}: iterations {state['iteration'] + 1}..{cfg.meta_iters}, "
        f"{len(TRAIN_TASKS)} tasks x {cfg.episodes} episodes, K={k} J={j} "
        f"({decisions} decisions/episode), outer Adam lr={cfg.outer_lr}")

    new_file = not os.path.isfile(log_path)
    with open(log_path, "a", newline="") as fh:
        w = csv.writer(fh)
        if new_file:
            w.writerow(["iteration", "episodes_ok", "episodes_failed", "post_adapt_mean_reward",
                        "post_adapt_nonzero_frac", "post_adapt_entropy", "actor_grad_norm",
                        "critic_grad_norm", "actor_param_change", "wall_s"]
                       + [f"reward_{t}_{a}" for t, a in TRAIN_TASKS])

    while state["iteration"] < cfg.meta_iters:
        it = state["iteration"] + 1
        theta = state["theta"]
        it_dir = os.path.join(root, f"iter_{it:04d}")
        t_it = time.monotonic()
        episodes = [(t, a, e) for (t, a) in TRAIN_TASKS for e in range(cfg.episodes)]

        def one(ep):
            t, a, e = ep
            d = os.path.join(it_dir, f"{t}_{a}_e{e}")
            g = os.path.join(d, "meta_grad.pt")
            if os.path.isfile(g):
                return ep, g, None
            if os.path.isdir(d):
                shutil.rmtree(d)
            seed = cfg.seed * 100_000 + it * 100 + TRAIN_TASKS.index((t, a)) * 10 + e
            args = common_daemon_args(cfg, seed) + [
                "--inner-updates", str(k), "--meta-grad-rollouts", str(j), "--meta-grad-out", g]
            r = run_campaign(d, t, a, "adaptive", exec_cap, cfg, checkpoint=theta,
                             daemon_args=" ".join(args), stop_file=g, wall_cap_s=cfg.wall_cap)
            return ep, (g if os.path.isfile(g) else None), r

        with cf.ThreadPoolExecutor(max_workers=cfg.jobs) as ex:
            results = list(ex.map(one, episodes))

        grads, diag_by_task, failed = [], {}, 0
        for (t, a, e), g, r in results:
            if g is None:
                failed += 1
                log(f"  {kind} it {it}: episode {t}/{a}#{e} produced no gradient "
                    f"(rc={r and r.get('rc')}, see {os.path.join(it_dir, f'{t}_{a}_e{e}')})")
                continue
            data = maml.load_grad(g)
            grads.append(data["grads"])
            diag_by_task.setdefault((t, a), []).extend(data["diagnostics"])

        if not grads:
            raise SystemExit(f"{kind} iteration {it}: no episode produced a gradient; "
                             f"inspect {it_dir}")

        mean = maml.average_grads(grads)
        theta_next = os.path.join(ck, f"theta_{it:04d}.pt")
        stats = maml.outer_step(theta, mean, theta_next, outer_state, lr=cfg.outer_lr)

        all_diag = [d for v in diag_by_task.values() for d in v]
        avg = lambda key, xs: sum(x[key] for x in xs) / max(len(xs), 1)  # noqa: E731
        row = [it, len(grads), failed, avg("mean_reward", all_diag), avg("nonzero_reward_frac", all_diag),
               avg("entropy", all_diag), stats["actor_grad_norm"], stats["critic_grad_norm"],
               stats["actor_param_change"], time.monotonic() - t_it]
        row += [avg("mean_reward", diag_by_task.get(ta, [])) if ta in diag_by_task else "" for ta in TRAIN_TASKS]
        with open(log_path, "a", newline="") as fh:
            csv.writer(fh).writerow(row)
        at = "theta'" if kind == "meta" else "theta"
        log(f"{kind} it {it}/{cfg.meta_iters}: {len(grads)} grads, reward@{at} "
            f"{row[3]:.4f}, non-zero {100 * row[4]:.1f}%, entropy {row[5]:.3f}, "
            f"|g_actor| {stats['actor_grad_norm']:.4f}, {row[-len(TRAIN_TASKS) - 1]:.0f}s")

        # Housekeeping: keep theta every 10 iterations, drop episode data unless asked to keep it.
        prev = theta
        state = {"iteration": it, "theta": theta_next}
        with open(state_path, "w") as fh:
            json.dump(state, fh)
        if prev != theta0 and os.path.basename(prev).startswith("theta_"):
            n = int(os.path.basename(prev)[6:10])
            if n % 10 != 0:
                os.remove(prev)
        if not cfg.keep_episodes:
            shutil.rmtree(it_dir, ignore_errors=True)

    shutil.copyfile(state["theta"], final)
    log(f"{kind}: final checkpoint -> {final}")
    return final


def phase_eval(cfg: argparse.Namespace, ckpts: Dict[str, str]) -> None:
    runs = []
    for (t, a) in TEST_TASKS:
        for arm in EVAL_ARMS:
            for trial in range(cfg.eval_trials):
                runs.append(("eval", t, a, arm, trial))
    for (t, a) in DIAG_TASKS:
        for arm in DIAG_ARMS:
            for trial in range(cfg.diag_trials):
                runs.append(("diag", t, a, arm, trial))
    todo = [r for r in runs if not os.path.isfile(os.path.join(_run_dir(cfg, r), "result.json"))]
    log(f"eval: {len(runs)} runs ({len(runs) - len(todo)} already done), "
        f"{cfg.eval_execs} executions each")

    def one(run):
        kind, t, a, arm, trial = run
        d = _run_dir(cfg, run)
        if os.path.isdir(d):
            shutil.rmtree(d)
        seed = cfg.seed * 1_000 + trial
        mode, ck, args = "adaptive", None, ""
        if arm in ("maml", "scratch", "joint"):
            ck = ckpts[arm]
            args = " ".join(common_daemon_args(cfg, seed))
        elif arm == "random_op":
            mode = "random"
        elif arm == "stock_afl":
            mode = "stock_afl"
        r = run_campaign(d, t, a, mode, cfg.eval_execs, cfg, checkpoint=ck, daemon_args=args,
                         wall_cap_s=cfg.wall_cap)
        r.update(kind=kind, target=t, arch=a, arm=arm, trial=trial)
        drop_checkpoints(cfg, d)
        with open(os.path.join(d, "result.json"), "w") as fh:
            json.dump(r, fh, indent=2)
        log(f"  {kind} {t}/{a} {arm:9s} trial {trial}: rc={r['rc']} "
            f"execs={r.get('execs_done')} {r['wall_s']:.0f}s")
        return r

    # Interleave arms so that a partial run still has every arm represented.
    todo.sort(key=lambda r: (r[4], r[0], r[1], r[2], EVAL_ARMS.index(r[3])))
    with cf.ThreadPoolExecutor(max_workers=cfg.jobs) as ex:
        list(ex.map(one, todo))


def _run_dir(cfg, run) -> str:
    kind, t, a, arm, trial = run
    return os.path.join(cfg.root, kind, f"{t}_{a}", arm, f"trial_{trial:02d}")


def phase_report(cfg: argparse.Namespace) -> None:
    cmd = [sys.executable, os.path.join(SCRIPT_DIR, "analyze_generalization.py"), "--root", cfg.root]
    log("report: " + " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=PROJECT_DIR)


# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="Experiment directory (put it under fuzzing_out/)")
    ap.add_argument("--profile", choices=sorted(PROFILES), default="full")
    ap.add_argument("--phases", default="gate,meta,joint,eval,report",
                    help="Comma-separated subset of gate,meta,joint,eval,report")
    ap.add_argument("--jobs", type=int, default=4, help="Parallel campaigns (default 4)")
    ap.add_argument("--seed", type=int, default=1, help="Experiment seed (theta0, episode seeds)")
    ap.add_argument("--entropy-coef", type=float, default=0.003,
                    help="PPO entropy bonus for all PPO arms (default 0.003)")
    ap.add_argument("--wall-cap", type=int, default=3600, help="Per-campaign wall-clock cap (s)")
    ap.add_argument("--dev-allow-host-bypasses", action="store_true")
    ap.add_argument("--seed-set", choices=["small", "min"], default="small",
                    help="Initial corpus: small = one minimal valid frame per target "
                         "(corpus/small_seeds, default); min = all-zero seeds of Experiment 2")
    ap.add_argument("--shaping-weights", default=None, metavar="W_HIT,W_LOCAL",
                    help="Dense shaping weights (default: the mutator's 0.05,0.10; "
                         "Experiment 2 used 0.25,0.50)")
    ap.add_argument("--keep-episodes", action="store_true", help="Keep meta-training episode data")
    ap.add_argument("--keep-checkpoints", action="store_true",
                    help="Keep per-run model checkpoints of gate/eval runs (~20 MB each)")
    for key, val in PROFILES["full"].items():
        ap.add_argument("--" + key.replace("_", "-"), type=type(val), default=None,
                        help=f"Override profile value (full: {val})")
    cfg = ap.parse_args()
    for key, val in PROFILES[cfg.profile].items():
        if getattr(cfg, key) is None:
            setattr(cfg, key, val)
    cfg.root = os.path.abspath(cfg.root)
    os.makedirs(cfg.root, exist_ok=True)
    phases = [p.strip() for p in cfg.phases.split(",") if p.strip()]

    with open(os.path.join(cfg.root, "experiment_config.json"), "w") as fh:
        json.dump({**vars(cfg), "phases": phases, "train_tasks": TRAIN_TASKS,
                   "test_tasks": TEST_TASKS, "diag_tasks": DIAG_TASKS,
                   "eval_arms": EVAL_ARMS, "started": time.strftime("%Y-%m-%d %H:%M:%S")},
                  fh, indent=2)

    missing = [f"build/{a}/fuzzer_{t}_{a}" for t, a in TRAIN_TASKS + TEST_TASKS
               if not os.path.isfile(os.path.join(PROJECT_DIR, "build", a, f"fuzzer_{t}_{a}"))]
    if missing:
        raise SystemExit(f"missing target binaries: {missing}")

    log(f"profile={cfg.profile} jobs={cfg.jobs} phases={phases} root={cfg.root}")
    theta0 = phase_init(cfg)
    ckpts = {"scratch": theta0,
             "maml": os.path.join(cfg.root, "checkpoints", "theta_meta.pt"),
             "joint": os.path.join(cfg.root, "checkpoints", "theta_joint.pt")}
    if "gate" in phases:
        phase_gate(cfg, theta0)
    if "meta" in phases:
        ckpts["maml"] = phase_train(cfg, theta0, "meta")
    if "joint" in phases:
        ckpts["joint"] = phase_train(cfg, theta0, "joint")
    if "eval" in phases:
        for arm in ("maml", "joint"):
            if not os.path.isfile(ckpts[arm]):
                raise SystemExit(f"eval needs {ckpts[arm]}: run the "
                                 f"{'meta' if arm == 'maml' else 'joint'} phase first")
        phase_eval(cfg, ckpts)
    if "report" in phases:
        phase_report(cfg)
    log("finished")


if __name__ == "__main__":
    main()
