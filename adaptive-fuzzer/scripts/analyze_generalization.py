#!/usr/bin/env python3
"""
analyze_generalization.py – Metrics, statistics and report for run_maml_experiment.py.

Coverage curve of a run: every queue entry's file name records the execution count
at which AFL++ found it (",execs:N,"; seeds are "orig:" = 0 executions). Replaying
the queue with afl-showmap gives the edges of each entry, and the cumulative union
in execution order is the exact edges-vs-executions curve c(n).

Metrics, per run, on coverage GAINED beyond the seed corpus (C0 = union of seeds):
  g(n) = c(n) - C0
  G*   = largest gain any run of the same target reaches within the budget N
  M1   = (1/(N G*)) * integral_0^N g(n) dn   adaptation area, higher is better
  M2   = min{n : g(n) >= 0.9 G*}             executions to 90 % of gainable coverage,
                                              lower is better, censored at N

Statistics: one-sided exact Mann-Whitney U (ties: mid-ranks) and Vargha-Delaney A12.

Pre-registered decision rule (held-out targets cmux/arm and cmux/riscv):
  generalisation CONFIRMED  maml beats scratch on M1 and on M2 on both architectures,
                            each with p < 0.05 and A12 >= 0.71
  PARTIAL                   at least one of those four comparisons passes
  NOT CONFIRMED             none passes

Usage: analyze_generalization.py --root fuzzing_out/maml_exp1 [--jobs 4]
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import glob
import json
import os
import re
import shutil
import statistics
import subprocess
import tempfile
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)

ALPHA = 0.05
A12_LARGE = 0.71
ARM_ORDER = ["maml", "scratch", "joint", "random_op", "stock_afl"]
ARM_LABEL = {"maml": "MAML init", "scratch": "Random init", "joint": "Joint pretrained",
             "random_op": "Random operator", "stock_afl": "Stock AFL++"}
ARM_COLOR = {"maml": "#c0392b", "scratch": "#2c7fb8", "joint": "#7b3294",
             "random_op": "#7f7f7f", "stock_afl": "#1b9e77"}
EXECS_RE = re.compile(r"execs:(\d+)")


# ---------------------------------------------------------------------------
# Coverage curves
# ---------------------------------------------------------------------------

def coverage_curve(run_dir: str) -> Optional[Dict[str, Any]]:
    """[(execs, cumulative_edges)] for one campaign, plus seed coverage C0."""
    queue = os.path.join(run_dir, "default", "queue")
    man_path = os.path.join(run_dir, "manifest.json")
    if not os.path.isdir(queue) or not os.path.isfile(man_path):
        return None
    with open(man_path) as fh:
        man = json.load(fh)
    binary, arch = man["binary"], man.get("arch", "native")

    entries = []
    for name in os.listdir(queue):
        if not name.startswith("id:"):
            continue
        m = EXECS_RE.search(name)
        execs = 0 if ("orig:" in name or m is None) else int(m.group(1))
        entries.append((execs, name))
    entries.sort()

    tmp = tempfile.mkdtemp(prefix="cov_", dir=run_dir)
    try:
        env = dict(os.environ)
        cmd = ["afl-showmap", "-q", "-t", "5000", "-m", "none", "-i", queue, "-o", tmp]
        if arch != "native":
            env["AFL_PATH"] = os.path.join(PROJECT_DIR, "build", f"qemu_{arch}_bin")
            cmd.insert(1, "-Q")
            # Replay with the campaign's coverage scope ("target_code_only:<start>-<end>"
            # restricts QEMU to the target code; older manifests counted all code)
            scope = str(man.get("coverage_scope", ""))
            env.pop("AFL_CODE_START", None)
            env.pop("AFL_CODE_END", None)
            if scope.startswith("target_code_only:"):
                start, end = scope.split(":", 1)[1].split("-")
                env["AFL_CODE_START"], env["AFL_CODE_END"] = start, end
        cmd += ["--", binary, "@@"]
        subprocess.run(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       timeout=3600, check=False)
        seen: set = set()
        curve: List[Tuple[int, int]] = []
        for execs, name in entries:
            path = os.path.join(tmp, name)
            if os.path.isfile(path):
                with open(path) as fh:
                    for line in fh:
                        if ":" in line:
                            seen.add(line.split(":", 1)[0])
            if curve and curve[-1][0] == execs:
                curve[-1] = (execs, len(seen))
            else:
                curve.append((execs, len(seen)))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    # c0 = coverage after all seeds (entries with execs == 0)
    c0 = max((e for x, e in curve if x == 0), default=0)
    return {"curve": curve, "c0": c0}


def gain_at(curve: List[Tuple[int, int]], c0: int, n: float) -> int:
    best = c0
    for x, e in curve:
        if x > n:
            break
        best = e
    return best - c0


def m1_area(curve, c0, n_budget, g_star) -> float:
    if g_star <= 0:
        return 0.0
    area, prev_x, prev_g = 0.0, 0.0, 0
    for x, e in curve:
        if x > n_budget:
            break
        area += prev_g * (x - prev_x)
        prev_x, prev_g = float(x), e - c0
    area += prev_g * (n_budget - prev_x)
    return area / (n_budget * g_star)


def m2_execs(curve, c0, n_budget, g_star) -> Optional[int]:
    if g_star <= 0:
        return None
    for x, e in curve:
        if x > n_budget:
            break
        if e - c0 >= 0.9 * g_star:
            return x
    return None


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def _midranks(values: List[float]) -> List[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        r = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = r
        i = j + 1
    return ranks


def mann_whitney_greater(x: List[float], y: List[float]) -> Tuple[float, float]:
    """Exact one-sided Mann-Whitney test of H1: X tends to be greater than Y.
    Returns (U, p). Exact permutation distribution of the rank sum (handles ties)."""
    n1, n2 = len(x), len(y)
    if n1 == 0 or n2 == 0:
        return float("nan"), float("nan")
    ranks = _midranks(list(x) + list(y))
    r2 = [int(round(2 * r)) for r in ranks]          # mid-ranks are multiples of 0.5
    observed = sum(r2[:n1])
    dist: List[Dict[int, int]] = [dict() for _ in range(n1 + 1)]
    dist[0][0] = 1
    for r in r2:
        for j in range(min(n1, len(dist) - 1), 0, -1):
            for s, c in dist[j - 1].items():
                dist[j][s + r] = dist[j].get(s + r, 0) + c
    total = sum(dist[n1].values())
    p = sum(c for s, c in dist[n1].items() if s >= observed) / total
    u = observed / 2.0 - n1 * (n1 + 1) / 2.0
    return u, p


def a12(x: List[float], y: List[float]) -> float:
    """Vargha-Delaney A12 = P(X > Y) + 0.5 P(X = Y)."""
    if not x or not y:
        return float("nan")
    s = sum(1.0 if a > b else 0.5 if a == b else 0.0 for a in x for b in y)
    return s / (len(x) * len(y))


def compare(xs, ys, higher_is_better: bool) -> Dict[str, float]:
    if not higher_is_better:
        xs, ys = [-v for v in xs], [-v for v in ys]
    u, p = mann_whitney_greater(xs, ys)
    eff = a12(xs, ys)
    return {"U": u, "p": p, "A12": eff, "pass": bool(p < ALPHA and eff >= A12_LARGE)}


# ---------------------------------------------------------------------------

def load_runs(root: str, kind: str, jobs: int) -> List[Dict[str, Any]]:
    runs = []
    for res_path in sorted(glob.glob(os.path.join(root, kind, "*", "*", "trial_*", "result.json"))):
        with open(res_path) as fh:
            r = json.load(fh)
        r["dir"] = os.path.dirname(res_path)
        runs.append(r)

    def curve_of(r):
        cache = os.path.join(r["dir"], "coverage_curve.json")
        if os.path.isfile(cache):
            with open(cache) as fh:
                return json.load(fh)
        c = coverage_curve(r["dir"])
        if c is not None:
            with open(cache, "w") as fh:
                json.dump(c, fh)
        return c

    with cf.ThreadPoolExecutor(max_workers=jobs) as ex:
        for r, c in zip(runs, ex.map(curve_of, runs)):
            r["cov"] = c
    return [r for r in runs if r.get("cov")]


def summarise(runs: List[Dict[str, Any]], budget: int) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    tasks = sorted({(r["target"], r["arch"]) for r in runs})
    for t, a in tasks:
        tr = [r for r in runs if (r["target"], r["arch"]) == (t, a)]
        g_star = max(gain_at(r["cov"]["curve"], r["cov"]["c0"], budget) for r in tr)
        arms: Dict[str, Any] = {}
        for r in tr:
            cv, c0 = r["cov"]["curve"], r["cov"]["c0"]
            r["M1"] = m1_area(cv, c0, budget, g_star)
            r["M2"] = m2_execs(cv, c0, budget, g_star)
            r["final_gain"] = gain_at(cv, c0, budget)
            arms.setdefault(r["arm"], []).append(r)
        task: Dict[str, Any] = {"G_star": g_star, "C0": tr[0]["cov"]["c0"], "arms": {}, "tests": {}}
        for arm, rs in arms.items():
            m1 = [r["M1"] for r in rs]
            m2 = [r["M2"] if r["M2"] is not None else budget + 1 for r in rs]
            ppo = [r.get("ppo", {}) for r in rs]
            task["arms"][arm] = {
                "n": len(rs),
                "M1": m1, "M2": m2,
                "M1_median": statistics.median(m1),
                "M2_median": statistics.median(m2),
                "M2_censored": sum(1 for r in rs if r["M2"] is None),
                "final_gain_median": statistics.median(r["final_gain"] for r in rs),
                "execs_median": statistics.median(r.get("execs_done") or 0 for r in rs),
                "crashes_total": sum(_saved_crashes(r["dir"]) for r in rs),
                "nonzero_reward_frac": _mean([p.get("nonzero_reward_frac") for p in ppo]),
                "final_entropy": _mean([p.get("last_entropy") for p in ppo]),
            }
        if "maml" in arms:
            for other in arms:
                if other == "maml":
                    continue
                A, B = task["arms"]["maml"], task["arms"][other]
                task["tests"][other] = {"M1": compare(A["M1"], B["M1"], True),
                                        "M2": compare(A["M2"], B["M2"], False)}
        out[f"{t}/{a}"] = task
    return out


def _mean(xs):
    xs = [x for x in xs if isinstance(x, (int, float))]
    return sum(xs) / len(xs) if xs else None


def _saved_crashes(run_dir: str) -> int:
    p = os.path.join(run_dir, "default", "fuzzer_stats")
    if not os.path.isfile(p):
        return 0
    with open(p) as fh:
        for line in fh:
            if line.startswith("saved_crashes"):
                return int(line.split(":", 1)[1].strip() or 0)
    return 0


def decide(held_out: Dict[str, Any]) -> Tuple[str, List[str]]:
    checks = []
    for task, s in held_out.items():
        t = s["tests"].get("scratch")
        if not t:
            continue
        for m in ("M1", "M2"):
            checks.append((f"{task} {m}", t[m]["pass"]))
    if not checks:
        return "NO DATA", []
    passed = [name for name, ok in checks if ok]
    if len(passed) == len(checks) and len(checks) == 4:
        verdict = "CONFIRMED"
    elif passed:
        verdict = "PARTIAL"
    else:
        verdict = "NOT CONFIRMED"
    return verdict, passed


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def plot_curves(runs, summary, budget, out_dir, prefix) -> List[str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    files = []
    grid = [budget * i / 200 for i in range(201)]
    for task, s in summary.items():
        t, a = task.split("/")
        fig, ax = plt.subplots(figsize=(6.4, 4.0))
        for arm in ARM_ORDER:
            rs = [r for r in runs if (r["target"], r["arch"], r["arm"]) == (t, a, arm)]
            if not rs:
                continue
            ys = [[gain_at(r["cov"]["curve"], r["cov"]["c0"], n) for n in grid] for r in rs]
            med = [statistics.median(col) for col in zip(*ys)]
            q1 = [sorted(col)[len(col) // 4] for col in zip(*ys)]
            q3 = [sorted(col)[(3 * len(col)) // 4] for col in zip(*ys)]
            ax.plot(grid, med, color=ARM_COLOR[arm], lw=1.8, label=f"{ARM_LABEL[arm]} (n={len(rs)})")
            ax.fill_between(grid, q1, q3, color=ARM_COLOR[arm], alpha=0.12, lw=0)
        ax.axhline(0.9 * s["G_star"], color="black", lw=0.8, ls=":", label="90% of G*")
        ax.set_xlabel("Executions")
        ax.set_ylabel("Edges gained beyond seeds")
        ax.set_title(f"{t} / {a} (C0 = {s['C0']} edges, G* = {s['G_star']})", fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="lower right")
        fig.tight_layout()
        path = os.path.join(out_dir, f"{prefix}_{t}_{a}.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        files.append(path)
    return files


def plot_training(root, out_dir) -> Optional[str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    series = {}
    for kind in ("meta", "joint"):
        p = os.path.join(root, kind, f"{kind}_log.csv")
        if os.path.isfile(p):
            with open(p) as fh:
                series[kind] = list(csv.DictReader(fh))
    if not series:
        return None
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    for kind, rows in series.items():
        it = [int(r["iteration"]) for r in rows]
        for ax, key, title in zip(axes, ("post_adapt_mean_reward", "post_adapt_nonzero_frac",
                                         "post_adapt_entropy"),
                                  ("Mean reward on measured rollouts", "Non-zero reward fraction",
                                   "Policy entropy (ln 18 = 2.890)")):
            ax.plot(it, [float(r[key]) for r in rows],
                    color="#c0392b" if kind == "meta" else "#7b3294",
                    label="FOMAML (at theta')" if kind == "meta" else "Joint (at theta)")
            ax.set_title(title, fontsize=9)
            ax.set_xlabel("Meta-iteration")
            ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    path = os.path.join(out_dir, "fig_training.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def fmt_p(p):
    return "n/a" if p != p else ("<0.001" if p < 0.001 else f"{p:.3f}")


def task_table(summary: Dict[str, Any], budget: int) -> List[str]:
    lines = []
    for task, s in summary.items():
        lines += [f"#### {task}  (seed coverage C0 = {s['C0']} edges, gainable G* = {s['G_star']} edges)", "",
                  "| Arm | n | M1 median (↑) | M2 median execs (↓) | not reached | final gain | "
                  "crashes | non-zero reward | final entropy |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for arm in ARM_ORDER:
            if arm not in s["arms"]:
                continue
            A = s["arms"][arm]
            m2 = "> N" if A["M2_median"] > budget else f"{A['M2_median']:,.0f}"
            nz = "–" if A["nonzero_reward_frac"] is None else f"{100 * A['nonzero_reward_frac']:.1f}%"
            en = "–" if A["final_entropy"] is None else f"{A['final_entropy']:.3f}"
            lines.append(f"| {ARM_LABEL[arm]} | {A['n']} | {A['M1_median']:.3f} | {m2} | "
                         f"{A['M2_censored']}/{A['n']} | {A['final_gain_median']:.0f} | "
                         f"{A['crashes_total']} | {nz} | {en} |")
        if s["tests"]:
            lines += ["", "| MAML vs | M1: p | M1: Â12 | M2: p | M2: Â12 | passes rule |",
                      "|---|---|---|---|---|---|"]
            for other in ARM_ORDER:
                if other not in s["tests"]:
                    continue
                t = s["tests"][other]
                ok = "M1 " + ("yes" if t["M1"]["pass"] else "no") + ", M2 " + ("yes" if t["M2"]["pass"] else "no")
                lines.append(f"| {ARM_LABEL[other]} | {fmt_p(t['M1']['p'])} | {t['M1']['A12']:.2f} | "
                             f"{fmt_p(t['M2']['p'])} | {t['M2']['A12']:.2f} | {ok} |")
        lines.append("")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    root = os.path.abspath(args.root)
    with open(os.path.join(root, "experiment_config.json")) as fh:
        cfg = json.load(fh)
    budget = int(cfg["eval_execs"])
    out_dir = os.path.join(root, "report")
    os.makedirs(out_dir, exist_ok=True)

    eval_runs = load_runs(root, "eval", args.jobs)
    diag_runs = load_runs(root, "diag", args.jobs)
    held = summarise(eval_runs, budget)
    diag = summarise(diag_runs, budget)
    verdict, passed = decide(held)
    meta_vs_joint = {task: s["tests"].get("joint") for task, s in held.items()}

    figs = plot_curves(eval_runs, held, budget, out_dir, "fig_heldout")
    figs += plot_curves(diag_runs, diag, budget, out_dir, "fig_diag")
    ftrain = plot_training(root, out_dir)

    gate = []
    gp = os.path.join(root, "gate", "gate.json")
    if os.path.isfile(gp):
        with open(gp) as fh:
            gate = json.load(fh)

    with open(os.path.join(out_dir, "per_run.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["kind", "target", "arch", "arm", "trial", "M1", "M2", "final_gain",
                    "execs_done", "wall_s", "nonzero_reward_frac", "final_entropy"])
        for r in eval_runs + diag_runs:
            p = r.get("ppo", {})
            w.writerow([r["kind"], r["target"], r["arch"], r["arm"], r["trial"], f"{r['M1']:.4f}",
                        r["M2"] if r["M2"] is not None else f">{budget}", r["final_gain"],
                        r.get("execs_done"), f"{r['wall_s']:.0f}", p.get("nonzero_reward_frac"),
                        p.get("last_entropy")])

    results = {"verdict": verdict, "passed_checks": passed, "budget_execs": budget,
               "held_out": held, "diagnostic": diag, "gate": gate, "config": cfg}
    with open(os.path.join(out_dir, "results.json"), "w") as fh:
        json.dump(results, fh, indent=2, default=str)

    L = ["# First-order MAML generalisation experiment", "",
         f"Experiment root: `{root}`  ",
         f"Profile `{cfg['profile']}`: {cfg['meta_iters']} meta-iterations, {cfg['episodes']} episodes per task, "
         f"K = {cfg['inner_updates']} inner PPO updates, J = {cfg['grad_rollouts']} gradient rollouts, "
         f"outer Adam lr {cfg['outer_lr']}, entropy coefficient {cfg['entropy_coef']}.  ",
         f"Evaluation: {cfg['eval_trials']} trials per arm, budget N = {budget:,} executions, "
         f"minimal seed corpus, dense reward for all PPO arms.", ""]
    if cfg["profile"] != "full":
        L += ["> **Smoke profile: pipeline check only. These numbers are not meaningful.**", ""]
    L += ["## Verdict", "",
          f"**Generalisation to the held-out CMUX target: {verdict}**", "",
          "Rule (fixed before the run): MAML init must beat random init on M1 (adaptation area, higher "
          "is better) and M2 (executions to 90% of gainable coverage, lower is better) on cmux/arm and "
          f"cmux/riscv, each with one-sided exact Mann-Whitney p < {ALPHA} and Â12 ≥ {A12_LARGE}.", "",
          f"Checks passed: {', '.join(passed) if passed else 'none'} "
          f"({len(passed)} of {sum(1 for s in held.values() if 'scratch' in s['tests']) * 2}).", ""]
    jt = [f"{task}: M1 p={fmt_p(t['M1']['p'])}, Â12={t['M1']['A12']:.2f}; "
          f"M2 p={fmt_p(t['M2']['p'])}, Â12={t['M2']['A12']:.2f}"
          for task, t in meta_vs_joint.items() if t]
    if jt:
        L += ["MAML vs joint pretraining (does meta-learning add anything beyond multi-task "
              "pretraining?): " + "; ".join(jt) + ".", ""]

    if gate:
        L += ["## Dense-reward check (gate)", "",
              "| Target | Reward | Non-zero reward (% of decisions) | PPO updates with signal | Final entropy |",
              "|---|---|---|---|---|"]
        for g in gate:
            p = g.get("ppo", {})
            ent = p.get("last_entropy")
            L.append(f"| {g['target']}/{g['arch']} | {g['shaping']} | "
                     f"{100 * (p.get('nonzero_reward_frac') or 0):.1f}% | "
                     f"{100 * (p.get('update_signal_frac') or 0):.0f}% | "
                     f"{'–' if ent is None else f'{ent:.3f}'} |")
        L.append("")

    L += ["## Held-out targets (never seen in training)", ""] + task_table(held, budget)
    L += [f"![{os.path.basename(f)}]({os.path.basename(f)})" for f in figs if "heldout" in f] + [""]
    L += ["## In-distribution diagnostic (training targets, new runs)", "",
          "If MAML does not beat random init here either, meta-training itself did not produce a "
          "better starting point, which is a different conclusion from a failure to transfer.", ""]
    L += task_table(diag, budget)
    L += [f"![{os.path.basename(f)}]({os.path.basename(f)})" for f in figs if "diag" in f] + [""]
    if ftrain:
        L += ["## Meta-training", "", f"![training]({os.path.basename(ftrain)})", ""]
    L += ["## Notes", "",
          "- Coverage is AFL++ QEMU edge coverage of the whole static binary (including libc), "
          "rebuilt per run by replaying the queue; the curve is exact at every queue entry.",
          "- M2 of runs that never reach 90% of G* is set to N+1 (worse than any reached value).",
          "- Campaigns ran in parallel, which lowers executions per second but not the metrics, "
          "which are measured per execution.",
          "- Files: `per_run.csv` (every run), `results.json` (all numbers), figures in this folder.", ""]
    with open(os.path.join(out_dir, "report.md"), "w") as fh:
        fh.write("\n".join(L))

    print("\n".join(L[:L.index("## Held-out targets (never seen in training)")]))
    for line in task_table(held, budget):
        print(line)
    print(f"Report: {os.path.join(out_dir, 'report.md')}")


if __name__ == "__main__":
    main()
