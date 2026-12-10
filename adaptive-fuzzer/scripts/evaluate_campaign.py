#!/usr/bin/env python3
"""
evaluate_campaign.py — Official ENV-4 Campaign Metrics & Comparative Aggregator.

Parses campaign outputs from `run_campaign.sh` runs (`stock_afl`, `random`, `adaptive`):
  - `manifest.json`
  - `fuzzer_stats` (including instrumented `total_mutated_execs` / `productive_mutated_execs`,
    `edges_found`, `total_edges`, `execs_per_sec`, `saved_crashes`, `corpus_count`)
  - 13-column AFL++ `plot_data` (with clean fallback if runtime <= 60s)
  - Crash discovery timestamps (`tte_first_crash_sec`)
  - Optional LAVA-M ground-truth bug harvest (`harvest_lava_bugs.py`)
  - PPO action monitoring JSONL summary (`ppo_action_monitoring.jsonl`)

Outputs per campaign:
  - `<eval_dir>/campaign_summary.json`
  - `<eval_dir>/coverage_timeline.csv`

Also supports `--aggregate <summary1.json> <summary2.json> ... --output-dir <dir>`
to produce Table II / Table IV comparison files (`comparison_summary.csv`, `comparison_summary.json`).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from typing import Any, Dict, List, Optional

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from harvest_lava_bugs import harvest_campaign
from triage_crashes import SIGNAL_NUM_TO_NAME, find_crash_dir, list_crashes


def _find_afl_file(out_dir: str, filename: str) -> Optional[str]:
    for rel in (os.path.join("default", filename), filename):
        p = os.path.join(out_dir, rel)
        if os.path.isfile(p):
            return p
    return None


def parse_fuzzer_stats(stats_path: Optional[str]) -> Dict[str, Any]:
    """Parse AFL++ `fuzzer_stats` key:value file cleanly."""
    parsed: Dict[str, Any] = {}
    if not stats_path or not os.path.isfile(stats_path):
        return parsed

    with open(stats_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if ":" not in line:
                continue
            k, v = line.split(":", 1)
            key = k.strip()
            val = v.strip()
            if val.endswith("%"):
                try:
                    parsed[key] = float(val[:-1])
                    continue
                except ValueError:
                    pass
            try:
                parsed[key] = int(val)
                continue
            except ValueError:
                pass
            try:
                parsed[key] = float(val)
                continue
            except ValueError:
                parsed[key] = val
    return parsed


def parse_plot_data(plot_path: Optional[str], stats: Dict[str, Any]) -> Dict[str, Any]:
    """Parse AFL++ 13-column `plot_data` into clean timeline rows, with <=60s fallback."""
    rows: List[Dict[str, Any]] = []
    if plot_path and os.path.isfile(plot_path):
        with open(plot_path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                parts = [p.strip() for p in s.split(",")]
                if len(parts) < 13:
                    continue
                try:
                    rel_t = int(float(parts[0]))
                    cvg_str = parts[6].rstrip("%").strip()
                    rows.append({
                        "relative_time_s": rel_t,
                        "cycles_done": int(float(parts[1])),
                        "corpus_count": int(float(parts[3])),
                        "bitmap_cvg_pct": float(cvg_str),
                        "saved_crashes": int(float(parts[7])),
                        "execs_per_sec": float(parts[10]),
                        "total_execs": int(float(parts[11])),
                        "edges_found": int(float(parts[12])),
                    })
                except ValueError:
                    continue

    sparse = False
    if not rows and stats:
        sparse = True
        edges = int(stats.get("edges_found", 0) or 0)
        tot_edges = int(stats.get("total_edges", 0) or 0)
        cvg_pct = (100.0 * edges / tot_edges) if tot_edges > 0 else float(stats.get("bitmap_cvg", 0.0) or 0.0)
        rows.append({
            "relative_time_s": int(stats.get("run_time", 0) or 0),
            "cycles_done": int(stats.get("cycles_done", 0) or 0),
            "corpus_count": int(stats.get("corpus_count", 0) or 0),
            "bitmap_cvg_pct": round(cvg_pct, 4),
            "saved_crashes": int(stats.get("saved_crashes", 0) or 0),
            "execs_per_sec": float(stats.get("execs_per_sec", 0.0) or 0.0),
            "total_execs": int(stats.get("execs_done", 0) or 0),
            "edges_found": edges,
        })

    return {"rows": rows, "plot_data_sparse": sparse}


def compute_tte_first_crash(out_dir: str, start_time_epoch: Optional[int]) -> Optional[float]:
    """Compute seconds to first saved AFL++ crash (`None` if zero crashes saved)."""
    for rel in (os.path.join("default", "crashes"), "crashes"):
        cdir = os.path.join(out_dir, rel)
        if not os.path.isdir(cdir):
            continue
        mtimes: List[float] = []
        for fn in os.listdir(cdir):
            if fn.startswith(".") or fn == "README.txt":
                continue
            full = os.path.join(cdir, fn)
            if os.path.isfile(full):
                mtimes.append(os.path.getmtime(full))
        if mtimes:
            earliest = min(mtimes)
            if start_time_epoch and start_time_epoch > 0:
                return round(max(0.0, earliest - float(start_time_epoch)), 3)
            return 0.0
    return None


def summarize_crashes(out_dir: str) -> Dict[str, Any]:
    """Raw unique saved crashes, per-signal counts and earliest crash time (from `time:` in file names)."""
    cdir = find_crash_dir(out_dir)
    rows = list_crashes(cdir) if cdir else []
    by_sig: Dict[str, int] = {}
    for r in rows:
        name = SIGNAL_NUM_TO_NAME.get(r["sig"], f"SIG{r['sig']}") if r["sig"] is not None else "UNKNOWN"
        by_sig[name] = by_sig.get(name, 0) + 1
    times = [r["time_ms"] for r in rows if r["time_ms"] is not None]
    return {
        "unique_crashes": len(rows),
        "crashes_by_signal": by_sig,
        "first_crash_time_sec": round(min(times) / 1000.0, 3) if times else None,
    }


def load_crash_triage(out_dir: str, eval_dir: Optional[str]) -> Optional[Dict[str, Any]]:
    """Load crash_triage.json written by triage_crashes.py (embedded QEMU campaigns)."""
    cands = []
    if eval_dir:
        cands.append(os.path.join(eval_dir, "crash_triage.json"))
    cands.append(os.path.join(out_dir, "evaluation", "crash_triage.json"))
    for c in cands:
        if os.path.isfile(c):
            with open(c, "r", encoding="utf-8") as f:
                return json.load(f)
    return None


def summarize_ppo_actions(out_dir: str) -> Optional[Dict[str, Any]]:
    """Summarize PPO 1,280-decision operator monitoring JSONL if present."""
    for rel in (os.path.join("metrics", "ppo_action_monitoring.jsonl"), "ppo_action_monitoring.jsonl"):
        p = os.path.join(out_dir, rel)
        if not os.path.isfile(p):
            continue
        records = []
        with open(p, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.strip():
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        if not records:
            return None
        total_sampled = sum(int(r.get("sampled_decisions", 0)) for r in records)
        total_executed = sum(int(r.get("confirmed_executions", 0)) for r in records)
        entropies = [float(r["collection_entropy"]) for r in records if r.get("collection_entropy") is not None]
        return {
            "windows": len(records),
            "total_sampled_decisions": total_sampled,
            "total_confirmed_executions": total_executed,
            "mean_collection_entropy": round(sum(entropies) / len(entropies), 6) if entropies else None,
            "latest_action_dim": records[-1].get("action_dim"),
            "latest_state_schema_version": records[-1].get("state_schema_version"),
        }
    return None


def evaluate_campaign(
    out_dir: str,
    eval_dir: Optional[str] = None,
    target_override: str = "",
    binary_override: str = "",
    validated_bugs_path: Optional[str] = None,
    replay_lava: bool = True,
) -> Dict[str, Any]:
    """Evaluate a single campaign output directory and write JSON + timeline CSV."""
    abs_out = os.path.abspath(out_dir)
    manifest: Dict[str, Any] = {}
    manifest_path = os.path.join(abs_out, "manifest.json")
    if os.path.isfile(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)

    target = target_override or str(manifest.get("target", ""))
    binary = binary_override or str(manifest.get("binary", ""))
    mode = str(manifest.get("mode", "unknown"))

    stats_path = _find_afl_file(abs_out, "fuzzer_stats")
    stats = parse_fuzzer_stats(stats_path)
    plot_path = _find_afl_file(abs_out, "plot_data")
    plot_res = parse_plot_data(plot_path, stats)

    edges_found = int(stats.get("edges_found", 0) or 0)
    total_edges = int(stats.get("total_edges", 0) or 0)
    bitmap_cvg_pct: Optional[float] = (
        round(100.0 * edges_found / total_edges, 4)
        if total_edges > 0
        else float(stats.get("bitmap_cvg", 0.0) or 0.0)
    )
    arch = str(manifest.get("arch") or "native")
    emulation = str(manifest.get("emulation") or "native")
    coverage_scope = manifest.get("coverage_scope")
    if emulation == "qemu-user":
        # Under QEMU there is no compile-time edge total: total_edges is just the AFL map size
        # (65536), so a percentage would be meaningless. Report absolute edges only.
        bitmap_cvg_pct = None

    total_mutated_execs = int(stats.get("total_mutated_execs", 0) or 0)
    productive_mutated_execs = int(stats.get("productive_mutated_execs", 0) or 0)
    productive_ratio: Optional[float] = (
        round(productive_mutated_execs / total_mutated_execs, 6)
        if total_mutated_execs > 0
        else None
    )

    lava_summary: Optional[Dict[str, Any]] = None
    pre_harvest = os.path.join(abs_out, "lava_harvest_summary.json")
    if replay_lava and target in ("base64", "md5sum", "uniq", "who"):
        lava_summary = harvest_campaign(
            out_dir=abs_out,
            binary=binary or None,
            target_name=target,
            validated_bugs_path=validated_bugs_path,
        )
        with open(pre_harvest, "w", encoding="utf-8") as f:
            json.dump(lava_summary, f, indent=2)
    elif os.path.isfile(pre_harvest):
        with open(pre_harvest, "r", encoding="utf-8") as f:
            lava_summary = json.load(f)

    start_time_epoch = stats.get("start_time")
    tte_first_crash = compute_tte_first_crash(
        abs_out, int(start_time_epoch) if isinstance(start_time_epoch, (int, float)) else None
    )

    crash_info = summarize_crashes(abs_out)
    if crash_info["first_crash_time_sec"] is not None:
        # `time:` in the crash file name is ms since campaign start (more exact than file mtime)
        tte_first_crash = crash_info["first_crash_time_sec"]

    eval_dir_for_triage = os.path.abspath(eval_dir) if eval_dir else None
    triage = load_crash_triage(abs_out, eval_dir_for_triage) if emulation == "qemu-user" else None
    first_bug_time = lava_summary.get("tte_first_bug_sec") if lava_summary else None
    if triage is not None:
        ms = triage.get("first_reproduced_time_ms")
        if ms is None and triage.get("method") == "signal_only":
            ms = triage.get("first_crash_time_ms")
        first_bug_time = round(ms / 1000.0, 3) if ms is not None else first_bug_time

    summary: Dict[str, Any] = {
        "out_dir": abs_out,
        "campaign_name": os.path.basename(abs_out),
        "target": target or None,
        "mode": mode,
        "reward_mode": manifest.get("reward_mode"),
        "sanitizer": manifest.get("sanitizer"),
        "arch": arch,
        "emulation": emulation,
        "coverage_scope": coverage_scope,
        "state_schema_version": manifest.get("state_schema_version"),
        "max_size_bytes": manifest.get("max_size_bytes"),
        "dev_allow_host_bypasses": manifest.get("dev_allow_host_bypasses"),
        "duration_configured_sec": manifest.get("duration_sec"),
        "run_time_sec": int(stats.get("run_time", 0) or 0),
        "execs_done": int(stats.get("execs_done", 0) or 0),
        "execs_per_sec": float(stats.get("execs_per_sec", 0.0) or 0.0),
        "total_mutated_execs": total_mutated_execs,
        "productive_mutated_execs": productive_mutated_execs,
        "productive_execution_ratio": productive_ratio,
        "edges_found": edges_found,
        "total_edges": total_edges,
        "bitmap_coverage_pct": bitmap_cvg_pct,
        "corpus_count": int(stats.get("corpus_count", 0) or 0),
        "saved_crashes": int(stats.get("saved_crashes", 0) or 0),
        "unique_crashes": crash_info["unique_crashes"],
        "crashes_by_signal": crash_info["crashes_by_signal"],
        "distinct_bugs": triage.get("distinct_bugs") if triage else None,
        "triage_method": triage.get("method") if triage else None,
        "crashes_reproduced": triage.get("reproduced") if triage else None,
        "crashes_unreproduced": triage.get("unreproduced") if triage else None,
        "saved_hangs": int(stats.get("saved_hangs", 0) or 0),
        "tte_first_crash_sec": tte_first_crash,
        "unique_validated_bugs": (
            lava_summary["unique_validated_bugs_count"] if lava_summary else None
        ),
        "unique_non_crashing_bugs": (
            lava_summary["unique_non_crashing_bugs_count"] if lava_summary else None
        ),
        "tte_first_bug_sec": first_bug_time,
        "plot_data_sparse": plot_res["plot_data_sparse"],
        "plot_points": len(plot_res["rows"]),
        "ppo_action_monitoring": summarize_ppo_actions(abs_out),
    }

    target_eval_dir = os.path.abspath(eval_dir or os.path.join(abs_out, "evaluation"))
    os.makedirs(target_eval_dir, exist_ok=True)

    summary_path = os.path.join(target_eval_dir, "campaign_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    timeline_path = os.path.join(target_eval_dir, "coverage_timeline.csv")
    fieldnames = [
        "relative_time_s",
        "cycles_done",
        "corpus_count",
        "bitmap_cvg_pct",
        "saved_crashes",
        "execs_per_sec",
        "total_execs",
        "edges_found",
    ]
    with open(timeline_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in plot_res["rows"]:
            writer.writerow(row)

    summary["summary_json_path"] = summary_path
    summary["timeline_csv_path"] = timeline_path
    return summary


def aggregate_summaries(inputs: List[str], out_dir: str) -> str:
    """Aggregate multiple campaign directories or `campaign_summary.json` files into comparison CSV/JSON."""
    rows: List[Dict[str, Any]] = []
    for item in inputs:
        p = os.path.abspath(item)
        if os.path.isdir(p):
            cand = os.path.join(p, "evaluation", "campaign_summary.json")
            if os.path.isfile(cand):
                with open(cand, "r", encoding="utf-8") as f:
                    rows.append(json.load(f))
            else:
                rows.append(evaluate_campaign(p))
        elif os.path.isfile(p):
            with open(p, "r", encoding="utf-8") as f:
                rows.append(json.load(f))

    os.makedirs(out_dir, exist_ok=True)
    comp_json = os.path.join(out_dir, "comparison_summary.json")
    with open(comp_json, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)

    comp_csv = os.path.join(out_dir, "comparison_summary.csv")
    cols = [
        "campaign_name",
        "target",
        "mode",
        "reward_mode",
        "arch",
        "coverage_scope",
        "run_time_sec",
        "edges_found",
        "total_edges",
        "bitmap_coverage_pct",
        "execs_done",
        "execs_per_sec",
        "total_mutated_execs",
        "productive_mutated_execs",
        "productive_execution_ratio",
        "saved_crashes",
        "unique_crashes",
        "distinct_bugs",
        "unique_validated_bugs",
        "tte_first_crash_sec",
        "tte_first_bug_sec",
    ]
    with open(comp_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k) for k in cols})
    return comp_csv


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate AFL++ / Adaptive Fuzzer campaign outputs (ENV-4).")
    p.add_argument("--out-dir", default="", help="Single campaign output directory to evaluate")
    p.add_argument("--eval-dir", default="", help="Optional evaluation directory (default: <out-dir>/evaluation)")
    p.add_argument("--target", default="", help="Override target name")
    p.add_argument("--binary", default="", help="Override target binary for LAVA harvest")
    p.add_argument("--validated-bugs", default=None, help="Path to LAVA-M validated_bugs oracle")
    p.add_argument("--no-replay-lava", action="store_true", help="Skip replaying inputs during evaluation")
    p.add_argument("--aggregate", nargs="+", default=[], help="Aggregate multiple campaign dirs or campaign_summary.json files")
    p.add_argument("--agg-out-dir", default="", help="Output directory for --aggregate")
    args = p.parse_args()

    if args.out_dir:
        s = evaluate_campaign(
            out_dir=args.out_dir,
            eval_dir=args.eval_dir or None,
            target_override=args.target,
            binary_override=args.binary,
            validated_bugs_path=args.validated_bugs,
            replay_lava=not args.no_replay_lava,
        )
        cov = (
            f"{s['edges_found']}/{s['total_edges']} ({s['bitmap_coverage_pct']:.2f}%)"
            if s["bitmap_coverage_pct"] is not None
            else f"{s['edges_found']} edges ({s['arch']}, {s['coverage_scope']})"
        )
        bugs = s["unique_validated_bugs"] if s["unique_validated_bugs"] is not None else s["distinct_bugs"]
        print(
            f"[eval] {s['campaign_name']} mode={s['mode']} arch={s['arch']} edges={cov} "
            f"exec/s={s['execs_per_sec']:.1f} "
            f"mutated={s['total_mutated_execs']} prod={s['productive_mutated_execs']} "
            f"crashes={s['saved_crashes']} bugs={bugs} -> {s['summary_json_path']}"
        )

    if args.aggregate:
        out_agg = os.path.abspath(args.agg_out_dir or os.getcwd())
        comp_csv = aggregate_summaries(args.aggregate, out_agg)
        print(f"[eval] Aggregated {len(args.aggregate)} campaigns -> {comp_csv}")

    if not args.out_dir and not args.aggregate:
        p.error("Provide --out-dir and/or --aggregate")


if __name__ == "__main__":
    main()
