#!/usr/bin/env python3
"""
plot_embedded_report.py — Table + figures for the embedded (Modbus/UART, QEMU ARM/RISC-V)
campaigns: AFL++ (`stock_afl`) vs Adaptive.

Reads finished campaigns (each needs `evaluation/campaign_summary.json`; optional
`evaluation/coverage_timeline.csv` and `evaluation/crash_triage.json`) and writes:

  embedded_metrics_table.{md,csv,json}   Table IV style: per target/arch, AFL++ vs Adaptive
                                         + gain %, for: edges found, distinct bugs, raw unique
                                         crashes, time-to-exploit, throughput.
  fig3_embedded_edges_over_time.{png,svg} 2x2 grid (modbus-arm, modbus-riscv, uart-arm,
                                         uart-riscv): edges found vs time, one line per mode.
  fig_embedded_metrics.{png,svg}         Grouped bars: edges, bugs, TTE, throughput.
  table3_bug_triage.md                   Table III style: each distinct bug (signal, fault type,
                                         function, location) per campaign.

Notes
  * Coverage = ABSOLUTE edges found (all code incl. statically linked libc). Under QEMU there is
    no code total, so no percentage is reported.
  * Bugs = distinct bugs from GDB crash triage (signal + faulting target function). Raw unique
    crashes (AFL++ path-distinct) are shown next to them.
  * TTE = time of the first crash that reproduced in triage (falls back to first crash).
  * Gain % = (Adaptive - AFL++) / AFL++ * 100. For TTE a NEGATIVE gain means Adaptive was faster.

Usage:
  plot_embedded_report.py --root <root_dir> --out-dir <root_dir>/report
  plot_embedded_report.py --campaigns <dir> <dir> ... --out-dir <dir>
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MODE_LABEL = {"stock_afl": "AFL++", "adaptive": "Adaptive", "random": "Random"}
MODE_ORDER = ["stock_afl", "adaptive"]
MODE_COLOR = {"stock_afl": "#1f77b4", "adaptive": "#ff7f0e", "random": "#2ca02c"}
CONFIG_ORDER = [("modbus", "arm"), ("modbus", "riscv"), ("uart", "arm"), ("uart", "riscv"),
                ("cmux", "arm"), ("cmux", "riscv")]

# (key, column title, formatter)
METRICS: List[Tuple[str, str]] = [
    ("edges_found", "Edges found (all code)"),
    ("distinct_bugs", "Distinct bugs (GDB triage)"),
    ("unique_crashes", "Raw unique crashes"),
    ("tte_sec", "Time-to-exploit (s)"),
    ("execs_per_sec", "Throughput (exec/s)"),
]


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------

def _find_summary(path: str) -> Optional[str]:
    p = os.path.abspath(path)
    if os.path.isfile(p):
        return p
    for cand in (os.path.join(p, "evaluation", "campaign_summary.json"),
                 os.path.join(p, "campaign_summary.json")):
        if os.path.isfile(cand):
            return cand
    return None


def load_campaign(path: str) -> Optional[Dict[str, Any]]:
    sp = _find_summary(path)
    if not sp:
        return None
    with open(sp, "r", encoding="utf-8") as f:
        s = json.load(f)
    ev_dir = os.path.dirname(sp)

    timeline: List[Tuple[float, float]] = []
    tl = s.get("timeline_csv_path") or os.path.join(ev_dir, "coverage_timeline.csv")
    if not os.path.isfile(tl):
        tl = os.path.join(ev_dir, "coverage_timeline.csv")
    if os.path.isfile(tl):
        with open(tl, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                timeline.append((float(row["relative_time_s"]), float(row["edges_found"])))
    if not timeline:
        timeline = [(float(s.get("run_time_sec") or 0), float(s.get("edges_found") or 0))]
    timeline.sort()

    triage = None
    tp = os.path.join(ev_dir, "crash_triage.json")
    if os.path.isfile(tp):
        with open(tp, "r", encoding="utf-8") as f:
            triage = json.load(f)

    tte = s.get("tte_first_bug_sec")
    if tte is None:
        tte = s.get("tte_first_crash_sec")
    bugs = s.get("distinct_bugs")

    return {
        "name": s.get("campaign_name"),
        "target": s.get("target"),
        "arch": s.get("arch") or "native",
        "mode": s.get("mode"),
        "edges_found": s.get("edges_found"),
        "distinct_bugs": bugs,
        "triage_method": s.get("triage_method"),
        "unique_crashes": s.get("unique_crashes", s.get("saved_crashes")),
        "tte_sec": tte,
        "execs_per_sec": s.get("execs_per_sec"),
        "run_time_sec": s.get("run_time_sec"),
        "timeline": timeline,
        "triage": triage,
    }


def discover(root: str) -> List[str]:
    out = []
    for name in sorted(os.listdir(root)):
        d = os.path.join(root, name)
        if os.path.isdir(d) and _find_summary(d):
            out.append(d)
    return out


# ----------------------------------------------------------------------------
# Table
# ----------------------------------------------------------------------------

def gain_pct(base: Optional[float], new: Optional[float]) -> Optional[float]:
    if base is None or new is None:
        return None
    if base == 0:
        return None
    return (new - base) / base * 100.0


def _fmt(v: Optional[float], key: str) -> str:
    if v is None:
        return "—"
    if key in ("edges_found", "distinct_bugs", "unique_crashes"):
        return f"{int(round(v))}"
    if key == "tte_sec":
        return f"{v:.2f}"  # sub-second times are common
    return f"{v:.1f}"


def _fmt_gain(g: Optional[float]) -> str:
    return "—" if g is None else f"{g:+.1f}%"


def build_table(camps: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    idx: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for c in camps:
        idx[(c["target"], c["arch"], c["mode"])] = c
    rows = []
    configs = [cfg for cfg in CONFIG_ORDER if any((cfg[0], cfg[1], m) in idx for m in MODE_ORDER)]
    extra = sorted({(c["target"], c["arch"]) for c in camps} - set(CONFIG_ORDER))
    for target, arch in configs + extra:
        base = idx.get((target, arch, "stock_afl"))
        adap = idx.get((target, arch, "adaptive"))
        row: Dict[str, Any] = {"target": target, "arch": arch}
        for key, _ in METRICS:
            b = base.get(key) if base else None
            a = adap.get(key) if adap else None
            row[key] = {"afl": b, "adaptive": a, "gain_pct": gain_pct(b, a)}
        rows.append(row)
    return rows


def write_table(rows: List[Dict[str, Any]], camps: List[Dict[str, Any]], out_dir: str) -> Dict[str, str]:
    paths: Dict[str, str] = {}

    # mean gain row
    mean_gain: Dict[str, Optional[float]] = {}
    for key, _ in METRICS:
        gs = [r[key]["gain_pct"] for r in rows if r[key]["gain_pct"] is not None]
        mean_gain[key] = sum(gs) / len(gs) if gs else None

    # --- Markdown
    md = out_dir + "/embedded_metrics_table.md"
    with open(md, "w", encoding="utf-8") as f:
        f.write("# Embedded targets under QEMU: AFL++ vs Adaptive\n\n")
        f.write("Each cell: AFL++ / Adaptive / gain. Gain % = (Adaptive − AFL++) / AFL++; "
                "for time-to-exploit a negative gain means Adaptive was faster.\n\n")
        head = "| Target / Arch | " + " | ".join(t for _, t in METRICS) + " |\n"
        f.write(head)
        f.write("|---|" + "---|" * len(METRICS) + "\n")
        for r in rows:
            cells = []
            for key, _ in METRICS:
                m = r[key]
                cells.append(f"{_fmt(m['afl'], key)} / {_fmt(m['adaptive'], key)} / {_fmt_gain(m['gain_pct'])}")
            f.write(f"| {r['target']} / {r['arch']} | " + " | ".join(cells) + " |\n")
        f.write("| **Mean gain** | " + " | ".join(f"**{_fmt_gain(mean_gain[k])}**" for k, _ in METRICS) + " |\n\n")
        methods = sorted({c.get("triage_method") or "none" for c in camps})
        runtimes = sorted({int(c["run_time_sec"]) for c in camps if c.get("run_time_sec") is not None})
        f.write("Notes:\n\n")
        f.write("- **Edges**: absolute edges found, all code instrumented by QEMU incl. statically linked libc "
                "(no percentage: QEMU has no code total, `total_edges` is only the 65,536-slot AFL map).\n")
        f.write("- **Distinct bugs**: signal + faulting target function after replaying crashes under "
                f"qemu-user + GDB (triage method(s): {', '.join(methods)}). **Raw unique crashes** are AFL++'s "
                "path-distinct crashes and over-count bugs.\n")
        f.write("- **TTE**: time of the first crash that reproduced in triage (first crash if triage unavailable).\n")
        f.write("- **Throughput**: average exec/s under qemu-user emulation.\n")
        f.write(f"- Campaign length(s): {', '.join(str(r) + ' s' for r in runtimes)}; single run per cell.\n")
    paths["table_md"] = md

    # --- CSV / JSON (flat)
    flat = []
    for r in rows:
        d: Dict[str, Any] = {"target": r["target"], "arch": r["arch"]}
        for key, _ in METRICS:
            d[f"{key}_afl"] = r[key]["afl"]
            d[f"{key}_adaptive"] = r[key]["adaptive"]
            d[f"{key}_gain_pct"] = None if r[key]["gain_pct"] is None else round(r[key]["gain_pct"], 2)
        flat.append(d)
    csv_path = out_dir + "/embedded_metrics_table.csv"
    if flat:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(flat[0].keys()))
            w.writeheader()
            w.writerows(flat)
    paths["table_csv"] = csv_path
    json_path = out_dir + "/embedded_metrics_table.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"rows": flat, "mean_gain_pct": mean_gain}, f, indent=2)
    paths["table_json"] = json_path
    return paths


def write_triage_table(camps: List[Dict[str, Any]], out_dir: str) -> str:
    path = out_dir + "/table3_bug_triage.md"
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Distinct bugs found per campaign (GDB crash triage)\n\n")
        f.write("| Target / Arch | Mode | # | Fault type | Signal | Function | Location | Crashes | First seen (s) |\n")
        f.write("|---|---|---:|---|---|---|---|---:|---:|\n")
        any_rows = False
        order = {m: i for i, m in enumerate(MODE_ORDER)}
        for c in sorted(camps, key=lambda c: (c["target"], c["arch"], order.get(c["mode"], 9))):
            tr = c.get("triage")
            if not tr:
                continue
            for b in tr.get("bugs", []):
                any_rows = True
                seen = "—" if b.get("first_seen_ms") is None else f"{b['first_seen_ms'] / 1000.0:.1f}"
                f.write(f"| {c['target']} / {c['arch']} | {MODE_LABEL.get(c['mode'], c['mode'])} | {b['id']} | "
                        f"{b.get('fault_type') or '—'} | {b.get('signal')} | {b.get('function') or '—'} | "
                        f"{b.get('location') or '—'} | {b.get('count')} | {seen} |\n")
        if not any_rows:
            f.write("| — | — | — | no triaged bugs | — | — | — | — | — |\n")
        f.write("\nUnreproduced crashes (did not fault under qemu-user) are listed in each campaign's "
                "`evaluation/crash_triage.json`.\n")
    return path


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------

def _time_unit(max_s: float) -> Tuple[str, float]:
    if max_s >= 2 * 3600:
        return "Time (hours)", 3600.0
    if max_s >= 5 * 60:
        return "Time (minutes)", 60.0
    return "Time (seconds)", 1.0


def fig_edges_over_time(camps: List[Dict[str, Any]], out_dir: str,
                        ymin: float = 800.0, ystep: float = 100.0) -> List[str]:
    idx = {(c["target"], c["arch"], c["mode"]): c for c in camps}
    configs = [cfg for cfg in CONFIG_ORDER if any((cfg[0], cfg[1], m) in idx for m in MODE_ORDER)]
    if not configs:
        return []
    max_s = max((t for c in camps for t, _ in c["timeline"]), default=1.0)
    xlabel, div = _time_unit(max_s)
    nrows = max(2, (len(configs) + 1) // 2)
    fig, axes = plt.subplots(nrows, 2, figsize=(10, 3.5 * nrows))
    flat = list(axes.flat)
    for i, ax in enumerate(flat):
        if i >= len(configs):
            ax.axis("off")
            continue
        target, arch = configs[i]
        for mode in MODE_ORDER:
            c = idx.get((target, arch, mode))
            if not c:
                continue
            xs = [t / div for t, _ in c["timeline"]]
            ys = [e for _, e in c["timeline"]]
            if len(xs) == 1:
                ax.plot(xs, ys, "o", color=MODE_COLOR[mode], label=MODE_LABEL[mode])
            else:
                ax.plot(xs, ys, color=MODE_COLOR[mode], linewidth=1.8, label=MODE_LABEL[mode])
        ax.set_title(f"({'abcdefgh'[i]}) {target} — {arch}", fontsize=10)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Edges found (all code)")
        vals = [e for m in MODE_ORDER if (target, arch, m) in idx for _, e in idx[(target, arch, m)]["timeline"]]
        lo = ymin if not vals or min(vals) >= ymin else math.floor(min(vals) / ystep) * ystep
        hi = (math.ceil(max(vals) / ystep) + 1) * ystep if vals else lo + ystep
        ax.set_ylim(lo, hi)
        ax.set_yticks([lo + k * ystep for k in range(int(round((hi - lo) / ystep)) + 1)])
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc="lower right")
    fig.suptitle("Edge coverage over time (QEMU user-mode, all code incl. libc)")
    fig.tight_layout()
    paths = []
    for ext in ("png", "svg"):
        p = os.path.join(out_dir, f"fig3_embedded_edges_over_time.{ext}")
        fig.savefig(p, dpi=150)
        paths.append(p)
    plt.close(fig)
    return paths


def fig_metric_bars(rows: List[Dict[str, Any]], out_dir: str) -> List[str]:
    if not rows:
        return []
    labels = [f"{r['target']}\n{r['arch']}" for r in rows]
    panels = [
        ("edges_found", "Edges found (all code)"),
        ("distinct_bugs", "Distinct bugs (GDB triage)"),
        ("tte_sec", "Time-to-exploit (s, lower is better)"),
        ("execs_per_sec", "Throughput (exec/s)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    xs = list(range(len(rows)))
    w = 0.38
    for ax, (key, title) in zip(axes.flat, panels):
        for j, mode_key in enumerate(("afl", "adaptive")):
            vals = [(r[key][mode_key] if r[key][mode_key] is not None else 0) for r in rows]
            color = MODE_COLOR["stock_afl" if mode_key == "afl" else "adaptive"]
            bars = ax.bar([x + (j - 0.5) * w for x in xs], vals, w, color=color,
                          label=MODE_LABEL["stock_afl" if mode_key == "afl" else "adaptive"])
            for b, v in zip(bars, vals):
                ax.annotate(_fmt(v, key), (b.get_x() + b.get_width() / 2, b.get_height()),
                            ha="center", va="bottom", fontsize=7)
        if key == "distinct_bugs":
            # raw unique crashes as faint outline bars for context
            for j, mode_key in enumerate(("afl", "adaptive")):
                raw = [(r["unique_crashes"][mode_key] or 0) for r in rows]
                ax.bar([x + (j - 0.5) * w for x in xs], raw, w, fill=False,
                       edgecolor=MODE_COLOR["stock_afl" if mode_key == "afl" else "adaptive"],
                       linestyle="--", linewidth=1, label="_nolegend_")
            ax.set_title(title + "\n(dashed outline = raw unique crashes)", fontsize=9)
        else:
            ax.set_title(title, fontsize=9)
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, fontsize=8)
        ax.grid(True, axis="y", alpha=0.3)
        ax.set_ylim(bottom=0)
    axes.flat[0].legend(fontsize=8)
    fig.suptitle("Embedded targets under QEMU: AFL++ vs Adaptive")
    fig.tight_layout()
    paths = []
    for ext in ("png", "svg"):
        p = os.path.join(out_dir, f"fig_embedded_metrics.{ext}")
        fig.savefig(p, dpi=150)
        paths.append(p)
    plt.close(fig)
    return paths


# ----------------------------------------------------------------------------

def generate(campaign_dirs: List[str], out_dir: str,
             ymin: float = 800.0, ystep: float = 100.0) -> Dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    camps = [c for c in (load_campaign(d) for d in campaign_dirs) if c]
    camps = [c for c in camps if c["mode"] in MODE_LABEL]
    if not camps:
        raise SystemExit("No evaluated campaigns found.")
    rows = build_table(camps)
    out: Dict[str, Any] = {}
    out.update(write_table(rows, camps, out_dir))
    out["table3_md"] = write_triage_table(camps, out_dir)
    out["fig3"] = fig_edges_over_time(camps, out_dir, ymin, ystep)
    out["metrics_fig"] = fig_metric_bars(rows, out_dir)
    out["campaigns"] = len(camps)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Embedded (QEMU) AFL++ vs Adaptive comparison table and figures.")
    ap.add_argument("--root", default="", help="Directory containing one sub-directory per campaign")
    ap.add_argument("--campaigns", nargs="*", default=[], help="Explicit campaign directories")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--fig3-ymin", type=float, default=800.0, help="Figure 3 y-axis start (default 800)")
    ap.add_argument("--fig3-ystep", type=float, default=100.0, help="Figure 3 y-axis tick interval (default 100)")
    args = ap.parse_args()
    dirs = list(args.campaigns)
    if args.root:
        dirs += discover(os.path.abspath(args.root))
    for k, v in generate(dirs, args.out_dir, args.fig3_ymin, args.fig3_ystep).items():
        print(f"[embedded_report] {k}: {v}")


if __name__ == "__main__":
    main()
