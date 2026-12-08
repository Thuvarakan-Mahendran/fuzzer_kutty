#!/usr/bin/env python3
"""
plot_lava_coverage.py — Paper Figure 3 / Figure 4 style coverage-over-time plots.

Reads finished campaigns (each needs `evaluation/campaign_summary.json` and
`evaluation/coverage_timeline.csv`, produced by `evaluate_campaign.py`) and writes:

  fig3_lava_coverage.{png,svg}  2x2 grid, one panel per LAVA-M target
                                (base64, md5sum, uniq, who): edge coverage (%)
                                vs. time, one line per mode (stock_afl/random/adaptive).
  fig4_overlay_coverage.{png,svg}
                                Single overlay chart: mean coverage (%) across the
                                targets present, one line per mode.

Coverage % = edges_found / total_edges * 100 (falls back to AFL++'s bitmap_cvg_pct
when total_edges is unknown). The time axis auto-selects seconds / minutes / hours.

Usage:
  python3 plot_lava_coverage.py \
      --campaigns out/base64_stock out/base64_adaptive out/md5sum_stock ... \
      --out-dir figures/lava
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import OrderedDict
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

LAVA_TARGETS = ["base64", "md5sum", "uniq", "who"]
_PALETTE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]

Series = List[Tuple[float, float]]  # (seconds, coverage %)


def _load(path_or_dir: str) -> Tuple[Dict[str, Any], Series]:
    p = os.path.abspath(path_or_dir)
    if os.path.isdir(p):
        cand = os.path.join(p, "evaluation", "campaign_summary.json")
        p = cand if os.path.isfile(cand) else os.path.join(p, "campaign_summary.json")
    with open(p, "r", encoding="utf-8") as f:
        summary = json.load(f)

    timeline_path = summary.get("timeline_csv_path") or os.path.join(
        os.path.dirname(p), "coverage_timeline.csv"
    )
    total_edges = float(summary.get("total_edges") or 0)
    pts: Series = []
    if os.path.isfile(timeline_path):
        with open(timeline_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                t = float(row["relative_time_s"])
                if total_edges > 0:
                    cov = 100.0 * float(row["edges_found"]) / total_edges
                else:
                    cov = float(row["bitmap_cvg_pct"])
                pts.append((t, cov))
    if not pts:
        pts = [(float(summary.get("run_time_sec") or 0), float(summary.get("bitmap_coverage_pct") or 0.0))]
    pts.sort()
    return summary, pts


def _mode_label(s: Dict[str, Any]) -> str:
    mode = s.get("mode") or "unknown"
    rm = s.get("reward_mode")
    return f"{mode} ({rm})" if rm and mode == "adaptive" else str(mode)


def _time_unit(max_s: float) -> Tuple[str, float]:
    if max_s >= 2 * 3600:
        return "Time (hours)", 3600.0
    if max_s >= 5 * 60:
        return "Time (minutes)", 60.0
    return "Time (seconds)", 1.0


def _value_at(pts: Series, t: float) -> float:
    """Step-function (last observed value) coverage at time t; 0 before first sample."""
    val = 0.0
    for x, y in pts:
        if x <= t:
            val = y
        else:
            break
    return val


def _draw(ax, series: Dict[str, Series], colors: Dict[str, str], unit_div: float) -> None:
    for label, pts in series.items():
        xs = [x / unit_div for x, _ in pts]
        ys = [y for _, y in pts]
        if len(pts) == 1:
            ax.plot(xs, ys, "o", color=colors[label], label=label)
        else:
            ax.plot(xs, ys, color=colors[label], linewidth=1.6, marker="o", markersize=2.5, label=label)
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.3)


def generate_lava_figures(campaign_paths: List[str], out_dir: str) -> Dict[str, str]:
    os.makedirs(out_dir, exist_ok=True)

    # data[target][label] = series
    data: Dict[str, Dict[str, Series]] = {}
    for path in campaign_paths:
        summary, pts = _load(path)
        target = str(summary.get("target") or "unknown")
        label = _mode_label(summary)
        bucket = data.setdefault(target, OrderedDict())
        if label in bucket:  # same target+mode twice: keep both, disambiguate
            label = f"{label} [{summary.get('campaign_name')}]"
        bucket[label] = pts

    if not data:
        raise SystemExit("No campaigns loaded.")

    labels = sorted({lbl for b in data.values() for lbl in b})
    colors = {lbl: _PALETTE[i % len(_PALETTE)] for i, lbl in enumerate(labels)}
    max_s = max((x for b in data.values() for pts in b.values() for x, _ in pts), default=1.0)
    xlabel, div = _time_unit(max_s)

    # ---- Figure 3: 2x2 per-target panels -------------------------------------
    targets = [t for t in LAVA_TARGETS if t in data] + [t for t in data if t not in LAVA_TARGETS]
    panel_letters = "abcdefgh"
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    flat = list(axes.flat)
    for i, ax in enumerate(flat):
        if i >= len(targets):
            ax.axis("off")
            continue
        t = targets[i]
        _draw(ax, data[t], colors, div)
        ax.set_title(f"({panel_letters[i]}) {t}", fontsize=10)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Edge Coverage (%)")
        ax.legend(fontsize=7, loc="best")
    if len(targets) > 4:
        print(f"[plot_lava] WARNING: {len(targets)} targets found; only the first 4 are drawn in Figure 3.")
    fig.suptitle("Edge coverage over time on LAVA-M targets")
    fig.tight_layout()
    out = {}
    for ext in ("png", "svg"):
        p = os.path.join(out_dir, f"fig3_lava_coverage.{ext}")
        fig.savefig(p, dpi=150)
        out[f"fig3_{ext}"] = p
    plt.close(fig)

    # ---- Figure 4: mean coverage across targets, one line per mode -----------
    overlay: Dict[str, Series] = {}
    for lbl in labels:
        per_target = [b[lbl] for b in data.values() if lbl in b]
        grid = sorted({x for pts in per_target for x, _ in pts})
        overlay[lbl] = [(t, sum(_value_at(pts, t) for pts in per_target) / len(per_target)) for t in grid]

    fig, ax = plt.subplots(1, 1, figsize=(7, 4.5))
    _draw(ax, overlay, colors, div)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Code Coverage (%)")
    ax.set_title(f"Overlay code coverage on LAVA-M (mean of {len(data)} target(s))")
    ax.legend(title="Fuzzer", fontsize=8)
    fig.tight_layout()
    for ext in ("png", "svg"):
        p = os.path.join(out_dir, f"fig4_overlay_coverage.{ext}")
        fig.savefig(p, dpi=150)
        out[f"fig4_{ext}"] = p
    plt.close(fig)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Figure 3/4 style LAVA-M coverage-over-time plots.")
    ap.add_argument("--campaigns", nargs="+", required=True,
                    help="Campaign dirs (or campaign_summary.json files); target/mode are read from each summary")
    ap.add_argument("--out-dir", required=True, help="Output directory for the figures")
    args = ap.parse_args()
    for k, v in generate_lava_figures(args.campaigns, args.out_dir).items():
        print(f"[plot_lava] {k}: {v}")


if __name__ == "__main__":
    main()
