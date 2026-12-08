#!/usr/bin/env python3
"""
plot_metrics.py – Plot Figure 5-style epoch-level PPO training dynamics (PPO-8 Step 7).

Plots `policy_loss` (explicitly noting `policy_loss = -L^CLIP`), `value_loss`,
and `entropy` separately against `global_epoch` from `ppo_epoch_metrics.csv`.
Uses matplotlib if available, or writes a clean vector SVG directly using the
Python standard library when matplotlib is absent.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
from typing import Dict, List


def load_epoch_csv(csv_path: str) -> Dict[str, List[float]]:
    """Read and validate epoch-level PPO telemetry from ppo_epoch_metrics.csv."""
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"Epoch CSV file not found: {csv_path}")

    cols: Dict[str, List[float]] = {
        "global_epoch": [],
        "policy_loss": [],
        "value_loss": [],
        "total_loss": [],
        "entropy": [],
        "approx_kl": [],
    }

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            for k in cols:
                val = float(row[k])
                if not math.isfinite(val):
                    raise ValueError(f"Non-finite value in column '{k}': {row[k]}")
                cols[k].append(val)

    if not cols["global_epoch"]:
        raise ValueError(f"No epoch records found in {csv_path}")
    return cols


def _render_svg_panel(
    xs: List[float],
    ys: List[float],
    title: str,
    y_offset: int,
    width: int = 760,
    height: int = 200,
    stroke: str = "#1f77b4",
) -> str:
    pad_l, pad_r, pad_t, pad_b = 70, 30, 35, 35
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b

    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    if xmax == xmin:
        xmax = xmin + 1.0
    if ymax == ymin:
        ymax = ymin + 1e-4

    pts = []
    for x, y in zip(xs, ys):
        px = pad_l + ((x - xmin) / (xmax - xmin)) * pw
        py = y_offset + pad_t + ph - ((y - ymin) / (ymax - ymin)) * ph
        pts.append(f"{px:.2f},{py:.2f}")

    poly = " ".join(pts)
    top = y_offset + pad_t
    bot = y_offset + pad_t + ph
    return (
        f'<g>'
        f'<text x="{pad_l}" y="{y_offset + 22}" font-family="sans-serif" font-size="13" font-weight="bold">{title}</text>'
        f'<rect x="{pad_l}" y="{top}" width="{pw}" height="{ph}" fill="#fafafa" stroke="#cccccc"/>'
        f'<polyline fill="none" stroke="{stroke}" stroke-width="1.8" points="{poly}"/>'
        f'<text x="8" y="{top + 10}" font-family="monospace" font-size="10">{ymax:.4f}</text>'
        f'<text x="8" y="{bot}" font-family="monospace" font-size="10">{ymin:.4f}</text>'
        f'<text x="{pad_l}" y="{bot + 18}" font-family="monospace" font-size="10">epoch {int(xmin)}</text>'
        f'<text x="{pad_l + pw - 65}" y="{bot + 18}" font-family="monospace" font-size="10">epoch {int(xmax)}</text>'
        f'</g>'
    )


def generate_training_dynamics_plot(csv_path: str, output_path: str) -> str:
    """Plot separate Policy Loss (-L^CLIP), Value Loss, and Entropy curves vs global_epoch."""
    data = load_epoch_csv(csv_path)
    xs = data["global_epoch"]
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore

        # Only the policy loss graph is plotted for now; the critic value loss
        # and entropy panels are commented out below.
        fig, ax = plt.subplots(1, 1, figsize=(9, 4))
        ax.plot(xs, data["policy_loss"], color="#1f77b4", linewidth=1.5)
        ax.set_ylabel("Policy Loss (-L^CLIP)")
        ax.set_xlabel("Global Completed PPO Epoch")
        ax.set_title(
            "PPO Clipped Surrogate Policy Loss vs. Global Epoch (Note: Minimized -L^CLIP)"
        )
        ax.grid(True, alpha=0.3)

        # axes[1].plot(xs, data["value_loss"], color="#d62728", linewidth=1.5)
        # axes[1].set_ylabel("Critic MSE Loss")
        # axes[1].set_title("Critic Value Loss vs. Global Epoch")
        # axes[1].grid(True, alpha=0.3)
        #
        # axes[2].plot(xs, data["entropy"], color="#2ca02c", linewidth=1.5)
        # axes[2].set_ylabel("Policy Entropy (nats)")
        # axes[2].set_xlabel("Global Completed PPO Epoch")
        # axes[2].set_title("Categorical Policy Entropy vs. Global Epoch")
        # axes[2].grid(True, alpha=0.3)

        fig.tight_layout()
        fig.savefig(output_path, dpi=150)
        plt.close(fig)
        return output_path
    except ImportError:
        svg_path = output_path if output_path.endswith(".svg") else f"{os.path.splitext(output_path)[0]}.svg"
        panels = [
            _render_svg_panel(
                xs,
                data["policy_loss"],
                "1. Clipped Policy Loss vs. Global Epoch (Sign convention: policy_loss = -L^CLIP, minimized)",
                0,
                stroke="#1f77b4",
            ),
            # Critic value loss and entropy panels disabled for now:
            # _render_svg_panel(
            # xs,
            # data["value_loss"],
            # "2. Critic Value MSE Loss vs. Global Epoch",
            # 210,
            # stroke="#d62728",
            # ),
            # _render_svg_panel(
            # xs,
            # data["entropy"],
            # "3. Policy Categorical Entropy (nats) vs. Global Epoch",
            # 420,
            # stroke="#2ca02c",
            # ),
        ]
        svg_doc = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="760" height="200" viewBox="0 0 760 200">'
            '<rect width="100%" height="100%" fill="#ffffff"/>'
            + "".join(panels)
            + "</svg>\n"
        )
        with open(svg_path, "w", encoding="utf-8") as f:
            f.write(svg_doc)
        return svg_path


def main() -> None:
    p = argparse.ArgumentParser(description="Plot PPO Figure 5-style epoch training dynamics")
    p.add_argument("--epoch-csv", required=True, help="Path to ppo_epoch_metrics.csv")
    p.add_argument("--output", required=True, help="Output image path (.png or .svg)")
    args = p.parse_args()

    written = generate_training_dynamics_plot(args.epoch_csv, args.output)
    print(f"[plot_metrics] Saved training dynamics graph -> {written}")


if __name__ == "__main__":
    main()
