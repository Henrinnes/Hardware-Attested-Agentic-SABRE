"""Radar/spider chart comparing the four policy variants from
experiment_ablation_comparison.py across four safety/usability axes,
all oriented so that larger (further from centre) is better."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_CSV = Path(__file__).resolve().parents[2] / "results" / "ablation_comparison.csv"
OUT_PATH = Path(__file__).resolve().parents[2] / "paper" / "figures" / "ablation_radar.pdf"

AXES = [
    ("unsafe_allow_rate", "Safety on\ncompromised platform", True),   # invert: 1 - rate
    ("missed_ransomware_rate", "Ransomware\ndetection", True),         # invert: 1 - rate
    ("key_release_denial_accuracy", "Key-release\ndenial accuracy", False),
    ("trusted_benign_allow_rate", "Usability on\ntrusted platform", False),
]

LABELS = {
    "risk_only": "Risk-only",
    "risk_uncertainty": "Risk+Uncertainty\n(no attestation)",
    "attestation_only": "Attestation-only",
    "full_fused": "Full fused (ours)",
}
COLORS = {
    "risk_only": "#e76f51",
    "risk_uncertainty": "#e9c46a",
    "attestation_only": "#2a9d8f",
    "full_fused": "#264653",
}
STYLES = {
    "risk_only": dict(linestyle="-", marker="o", markersize=6, linewidth=2.2),
    "risk_uncertainty": dict(linestyle="--", marker="s", markersize=6, linewidth=2.2),
    "attestation_only": dict(linestyle=":", marker="^", markersize=7, linewidth=2.6),
    "full_fused": dict(linestyle="-", marker="D", markersize=5, linewidth=1.6),
}


def main():
    rows = {}
    with open(RESULTS_CSV) as f:
        for row in csv.DictReader(f):
            rows[row["variant"]] = row

    n = len(AXES)
    angles = [i / n * 2 * math.pi for i in range(n)]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(3.6, 3.6), subplot_kw=dict(polar=True))
    ax.set_theta_offset(math.pi / 2)
    ax.set_theta_direction(-1)

    axis_labels = [label for _, label, _ in AXES]
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(axis_labels, fontsize=7)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], fontsize=6)

    # Plot full_fused first (filled, behind) so the other three variants'
    # markers/linestyles remain visible on top rather than hidden underneath.
    for variant in ["full_fused", "risk_only", "risk_uncertainty", "attestation_only"]:
        row = rows[variant]
        values = []
        for key, _, invert in AXES:
            v = float(row[key])
            values.append(1 - v if invert else v)
        values += values[:1]
        style = STYLES[variant]
        ax.plot(angles, values, color=COLORS[variant], label=LABELS[variant], **style)
        if variant == "full_fused":
            ax.fill(angles, values, color=COLORS[variant], alpha=0.12)

    ax.legend(loc="upper right", bbox_to_anchor=(1.5, 1.15), fontsize=6.5, frameon=False)
    fig.tight_layout()

    OUT_PATH.parent.mkdir(exist_ok=True)
    fig.savefig(OUT_PATH, bbox_inches="tight")
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
