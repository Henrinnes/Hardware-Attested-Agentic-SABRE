"""Stacked bar chart: cost decomposition (untuned default vs. TPE-tuned
thresholds), by weighted component (C_FN*miss, C_FP*over-contain,
C_ESC*escalate, C_MON*monitor), mean over 10 seeds, from
results/tpe_tuning_components.csv and results/tpe_tuning.csv."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COMPONENTS_CSV = Path(__file__).resolve().parents[2] / "results" / "tpe_tuning_components.csv"
SUMMARY_CSV = Path(__file__).resolve().parents[2] / "results" / "tpe_tuning.csv"
OUT_PATH = Path(__file__).resolve().parents[2] / "paper" / "figures" / "tpe_comparison.pdf"

C_FN, C_FP, C_ESC, C_MON = 10.0, 3.0, 1.0, 0.3
WEIGHTS = {"miss_rate": C_FN, "over_contain_rate": C_FP, "escalate_rate": C_ESC, "monitor_rate": C_MON}
COMPONENTS = [
    ("miss_rate", "Missed ransomware", "#e63946"),
    ("over_contain_rate", "Over-contained benign", "#f4a261"),
    ("escalate_rate", "Escalation", "#e9c46a"),
    ("monitor_rate", "Monitoring", "#a8dadc"),
]
LABELS = {"untuned_default": "Untuned\ndefault", "tpe_tuned": "TPE-tuned"}


def main():
    component_rows = {}
    with open(COMPONENTS_CSV) as f:
        for row in csv.DictReader(f):
            component_rows.setdefault(row["condition"], {})[row["component"]] = float(row["mean"])

    summary_rows = {}
    with open(SUMMARY_CSV) as f:
        for row in csv.DictReader(f):
            summary_rows[row["condition"]] = row

    conditions = ["untuned_default", "tpe_tuned"]
    fig, ax = plt.subplots(figsize=(3.3, 2.6))

    x = range(len(conditions))
    bottoms = [0.0] * len(conditions)
    for key, label, color in COMPONENTS:
        values = [WEIGHTS[key] * component_rows[c][key] for c in conditions]
        ax.bar(x, values, bottom=bottoms, color=color, label=label, width=0.55, edgecolor="white")
        bottoms = [b + v for b, v in zip(bottoms, values)]

    for i, c in enumerate(conditions):
        ax.text(i, bottoms[i] + 0.008, f"{float(summary_rows[c]['cost_mean']):.3f}",
                ha="center", va="bottom", fontsize=8, fontweight="bold")

    ax.set_xticks(list(x))
    ax.set_xticklabels([LABELS[c] for c in conditions], fontsize=8.5)
    ax.set_ylabel("Weighted cost (mean, 10 seeds)", fontsize=7.8)
    ax.tick_params(axis="y", labelsize=7.5)
    ax.legend(loc="upper right", fontsize=6, frameon=False)
    ax.set_ylim(0, 0.33)
    fig.tight_layout()

    OUT_PATH.parent.mkdir(exist_ok=True)
    fig.savefig(OUT_PATH)
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
