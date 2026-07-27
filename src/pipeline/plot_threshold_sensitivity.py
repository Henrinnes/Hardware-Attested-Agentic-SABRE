"""Plots the threshold-sensitivity sweep (results/threshold_sensitivity.csv)
as quarantine/escalate/monitor rate vs. the uncertainty_high threshold."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_CSV = Path(__file__).resolve().parents[2] / "results" / "threshold_sensitivity.csv"
OUT_PATH = Path(__file__).resolve().parents[2] / "paper" / "figures" / "threshold_sensitivity.pdf"

COLORS = {"quarantine": "#f4a261", "escalate": "#e76f51", "monitor": "#e9c46a"}


def main():
    series = defaultdict(list)
    xs = defaultdict(list)
    with open(RESULTS_CSV) as f:
        for row in csv.DictReader(f):
            action = row["action"]
            xs[action].append(float(row["uncertainty_high"]))
            series[action].append(float(row["rate"]) * 100)

    fig, ax = plt.subplots(figsize=(3.3, 2.6))
    for action in ["quarantine", "escalate", "monitor"]:
        if action in series:
            ax.plot(xs[action], series[action], marker="o", markersize=3,
                     color=COLORS[action], label=action)

    ax.set_xlabel(r"Uncertainty threshold $\kappa$")
    ax.set_ylabel("Action rate (%)")
    ax.legend(loc="center left", fontsize=7, frameon=False)
    ax.set_ylim(0, 100)
    fig.tight_layout()

    OUT_PATH.parent.mkdir(exist_ok=True)
    fig.savefig(OUT_PATH)
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
