"""TDSC version of plot_usenix_adversarial.py (axis limits follow the data).

Dual-axis line plot: caught rate (quarantine+escalate) and mean
epistemic uncertainty vs. adversarial perturbation budget epsilon, from
results/ransmap_adversarial_robustness.csv. Makes the collapse visible,
and specifically that uncertainty does NOT compensate (it decreases,
not spikes, as the attack strengthens) -- the finding that the
uncertainty gate offers no real protection here."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

CSV_PATH = Path(__file__).resolve().parents[2] / "results" / "ransmap_adversarial_robustness.csv"
OUT_PATH = Path(__file__).resolve().parents[2] / "paper_tdsc" / "figures" / "adversarial_robustness.pdf"


def main():
    rows = []
    with open(CSV_PATH) as f:
        for row in csv.DictReader(f):
            rows.append({k: float(v) if v not in ("", "nan") else float("nan") for k, v in row.items()})

    eps = [r["epsilon"] for r in rows]
    caught = [r["adv_caught_rate"] * 100 for r in rows]
    unc = [r["mean_uncertainty_adv"] for r in rows]

    fig, ax1 = plt.subplots(figsize=(3.3, 2.7))
    color1 = "#e63946"
    ax1.plot(eps, caught, marker="o", color=color1, linewidth=1.8, label="Caught rate")
    ax1.set_xlabel(r"Perturbation budget $\epsilon$ ($L_\infty$, std-dev units)", fontsize=7.6)
    ax1.set_ylabel("Caught rate (%)\n(quarantine+escalate)", fontsize=7.6, color=color1)
    ax1.tick_params(axis="y", labelcolor=color1, labelsize=7.5)
    ax1.tick_params(axis="x", labelsize=7.5)
    ax1.set_ylim(-3, 1.15 * max(caught))

    ax2 = ax1.twinx()
    color2 = "#457b9d"
    ax2.plot(eps, unc, marker="s", color=color2, linewidth=1.8, linestyle="--", label="Mean uncertainty")
    ax2.set_ylabel("Mean epistemic\nuncertainty", fontsize=7.6, color=color2)
    ax2.tick_params(axis="y", labelcolor=color2, labelsize=7.5)
    ax2.set_ylim(0, 1.15 * max(unc))

    fig.tight_layout()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH)
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
