"""Grouped bar chart: weighted cost per method under the binary
contain/allow framing vs. the fair, escalate-crediting 3-way framing,
from results/ransmap_baselines.csv and results/ransmap_baselines_fair3way.csv.
Makes the Baselines subsection's findings visible rather than only stated
in prose -- both that the escalate-crediting gap narrows but does not
reverse, and that the two stronger ensembles (random forest, gradient
boosting) underperform the other four learned methods, not just our
policy. The sixth learned method (Learned Monotonic) is the purpose-built
fix tested in sec:learned-escalate, not another off-the-shelf baseline."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_CSV = Path(__file__).resolve().parents[2] / "results" / "ransmap_baselines.csv"
FAIR_CSV = Path(__file__).resolve().parents[2] / "results" / "ransmap_baselines_fair3way.csv"
OUT_PATH = Path(__file__).resolve().parents[2] / "paper_usenix" / "figures" / "baseline_costs.pdf"

METHODS = [
    ("logistic_regression", "logistic_regression_3way", "Logistic\nRegression", "#457b9d"),
    ("decision_tree_depth3", "decision_tree_depth3_3way", "Decision\nTree", "#1d3557"),
    ("random_forest", "random_forest_3way", "Random\nForest", "#6a994e"),
    ("gradient_boosting", "gradient_boosting_3way", "Gradient\nBoosting", "#a7c957"),
    ("mlp", "mlp_3way", "MLP", "#bc4749"),
    ("learned_monotonic_escalate", "learned_monotonic_escalate_3way", "Learned\nMonotonic", "#6b3fa0"),
    ("our_fused_policy_default", "our_fused_policy_default_3term", "Our Policy\n(default)", "#e63946"),
    ("our_fused_policy_tuned", "our_fused_policy_tuned_3term", "Our Policy\n(tuned)", "#f4a261"),
]


def main():
    binary_cost = {}
    with open(BASE_CSV) as f:
        for row in csv.DictReader(f):
            binary_cost[row["method"]] = float(row["weighted_cost"])

    fair_cost = {}
    with open(FAIR_CSV) as f:
        for row in csv.DictReader(f):
            fair_cost[row["method"]] = float(row["weighted_cost"])

    fig, ax = plt.subplots(figsize=(7.0, 2.9))
    x = range(len(METHODS))
    width = 0.34

    binary_vals = [binary_cost[b] for b, _, _, _ in METHODS]
    fair_vals = [fair_cost[f] for _, f, _, _ in METHODS]
    colors = [c for _, _, _, c in METHODS]

    ax.bar([i - width / 2 for i in x], binary_vals, width=width, color=colors,
           edgecolor="white", label="Binary (contain/allow)")
    ax.bar([i + width / 2 for i in x], fair_vals, width=width, color=colors,
           edgecolor="white", alpha=0.55, hatch="///", label="Fair 3-way (escalate-credited)")

    for i, v in enumerate(binary_vals):
        ax.text(i - width / 2, v + 0.24, f"{v:.2f}", ha="center", va="bottom", fontsize=6.5)
    for i, v in enumerate(fair_vals):
        ax.text(i + width / 2, v + 0.05, f"{v:.2f}", ha="center", va="bottom", fontsize=6.5)

    ax.set_xticks(list(x))
    ax.set_xticklabels([label for _, _, label, _ in METHODS], fontsize=7.6)
    ax.set_ylabel("Weighted cost (test split)", fontsize=8.5)
    ax.tick_params(axis="y", labelsize=8.0)
    ax.set_ylim(0, 4.1)
    ax.legend(loc="upper left", fontsize=6.5, frameon=False)
    fig.tight_layout()

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH)
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
