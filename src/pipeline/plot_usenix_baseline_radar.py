"""Radar/spider chart: all eight methods (five baselines, the purpose-built
learned-monotonic method from sec:learned-escalate, and our policy at
both operating points) across four axes -- weighted cost, miss rate,
over-contain rate, escalate rate -- from the fair 3-way framing
(results/ransmap_baselines_fair3way.csv). Complements Figure 2 (which
shows cost alone, binary vs. fair framing): this shows the full shape
of each method's error profile, not just the single scalar it reduces
to. Each axis is min-max normalised across all methods so the shapes
are comparable; raw values are already reported in prose and Figure 2,
this figure is for the shape of the trade-off, not for reading off exact
numbers."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CSV_PATH = Path(__file__).resolve().parents[2] / "results" / "ransmap_baselines_fair3way.csv"
OUT_PATH = Path(__file__).resolve().parents[2] / "paper_usenix" / "figures" / "baseline_radar.pdf"

AXES = [
    ("weighted_cost", "Cost"),
    ("miss_rate", "Miss rate"),
    ("over_contain_rate", "Over-contain rate"),
    ("escalate_rate", "Escalate rate"),
]

METHOD_STYLE = [
    ("logistic_regression_3way", "Logistic Regression", "#457b9d", "-"),
    ("decision_tree_depth3_3way", "Decision Tree", "#1d3557", ":"),
    ("random_forest_3way", "Random Forest", "#6a994e", "-"),
    ("gradient_boosting_3way", "Gradient Boosting", "#a7c957", "-"),
    ("mlp_3way", "MLP", "#bc4749", "-."),
    ("learned_monotonic_escalate_3way", "Learned Monotonic", "#6b3fa0", "-"),
    ("our_fused_policy_default_3term", "Our Policy (default)", "#e63946", "--"),
    ("our_fused_policy_tuned_3term", "Our Policy (tuned)", "#f4a261", "--"),
]


def main():
    rows = {}
    with open(CSV_PATH) as f:
        for row in csv.DictReader(f):
            rows[row["method"]] = {k: float(row[k]) for k, _ in AXES}

    # Min-max normalise each axis across the 7 methods, so all axes share
    # a common [0, 1] scale for shape comparison.
    normed = {m: {} for m in rows}
    for key, _ in AXES:
        vals = [rows[m][key] for m in rows]
        lo, hi = min(vals), max(vals)
        span = hi - lo if hi > lo else 1.0
        for m in rows:
            normed[m][key] = (rows[m][key] - lo) / span

    n = len(AXES)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(3.4, 3.4), subplot_kw=dict(polar=True))
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)

    for method, label, color, style in METHOD_STYLE:
        vals = [normed[method][key] for key, _ in AXES]
        vals += vals[:1]
        ax.plot(angles, vals, color=color, linewidth=1.5, linestyle=style, label=label)
        ax.fill(angles, vals, color=color, alpha=0.04)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([label for _, label in AXES], fontsize=7.6)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.25", "0.5", "0.75", "1.0"], fontsize=5.8)
    ax.set_ylim(0, 1.0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), fontsize=6.0,
              frameon=False, ncol=2)
    fig.tight_layout()

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH)
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
