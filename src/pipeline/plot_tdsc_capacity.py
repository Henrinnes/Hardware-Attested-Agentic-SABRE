"""Capacity curves for the TDSC paper: miss rate and escalation precision versus
analyst capacity c (contain the top 5% of test windows, escalate the next c),
mean +/- std over seeds, from results/ransmap_multiseed_triage.csv."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "paper_tdsc" / "figures" / "capacity.pdf"
SERIES = {
    "our_fused_policy [uncertainty-gated]": ("Policy, uncertainty-gated", "#c0392b", "-"),
    "fused_risk [risk-ranked]": ("Policy, risk-ranked", "#2c3e50", "-"),
    "logistic_regression": ("Logistic regression", "#7f8c8d", "--"),
    "learned_monotonic_escalate": ("Monotonic GBM", "#16a085", ":"),
}


def curve(df, metric, method):
    d = df[df.metric.str.startswith(metric + "@") & (df.method == method)].copy()
    d["c"] = d.metric.str.split("@").str[1].astype(float)
    return d.sort_values("c")


def main():
    df = pd.read_csv(ROOT / "results" / "ransmap_multiseed_triage.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5))
    for ax, metric, ylabel in ((axes[0], "rate_miss", "Miss rate"),
                               (axes[1], "rate_esc_precision", "Escalation precision")):
        for method, (label, colour, style) in SERIES.items():
            d = curve(df, metric, method)
            if metric == "rate_esc_precision":
                d = d[d.c > 0]
            ax.plot(100 * d.c, d["mean"], style, color=colour, label=label, linewidth=1.4)
            ax.fill_between(100 * d.c, d["mean"] - d["std"], d["mean"] + d["std"], color=colour, alpha=0.15,
                            linewidth=0)
        ax.set_xlabel("Analyst capacity $c$ (% of windows escalated)")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=6.5, frameon=False)
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight", pad_inches=0.03)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
