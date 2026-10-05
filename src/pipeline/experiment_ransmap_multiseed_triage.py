"""
Seed robustness of the triage comparisons: repeats the fused-score build
(MC-Dropout scoring, CTGAN-augmented Decision MLP) for SEEDS and reports
mean and standard deviation over seeds of

  - the fair 3-way weighted cost (triage_scoring.evaluate),
  - threshold-free detection quality, and
  - rate-based triage (experiment_ransmap_detection_capacity.py),

so that differences between methods can be read against run-to-run spread.
Writes results/ransmap_multiseed_triage.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import experiment_ransmap_detection_capacity as dc  # noqa: E402
import ransmap_scores  # noqa: E402
import triage_scoring as ts  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
SEEDS = (0, 1, 2, 3, 4)
# Finer capacity grid for the capacity-curve figure (subset of methods).
CURVE_CAPACITIES = (0.0, 0.025, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30)
CURVE_METHODS = ("fused_risk", "logistic_regression", "learned_monotonic_escalate")


def one_seed(seed: int) -> list[dict]:
    sc = ransmap_scores.fused_scores(dc.SPLIT, seed)
    fv, ft = np.c_[sc.risk_val, sc.sig_val], np.c_[sc.risk_test, sc.sig_test]
    probs = ts.fit_baselines(ts.make_baselines(seed), fv, sc.y_val, ft)
    probs.update(ts.fit_baselines(
        {"learned_monotonic_escalate": HistGradientBoostingClassifier(monotonic_cst=[1, 1, 1], random_state=seed)},
        np.c_[fv, dc.conformal_ambiguous(sc.risk_val, sc.risk_val, sc.y_val)], sc.y_val,
        np.c_[ft, dc.conformal_ambiguous(sc.risk_test, sc.risk_val, sc.y_val)]))

    rows = []
    _, three_way, _ = ts.evaluate(probs, sc.risk_val, sc.sig_val, sc.y_val, sc.risk_test, sc.sig_test, sc.y_test)
    for r in three_way:
        rows.append({"seed": seed, "metric": "fair3way_cost", "method": r["method"], "value": r["weighted_cost"]})

    probs["fused_risk"] = (sc.risk_val, sc.risk_test)
    for name, (_, pt) in probs.items():
        rows += [{"seed": seed, "metric": "roc_auc", "method": name, "value": roc_auc_score(sc.y_test, pt)},
                 {"seed": seed, "metric": "pr_auc", "method": name, "value": average_precision_score(sc.y_test, pt)}]

    caps = sorted(set(dc.CAPACITIES) | set(CURVE_CAPACITIES))
    for cap in caps:
        for name, (_, pt) in probs.items():
            if cap not in dc.CAPACITIES and name not in CURVE_METHODS:
                continue
            r = dc.triage(*dc.rate_ranked(pt, cap), sc.y_test)
            label = "fused_risk [risk-ranked]" if name == "fused_risk" else name
            rows += [{"seed": seed, "metric": f"rate_miss@{cap:.3f}", "method": label, "value": r["miss_rate"]},
                     {"seed": seed, "metric": f"rate_esc_precision@{cap:.3f}", "method": label,
                      "value": r["escalation_precision"]},
                     {"seed": seed, "metric": f"rate_false_containment@{cap:.3f}", "method": label,
                      "value": r["false_containment_rate"]}]
    for cap in caps:
        kappas = np.quantile(sc.sig_val, np.linspace(0.02, 0.98, ts.N_GRID))
        kappa = min(kappas, key=lambda k: dc.triage(*dc.rate_gated(sc.risk_val, sc.sig_val, k, cap), sc.y_val)["miss_rate"])
        r = dc.triage(*dc.rate_gated(sc.risk_test, sc.sig_test, kappa, cap), sc.y_test)
        rows += [{"seed": seed, "metric": f"rate_miss@{cap:.3f}", "method": "our_fused_policy [uncertainty-gated]",
                  "value": r["miss_rate"]},
                 {"seed": seed, "metric": f"rate_esc_precision@{cap:.3f}", "method": "our_fused_policy [uncertainty-gated]",
                  "value": r["escalation_precision"]},
                 {"seed": seed, "metric": f"rate_false_containment@{cap:.3f}",
                  "method": "our_fused_policy [uncertainty-gated]", "value": r["false_containment_rate"]}]
    return rows


def run():
    raw = pd.DataFrame([row for s in SEEDS for row in one_seed(s)])
    raw.to_csv(RESULTS_DIR / "ransmap_multiseed_triage_raw.csv", index=False)
    agg = (raw.groupby(["metric", "method"])["value"].agg(["mean", "std", "min", "max", "count"])
              .reset_index())
    agg.to_csv(RESULTS_DIR / "ransmap_multiseed_triage.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 500):
        print(agg.round(4).to_string(index=False))


if __name__ == "__main__":
    run()
