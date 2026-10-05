"""
Mondrian conformal calibration on the fused risk p, the score the policy
consumes (paper Eq. conformal), rather than the Behavioural agent's score
alone (experiment_ransmap_conformal.py).

For each seed of the shared fused-score build (ransmap_scores.py), calibrate
class-conditional thresholds on the family-holdout split's in-distribution
validation windows, then on the family-shifted test windows report

  - empirical coverage and set composition at alpha in {0.01, 0.05, 0.10}, and
  - at alpha = 0.05, how many policy decisions the conformal set changes:
    the Zero Trust policy engine is run on (p, sigma) with the real set and
    with ConformalResult.from_risk_score, which is a singleton whenever p is
    in the High band and so leaves the |Gamma| = 1 condition always true.

Writes results/ransmap_conformal_fused_raw.csv and
results/ransmap_conformal_fused.csv (mean/std/min/max over seeds).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ransmap_scores  # noqa: E402
from experiment_ransmap_conformal import (  # noqa: E402
    ALPHAS, DEFAULT_THRESHOLDS, PRIMARY_ALPHA, conformal_metrics, mondrian_thresholds, real_conformal_result)
from policy.conformal import ConformalResult  # noqa: E402
from policy.zero_trust import ZeroTrustPolicyEngine  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
SPLIT = "family_holdout"
SEEDS = (0, 1, 2, 3, 4)


def one_seed(seed: int) -> dict:
    sc = ransmap_scores.fused_scores(SPLIT, seed)
    r = {"seed": seed, "n_test_windows": len(sc.risk_test)}
    for alpha in ALPHAS:
        q1, q0 = mondrian_thresholds(sc.risk_val, sc.y_val, alpha)
        m, _, _ = conformal_metrics(sc.risk_test, sc.y_test, q1, q0)
        r.update({f"{k}@{alpha}": v for k, v in m.items()})
        r[f"q1@{alpha}"], r[f"q0@{alpha}"] = q1, q0

    q1, q0 = mondrian_thresholds(sc.risk_val, sc.y_val, PRIMARY_ALPHA)
    _, inc1, inc0 = conformal_metrics(sc.risk_test, sc.y_test, q1, q0)
    engine = ZeroTrustPolicyEngine(DEFAULT_THRESHOLDS)
    flips = high = high_ambiguous = 0
    for p, s, i1, i0 in zip(sc.risk_test, sc.sig_test, inc1, inc0):
        p, s = float(p), float(s)
        real = real_conformal_result(bool(i1), bool(i0))
        free = ConformalResult.from_risk_score(p, tau_low=DEFAULT_THRESHOLDS.risk_medium,
                                               tau_high=DEFAULT_THRESHOLDS.risk_high)
        a_real = {a.value for a in engine.decide(True, p, s, real).actions}
        a_free = {a.value for a in engine.decide(True, p, s, free).actions}
        flips += a_real != a_free
        if p >= DEFAULT_THRESHOLDS.risk_high:
            high += 1
            high_ambiguous += not (bool(i1) ^ bool(i0))
    r.update({"n_flips": flips, "n_high_band": high, "n_high_band_not_singleton": high_ambiguous})
    return r


def run():
    raw = pd.DataFrame([one_seed(s) for s in SEEDS])
    raw.to_csv(RESULTS_DIR / "ransmap_conformal_fused_raw.csv", index=False)
    agg = raw.drop(columns="seed").agg(["mean", "std", "min", "max"]).T.reset_index(names="metric")
    agg.to_csv(RESULTS_DIR / "ransmap_conformal_fused.csv", index=False)
    print(agg.round(4).to_string(index=False))


if __name__ == "__main__":
    run()
