"""
Supersedes experiment_ransmap_baselines.py: adds an 8th method -- a
monotonic-constrained learned Escalate boundary -- to test the concrete
next step the paper's own Baselines section names: "learning the joint
risk-uncertainty decision boundary directly... as the most concrete
next step this comparison points to."

Recomputes ALL methods (5 baselines, our policy default/tuned, and the
new method) fresh, in one consistent run, rather than appending to the
previously-committed CSVs -- this avoids comparing the new method
against baseline numbers drawn under a different MC-Dropout realisation
(a real, previously-encountered non-determinism issue in this project).
Every number in this script's output is drawn from the same single run.

The new method, design rationale:
  - Input is (risk, uncertainty, conformal_ambiguous) -- 3-D, not the
    2-D (risk, uncertainty) the existing baselines/policy use. The third
    feature is the REAL Mondrian-calibrated ambiguity flag from
    experiment_ransmap_conformal.py's alpha=0.05 calibration (same
    q1/q0 constants reused, not recomputed, matching
    experiment_ransmap_adversarial.py's convention), which the paper's
    policy currently only uses narrowly (Quarantine's |c|=1 check) --
    this routes it into the Escalate decision directly instead.
  - Model is sklearn's HistGradientBoostingClassifier with
    monotonic_cst=[1,1,1]: increasing risk, increasing uncertainty, or
    becoming conformally ambiguous can only ever push the prediction
    toward "ransomware" (hence toward Escalate/contain), never away
    from it. This is a real, load-bearing design constraint, not an
    incidental choice: an unconstrained learned boundary could in
    principle de-escalate as risk increases in some region, which is
    not an acceptable property for a security policy deciding key
    release, however good its aggregate cost looks. Monotonicity keeps
    the learned boundary auditable in the one sense that matters here.
  - Evaluated under the IDENTICAL protocol as the five existing
    baselines: fit on the real family-holdout val set, thresholded via
    the same best_threshold / best_threshold_pair sweep, evaluated on
    the same held-out, family-shifted test set, same cost weights.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

AGENTIC_SABRE_ROOT = Path(os.environ.get("AGENTIC_SABRE_ROOT", "/home/henry_k/Agentic_SABRE"))
sys.path.insert(0, str(AGENTIC_SABRE_ROOT))

import eval_sabre2 as base  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import ransmap_scores  # noqa: E402
import triage_scoring as ts  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
SPLIT = "family_holdout"
SEED = 0


# Real Mondrian conformal thresholds at alpha=0.05, from
# results/ransmap_conformal_coverage.csv (experiment_ransmap_conformal.py) --
# reused directly, not recomputed, matching experiment_ransmap_adversarial.py.
Q1, Q0 = ts.conformal_quantiles(0.05)


def conformal_ambiguous(probs: np.ndarray) -> np.ndarray:
    inc1 = probs >= 1 - Q1
    inc0 = probs <= Q0
    return (inc1 & inc0).astype(np.float32)




def run():
    RESULTS_DIR.mkdir(exist_ok=True)
    sc = ransmap_scores.fused_scores(SPLIT, SEED)
    risk_val, sig_val, y_val = sc.risk_val, sc.sig_val, sc.y_val
    risk_test, sig_test, y_test = sc.risk_test, sc.sig_test, sc.y_test

    feats_val_2d = np.stack([risk_val, sig_val], axis=1)
    feats_test_2d = np.stack([risk_test, sig_test], axis=1)
    print("Fitting the five baselines on validation ...")
    method_probs = ts.fit_baselines(ts.make_baselines(SEED), feats_val_2d, y_val, feats_test_2d)

    # -- monotonic-constrained learned Escalate boundary on
    #    (risk, uncertainty, real conformal ambiguity flag) --
    print("Fitting learned_monotonic_escalate (risk, uncertainty, conformal-ambiguous) ...")
    feats_val_3d = np.stack([risk_val, sig_val, conformal_ambiguous(risk_val)], axis=1)
    feats_test_3d = np.stack([risk_test, sig_test, conformal_ambiguous(risk_test)], axis=1)
    method_probs.update(ts.fit_baselines(
        {"learned_monotonic_escalate": HistGradientBoostingClassifier(monotonic_cst=[1, 1, 1], random_state=SEED)},
        feats_val_3d, y_val, feats_test_3d))

    rows, fair_rows, budget_rows = ts.evaluate(method_probs, risk_val, sig_val, y_val,
                                               risk_test, sig_test, y_test)
    out_path = RESULTS_DIR / "ransmap_baselines.csv"
    fair_path = RESULTS_DIR / "ransmap_baselines_fair3way.csv"
    ts.write_csv(out_path, rows)
    ts.write_csv(fair_path, fair_rows)
    ts.write_csv(RESULTS_DIR / "ransmap_baselines_budget.csv", budget_rows)
    return out_path, rows, fair_path, fair_rows


if __name__ == "__main__":
    out_path, rows, fair_path, fair_rows = run()
    print(f"\nWrote {out_path}")
    for row in rows:
        print(row)
    print(f"\nWrote {fair_path}")
    for row in fair_rows:
        print(row)
