"""
Credible fusion baselines on real RanSMAP (Reviewer 3, priority item 4:
"baselines are too weak... add logistic regression, decision tree...").

Trains five standard, learned baselines -- logistic regression, a
depth-limited decision tree, a random forest, gradient boosting, and a
small MLP -- on the SAME real, fully-fused (risk, uncertainty) pair our
own policy consumes (the trained, CTGAN-augmented Decision MLP output
from experiment_ransmap_three_agent.py, not a raw single-agent score),
calibrated on the family-holdout split's real, in-distribution VAL set
and evaluated on the same held-out, family-shifted TEST set used
throughout this project's real-data work. No leakage: baselines never see
test labels during fitting/threshold selection, and "our policy"
comparison point uses the identical fused features, so the comparison is
genuinely apples-to-apples, not baselines-on-a-weaker-signal. The three
stronger model classes (random forest, gradient boosting, MLP) exist to
check whether logistic regression/a single tree understated how much a
learned model can beat our rule-based policy on this signal.

Deliberately a simpler action space for the baselines (binary
contain/allow, no monitor/escalate middle ground) -- an honest baseline,
not a strawman: we report the same two safety-relevant rates (miss,
over-contain) and the same weighted cost terms our own objective uses, so
the comparison is precisely about what a method WITHOUT uncertainty-gated
escalation can achieve on the identical fused signal.

All scoring -- the binary and 3-way framings, the escalation-budget
variant, the trivial references and the policy's own threshold search --
lives in triage_scoring.py and is shared with the learned-escalate and
cost-sensitivity experiments.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

AGENTIC_SABRE_ROOT = Path(os.environ.get("AGENTIC_SABRE_ROOT", "/home/henry_k/Agentic_SABRE"))
sys.path.insert(0, str(AGENTIC_SABRE_ROOT))

import eval_sabre2 as base  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import ransmap_scores  # noqa: E402
import triage_scoring as ts  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
SPLIT = "family_holdout"
SEED = 0





def run():
    RESULTS_DIR.mkdir(exist_ok=True)
    sc = ransmap_scores.fused_scores(SPLIT, SEED)
    risk_val, sig_val, y_val = sc.risk_val, sc.sig_val, sc.y_val
    risk_test, sig_test, y_test = sc.risk_test, sc.sig_test, sc.y_test

    print("Checking the vectorised policy against ZeroTrustPolicyEngine on the test windows ...")
    ts.assert_policy_matches_engine(risk_test, sig_test, *ts.POLICY_DEFAULT)

    feats_val = np.stack([risk_val, sig_val], axis=1)
    feats_test = np.stack([risk_test, sig_test], axis=1)
    print("Fitting the five baselines on validation and scoring every method ...")
    method_probs = ts.fit_baselines(ts.make_baselines(SEED), feats_val, y_val, feats_test)
    rows, fair_rows, budget_rows = ts.evaluate(method_probs, risk_val, sig_val, y_val,
                                               risk_test, sig_test, y_test)

    out_path = RESULTS_DIR / "ransmap_baselines.csv"
    fair_path = RESULTS_DIR / "ransmap_baselines_fair3way.csv"
    budget_path = RESULTS_DIR / "ransmap_baselines_budget.csv"
    ts.write_csv(out_path, rows)
    ts.write_csv(fair_path, fair_rows)
    ts.write_csv(budget_path, budget_rows)
    print(f"Wrote {budget_path}")
    return out_path, rows, fair_path, fair_rows


if __name__ == "__main__":
    out_path, rows, fair_path, fair_rows = run()
    print(f"Wrote {out_path}")
    for row in rows:
        print(row)
    print(f"\nWrote {fair_path} (fair 3-way: escalate credited for everyone)")
    for row in fair_rows:
        print(row)
