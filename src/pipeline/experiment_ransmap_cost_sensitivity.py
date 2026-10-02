"""
Cost-weight sensitivity sweep (review-driven addition): the paper's
central baseline-comparison conclusion -- that the AND-conjunction
policy loses to a directly learned decision boundary -- is reported
under a single, asserted cost weighting (c_FN, c_FP, c_esc) = (10, 3, 1)
and never varied. This script checks whether that conclusion is an
artifact of that specific choice or holds across a range of operating
points.

Model fitting does not depend on the cost weights -- only threshold
selection does -- so this reuses the exact same expensive pipeline
(fusion MLP training, per-baseline model fitting) from
experiment_ransmap_learned_escalate.py ONCE, then re-runs only the
(cheap) threshold search under each cost setting.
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
C_ESC = 1.0

# c_FN/c_FP ratios, holding c_FP=3 fixed (so the paper's reported
# operating point, ratio 10/3 ~= 3.33, sits inside this range) --
# matching the reviewer-suggested sweep {1,2,5,10,20,50,100}.
C_FP = 3.0
RATIOS = [1, 2, 5, 10, 20, 50, 100]
# Escalation capacity for the budget-constrained columns (fraction of windows).
BUDGET = 0.10




def run():
    RESULTS_DIR.mkdir(exist_ok=True)
    sc = ransmap_scores.fused_scores(SPLIT, SEED)
    risk_val, sig_val, y_val = sc.risk_val, sc.sig_val, sc.y_val
    risk_test, sig_test, y_test = sc.risk_test, sc.sig_test, sc.y_test

    feats_val_2d = np.stack([risk_val, sig_val], axis=1)
    feats_test_2d = np.stack([risk_test, sig_test], axis=1)
    print("Fitting all 5 baselines once (fitting does not depend on cost weights) ...")
    method_probs = ts.fit_baselines(ts.make_baselines(SEED), feats_val_2d, y_val, feats_test_2d)

    rows = []
    for ratio in RATIOS:
        c_fn = ratio * C_FP
        print(f"c_FN/c_FP = {ratio} (c_FN={c_fn}, c_FP={C_FP}, c_esc={C_ESC}) ...")
        _, three_way, budgeted = ts.evaluate(method_probs, risk_val, sig_val, y_val,
                                             risk_test, sig_test, y_test,
                                             c_fn=c_fn, c_fp=C_FP, c_esc=C_ESC, budgets=(BUDGET,))
        capped = {r["method"]: r for r in budgeted}
        for r in three_way:
            if r["method"] == "our_fused_policy_default_3term":
                continue
            name = r["method"].replace("_3way", "").replace("_3term", "")
            b = capped.get(r["method"])
            rows.append({"ratio": ratio, "method": name,
                         "fair3way_cost": r["weighted_cost"], "fair3way_escalate_rate": r["escalate_rate"],
                         f"budget{int(BUDGET * 100)}_cost": b["weighted_cost"] if b else None,
                         f"budget{int(BUDGET * 100)}_escalate_rate": b["escalate_rate"] if b else None})

    out_path = RESULTS_DIR / "ransmap_cost_sensitivity.csv"
    ts.write_csv(out_path, rows)
    print(f"\nWrote {out_path}")

    key = f"budget{int(BUDGET * 100)}_cost"
    print(f"\nSummary per ratio: best learned baseline vs our tuned policy (unconstrained | escalation <= {BUDGET:.0%})")
    for ratio in RATIOS:
        rr = [r for r in rows if r["ratio"] == ratio]
        learned = [r for r in rr if r["method"] not in ("our_fused_policy_tuned",) and not r["method"].startswith("trivial_")]
        ours = next(r for r in rr if r["method"] == "our_fused_policy_tuned")
        esc_all = next(r for r in rr if r["method"] == "trivial_escalate_all")["fair3way_cost"]
        best = min(learned, key=lambda r: r["fair3way_cost"])
        best_b = min((r for r in learned if r[key] is not None), key=lambda r: r[key])
        print(f"  ratio={ratio:>4}: best={best['fair3way_cost']:.3f} ({best['method']}), ours={ours['fair3way_cost']:.3f}, "
              f"escalate-all={esc_all:.3f} | capped: best={best_b[key]:.3f}, ours={ours[key]:.3f}")
    return out_path, rows


if __name__ == "__main__":
    run()
