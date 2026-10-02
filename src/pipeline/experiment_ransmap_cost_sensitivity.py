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


def score_subset(subset, beh_m, beh_sc, know_m, know_sc, know_lookup, sem_fill):
    X_beh, y, fam = base.load_beh_split(SPLIT, subset)
    Xs = beh_sc.transform(X_beh).astype(np.float32)
    p_b, sig_b = base.mc_infer_batched(beh_m, Xs)
    Xk = np.stack([know_lookup(f) for f in fam]).astype(np.float32)
    p_k, sig_k = base.mc_infer_batched(know_m, Xk)
    n = len(p_b)
    p_s = np.full(n, sem_fill[0], np.float32)
    sig_s = np.full(n, sem_fill[1], np.float32)
    p_s_pc, p_b_pc, p_k_pc = base.peer_consult(p_s, p_b, p_k, sig_s, sig_b, sig_k)
    X = np.stack([p_s_pc, p_b_pc, p_k_pc, sig_s, sig_b, sig_k], axis=1).astype(np.float32)
    sig_max = np.stack([sig_b, sig_k]).max(0)
    return X, y, sig_max


def run():
    RESULTS_DIR.mkdir(exist_ok=True)
    sem_m = base.load_semantic()
    know_m, know_sc = base.load_knowledge()
    _, mlp_sc_ref, _, _ = base.load_decision_mlp()
    know_lookup = base.build_knowledge_lookup(know_m, know_sc)
    sem_fill = base.build_semantic_fill(sem_m)
    sem_fill = (sem_fill[0], float(mlp_sc_ref.mean_[3]))
    beh_m, beh_sc = base.load_behavioral(SPLIT)
    beh_m_rs, beh_sc_rs = base.load_behavioral("random_stratified")

    print("Building 6-D OOF training score space (random_stratified) ...")
    p_b_tr, sig_b_tr, y_tr, fam_tr = base.build_oof_behavioural_scores()
    Xk_tr = np.stack([know_lookup(f) for f in fam_tr]).astype(np.float32)
    p_k_tr, sig_k_tr = base.mc_infer_batched(know_m, Xk_tr)
    n_tr = len(p_b_tr)
    p_s_tr = np.full(n_tr, sem_fill[0], np.float32)
    sig_s_tr = np.full(n_tr, sem_fill[1], np.float32)
    p_s_tr_pc, p_b_tr_pc, p_k_tr_pc = base.peer_consult(p_s_tr, p_b_tr, p_k_tr, sig_s_tr, sig_b_tr, sig_k_tr)
    X_tr_score = np.stack([p_s_tr_pc, p_b_tr_pc, p_k_tr_pc, sig_s_tr, sig_b_tr, sig_k_tr], axis=1).astype(np.float32)
    y_tr_score = y_tr.astype(np.float32)

    print("Scoring random_stratified test (for early stopping) ...")
    X_beh_rs, y_rs2, fam_rs = base.load_beh_split("random_stratified", "test")
    Xs_rs = beh_sc_rs.transform(X_beh_rs).astype(np.float32)
    p_b_rs, sig_b_rs = base.mc_infer_batched(beh_m_rs, Xs_rs)
    Xk_rs = np.stack([know_lookup(f) for f in fam_rs]).astype(np.float32)
    p_k_rs, sig_k_rs = base.mc_infer_batched(know_m, Xk_rs)
    n_rs = len(p_b_rs)
    p_s_rs = np.full(n_rs, sem_fill[0], np.float32)
    sig_s_rs = np.full(n_rs, sem_fill[1], np.float32)
    p_s_rs_pc, p_b_rs_pc, p_k_rs_pc = base.peer_consult(p_s_rs, p_b_rs, p_k_rs, sig_s_rs, sig_b_rs, sig_k_rs)
    X_te_score = np.stack([p_s_rs_pc, p_b_rs_pc, p_k_rs_pc, sig_s_rs, sig_b_rs, sig_k_rs], axis=1).astype(np.float32)

    print(f"Training CTGAN-augmented fusion MLP, seed {SEED} (identical procedure) ...")
    _, _, _, eval_mlp, eval_sc = base.train_mlp_variant(
        X_tr_score, y_tr_score, X_te_score, y_rs2, aug="ctgan", seed=SEED
    )

    print("Scoring val/test subsets of family_holdout ...")
    X_val, y_val, sig_val = score_subset("val", beh_m, beh_sc, know_m, know_sc, know_lookup, sem_fill)
    X_test, y_test, sig_test = score_subset("test", beh_m, beh_sc, know_m, know_sc, know_lookup, sem_fill)

    risk_val = base.fuse_mlp(eval_mlp, eval_sc, 1.0, X_val)
    risk_test = base.fuse_mlp(eval_mlp, eval_sc, 1.0, X_test)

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
