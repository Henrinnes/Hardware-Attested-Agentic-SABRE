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
import triage_scoring as ts  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
SPLIT = "family_holdout"
SEED = 0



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

    print(f"Training CTGAN-augmented fusion MLP, seed {SEED} (matching experiment_ransmap_three_agent.py) ...")
    _, _, _, eval_mlp, eval_sc = base.train_mlp_variant(
        X_tr_score, y_tr_score, X_te_score, y_rs2, aug="ctgan", seed=SEED
    )

    print("Scoring val/test subsets of family_holdout (full 6-D feature space) ...")
    X_val, y_val, sig_val = score_subset("val", beh_m, beh_sc, know_m, know_sc, know_lookup, sem_fill)
    X_test, y_test, sig_test = score_subset("test", beh_m, beh_sc, know_m, know_sc, know_lookup, sem_fill)

    risk_val = base.fuse_mlp(eval_mlp, eval_sc, 1.0, X_val)
    risk_test = base.fuse_mlp(eval_mlp, eval_sc, 1.0, X_test)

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
