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

    print(f"Training CTGAN-augmented fusion MLP, seed {SEED} ...")
    _, _, _, eval_mlp, eval_sc = base.train_mlp_variant(
        X_tr_score, y_tr_score, X_te_score, y_rs2, aug="ctgan", seed=SEED
    )

    print("Scoring val/test subsets of family_holdout (full 6-D feature space) ...")
    X_val, y_val, sig_val = score_subset("val", beh_m, beh_sc, know_m, know_sc, know_lookup, sem_fill)
    X_test, y_test, sig_test = score_subset("test", beh_m, beh_sc, know_m, know_sc, know_lookup, sem_fill)

    risk_val = base.fuse_mlp(eval_mlp, eval_sc, 1.0, X_val)
    risk_test = base.fuse_mlp(eval_mlp, eval_sc, 1.0, X_test)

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
