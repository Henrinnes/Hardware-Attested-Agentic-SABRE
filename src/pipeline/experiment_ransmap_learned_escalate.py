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

import csv
import os
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier

AGENTIC_SABRE_ROOT = Path(os.environ.get("AGENTIC_SABRE_ROOT", "/home/henry_k/Agentic_SABRE"))
sys.path.insert(0, str(AGENTIC_SABRE_ROOT))

import eval_sabre2 as base  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from policy.conformal import ConformalResult  # noqa: E402
from policy.zero_trust import PolicyThresholds, ZeroTrustPolicyEngine  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
SPLIT = "family_holdout"
SEED = 0
DEFAULT_THRESHOLDS = PolicyThresholds()

C_FN, C_FP = 10.0, 3.0
C_ESC = 1.0
N_GRID = 60

# Real Mondrian conformal thresholds at alpha=0.05, from
# results/ransmap_conformal_coverage.csv (experiment_ransmap_conformal.py) --
# reused directly, not recomputed, matching experiment_ransmap_adversarial.py.
Q1 = 0.6045590813146006
Q0 = 0.5078073426549536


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


def cost_at_threshold(probs, y, tau, c_fn=C_FN, c_fp=C_FP):
    predict_ransom = probs >= tau
    miss = float(((~predict_ransom) & (y == 1)).mean())
    over_contain = float((predict_ransom & (y == 0)).mean())
    cost = c_fn * miss + c_fp * over_contain
    return cost, miss, over_contain


def best_threshold(probs_val, y_val):
    candidates = np.unique(probs_val)
    best = (float("inf"), 0.5)
    for tau in candidates:
        cost, _, _ = cost_at_threshold(probs_val, y_val, tau)
        if cost < best[0]:
            best = (cost, tau)
    return best[1]


def three_way_at_thresholds(probs, y, tau_low, tau_high, c_fn=C_FN, c_fp=C_FP, c_esc=C_ESC):
    allow = probs < tau_low
    escalate = (probs >= tau_low) & (probs < tau_high)
    contain = probs >= tau_high
    miss = float((allow & (y == 1)).mean())
    over_contain = float((contain & (y == 0)).mean())
    escalate_rate = float(escalate.mean())
    cost = c_fn * miss + c_fp * over_contain + c_esc * escalate_rate
    return cost, miss, over_contain, escalate_rate


def best_threshold_pair(probs_val, y_val, n_grid=N_GRID):
    quantiles = np.quantile(probs_val, np.linspace(0, 1, n_grid))
    best = (float("inf"), quantiles[0], quantiles[0])
    for tau_low in quantiles:
        for tau_high in quantiles:
            if tau_high < tau_low:
                continue
            cost, _, _, _ = three_way_at_thresholds(probs_val, y_val, tau_low, tau_high)
            if cost < best[0]:
                best = (cost, tau_low, tau_high)
    return best[1], best[2]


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

    rows = []
    fair_rows = []

    def add_baseline(name, clf, feats_val, feats_test):
        clf.fit(feats_val, y_val)
        probs_val = clf.predict_proba(feats_val)[:, 1]
        probs_test = clf.predict_proba(feats_test)[:, 1]

        tau = best_threshold(probs_val, y_val)
        cost, miss, over = cost_at_threshold(probs_test, y_test, tau)
        rows.append({"method": name, "tau": tau, "miss_rate": miss,
                     "over_contain_rate": over, "weighted_cost": cost})

        tau_low, tau_high = best_threshold_pair(probs_val, y_val)
        cost3, miss3, over3, esc3 = three_way_at_thresholds(probs_test, y_test, tau_low, tau_high)
        fair_rows.append({"method": f"{name}_3way", "tau_low": tau_low, "tau_high": tau_high,
                           "miss_rate": miss3, "over_contain_rate": over3, "escalate_rate": esc3,
                           "weighted_cost": cost3})
        return probs_val, probs_test

    feats_val_2d = np.stack([risk_val, sig_val], axis=1)
    feats_test_2d = np.stack([risk_test, sig_test], axis=1)

    print("Fitting logistic_regression ...")
    add_baseline("logistic_regression", LogisticRegression(max_iter=1000), feats_val_2d, feats_test_2d)
    print("Fitting decision_tree_depth3 ...")
    add_baseline("decision_tree_depth3", DecisionTreeClassifier(max_depth=3, random_state=SEED),
                 feats_val_2d, feats_test_2d)
    print("Fitting random_forest ...")
    add_baseline("random_forest", RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1),
                 feats_val_2d, feats_test_2d)
    print("Fitting gradient_boosting ...")
    add_baseline("gradient_boosting", GradientBoostingClassifier(random_state=SEED), feats_val_2d, feats_test_2d)
    print("Fitting mlp ...")
    add_baseline("mlp", MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=2000, random_state=SEED),
                 feats_val_2d, feats_test_2d)

    # -- NEW: monotonic-constrained learned Escalate boundary on
    #    (risk, uncertainty, real conformal ambiguity flag) --
    print("Fitting learned_monotonic_escalate (risk, uncertainty, conformal-ambiguous) ...")
    amb_val = conformal_ambiguous(risk_val)
    amb_test = conformal_ambiguous(risk_test)
    feats_val_3d = np.stack([risk_val, sig_val, amb_val], axis=1)
    feats_test_3d = np.stack([risk_test, sig_test, amb_test], axis=1)
    monotonic_clf = HistGradientBoostingClassifier(monotonic_cst=[1, 1, 1], random_state=SEED)
    add_baseline("learned_monotonic_escalate", monotonic_clf, feats_val_3d, feats_test_3d)

    # -- Our fused rule-based policy, recomputed fresh in this same run
    #    for internal consistency with the new method above --
    def policy_miss_over(risk, sig, y, tau_high):
        thresholds = PolicyThresholds(risk_medium=DEFAULT_THRESHOLDS.risk_medium,
                                       risk_high=tau_high,
                                       uncertainty_high=DEFAULT_THRESHOLDS.uncertainty_high)
        engine_ = ZeroTrustPolicyEngine(thresholds)
        miss = over = 0
        for ri, ui, yi in zip(risk, sig, y):
            conformal = ConformalResult.from_risk_score(
                float(ri), tau_low=thresholds.risk_medium, tau_high=thresholds.risk_high
            )
            decision = engine_.decide(True, float(ri), float(ui), conformal)
            contains = "quarantine" in {a.value for a in decision.actions}
            if not contains and yi == 1:
                miss += 1
            if contains and yi == 0:
                over += 1
        n = len(y)
        return miss / n, over / n

    def policy_miss_over_escalate(risk, sig, y, tau_high):
        thresholds = PolicyThresholds(risk_medium=DEFAULT_THRESHOLDS.risk_medium,
                                       risk_high=tau_high,
                                       uncertainty_high=DEFAULT_THRESHOLDS.uncertainty_high)
        engine_ = ZeroTrustPolicyEngine(thresholds)
        miss = over = esc = 0
        for ri, ui, yi in zip(risk, sig, y):
            conformal = ConformalResult.from_risk_score(
                float(ri), tau_low=thresholds.risk_medium, tau_high=thresholds.risk_high
            )
            decision = engine_.decide(True, float(ri), float(ui), conformal)
            actions = {a.value for a in decision.actions}
            contains = "quarantine" in actions
            escalates = "escalate" in actions
            if not contains and yi == 1:
                miss += 1
            if contains and yi == 0:
                over += 1
            if escalates:
                esc += 1
        n = len(y)
        return miss / n, over / n, esc / n

    val_taus = np.unique(risk_val)

    miss_default, over_default = policy_miss_over(risk_test, sig_test, y_test, DEFAULT_THRESHOLDS.risk_high)
    cost_default = C_FN * miss_default + C_FP * over_default
    rows.append({"method": "our_fused_policy_default", "tau": DEFAULT_THRESHOLDS.risk_high,
                 "miss_rate": miss_default, "over_contain_rate": over_default, "weighted_cost": cost_default})

    best = (float("inf"), DEFAULT_THRESHOLDS.risk_high)
    for tau_high in val_taus:
        miss_v, over_v = policy_miss_over(risk_val, sig_val, y_val, float(tau_high))
        cost_v = C_FN * miss_v + C_FP * over_v
        if cost_v < best[0]:
            best = (cost_v, float(tau_high))
    tau_ours_tuned = best[1]
    miss_tuned, over_tuned = policy_miss_over(risk_test, sig_test, y_test, tau_ours_tuned)
    cost_tuned = C_FN * miss_tuned + C_FP * over_tuned
    rows.append({"method": "our_fused_policy_tuned", "tau": tau_ours_tuned, "miss_rate": miss_tuned,
                 "over_contain_rate": over_tuned, "weighted_cost": cost_tuned})

    miss3_def, over3_def, esc3_def = policy_miss_over_escalate(
        risk_test, sig_test, y_test, DEFAULT_THRESHOLDS.risk_high)
    cost3_def = C_FN * miss3_def + C_FP * over3_def + C_ESC * esc3_def
    fair_rows.append({"method": "our_fused_policy_default_3term", "tau_low": None,
                       "tau_high": DEFAULT_THRESHOLDS.risk_high,
                       "miss_rate": miss3_def, "over_contain_rate": over3_def, "escalate_rate": esc3_def,
                       "weighted_cost": cost3_def})

    best3 = (float("inf"), DEFAULT_THRESHOLDS.risk_high)
    for tau_high in val_taus:
        mv, ov, ev = policy_miss_over_escalate(risk_val, sig_val, y_val, float(tau_high))
        cv = C_FN * mv + C_FP * ov + C_ESC * ev
        if cv < best3[0]:
            best3 = (cv, float(tau_high))
    tau_ours_tuned3 = best3[1]
    miss3_tun, over3_tun, esc3_tun = policy_miss_over_escalate(risk_test, sig_test, y_test, tau_ours_tuned3)
    cost3_tun = C_FN * miss3_tun + C_FP * over3_tun + C_ESC * esc3_tun
    fair_rows.append({"method": "our_fused_policy_tuned_3term", "tau_low": None, "tau_high": tau_ours_tuned3,
                       "miss_rate": miss3_tun, "over_contain_rate": over3_tun, "escalate_rate": esc3_tun,
                       "weighted_cost": cost3_tun})

    out_path = RESULTS_DIR / "ransmap_baselines.csv"
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["method", "tau", "miss_rate", "over_contain_rate", "weighted_cost"])
        writer.writeheader()
        writer.writerows(rows)

    fair_path = RESULTS_DIR / "ransmap_baselines_fair3way.csv"
    with open(fair_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["method", "tau_low", "tau_high", "miss_rate",
                                                "over_contain_rate", "escalate_rate", "weighted_cost"])
        writer.writeheader()
        writer.writerows(fair_rows)

    return out_path, rows, fair_path, fair_rows


if __name__ == "__main__":
    out_path, rows, fair_path, fair_rows = run()
    print(f"\nWrote {out_path}")
    for row in rows:
        print(row)
    print(f"\nWrote {fair_path}")
    for row in fair_rows:
        print(row)
