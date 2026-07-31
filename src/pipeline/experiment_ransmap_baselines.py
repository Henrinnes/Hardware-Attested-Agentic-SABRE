"""
Credible fusion baselines on real RanSMAP (Reviewer 3, priority item 4:
"baselines are too weak... add logistic regression, decision tree...").

Trains two standard, learned baselines -- logistic regression and a
depth-limited decision tree -- on the SAME real, fully-fused (risk,
uncertainty) pair our own policy consumes (the trained, CTGAN-augmented
Decision MLP output from experiment_ransmap_three_agent.py, not a raw
single-agent score), calibrated on the family-holdout split's real,
in-distribution VAL set and evaluated on the same held-out, family-shifted
TEST set used throughout this project's real-data work. No leakage:
baselines never see test labels during fitting/threshold selection, and
"our policy" comparison point uses the identical fused features, so the
comparison is genuinely apples-to-apples, not baselines-on-a-weaker-signal.

Deliberately a simpler action space for the baselines (binary
contain/allow, no monitor/escalate middle ground) -- an honest baseline,
not a strawman: we report the same two safety-relevant rates (miss,
over-contain) and the same weighted cost terms our own objective uses, so
the comparison is precisely about what a method WITHOUT uncertainty-gated
escalation can achieve on the identical fused signal.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

AGENTIC_SABRE_ROOT = Path("/home/henry_k/Agentic_SABRE")
sys.path.insert(0, str(AGENTIC_SABRE_ROOT))

import eval_sabre2 as base  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from policy.conformal import ConformalResult  # noqa: E402
from policy.zero_trust import PolicyThresholds, ZeroTrustPolicyEngine  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
SPLIT = "family_holdout"
SEED = 0
DEFAULT_THRESHOLDS = PolicyThresholds()

C_FN, C_FP = 10.0, 3.0  # same relative weights as the main cost objective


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

    rows = []

    # -- Logistic regression on the real fused (risk, uncertainty) --
    lr = LogisticRegression(max_iter=1000)
    feats_val = np.stack([risk_val, sig_val], axis=1)
    feats_test = np.stack([risk_test, sig_test], axis=1)
    lr.fit(feats_val, y_val)
    probs_val_lr = lr.predict_proba(feats_val)[:, 1]
    probs_test_lr = lr.predict_proba(feats_test)[:, 1]
    tau_lr = best_threshold(probs_val_lr, y_val)
    cost_lr, miss_lr, over_lr = cost_at_threshold(probs_test_lr, y_test, tau_lr)
    rows.append({"method": "logistic_regression", "tau": tau_lr, "miss_rate": miss_lr,
                 "over_contain_rate": over_lr, "weighted_cost": cost_lr})

    # -- Decision tree (depth-limited) on the same real fused (risk, uncertainty) --
    tree = DecisionTreeClassifier(max_depth=3, random_state=SEED)
    tree.fit(feats_val, y_val)
    probs_val_tree = tree.predict_proba(feats_val)[:, 1]
    probs_test_tree = tree.predict_proba(feats_test)[:, 1]
    tau_tree = best_threshold(probs_val_tree, y_val)
    cost_tree, miss_tree, over_tree = cost_at_threshold(probs_test_tree, y_test, tau_tree)
    rows.append({"method": "decision_tree_depth3", "tau": tau_tree, "miss_rate": miss_tree,
                 "over_contain_rate": over_tree, "weighted_cost": cost_tree})

    # -- Our fused rule-based policy, same binary framing (contain=quarantine-or-worse,
    #    allow=allow/monitor/escalate) for a fair cost comparison on the identical
    #    fused risk/uncertainty pair. Reported at BOTH the paper's default threshold
    #    (untuned, simulation-calibrated) AND a version tuned by the identical
    #    val-set cost-sweep procedure used for the baselines above -- comparing a
    #    tuned baseline against our untuned default would be unfair in our favor's
    #    opposite direction; both tuned and untuned points are reported honestly.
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

    miss_default, over_default = policy_miss_over(risk_test, sig_test, y_test, DEFAULT_THRESHOLDS.risk_high)
    cost_default = C_FN * miss_default + C_FP * over_default
    rows.append({"method": "our_fused_policy_default", "tau": DEFAULT_THRESHOLDS.risk_high,
                 "miss_rate": miss_default, "over_contain_rate": over_default, "weighted_cost": cost_default})

    val_taus = np.unique(risk_val)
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

    out_path = RESULTS_DIR / "ransmap_baselines.csv"
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["method", "tau", "miss_rate", "over_contain_rate", "weighted_cost"])
        writer.writeheader()
        writer.writerows(rows)

    return out_path, rows


if __name__ == "__main__":
    out_path, rows = run()
    print(f"Wrote {out_path}")
    for row in rows:
        print(row)
