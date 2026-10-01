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

import csv
import os
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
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
C_ESC = 1.0
N_GRID = 60

# c_FN/c_FP ratios, holding c_FP=3 fixed (so the paper's reported
# operating point, ratio 10/3 ~= 3.33, sits inside this range) --
# matching the reviewer-suggested sweep {1,2,5,10,20,50,100}.
C_FP = 3.0
RATIOS = [1, 2, 5, 10, 20, 50, 100]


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


def cost_at_threshold(probs, y, tau, c_fn, c_fp):
    predict_ransom = probs >= tau
    miss = float(((~predict_ransom) & (y == 1)).mean())
    over_contain = float((predict_ransom & (y == 0)).mean())
    return c_fn * miss + c_fp * over_contain


def best_threshold(probs_val, y_val, c_fn, c_fp):
    candidates = np.unique(probs_val)
    best = (float("inf"), 0.5)
    for tau in candidates:
        cost = cost_at_threshold(probs_val, y_val, tau, c_fn, c_fp)
        if cost < best[0]:
            best = (cost, tau)
    return best[1]


def three_way_at_thresholds(probs, y, tau_low, tau_high, c_fn, c_fp, c_esc):
    allow = probs < tau_low
    escalate = (probs >= tau_low) & (probs < tau_high)
    contain = probs >= tau_high
    miss = float((allow & (y == 1)).mean())
    over_contain = float((contain & (y == 0)).mean())
    escalate_rate = float(escalate.mean())
    cost = c_fn * miss + c_fp * over_contain + c_esc * escalate_rate
    return cost


def best_threshold_pair(probs_val, y_val, c_fn, c_fp, c_esc, n_grid=N_GRID):
    quantiles = np.quantile(probs_val, np.linspace(0, 1, n_grid))
    best = (float("inf"), quantiles[0], quantiles[0])
    for tau_low in quantiles:
        for tau_high in quantiles:
            if tau_high < tau_low:
                continue
            cost = three_way_at_thresholds(probs_val, y_val, tau_low, tau_high, c_fn, c_fp, c_esc)
            if cost < best[0]:
                best = (cost, tau_low, tau_high)
    return best[1], best[2]


def policy_cost_3way(risk, sig, y, tau_high, c_fn, c_fp, c_esc):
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
    return c_fn * (miss / n) + c_fp * (over / n) + c_esc * (esc / n)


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

    baselines = {
        "logistic_regression": LogisticRegression(max_iter=1000),
        "decision_tree_depth3": DecisionTreeClassifier(max_depth=3, random_state=SEED),
        "random_forest": RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1),
        "gradient_boosting": GradientBoostingClassifier(random_state=SEED),
        "mlp": MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=2000, random_state=SEED),
    }
    print("Fitting all 5 baselines once (fitting does not depend on cost weights) ...")
    probs = {}
    for name, clf in baselines.items():
        clf.fit(feats_val_2d, y_val)
        probs[name] = (clf.predict_proba(feats_val_2d)[:, 1], clf.predict_proba(feats_test_2d)[:, 1])

    val_taus = np.unique(risk_val)
    rows = []
    for ratio in RATIOS:
        c_fn = ratio * C_FP
        print(f"c_FN/c_FP = {ratio} (c_FN={c_fn}, c_FP={C_FP}, c_esc={C_ESC}) ...")

        for name, (probs_val, probs_test) in probs.items():
            tau_low, tau_high = best_threshold_pair(probs_val, y_val, c_fn, C_FP, C_ESC)
            cost3 = three_way_at_thresholds(probs_test, y_test, tau_low, tau_high, c_fn, C_FP, C_ESC)
            rows.append({"ratio": ratio, "method": name, "fair3way_cost": cost3})

        best_p = (float("inf"), DEFAULT_THRESHOLDS.risk_high)
        for tau_high in val_taus:
            cv = policy_cost_3way(risk_val, sig_val, y_val, float(tau_high), c_fn, C_FP, C_ESC)
            if cv < best_p[0]:
                best_p = (cv, float(tau_high))
        cost_ours_tuned = policy_cost_3way(risk_test, sig_test, y_test, best_p[1], c_fn, C_FP, C_ESC)
        rows.append({"ratio": ratio, "method": "our_fused_policy_tuned", "fair3way_cost": cost_ours_tuned})

    out_path = RESULTS_DIR / "ransmap_cost_sensitivity.csv"
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["ratio", "method", "fair3way_cost"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nWrote {out_path}")

    print("\nSummary: best baseline cost vs our tuned policy cost, per ratio")
    for ratio in RATIOS:
        ratio_rows = [r for r in rows if r["ratio"] == ratio]
        baseline_costs = [r["fair3way_cost"] for r in ratio_rows if r["method"] != "our_fused_policy_tuned"]
        ours = [r["fair3way_cost"] for r in ratio_rows if r["method"] == "our_fused_policy_tuned"][0]
        best_baseline = min(baseline_costs)
        print(f"  ratio={ratio:>4}: best baseline={best_baseline:.3f}, ours_tuned={ours:.3f}, "
              f"ours_wins={ours < best_baseline}")

    return out_path, rows


if __name__ == "__main__":
    run()
