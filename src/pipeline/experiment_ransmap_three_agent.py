"""
Full three-agent (Semantic+Behavioural+Knowledge -> Decision MLP) real-data
replication on held-out RanSMAP, superseding the Behavioural-CNN-only check
in experiment_ransmap_real.py.

Directly reuses the base framework's own leak-safe cross-dataset fusion
machinery (Agentic_SABRE/eval_sabre2.py) rather than reimplementing it:
Semantic and Knowledge contribute a fixed, label-independent corpus-mean
score (RDset and RansKnow have no real per-sample pairing with RanSMAP),
Behavioural out-of-fold scores carry the only genuine per-sample signal,
and a freshly retrained, CTGAN-augmented Decision MLP fuses all three --
this is the SAME model class that produces the base framework's own cited
headline numbers (AUROC 0.681 family-holdout), not the static pretrained
checkpoint (`decision_fuser_3agent.json`), which is a different, older
fusion head and gives a materially different (lower) number if used
directly. Matching the base framework's actual reported-number procedure
is what makes this a faithful reproduction rather than an inference-only
shortcut that happens to look similar.

No retraining of the Behavioural/Semantic/Knowledge agents themselves --
only the small fusion MLP is (re)trained, exactly as the base framework's
own eval_sabre2.py does, on out-of-fold behavioural scores plus the fixed
corpus-mean fills, then applied purely at inference time to the held-out
family-shifted test split.

Answers Reviewer 3's priority item 2 ("full SABRE pipeline on real data,
not only the Behavioural CNN") and AAAI Discussion Limitation 1.
"""

from __future__ import annotations

import csv
import os
import sys
import statistics
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

AGENTIC_SABRE_ROOT = Path(os.environ.get("AGENTIC_SABRE_ROOT", "/home/henry_k/Agentic_SABRE"))
sys.path.insert(0, str(AGENTIC_SABRE_ROOT))

import eval_sabre2 as base  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from policy.conformal import ConformalResult  # noqa: E402
from policy.zero_trust import PolicyThresholds, ZeroTrustPolicyEngine  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
DEFAULT_THRESHOLDS = PolicyThresholds()
SEEDS = list(range(6))  # matches base framework's K_SEEDS


def build_scored_splits():
    sem_m = base.load_semantic()
    know_m, know_sc = base.load_knowledge()
    _, mlp_sc_ref, _, _ = base.load_decision_mlp()
    know_lookup = base.build_knowledge_lookup(know_m, know_sc)
    sem_fill = base.build_semantic_fill(sem_m)
    sem_fill = (sem_fill[0], float(mlp_sc_ref.mean_[3]))  # match main()'s exact correction

    splits = ["random_stratified", "family_holdout"]
    beh_models = {s: base.load_behavioral(s) for s in splits}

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

    print("Precomputing test-set score matrices (random_stratified, family_holdout) ...")
    split_data = {}
    for split in splits:
        beh_m_s, beh_sc_s = beh_models[split]
        scored = base.score_bk(split, beh_m_s, beh_sc_s, know_m, know_sc, know_lookup,
                                *base.load_decision_mlp()[:3], sem_fill, use_pc=True)
        p_s_pc, p_b_pc, p_k_pc = scored["p_s"], scored["p_b"], scored["p_k"]
        sig_s_s, sig_b_s, sig_k_s = scored["sig_s"], scored["sig_b"], scored["sig_k"]
        X_te_pc = np.stack([p_s_pc, p_b_pc, p_k_pc, sig_s_s, sig_b_s, sig_k_s], axis=1).astype(np.float32)
        split_data[split] = {"y": scored["y"], "X_te_pc": X_te_pc, "sig_max": scored["sig_max"]}

    return X_tr_score, y_tr_score, split_data


def run():
    RESULTS_DIR.mkdir(exist_ok=True)
    X_tr_score, y_tr_score, split_data = build_scored_splits()
    y_te_rs = split_data["random_stratified"]["y"]
    X_te_score = split_data["random_stratified"]["X_te_pc"]

    y_fh = split_data["family_holdout"]["y"]
    X_fh = split_data["family_holdout"]["X_te_pc"]
    uncertainty_fh = split_data["family_holdout"]["sig_max"]

    fh_probs_per_seed = []
    aurocs, auprcs = [], []
    for seed in SEEDS:
        print(f"Training CTGAN-augmented fusion MLP, seed {seed} ...")
        _, _, _, eval_mlp, eval_sc = base.train_mlp_variant(
            X_tr_score, y_tr_score, X_te_score, y_te_rs, aug="ctgan", seed=seed
        )
        probs_fh = base.fuse_mlp(eval_mlp, eval_sc, 1.0, X_fh)
        fh_probs_per_seed.append(probs_fh)
        auroc = roc_auc_score(y_fh, probs_fh)
        auprc = average_precision_score(y_fh, probs_fh)
        aurocs.append(auroc)
        auprcs.append(auprc)
        print(f"  seed {seed}: family-holdout AUROC={auroc:.4f} AUPRC={auprc:.4f}")

    risk_fh = np.mean(np.stack(fh_probs_per_seed), axis=0)  # mean fused risk across seeds
    mean_auroc = statistics.fmean(aurocs)
    std_auroc = statistics.pstdev(aurocs)
    mean_auprc = statistics.fmean(auprcs)

    engine = ZeroTrustPolicyEngine(DEFAULT_THRESHOLDS)
    rows = []
    for attestation_passed in (True, False):
        for is_ransom in (0, 1):
            mask = y_fh == is_ransom
            r, u = risk_fh[mask], uncertainty_fh[mask]
            action_counts: dict[str, int] = {}
            for ri, ui in zip(r, u):
                conformal = ConformalResult.from_risk_score(
                    float(ri), tau_low=DEFAULT_THRESHOLDS.risk_medium, tau_high=DEFAULT_THRESHOLDS.risk_high
                )
                decision = engine.decide(attestation_passed, float(ri), float(ui), conformal)
                key = "+".join(sorted(a.value for a in decision.actions))
                action_counts[key] = action_counts.get(key, 0) + 1
            n_cls = int(mask.sum())
            for key, count in sorted(action_counts.items()):
                rows.append({
                    "attestation_passed": attestation_passed,
                    "class": "ransomware" if is_ransom else "benign",
                    "n": n_cls, "actions": key, "count": count, "rate": count / n_cls,
                })

    out_path = RESULTS_DIR / "ransmap_three_agent_policy_rates.csv"
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["attestation_passed", "class", "n", "actions", "count", "rate"])
        writer.writeheader()
        writer.writerows(rows)

    auroc_path = RESULTS_DIR / "ransmap_three_agent_auroc.csv"
    with open(auroc_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["seed", "auroc", "auprc"])
        writer.writeheader()
        for seed, a, p in zip(SEEDS, aurocs, auprcs):
            writer.writerow({"seed": seed, "auroc": a, "auprc": p})

    return out_path, rows, len(y_fh), mean_auroc, std_auroc, mean_auprc


if __name__ == "__main__":
    out_path, rows, n, mean_auroc, std_auroc, mean_auprc = run()
    print(f"\nWrote {out_path}")
    print(f"n={n} windows, fused Decision MLP AUROC={mean_auroc:.4f}+-{std_auroc:.4f} "
          f"(mean+-std over {len(SEEDS)} seeds) AUPRC={mean_auprc:.4f}")
    print("(paper's cited base-framework figure for this split: AUROC 0.681)")
    for row in rows:
        print(row)
