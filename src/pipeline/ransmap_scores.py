"""
Fused (risk, uncertainty) scores on a RanSMAP split, built exactly as
experiment_ransmap_three_agent.py builds them: out-of-fold Behavioural scores
on random_stratified train, corpus-constant Semantic and Knowledge inputs,
peer consultation, and the CTGAN-augmented Decision MLP (seeded), applied to
the split's validation and test windows.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

AGENTIC_SABRE_ROOT = Path(os.environ.get("AGENTIC_SABRE_ROOT", "/home/henry_k/Agentic_SABRE"))
sys.path.insert(0, str(AGENTIC_SABRE_ROOT))

import eval_sabre2 as base  # noqa: E402


@dataclass
class FusedScores:
    risk_val: np.ndarray
    sig_val: np.ndarray
    y_val: np.ndarray
    risk_test: np.ndarray
    sig_test: np.ndarray
    y_test: np.ndarray
    fam_test: np.ndarray


def _score_subset(split, subset, beh_m, beh_sc, know_m, know_lookup, sem_fill):
    X_beh, y, fam = base.load_beh_split(split, subset)
    p_b, sig_b = base.mc_infer_batched(beh_m, beh_sc.transform(X_beh).astype(np.float32))
    p_k, sig_k = base.mc_infer_batched(know_m, np.stack([know_lookup(f) for f in fam]).astype(np.float32))
    n = len(p_b)
    p_s, sig_s = np.full(n, sem_fill[0], np.float32), np.full(n, sem_fill[1], np.float32)
    p_s_pc, p_b_pc, p_k_pc = base.peer_consult(p_s, p_b, p_k, sig_s, sig_b, sig_k)
    X = np.stack([p_s_pc, p_b_pc, p_k_pc, sig_s, sig_b, sig_k], axis=1).astype(np.float32)
    return X, y, np.stack([sig_b, sig_k]).max(0), fam


def _seed_everything(seed: int) -> None:
    """MC-Dropout scoring and CTGAN sampling draw from these generators."""
    import random

    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def fused_scores(split: str = "family_holdout", seed: int = 0) -> FusedScores:
    _seed_everything(seed)
    sem_m = base.load_semantic()
    know_m, know_sc = base.load_knowledge()
    _, mlp_sc_ref, _, _ = base.load_decision_mlp()
    know_lookup = base.build_knowledge_lookup(know_m, know_sc)
    sem_fill = (base.build_semantic_fill(sem_m)[0], float(mlp_sc_ref.mean_[3]))
    beh_m, beh_sc = base.load_behavioral(split)
    beh_m_rs, beh_sc_rs = base.load_behavioral("random_stratified")

    print("Building 6-D OOF training score space (random_stratified) ...")
    p_b_tr, sig_b_tr, y_tr, fam_tr = base.build_oof_behavioural_scores()
    p_k_tr, sig_k_tr = base.mc_infer_batched(know_m, np.stack([know_lookup(f) for f in fam_tr]).astype(np.float32))
    n_tr = len(p_b_tr)
    p_s_tr, sig_s_tr = np.full(n_tr, sem_fill[0], np.float32), np.full(n_tr, sem_fill[1], np.float32)
    p_s_pc, p_b_pc, p_k_pc = base.peer_consult(p_s_tr, p_b_tr, p_k_tr, sig_s_tr, sig_b_tr, sig_k_tr)
    X_tr = np.stack([p_s_pc, p_b_pc, p_k_pc, sig_s_tr, sig_b_tr, sig_k_tr], axis=1).astype(np.float32)

    print("Scoring random_stratified test (for early stopping) ...")
    X_rs, y_rs, _, _ = _score_subset("random_stratified", "test", beh_m_rs, beh_sc_rs, know_m, know_lookup, sem_fill)

    print(f"Training CTGAN-augmented fusion MLP, seed {seed} ...")
    _, _, _, mlp, mlp_sc = base.train_mlp_variant(X_tr, y_tr.astype(np.float32), X_rs, y_rs, aug="ctgan", seed=seed)

    print(f"Scoring val/test subsets of {split} ...")
    X_val, y_val, sig_val, _ = _score_subset(split, "val", beh_m, beh_sc, know_m, know_lookup, sem_fill)
    X_test, y_test, sig_test, fam_test = _score_subset(split, "test", beh_m, beh_sc, know_m, know_lookup, sem_fill)
    return FusedScores(base.fuse_mlp(mlp, mlp_sc, 1.0, X_val), sig_val, y_val,
                       base.fuse_mlp(mlp, mlp_sc, 1.0, X_test), sig_test, y_test, fam_test)
