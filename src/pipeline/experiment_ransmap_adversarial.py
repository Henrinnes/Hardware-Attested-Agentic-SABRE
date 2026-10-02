"""
Real feature-space adversarial-robustness experiment against the real
Behavioural CNN agent (Discussion and Limitations: "the behavioural
detector's adversarial robustness is untested" -> a real, measured
result).

Threat model and scope, stated precisely rather than left implicit: an
attacker who controls the guest OS crafts telemetry for the CURRENT
session to evade the behavioural detector, on an otherwise trusted
platform (attestation passes, a=1 -- this experiment is entirely within
the a=1 branch and says nothing new about Proposition 1, which concerns
only the a=0 branches and is untouched by anything here). The only
per-session, telemetry-derived component an attacker can influence is
the Behavioural agent's input feature vector; Semantic and Knowledge
scores are fixed corpus-mean/lookup fills independent of this session's
telemetry (per experiment_ransmap_three_agent.py), so they are not
attack surface for this threat model and are left unperturbed.

Attack: feature-space PGD with Expectation-over-Transformation (EOT) --
gradients averaged over T stochastic MC-Dropout forward passes at each
step, not a single-pass gradient, because a naive single-pass attack
against a stochastic-dropout model is exactly the "obfuscated gradients
give a false sense of security" pitfall (Athalye et al., 2018): it can
report a model as robust only because the naive attack's gradient
estimate is bad, not because the model actually resists a properly
estimated one.

The adversarial (p_b, sigma_b) this produces is then propagated through
the REAL, unmodified peer_consult + CTGAN-retrained fusion MLP forward
pipeline (the same procedure and same code path as
experiment_ransmap_three_agent.py / experiment_ransmap_baselines.py, not
a re-implementation) to get the real final fused (risk, uncertainty) an
attacker would actually achieve, then through the real Zero Trust policy
engine (default thresholds, real Mondrian-conformal prediction sets from
experiment_ransmap_conformal.py's alpha=0.05 calibration) to measure
whether the perturbation flips the OPERATIONAL decision (caught vs.
evaded), not just a raw probability crossing 0.5.

Scope disclosed honestly: this is a feature-space attack (perturbing the
already-extracted feature vector within an L_inf ball, in
standard-deviation units since features are StandardScaler-transformed),
not a problem-space attack (crafting real raw storage/memory-access
telemetry that would produce this perturbation under the collector's own
feature extraction) -- the latter is a materially harder, separate
question this experiment does not answer.
"""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

import numpy as np
import torch

AGENTIC_SABRE_ROOT = Path(os.environ.get("AGENTIC_SABRE_ROOT", "/home/henry_k/Agentic_SABRE"))
sys.path.insert(0, str(AGENTIC_SABRE_ROOT))

import eval_sabre2 as base  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import triage_scoring as ts  # noqa: E402
from policy.conformal import ConformalLabel, ConformalResult  # noqa: E402
from policy.zero_trust import PolicyAction, PolicyThresholds, ZeroTrustPolicyEngine  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
SPLIT = "family_holdout"
SEED = 0
DEFAULT_THRESHOLDS = PolicyThresholds()

T_ATTACK = 8       # stochastic passes per EOT gradient estimate (attack-time)
PGD_STEPS = 10
EPSILONS = [0.1, 0.25, 0.5, 1.0]  # L_inf budget, in std-dev units (features are StandardScaler-transformed)

# Real Mondrian conformal thresholds at alpha=0.05, from
# results/ransmap_conformal_coverage.csv (experiment_ransmap_conformal.py),
# reused directly rather than recomputed, matching this project's existing
# "reuse the real calibration, don't re-derive it" convention.
CONFORMAL_ALPHA = 0.05
Q1, Q0 = ts.conformal_quantiles(0.05)


def conformal_set_from_prob(prob: float) -> ConformalResult:
    inc1 = prob >= 1 - Q1  # ransomware included
    inc0 = prob <= Q0      # benign included
    labels = set()
    if inc1:
        labels.add(ConformalLabel.RANSOMWARE)
    if inc0:
        labels.add(ConformalLabel.BENIGN)
    if not labels:
        labels = {ConformalLabel.BENIGN, ConformalLabel.RANSOMWARE}  # empty set -> treat as ambiguous
    return ConformalResult(frozenset(labels))


def eot_pgd_attack(model, x0: torch.Tensor, epsilon: float, steps=PGD_STEPS, t=T_ATTACK) -> torch.Tensor:
    """Feature-space L_inf PGD with EOT gradient averaging over T stochastic
    MC-Dropout forward passes per step, minimising the model's own predicted
    ransomware probability (evasion objective)."""
    model.to(base.DEVICE)
    model.apply(base._enable_mc)
    step_size = 2.0 * epsilon / steps
    x_orig = x0.clone().detach()
    x = x0.clone().detach()
    for _ in range(steps):
        x.requires_grad_(True)
        passes = [model(x.unsqueeze(1)) for _ in range(t)]
        loss = torch.stack(passes).mean()
        grad = torch.autograd.grad(loss, x)[0]
        with torch.no_grad():
            x = x - step_size * grad.sign()
            x = torch.max(torch.min(x, x_orig + epsilon), x_orig - epsilon)
        x = x.detach()
    return x


def run():
    RESULTS_DIR.mkdir(exist_ok=True)

    print("Loading real agents and real fused-MLP training pipeline (matching experiment_ransmap_three_agent.py) ...")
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

    print("Loading real ransomware-labelled family-holdout test sessions ...")
    X_beh, y, fam = base.load_beh_split(SPLIT, "test")
    ransom_mask = y == 1
    X_ransom = X_beh[ransom_mask]
    fam_ransom = fam[ransom_mask]
    n = len(X_ransom)
    print(f"  {n} real ransomware-labelled test windows")

    Xs_ransom = beh_sc.transform(X_ransom).astype(np.float32)
    Xk_ransom = np.stack([know_lookup(f) for f in fam_ransom]).astype(np.float32)
    p_k_ransom, sig_k_ransom = base.mc_infer_batched(know_m, Xk_ransom)
    p_s_ransom = np.full(n, sem_fill[0], np.float32)
    sig_s_ransom = np.full(n, sem_fill[1], np.float32)

    def to_fused_risk_uncertainty(p_b, sig_b):
        p_s_pc, p_b_pc, p_k_pc = base.peer_consult(p_s_ransom, p_b, p_k_ransom, sig_s_ransom, sig_b, sig_k_ransom)
        X = np.stack([p_s_pc, p_b_pc, p_k_pc, sig_s_ransom, sig_b, sig_k_ransom], axis=1).astype(np.float32)
        risk = base.fuse_mlp(eval_mlp, eval_sc, 1.0, X)
        sig_max = np.stack([sig_b, sig_k_ransom]).max(0)
        return risk, sig_max

    def caught(risk, sig):
        rows = []
        for r, u in zip(risk, sig):
            decision = ZeroTrustPolicyEngine(DEFAULT_THRESHOLDS).decide(
                True, float(r), float(u), conformal_set_from_prob(float(r))
            )
            actions = decision.actions
            rows.append(bool(actions & {PolicyAction.QUARANTINE, PolicyAction.ESCALATE}))
        return np.array(rows)

    print("Scoring ORIGINAL (unperturbed) real ransomware windows through the real pipeline ...")
    p_b_orig, sig_b_orig = base.mc_infer_batched(beh_m, Xs_ransom, T=base.T_MC)
    risk_orig, sig_orig = to_fused_risk_uncertainty(p_b_orig, sig_b_orig)
    caught_orig = caught(risk_orig, sig_orig)
    orig_caught_rate = float(caught_orig.mean())
    print(f"  Original caught rate (quarantine+escalate): {orig_caught_rate:.4f}")

    rows = [{
        "epsilon": 0.0,
        "n_windows": n,
        "orig_caught_rate": orig_caught_rate,
        "adv_caught_rate": orig_caught_rate,
        "evasion_rate": 0.0,
        "mean_uncertainty_orig": float(sig_orig.mean()),
        "mean_uncertainty_adv": float(sig_orig.mean()),
        "mean_uncertainty_evaded_subset": float("nan"),
    }]

    x0 = torch.tensor(Xs_ransom, dtype=torch.float32, device=base.DEVICE)

    for epsilon in EPSILONS:
        print(f"Running EOT-PGD attack, epsilon={epsilon} ({PGD_STEPS} steps, T={T_ATTACK} EOT passes/step) ...")
        x_adv = eot_pgd_attack(beh_m, x0, epsilon)
        Xs_adv = x_adv.cpu().numpy()

        p_b_adv, sig_b_adv = base.mc_infer_batched(beh_m, Xs_adv, T=base.T_MC)
        risk_adv, sig_adv = to_fused_risk_uncertainty(p_b_adv, sig_b_adv)
        caught_adv = caught(risk_adv, sig_adv)
        adv_caught_rate = float(caught_adv.mean())

        was_caught_now_evaded = caught_orig & (~caught_adv)
        evasion_rate = float(was_caught_now_evaded.sum() / max(1, caught_orig.sum()))

        evaded_unc = sig_adv[was_caught_now_evaded]
        mean_unc_evaded = float(evaded_unc.mean()) if len(evaded_unc) else float("nan")

        print(f"  adv caught rate={adv_caught_rate:.4f}  evasion_rate(of originally-caught)={evasion_rate:.4f}"
              f"  mean_uncertainty_adv={sig_adv.mean():.4f}")

        rows.append({
            "epsilon": epsilon,
            "n_windows": n,
            "orig_caught_rate": orig_caught_rate,
            "adv_caught_rate": adv_caught_rate,
            "evasion_rate": evasion_rate,
            "mean_uncertainty_orig": float(sig_orig.mean()),
            "mean_uncertainty_adv": float(sig_adv.mean()),
            "mean_uncertainty_evaded_subset": mean_unc_evaded,
        })

    out_path = RESULTS_DIR / "ransmap_adversarial_robustness.csv"
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    return out_path, rows


if __name__ == "__main__":
    out_path, rows = run()
    print(f"\nWrote {out_path}")
    for row in rows:
        print(row)
