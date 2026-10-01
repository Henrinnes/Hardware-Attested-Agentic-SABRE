"""
Saves real feature vectors for a t-SNE visualisation of the adversarial
collapse reported in experiment_ransmap_adversarial.py / sec:adversarial:
benign windows, ransomware windows, and the SAME ransomware windows after
the real EOT-PGD attack against the real Behavioural CNN checkpoint, all
in the real 16-D storage/memory-access feature space
(base.BEHAVIOR_COLS), StandardScaler-transformed exactly as the
Behavioural agent consumes it.

Does not need the CTGAN-retrained fusion MLP (unlike
experiment_ransmap_adversarial.py) -- t-SNE here is run directly on the
Behavioural agent's own input space, the space the attack actually
perturbs, not the fused (risk, uncertainty) output. This is a
deliberately different, complementary view: the adversarial-robustness
section already shows the fused DECISION collapses; this shows what the
underlying FEATURE geometry looks like when it does.

Subsamples for tractability and a legible plot (t-SNE on 17k+ points is
slow and unreadable at 2-column figure size); stratified random subsample
with a fixed seed, not cherry-picked.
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

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
SPLIT = "family_holdout"
SEED = 0
N_PER_CLASS = 600          # subsample size per group, for a legible plot
ATTACK_EPSILON = 0.25      # matches sec:adversarial's headline 98.4%-evasion budget
T_ATTACK = 8
PGD_STEPS = 10


def eot_pgd_attack(model, x0: torch.Tensor, epsilon: float, steps=PGD_STEPS, t=T_ATTACK) -> torch.Tensor:
    """Same attack as experiment_ransmap_adversarial.py -- kept identical
    (not re-derived) so the t-SNE picture and the caught-rate numbers in
    sec:adversarial describe the same attack."""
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
    rng = np.random.default_rng(SEED)

    print("Loading real Behavioural CNN checkpoint + scaler ...")
    beh_m, beh_sc = base.load_behavioral(SPLIT)

    print("Loading real family-holdout test windows ...")
    X_beh, y, fam = base.load_beh_split(SPLIT, "test")

    benign_idx = np.where(y == 0)[0]
    ransom_idx = np.where(y == 1)[0]
    benign_sample = rng.choice(benign_idx, size=min(N_PER_CLASS, len(benign_idx)), replace=False)
    ransom_sample = rng.choice(ransom_idx, size=min(N_PER_CLASS, len(ransom_idx)), replace=False)

    Xs_benign = beh_sc.transform(X_beh[benign_sample]).astype(np.float32)
    Xs_ransom = beh_sc.transform(X_beh[ransom_sample]).astype(np.float32)

    print(f"Running real EOT-PGD attack (epsilon={ATTACK_EPSILON}) on the "
          f"{len(ransom_sample)} sampled ransomware windows ...")
    x0 = torch.tensor(Xs_ransom, dtype=torch.float32, device=base.DEVICE)
    x_adv = eot_pgd_attack(beh_m, x0, ATTACK_EPSILON)
    Xs_ransom_adv = x_adv.cpu().numpy()

    out_path = RESULTS_DIR / "ransmap_tsne_features.csv"
    n_features = Xs_benign.shape[1]
    fieldnames = ["group"] + [f"f{i}" for i in range(n_features)]
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for group, arr in [("benign", Xs_benign), ("ransomware", Xs_ransom),
                            ("ransomware_adversarial", Xs_ransom_adv)]:
            for row in arr:
                writer.writerow({"group": group, **{f"f{i}": float(v) for i, v in enumerate(row)}})

    print(f"Wrote {out_path}: {len(Xs_benign)} benign, {len(Xs_ransom)} ransomware, "
          f"{len(Xs_ransom_adv)} ransomware_adversarial, {n_features}-D features")
    return out_path


if __name__ == "__main__":
    run()
