"""
Real-data replication of the main policy-rate experiment (Table 2): instead
of Gaussian-simulated (risk, uncertainty) populations, this scores genuine
held-out RanSMAP sessions with the base framework's already-trained
Behavioural Agent (CNN, MC-Dropout T=10, family-holdout checkpoint -- the
same conservative unseen-family generalisation scenario whose AUROC of
0.707 this paper already cites from the base framework's own results), then
runs the resulting real (risk, uncertainty) pairs through this paper's
unmodified Zero Trust Policy Engine, crossed with both attestation states.

Deliberately scoped: no retraining, no hyperparameter tuning, and no use of
the cross-dataset (Semantic+Behavioural+Knowledge) leak-safe fusion
machinery behind the base framework's own headline numbers -- this is pure
inference with an existing, already-validated checkpoint on its own native
dataset, held-out families the checkpoint never saw in training.
"""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

AGENTIC_SABRE_ROOT = Path(os.environ.get("AGENTIC_SABRE_ROOT", "/home/henry_k/Agentic_SABRE"))
sys.path.insert(0, str(AGENTIC_SABRE_ROOT))

from Agentic_SABRE.agents.behavioural import BehavioralAgent  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from policy.conformal import ConformalResult  # noqa: E402
from policy.zero_trust import PolicyThresholds, ZeroTrustPolicyEngine  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
SPLIT_DIR = AGENTIC_SABRE_ROOT / "splits" / "family_holdout"
PARQUET = Path(os.environ.get("SABRE_DATA_DIR", "/home/henry_k/Datasets")) / "ransmap_extracted" / "ransmap_train.parquet"
CHECKPOINTS = AGENTIC_SABRE_ROOT / "checkpoints"

FEATURE_COLS = [
    "avg_read_throughput", "avg_write_throughput",
    "read_LBA_variance", "write_LBA_variance",
    "write_entropy_mean", "mem_read_entropy_mean", "mem_write_entropy_mean",
    "mem_readwrite_entropy_mean", "mem_read_GPA_variance",
    "mem_write_GPA_variance", "mem_readwrite_GPA_variance",
    "mem_exec_GPA_variance", "mem_read_count", "mem_write_count",
    "mem_readwrite_count", "mem_exec_count",
]

DEFAULT_THRESHOLDS = PolicyThresholds()


def load_real_scores():
    test_sessions = set(SPLIT_DIR.joinpath("test_sessions.txt").read_text().split())
    df = pd.read_parquet(PARQUET)
    df = df[df["session"].isin(test_sessions)].reset_index(drop=True)
    assert len(df) > 0, "no matching held-out sessions found in parquet"

    agent = BehavioralAgent(
        checkpoint_path=str(CHECKPOINTS / "behavioral_cnn_family_holdout.pt"),
        metadata_path=str(CHECKPOINTS / "metadata.json"),
        scaler_path=str(CHECKPOINTS / "behavioral_scaler_family_holdout.joblib"),
        T=10,
    )
    X = df[FEATURE_COLS].to_numpy(dtype=np.float32)
    outputs = agent.score_batch([{"features": v} for v in X])
    risk = np.array([o.prob for o in outputs])
    uncertainty = np.array([o.uncert for o in outputs])
    label = df["label"].astype(int).to_numpy()
    families = sorted(df["class_name"].unique().tolist())
    return risk, uncertainty, label, families, len(df)


def run():
    RESULTS_DIR.mkdir(exist_ok=True)
    risk, uncertainty, label, families, n_sessions = load_real_scores()
    engine = ZeroTrustPolicyEngine(DEFAULT_THRESHOLDS)

    rows = []
    for attestation_passed in (True, False):
        for is_ransom in (0, 1):
            mask = label == is_ransom
            r, u = risk[mask], uncertainty[mask]
            n = len(r)
            action_counts: dict[str, int] = {}
            for ri, ui in zip(r, u):
                conformal = ConformalResult.from_risk_score(
                    float(ri), tau_low=DEFAULT_THRESHOLDS.risk_medium, tau_high=DEFAULT_THRESHOLDS.risk_high
                )
                decision = engine.decide(attestation_passed, float(ri), float(ui), conformal)
                key = "+".join(sorted(a.value for a in decision.actions))
                action_counts[key] = action_counts.get(key, 0) + 1
            for key, count in sorted(action_counts.items()):
                rows.append({
                    "attestation_passed": attestation_passed,
                    "class": "ransomware" if is_ransom else "benign",
                    "n": n,
                    "actions": key,
                    "count": count,
                    "rate": count / n,
                })

    out_path = RESULTS_DIR / "ransmap_real_policy_rates.csv"
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["attestation_passed", "class", "n", "actions", "count", "rate"])
        writer.writeheader()
        writer.writerows(rows)

    return out_path, rows, n_sessions, families


if __name__ == "__main__":
    path, rows, n_sessions, families = run()
    print(f"Wrote {path}")
    print(f"{n_sessions} real held-out RanSMAP windows, families: {families}")
    for row in rows:
        print(row)
