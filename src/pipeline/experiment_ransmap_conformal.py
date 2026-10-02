"""
Real Mondrian conformal calibration on RanSMAP (Reviewer 3, priority item 3
and the paper's own "Conformal Gate Ablation" prediction: "once the Mondrian
predictor... replaces this placeholder, the ablation should be re-run and
may show a real effect").

Calibrates class-conditional conformal quantile thresholds (the same
mondrian_thresholds/conformal_metrics procedure already implemented and
validated in the base framework's run_ea_ed_experiments.py, E-C experiment)
on the family-holdout split's real, in-distribution VAL set (180 sessions,
train families), then applies them to the same held-out, family-shifted
TEST set (580 sessions, unseen families) already scored for the AAAI
paper's Real-Data Replication section.

This is a genuine calibration-under-distribution-shift test: val and test
are drawn from disjoint family sets, so exchangeability is violated by
construction, exactly the scenario the base framework's own E-C experiment
was designed to probe. We report whatever coverage results honestly,
whether or not it holds at the nominal level.

No retraining, no placeholder: this replaces ConformalResult.from_risk_score
with a real, data-calibrated Mondrian conformal predictor for the trusted-
platform branch of the unmodified Zero Trust Policy Engine, and reports
whether real conformal ambiguity actually changes any policy decision
relative to the paper's threshold-based placeholder (previously 0/5,000
flips, by construction, on simulated data).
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
from policy.conformal import ConformalLabel, ConformalResult  # noqa: E402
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
ALPHAS = [0.01, 0.05, 0.10]  # miscoverage rates -> 99%, 95%, 90% nominal
PRIMARY_ALPHA = 0.05


def _score(agent: BehavioralAgent, df: pd.DataFrame):
    X = df[FEATURE_COLS].to_numpy(dtype=np.float32)
    outputs = agent.score_batch([{"features": v} for v in X])
    risk = np.array([o.prob for o in outputs])
    uncertainty = np.array([o.uncert for o in outputs])
    label = df["label"].astype(int).to_numpy()
    return risk, uncertainty, label


def mondrian_thresholds(probs_cal: np.ndarray, y_cal: np.ndarray, alpha: float):
    idx1, idx0 = y_cal == 1, y_cal == 0
    scores1 = 1.0 - probs_cal[idx1]
    scores0 = probs_cal[idx0]
    n1, n0 = idx1.sum(), idx0.sum()
    q1 = float(np.quantile(scores1, min(1.0, np.ceil((n1 + 1) * (1 - alpha)) / n1)))
    q0 = float(np.quantile(scores0, min(1.0, np.ceil((n0 + 1) * (1 - alpha)) / n0)))
    return q1, q0


def conformal_metrics(probs_test: np.ndarray, y_test: np.ndarray, q1: float, q0: float):
    inc1 = probs_test >= 1 - q1
    inc0 = probs_test <= q0
    detect = inc1 & ~inc0
    benign = inc0 & ~inc1
    ambiguous = inc1 & inc0        # both labels included -- true escalate case
    empty = ~inc1 & ~inc0          # neither label included -- should be rare/never
    correct = (y_test * inc1 + (1 - y_test) * inc0).astype(bool)
    tp = int((detect & (y_test == 1)).sum())
    fp = int((detect & (y_test == 0)).sum())
    return {
        "empirical_coverage": float(correct.mean()),
        "detect_rate": float(detect.mean()),
        "benign_rate": float(benign.mean()),
        "escalate_rate": float(ambiguous.mean()),
        "empty_rate": float(empty.mean()),
        "detect_precision": tp / (tp + fp) if (tp + fp) > 0 else 0.0,
    }, inc1, inc0


def real_conformal_result(inc1: bool, inc0: bool) -> ConformalResult:
    labels = set()
    if inc1:
        labels.add(ConformalLabel.RANSOMWARE)
    if inc0:
        labels.add(ConformalLabel.BENIGN)
    if not labels:
        # Neither included (possible only for small/adversarial calibration
        # sets): treat as ambiguous, per ConformalResult's own docstring.
        labels = {ConformalLabel.BENIGN, ConformalLabel.RANSOMWARE}
    return ConformalResult(frozenset(labels))


def run():
    RESULTS_DIR.mkdir(exist_ok=True)

    val_sessions = set(SPLIT_DIR.joinpath("val_sessions.txt").read_text().split())
    test_sessions = set(SPLIT_DIR.joinpath("test_sessions.txt").read_text().split())
    df = pd.read_parquet(PARQUET)
    val_df = df[df["session"].isin(val_sessions)].reset_index(drop=True)
    test_df = df[df["session"].isin(test_sessions)].reset_index(drop=True)
    assert len(val_df) > 0 and len(test_df) > 0

    agent = BehavioralAgent(
        checkpoint_path=str(CHECKPOINTS / "behavioral_cnn_family_holdout.pt"),
        metadata_path=str(CHECKPOINTS / "metadata.json"),
        scaler_path=str(CHECKPOINTS / "behavioral_scaler_family_holdout.joblib"),
        T=10,
    )
    val_risk, _, val_label = _score(agent, val_df)
    test_risk, test_uncertainty, test_label = _score(agent, test_df)

    # -- Coverage-under-shift diagnostics across alphas (honest report) -----
    coverage_rows = []
    for alpha in ALPHAS:
        q1, q0 = mondrian_thresholds(val_risk, val_label, alpha)
        m, _, _ = conformal_metrics(test_risk, test_label, q1, q0)
        coverage_rows.append({
            "alpha": alpha, "nominal_coverage": round(1 - alpha, 2),
            "empirical_coverage": m["empirical_coverage"],
            "detect_rate": m["detect_rate"], "benign_rate": m["benign_rate"],
            "escalate_rate": m["escalate_rate"], "empty_rate": m["empty_rate"],
            "detect_precision": m["detect_precision"],
            "q1": q1, "q0": q0,
        })
    with open(RESULTS_DIR / "ransmap_conformal_coverage.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(coverage_rows[0].keys()))
        writer.writeheader()
        writer.writerows(coverage_rows)

    # -- Real-vs-placeholder policy-decision flip test, at PRIMARY_ALPHA ----
    q1, q0 = mondrian_thresholds(val_risk, val_label, PRIMARY_ALPHA)
    _, inc1, inc0 = conformal_metrics(test_risk, test_label, q1, q0)

    engine = ZeroTrustPolicyEngine(DEFAULT_THRESHOLDS)
    flips = 0
    flip_examples = []
    action_counts_real: dict[str, int] = {}
    action_counts_placeholder: dict[str, int] = {}
    n = len(test_risk)
    for i in range(n):
        r, u = float(test_risk[i]), float(test_uncertainty[i])
        real_c = real_conformal_result(bool(inc1[i]), bool(inc0[i]))
        placeholder_c = ConformalResult.from_risk_score(
            r, tau_low=DEFAULT_THRESHOLDS.risk_medium, tau_high=DEFAULT_THRESHOLDS.risk_high
        )
        decision_real = engine.decide(True, r, u, real_c)
        decision_placeholder = engine.decide(True, r, u, placeholder_c)
        key_real = "+".join(sorted(a.value for a in decision_real.actions))
        key_placeholder = "+".join(sorted(a.value for a in decision_placeholder.actions))
        action_counts_real[key_real] = action_counts_real.get(key_real, 0) + 1
        action_counts_placeholder[key_placeholder] = action_counts_placeholder.get(key_placeholder, 0) + 1
        if key_real != key_placeholder:
            flips += 1
            if len(flip_examples) < 5:
                flip_examples.append((r, u, key_placeholder, key_real))

    flip_path = RESULTS_DIR / "ransmap_conformal_flips.csv"
    with open(flip_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["metric", "value"])
        writer.writeheader()
        writer.writerow({"metric": "n_test_windows", "value": n})
        writer.writerow({"metric": "n_flips", "value": flips})
        writer.writerow({"metric": "flip_rate", "value": flips / n})
        for k, v in sorted(action_counts_placeholder.items()):
            writer.writerow({"metric": f"placeholder_action[{k}]", "value": v})
        for k, v in sorted(action_counts_real.items()):
            writer.writerow({"metric": f"real_conformal_action[{k}]", "value": v})

    return coverage_rows, flips, n, flip_examples


if __name__ == "__main__":
    coverage_rows, flips, n, flip_examples = run()
    print("Coverage under distribution shift (calibrated on in-distribution val, tested on family-shifted test):")
    for row in coverage_rows:
        print(f"  alpha={row['alpha']}  nominal={row['nominal_coverage']}  "
              f"empirical={row['empirical_coverage']:.4f}  escalate_rate={row['escalate_rate']:.4f}  "
              f"empty_rate={row['empty_rate']:.4f}  detect_precision={row['detect_precision']:.4f}")
    print(f"\nReal-vs-placeholder conformal, alpha={PRIMARY_ALPHA}: {flips}/{n} flips ({flips/n:.4%})")
    for r, u, ph, real in flip_examples:
        print(f"  example: r={r:.3f} u={u:.3f}  placeholder={ph}  real={real}")
