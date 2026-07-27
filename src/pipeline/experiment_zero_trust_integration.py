"""
Experiment 13 (Zero Trust integration) + Experiment 14 (end-to-end overhead),
run against simulated score pools since the trained SABRE Decision Agent
(WP3) is not yet reproduced in this environment (needs RanSMAP, WP2).

Simulates two populations of Decision-Agent outputs (benign-like: low risk,
low uncertainty; ransomware-like: high risk, variable uncertainty), crossed
with attestation pass/fail, and reports:

  1. Policy action rates per (attestation status x population), matching
     the Section 16 "Zero Trust policy table" artefact.
  2. End-to-end latency (attestation verify + policy decision), matching
     the Section 16 "Latency breakdown" artefact.

Outputs:
  results/zero_trust_integration_results.csv
  results/latency_benchmark.csv
"""

from __future__ import annotations

import csv
import random
import statistics
import time
from pathlib import Path

from agentic_sabre.contracts import FusionOutput

from pipeline.integration import HardwareAttestedSABRE
from policy.zero_trust import PolicyThresholds
from tpm.simulator import TrustedBaseline, measure

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
N_PER_CELL = 5000
SEED = 42


def _trusted_pcr():
    return measure(
        firmware_hash="fw-hash-v1",
        secure_boot_state="secure-boot-on",
        vm_policy_hash="vm-policy-hash-v1",
    )


def _untrusted_pcr():
    return measure(
        firmware_hash="fw-hash-TAMPERED",
        secure_boot_state="secure-boot-on",
        vm_policy_hash="vm-policy-hash-v1",
    )


def _sample_benign(rng: random.Random) -> FusionOutput:
    risk = max(0.0, min(1.0, rng.gauss(0.10, 0.08)))
    uncert = max(0.0, min(1.0, rng.gauss(0.05, 0.04)))
    return FusionOutput(prob=risk, uncert=uncert)


def _sample_ransomware(rng: random.Random) -> FusionOutput:
    risk = max(0.0, min(1.0, rng.gauss(0.85, 0.12)))
    uncert = max(0.0, min(1.0, abs(rng.gauss(0.20, 0.18))))
    return FusionOutput(prob=risk, uncert=uncert)


def run_integration_experiment():
    rng = random.Random(SEED)
    baseline = TrustedBaseline(pcr_vector=_trusted_pcr())
    pipeline = HardwareAttestedSABRE(baseline=baseline, thresholds=PolicyThresholds())

    cells = {
        ("trusted", "benign"): (_trusted_pcr(), _sample_benign),
        ("trusted", "ransomware"): (_trusted_pcr(), _sample_ransomware),
        ("untrusted", "benign"): (_untrusted_pcr(), _sample_benign),
        ("untrusted", "ransomware"): (_untrusted_pcr(), _sample_ransomware),
    }

    rows = []
    for (platform, population), (pcr, sampler) in cells.items():
        action_counts: dict[str, int] = {}
        for _ in range(N_PER_CELL):
            sabre_output = sampler(rng)
            result = pipeline.evaluate_session(pcr, sabre_output)
            for action in sorted(a.value for a in result.policy_decision.actions):
                action_counts[action] = action_counts.get(action, 0) + 1
        for action, count in sorted(action_counts.items()):
            rows.append(
                {
                    "platform": platform,
                    "population": population,
                    "action": action,
                    "count": count,
                    "rate": count / N_PER_CELL,
                }
            )

    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / "zero_trust_integration_results.csv"
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["platform", "population", "action", "count", "rate"])
        writer.writeheader()
        writer.writerows(rows)
    return out_path, rows


def run_latency_benchmark(n_reps: int = 2000):
    rng = random.Random(SEED)
    baseline = TrustedBaseline(pcr_vector=_trusted_pcr())
    pipeline = HardwareAttestedSABRE(baseline=baseline, thresholds=PolicyThresholds())
    pcr = _trusted_pcr()

    latencies_us = []
    for _ in range(n_reps):
        sabre_output = _sample_benign(rng) if rng.random() < 0.5 else _sample_ransomware(rng)
        start = time.perf_counter()
        pipeline.evaluate_session(pcr, sabre_output)
        latencies_us.append((time.perf_counter() - start) * 1e6)

    latencies_us.sort()
    stats = {
        "n": n_reps,
        "median_us": statistics.median(latencies_us),
        "mean_us": statistics.fmean(latencies_us),
        "p95_us": latencies_us[int(0.95 * n_reps) - 1],
        "p99_us": latencies_us[int(0.99 * n_reps) - 1],
    }

    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / "latency_benchmark.csv"
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(stats.keys()))
        writer.writeheader()
        writer.writerow(stats)
    return out_path, stats


if __name__ == "__main__":
    integration_path, rows = run_integration_experiment()
    print(f"Wrote {integration_path}")
    for row in rows:
        print(row)

    latency_path, stats = run_latency_benchmark()
    print(f"Wrote {latency_path}")
    print(stats)
