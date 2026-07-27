"""
Latency breakdown: attestation (nonce + quote + verify) vs. conformal wrapper
vs. policy decision, timed separately, plus the combined end-to-end figure
already reported by experiment_zero_trust_integration.py.
"""

from __future__ import annotations

import csv
import random
import statistics
import time
from pathlib import Path

from agentic_sabre.contracts import FusionOutput

from policy.conformal import ConformalResult
from policy.zero_trust import PolicyThresholds, ZeroTrustPolicyEngine
from tpm.simulator import TrustedBaseline, TPMSimulator, measure

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
N_REPS = 3000
SEED = 42


def _trusted_pcr():
    return measure(
        firmware_hash="fw-hash-v1",
        secure_boot_state="secure-boot-on",
        vm_policy_hash="vm-policy-hash-v1",
    )


def _sample(rng: random.Random) -> FusionOutput:
    if rng.random() < 0.5:
        risk = max(0.0, min(1.0, rng.gauss(0.10, 0.08)))
        uncert = max(0.0, min(1.0, rng.gauss(0.05, 0.04)))
    else:
        risk = max(0.0, min(1.0, rng.gauss(0.85, 0.12)))
        uncert = max(0.0, min(1.0, abs(rng.gauss(0.20, 0.18))))
    return FusionOutput(prob=risk, uncert=uncert)


def _percentiles(values_us: list[float]) -> dict:
    values_us = sorted(values_us)
    n = len(values_us)
    return {
        "n": n,
        "median_us": statistics.median(values_us),
        "mean_us": statistics.fmean(values_us),
        "p95_us": values_us[int(0.95 * n) - 1],
        "p99_us": values_us[int(0.99 * n) - 1],
    }


def run():
    rng = random.Random(SEED)
    baseline = TrustedBaseline(pcr_vector=_trusted_pcr())
    tpm = TPMSimulator(baseline)
    thresholds = PolicyThresholds()
    engine = ZeroTrustPolicyEngine(thresholds)
    pcr = _trusted_pcr()

    attestation_us, conformal_us, policy_us = [], [], []

    for _ in range(N_REPS):
        sabre_output = _sample(rng)

        start = time.perf_counter()
        nonce = tpm.new_nonce()
        quote = tpm.quote(pcr, nonce)
        attestation = tpm.verify(quote, pcr, nonce)
        attestation_us.append((time.perf_counter() - start) * 1e6)

        start = time.perf_counter()
        conformal_result = ConformalResult.from_risk_score(
            sabre_output.prob, tau_low=thresholds.risk_medium, tau_high=thresholds.risk_high
        )
        conformal_us.append((time.perf_counter() - start) * 1e6)

        start = time.perf_counter()
        engine.decide(attestation.passed, sabre_output.prob, sabre_output.uncert, conformal_result)
        policy_us.append((time.perf_counter() - start) * 1e6)

    stats = {
        "attestation": _percentiles(attestation_us),
        "conformal": _percentiles(conformal_us),
        "policy_decision": _percentiles(policy_us),
    }

    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / "latency_breakdown.csv"
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["component", "n", "median_us", "mean_us", "p95_us", "p99_us"])
        for component, s in stats.items():
            writer.writerow([component, s["n"], s["median_us"], s["mean_us"], s["p95_us"], s["p99_us"]])

    return out_path, stats


if __name__ == "__main__":
    path, stats = run()
    print(f"Wrote {path}")
    for component, s in stats.items():
        print(component, s)
