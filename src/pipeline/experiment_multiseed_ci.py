"""
Re-runs the main Zero Trust integration experiment (Table 2) across 10 seeds
to report mean +/- std instead of a single-run point estimate, addressing
the "false precision" concern: a single simulation run's percentages (e.g.
99.44%) imply more precision than a stochastic simulation warrants.
"""

from __future__ import annotations

import csv
import random
import statistics
from pathlib import Path

from agentic_sabre.contracts import FusionOutput

from pipeline.integration import HardwareAttestedSABRE
from policy.zero_trust import PolicyThresholds
from tpm.simulator import TrustedBaseline, measure

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
N_PER_CELL = 5000
SEEDS = list(range(10))


def _trusted_pcr():
    return measure(firmware_hash="fw-hash-v1", secure_boot_state="secure-boot-on",
                    vm_policy_hash="vm-policy-hash-v1")


def _untrusted_pcr():
    return measure(firmware_hash="fw-hash-TAMPERED", secure_boot_state="secure-boot-on",
                    vm_policy_hash="vm-policy-hash-v1")


def _sample_benign(rng: random.Random) -> FusionOutput:
    risk = max(0.0, min(1.0, rng.gauss(0.10, 0.08)))
    uncert = max(0.0, min(1.0, rng.gauss(0.05, 0.04)))
    return FusionOutput(prob=risk, uncert=uncert)


def _sample_ransomware(rng: random.Random) -> FusionOutput:
    risk = max(0.0, min(1.0, rng.gauss(0.85, 0.12)))
    uncert = max(0.0, min(1.0, abs(rng.gauss(0.20, 0.18))))
    return FusionOutput(prob=risk, uncert=uncert)


def run():
    cells = {
        ("trusted", "benign"): (_trusted_pcr(), _sample_benign),
        ("trusted", "ransomware"): (_trusted_pcr(), _sample_ransomware),
        ("untrusted", "ransomware"): (_untrusted_pcr(), _sample_ransomware),
    }

    per_seed_rates: dict[tuple, dict[str, float]] = {k: {} for k in cells}

    for seed in SEEDS:
        rng = random.Random(seed)
        baseline = TrustedBaseline(pcr_vector=_trusted_pcr())
        pipeline = HardwareAttestedSABRE(baseline=baseline, thresholds=PolicyThresholds())

        for cell_key, (pcr, sampler) in cells.items():
            action_counts: dict[str, int] = {}
            for _ in range(N_PER_CELL):
                sabre_output = sampler(rng)
                result = pipeline.evaluate_session(pcr, sabre_output)
                for action in {a.value for a in result.policy_decision.actions}:
                    action_counts[action] = action_counts.get(action, 0) + 1
            for action, count in action_counts.items():
                per_seed_rates[cell_key].setdefault(action, []).append(count / N_PER_CELL)

    rows = []
    for (platform, population), action_rates in per_seed_rates.items():
        for action, rates in action_rates.items():
            rows.append({
                "platform": platform,
                "population": population,
                "action": action,
                "mean_rate": statistics.fmean(rates),
                "std_rate": statistics.pstdev(rates) if len(rates) > 1 else 0.0,
                "n_seeds": len(rates),
            })

    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / "multiseed_ci.csv"
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["platform", "population", "action", "mean_rate", "std_rate", "n_seeds"])
        writer.writeheader()
        writer.writerows(rows)

    return out_path, rows


if __name__ == "__main__":
    path, rows = run()
    print(f"Wrote {path}")
    for row in sorted(rows, key=lambda r: (r["platform"], r["population"], r["action"])):
        print(row)
