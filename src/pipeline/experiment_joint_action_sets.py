"""
Joint action-SET distribution (not marginal per-action rates) for the main
2x2 (platform x population) design, addressing the critique that marginal
rates don't reveal co-occurrence structure (e.g. how many sessions get
exactly {deny_key}, vs {deny_key, isolate}, vs {deny_key, isolate, escalate}).
"""

from __future__ import annotations

import csv
import random
from pathlib import Path

from agentic_sabre.contracts import FusionOutput

from pipeline.integration import HardwareAttestedSABRE
from policy.zero_trust import PolicyThresholds
from tpm.simulator import TrustedBaseline, measure

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
N_PER_CELL = 5000
SEED = 42


def _trusted_pcr():
    return measure(firmware_hash="fw-hash-v1", secure_boot_state="secure-boot-on",
                    vm_policy_hash="vm-policy-hash-v1")


def _untrusted_pcr():
    return measure(firmware_hash="fw-hash-TAMPERED", secure_boot_state="secure-boot-on",
                    vm_policy_hash="vm-policy-hash-v1")


def _sample_benign(rng):
    risk = max(0.0, min(1.0, rng.gauss(0.10, 0.08)))
    uncert = max(0.0, min(1.0, rng.gauss(0.05, 0.04)))
    return FusionOutput(prob=risk, uncert=uncert)


def _sample_ransomware(rng):
    risk = max(0.0, min(1.0, rng.gauss(0.85, 0.12)))
    uncert = max(0.0, min(1.0, abs(rng.gauss(0.20, 0.18))))
    return FusionOutput(prob=risk, uncert=uncert)


def run():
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
        set_counts: dict[str, int] = {}
        for _ in range(N_PER_CELL):
            sabre_output = sampler(rng)
            result = pipeline.evaluate_session(pcr, sabre_output)
            action_set = "+".join(sorted(a.value for a in result.policy_decision.actions))
            set_counts[action_set] = set_counts.get(action_set, 0) + 1
        for action_set, count in sorted(set_counts.items(), key=lambda kv: -kv[1]):
            rows.append({
                "platform": platform, "population": population,
                "action_set": action_set, "count": count, "rate": count / N_PER_CELL,
            })

    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / "joint_action_sets.csv"
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["platform", "population", "action_set", "count", "rate"])
        writer.writeheader()
        writer.writerows(rows)
    return out_path, rows


if __name__ == "__main__":
    path, rows = run()
    print(f"Wrote {path}")
    for row in rows:
        print(row)
