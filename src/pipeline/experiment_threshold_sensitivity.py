"""
Threshold sensitivity sweep for the Zero Trust policy engine.

Varies `uncertainty_high` (the Low/High uncertainty cut point, Section 11)
over a grid and reports how the trusted-platform, ransomware-like action
mix shifts between quarantine (auto-contain) and escalate (human review),
holding the risk thresholds fixed. This is the untuned-defaults counterpart
to WP4/Experiment 5 (Bayesian TPE threshold optimisation), which will
replace this grid with a validation-set-tuned threshold once WP2/WP3 land.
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
N_PER_POINT = 5000
SEED = 42
UNCERTAINTY_GRID = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]


def _trusted_pcr():
    return measure(
        firmware_hash="fw-hash-v1",
        secure_boot_state="secure-boot-on",
        vm_policy_hash="vm-policy-hash-v1",
    )


def _sample_ransomware(rng: random.Random) -> FusionOutput:
    risk = max(0.0, min(1.0, rng.gauss(0.85, 0.12)))
    uncert = max(0.0, min(1.0, abs(rng.gauss(0.20, 0.18))))
    return FusionOutput(prob=risk, uncert=uncert)


def run():
    rows = []
    for uncertainty_high in UNCERTAINTY_GRID:
        rng = random.Random(SEED)
        baseline = TrustedBaseline(pcr_vector=_trusted_pcr())
        thresholds = PolicyThresholds(uncertainty_high=uncertainty_high)
        pipeline = HardwareAttestedSABRE(baseline=baseline, thresholds=thresholds)
        pcr = _trusted_pcr()

        action_counts: dict[str, int] = {}
        for _ in range(N_PER_POINT):
            sabre_output = _sample_ransomware(rng)
            result = pipeline.evaluate_session(pcr, sabre_output)
            for action in sorted(a.value for a in result.policy_decision.actions):
                action_counts[action] = action_counts.get(action, 0) + 1

        for action, count in sorted(action_counts.items()):
            rows.append(
                {
                    "uncertainty_high": uncertainty_high,
                    "action": action,
                    "count": count,
                    "rate": count / N_PER_POINT,
                }
            )

    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / "threshold_sensitivity.csv"
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["uncertainty_high", "action", "count", "rate"])
        writer.writeheader()
        writer.writerows(rows)
    return out_path, rows


if __name__ == "__main__":
    path, rows = run()
    print(f"Wrote {path}")
    for row in rows:
        print(row)
