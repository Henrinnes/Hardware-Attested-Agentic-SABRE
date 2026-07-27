"""
Conformal-gate ablation.

Compares the fused policy's trusted-platform, ransomware-like action mix
under two conditions, holding risk/uncertainty/attestation fixed:

  (a) with-conformal:    conformal_result = ConformalResult.from_risk_score(...)
                          (can report an ambiguous {benign, ransomware} set)
  (b) without-conformal:  conformal_result is forced to a single class
                          (whichever side of risk_high the score falls),
                          i.e. the conformal wrapper is disabled

This isolates what the conformal gate buys WP6's Table 1 rule "Pass / High
risk / Low uncertainty / single ransomware class -> Quarantine": without it,
sessions with an ambiguous prediction set can be auto-quarantined purely on
risk + low uncertainty, which the full policy design deliberately withholds.
"""

from __future__ import annotations

import csv
import random
from pathlib import Path

from agentic_sabre.contracts import FusionOutput

from policy.conformal import ConformalLabel, ConformalResult
from policy.zero_trust import PolicyThresholds, ZeroTrustPolicyEngine
from tpm.simulator import TrustedBaseline, TPMSimulator, measure

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
N = 5000
SEED = 42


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


def _forced_single_class(risk_score: float, risk_high: float) -> ConformalResult:
    label = ConformalLabel.RANSOMWARE if risk_score >= risk_high else ConformalLabel.BENIGN
    return ConformalResult(frozenset({label}))


def run():
    rng_a = random.Random(SEED)
    rng_b = random.Random(SEED)  # identical stream so the two conditions see the same samples

    thresholds = PolicyThresholds()
    engine = ZeroTrustPolicyEngine(thresholds)
    baseline = TrustedBaseline(pcr_vector=_trusted_pcr())
    tpm = TPMSimulator(baseline)
    pcr = _trusted_pcr()

    counts_with: dict[str, int] = {}
    counts_without: dict[str, int] = {}
    flips = 0

    for _ in range(N):
        sabre_output = _sample_ransomware(rng_a)
        _ = _sample_ransomware(rng_b)  # keep the two RNG streams aligned

        nonce = tpm.new_nonce()
        quote = tpm.quote(pcr, nonce)
        attestation = tpm.verify(quote, pcr, nonce)

        conformal_with = ConformalResult.from_risk_score(
            sabre_output.prob, tau_low=thresholds.risk_medium, tau_high=thresholds.risk_high
        )
        conformal_without = _forced_single_class(sabre_output.prob, thresholds.risk_high)

        decision_with = engine.decide(
            attestation.passed, sabre_output.prob, sabre_output.uncert, conformal_with
        )
        decision_without = engine.decide(
            attestation.passed, sabre_output.prob, sabre_output.uncert, conformal_without
        )

        for action in sorted(a.value for a in decision_with.actions):
            counts_with[action] = counts_with.get(action, 0) + 1
        for action in sorted(a.value for a in decision_without.actions):
            counts_without[action] = counts_without.get(action, 0) + 1

        if decision_with.actions != decision_without.actions:
            flips += 1

    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / "conformal_ablation.csv"
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["condition", "action", "count", "rate"])
        for action, count in sorted(counts_with.items()):
            writer.writerow(["with_conformal", action, count, count / N])
        for action, count in sorted(counts_without.items()):
            writer.writerow(["without_conformal", action, count, count / N])
        writer.writerow(["both", "flip_rate", flips, flips / N])

    return out_path, counts_with, counts_without, flips


if __name__ == "__main__":
    path, counts_with, counts_without, flips = run()
    print(f"Wrote {path}")
    print("with_conformal:", counts_with)
    print("without_conformal:", counts_without)
    print(f"flip_rate: {flips}/{N} = {flips / N:.4f}")
