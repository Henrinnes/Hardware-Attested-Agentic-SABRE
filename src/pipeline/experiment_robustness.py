"""
Robustness experiments against the TPM/vTPM simulator and policy engine.

Three attacks/conditions actually exercised against the real code (not
claimed without measurement):

  1. Replay attack: an attacker records a valid (quote, pcr, nonce) from a
     genuine session and replays the quote against a fresh nonce issued for
     a new session. Detection rate over N trials.
  2. Partial PCR corruption: exactly one register (firmware / secure-boot /
     VM-policy) is tampered while the other two remain correct. Detection
     rate per corrupted register.
  3. Evasive ("low-and-slow") ransomware population: risk deliberately
     sampled just under the Medium/High risk boundary (evading a
     risk-threshold-only policy) but with moderately elevated uncertainty
     (novel/unusual behaviour to the model). Compares the full fused
     policy's action mix against a risk-only policy on the same samples.
"""

from __future__ import annotations

import csv
import random
from pathlib import Path

from agentic_sabre.contracts import FusionOutput

from policy.conformal import ConformalResult
from policy.zero_trust import PolicyThresholds, ZeroTrustPolicyEngine
from tpm.simulator import PCRVector, TrustedBaseline, TPMSimulator, measure

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
SEED = 42
N = 5000


def _trusted_pcr():
    return measure(firmware_hash="fw-hash-v1", secure_boot_state="secure-boot-on",
                    vm_policy_hash="vm-policy-hash-v1")


def replay_attack_detection(tpm: TPMSimulator, pcr: PCRVector, n: int) -> float:
    detected = 0
    for _ in range(n):
        genuine_nonce = tpm.new_nonce()
        recorded_quote = tpm.quote(pcr, genuine_nonce)  # attacker records this
        fresh_nonce = tpm.new_nonce()                   # verifier issues a new nonce
        result = tpm.verify(recorded_quote, pcr, fresh_nonce)  # attacker replays old quote
        if not result.passed:
            detected += 1
    return detected / n


def partial_pcr_corruption_detection(tpm: TPMSimulator, n: int) -> dict[str, float]:
    registers = {
        "firmware": dict(firmware_hash="fw-hash-TAMPERED", secure_boot_state="secure-boot-on", vm_policy_hash="vm-policy-hash-v1"),
        "secure_boot": dict(firmware_hash="fw-hash-v1", secure_boot_state="secure-boot-TAMPERED", vm_policy_hash="vm-policy-hash-v1"),
        "vm_policy": dict(firmware_hash="fw-hash-v1", secure_boot_state="secure-boot-on", vm_policy_hash="vm-policy-hash-TAMPERED"),
    }
    rates = {}
    for label, kwargs in registers.items():
        tampered_pcr = measure(**kwargs)
        detected = 0
        for _ in range(n):
            nonce = tpm.new_nonce()
            quote = tpm.quote(tampered_pcr, nonce)
            result = tpm.verify(quote, tampered_pcr, nonce)
            if not result.passed:
                detected += 1
        rates[label] = detected / n
    return rates


def _sample_evasive(rng: random.Random) -> FusionOutput:
    risk = max(0.0, min(1.0, rng.gauss(0.35, 0.05)))       # just under risk_medium=0.4
    uncert = max(0.0, min(1.0, abs(rng.gauss(0.22, 0.06))))  # moderately elevated (novel behaviour)
    return FusionOutput(prob=risk, uncert=uncert)


def evasive_population_comparison(n: int) -> dict:
    rng = random.Random(SEED)
    thresholds = PolicyThresholds()
    engine = ZeroTrustPolicyEngine(thresholds)

    risk_only_counts: dict[str, int] = {}
    fused_counts: dict[str, int] = {}

    for _ in range(n):
        s = _sample_evasive(rng)

        # risk-only: single threshold comparison
        if s.prob >= thresholds.risk_high:
            ro_action = "quarantine"
        elif s.prob >= thresholds.risk_medium:
            ro_action = "monitor"
        else:
            ro_action = "allow"
        risk_only_counts[ro_action] = risk_only_counts.get(ro_action, 0) + 1

        conformal_result = ConformalResult.from_risk_score(
            s.prob, tau_low=thresholds.risk_medium, tau_high=thresholds.risk_high
        )
        decision = engine.decide(True, s.prob, s.uncert, conformal_result)
        for a in decision.actions:
            fused_counts[a.value] = fused_counts.get(a.value, 0) + 1

    return {"risk_only": risk_only_counts, "fused": fused_counts}


def run():
    baseline = TrustedBaseline(pcr_vector=_trusted_pcr())
    tpm = TPMSimulator(baseline)
    pcr = _trusted_pcr()

    replay_rate = replay_attack_detection(tpm, pcr, N)
    corruption_rates = partial_pcr_corruption_detection(tpm, N)
    evasive = evasive_population_comparison(N)

    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / "robustness_experiments.csv"
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["experiment", "condition", "metric", "value"])
        writer.writerow(["replay_attack", "all", "detection_rate", replay_rate])
        for reg, rate in corruption_rates.items():
            writer.writerow(["partial_pcr_corruption", reg, "detection_rate", rate])
        for policy_name, counts in evasive.items():
            for action, count in sorted(counts.items()):
                writer.writerow(["evasive_population", policy_name, action, count / N])

    return out_path, replay_rate, corruption_rates, evasive


if __name__ == "__main__":
    path, replay_rate, corruption_rates, evasive = run()
    print(f"Wrote {path}")
    print("replay_attack detection_rate:", replay_rate)
    print("partial_pcr_corruption:", corruption_rates)
    print("evasive_population:", evasive)
