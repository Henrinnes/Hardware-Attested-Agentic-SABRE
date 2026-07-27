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

Repeated over ten runs (matching the multi-seed treatment already applied
elsewhere) to report mean +/- std rather than a single run. Replay and PCR
corruption use os.urandom internally (via TPMSimulator.new_nonce), so each
run already draws fresh randomness without an explicit seed; the evasive
population is explicitly reseeded per run.
"""

from __future__ import annotations

import csv
import random
import statistics
from pathlib import Path

from agentic_sabre.contracts import FusionOutput

from policy.conformal import ConformalResult
from policy.zero_trust import PolicyThresholds, ZeroTrustPolicyEngine
from tpm.simulator import PCRVector, TrustedBaseline, TPMSimulator, measure

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
SEEDS = list(range(10))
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


def evasive_population_comparison(n: int, seed: int) -> dict:
    rng = random.Random(seed)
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

    return {
        "risk_only_allow": risk_only_counts.get("allow", 0) / n,
        "risk_only_monitor": risk_only_counts.get("monitor", 0) / n,
        "fused_allow": fused_counts.get("allow", 0) / n,
        "fused_monitor": fused_counts.get("monitor", 0) / n,
    }


def run():
    baseline = TrustedBaseline(pcr_vector=_trusted_pcr())
    tpm = TPMSimulator(baseline)
    pcr = _trusted_pcr()

    replay_rates = [replay_attack_detection(tpm, pcr, N) for _ in SEEDS]
    corruption_runs = [partial_pcr_corruption_detection(tpm, N) for _ in SEEDS]
    evasive_runs = [evasive_population_comparison(N, seed) for seed in SEEDS]

    rows = []
    rows.append({
        "experiment": "replay_attack", "condition": "all",
        "mean": statistics.fmean(replay_rates), "std": statistics.pstdev(replay_rates),
        "n_seeds": len(SEEDS),
    })
    for reg in ["firmware", "secure_boot", "vm_policy"]:
        values = [run_[reg] for run_ in corruption_runs]
        rows.append({
            "experiment": "partial_pcr_corruption", "condition": reg,
            "mean": statistics.fmean(values), "std": statistics.pstdev(values),
            "n_seeds": len(SEEDS),
        })
    for key in ["risk_only_allow", "risk_only_monitor", "fused_allow", "fused_monitor"]:
        values = [run_[key] for run_ in evasive_runs]
        rows.append({
            "experiment": "evasive_population", "condition": key,
            "mean": statistics.fmean(values), "std": statistics.pstdev(values),
            "n_seeds": len(SEEDS),
        })

    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / "robustness_experiments.csv"
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["experiment", "condition", "mean", "std", "n_seeds"])
        writer.writeheader()
        writer.writerows(rows)

    return out_path, rows


if __name__ == "__main__":
    path, rows = run()
    print(f"Wrote {path}")
    for row in rows:
        print(row)
