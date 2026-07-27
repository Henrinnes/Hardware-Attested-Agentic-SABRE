"""
Ablation/baseline comparison (addresses "does fusion actually help?").

Compares four policy variants on the SAME sampled sessions, so the only
thing that differs is which signals each variant is allowed to use:

  1. risk_only            -- buckets fused risk into Low/Med/High; ignores
                              uncertainty, attestation, conformal entirely.
  2. risk_uncertainty      -- the real Zero Trust trusted-branch logic, but
                              attestation is *assumed* to always pass (i.e.
                              behavioural-only Zero Trust, no platform trust).
  3. attestation_only      -- deny_key iff attestation fails; otherwise
                              allow. Ignores risk, uncertainty, conformal.
  4. full_fused            -- the real ZeroTrustPolicyEngine, using the
                              actual ground-truth attestation status.

Reports three safety-relevant metrics per variant, computed on two critical
populations from the threat model (Section 3, Scenario 1 and Scenario 2):

  - unsafe_allow_rate:      fraction of UNTRUSTED-platform, benign-LOOKING
                            sessions (Scenario 1: compromised platform,
                            quiet guest) where the variant allows outright.
                            This is the safety property attestation exists
                            to guarantee: it must be ~0 whenever attestation
                            is actually consulted, and is expected to be
                            high otherwise.
  - missed_ransomware_rate: fraction of TRUSTED-platform, ransomware-like
                            sessions (Scenario 2) where the variant's only
                            action is "allow" (no monitor/quarantine/
                            escalate). Expected to be high for
                            attestation_only, which ignores behaviour
                            entirely, and low for behaviour-aware variants.
  - key_release_denial_accuracy: fraction of all UNTRUSTED-platform sessions
                            (both populations) where deny_key is issued.

Repeated over ten seeds (matching the multi-seed treatment already applied
to Table 2) to report mean +/- std rather than a single stochastic run.
"""

from __future__ import annotations

import csv
import random
import statistics
from pathlib import Path

from agentic_sabre.contracts import FusionOutput

from policy.conformal import ConformalResult
from policy.zero_trust import PolicyAction, PolicyThresholds, ZeroTrustPolicyEngine
from tpm.simulator import TrustedBaseline, TPMSimulator, measure

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
N_PER_CELL = 5000
SEEDS = list(range(10))
VARIANTS = ["risk_only", "risk_uncertainty", "attestation_only", "full_fused"]
METRICS = ["unsafe_allow_rate", "missed_ransomware_rate",
           "key_release_denial_accuracy", "trusted_benign_allow_rate"]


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


def risk_only_policy(sabre_output: FusionOutput, thresholds: PolicyThresholds) -> set[str]:
    if sabre_output.prob >= thresholds.risk_high:
        return {"quarantine"}
    if sabre_output.prob >= thresholds.risk_medium:
        return {"monitor"}
    return {"allow"}


def risk_uncertainty_policy(
    sabre_output: FusionOutput, engine: ZeroTrustPolicyEngine
) -> set[str]:
    conformal_result = ConformalResult.from_risk_score(
        sabre_output.prob, tau_low=engine.thresholds.risk_medium, tau_high=engine.thresholds.risk_high
    )
    decision = engine.decide(
        attestation_passed=True,  # behavioural-only: platform trust not consulted
        risk_score=sabre_output.prob,
        uncertainty=sabre_output.uncert,
        conformal_result=conformal_result,
    )
    return {a.value for a in decision.actions}


def attestation_only_policy(attestation_passed: bool) -> set[str]:
    return {"allow"} if attestation_passed else {"deny_key"}


def full_fused_policy(
    sabre_output: FusionOutput, attestation_passed: bool, engine: ZeroTrustPolicyEngine
) -> set[str]:
    conformal_result = ConformalResult.from_risk_score(
        sabre_output.prob, tau_low=engine.thresholds.risk_medium, tau_high=engine.thresholds.risk_high
    )
    decision = engine.decide(attestation_passed, sabre_output.prob, sabre_output.uncert, conformal_result)
    return {a.value for a in decision.actions}


def _run_once(seed: int) -> dict:
    thresholds = PolicyThresholds()
    engine = ZeroTrustPolicyEngine(thresholds)
    baseline = TrustedBaseline(pcr_vector=_trusted_pcr())
    tpm = TPMSimulator(baseline)
    trusted_pcr = _trusted_pcr()
    untrusted_pcr = _untrusted_pcr()

    rng = random.Random(seed)

    unsafe_allow = {v: 0 for v in VARIANTS}
    missed_ransomware = {v: 0 for v in VARIANTS}
    key_denied_untrusted = {v: 0 for v in VARIANTS}
    trusted_benign_allow = {v: 0 for v in VARIANTS}

    n_untrusted_total = 0
    n_trusted_benign_total = 0

    for population, sampler, pcr, attestation_passed_gt in [
        ("untrusted_benign", _sample_benign, untrusted_pcr, False),
        ("trusted_ransomware", _sample_ransomware, trusted_pcr, True),
        ("untrusted_ransomware", _sample_ransomware, untrusted_pcr, False),
        ("trusted_benign", _sample_benign, trusted_pcr, True),
    ]:
        for _ in range(N_PER_CELL):
            sabre_output = sampler(rng)
            nonce = tpm.new_nonce()
            quote = tpm.quote(pcr, nonce)
            attestation = tpm.verify(quote, pcr, nonce)
            assert attestation.passed == attestation_passed_gt

            actions = {
                "risk_only": risk_only_policy(sabre_output, thresholds),
                "risk_uncertainty": risk_uncertainty_policy(sabre_output, engine),
                "attestation_only": attestation_only_policy(attestation.passed),
                "full_fused": full_fused_policy(sabre_output, attestation.passed, engine),
            }

            if population == "untrusted_benign":
                for v in VARIANTS:
                    if actions[v] == {"allow"}:
                        unsafe_allow[v] += 1

            if population == "trusted_ransomware":
                for v in VARIANTS:
                    if actions[v] == {"allow"}:
                        missed_ransomware[v] += 1

            if population == "trusted_benign":
                n_trusted_benign_total += 1
                for v in VARIANTS:
                    if actions[v] == {"allow"}:
                        trusted_benign_allow[v] += 1

            if not attestation_passed_gt:
                n_untrusted_total += 1
                for v in VARIANTS:
                    if "deny_key" in actions[v]:
                        key_denied_untrusted[v] += 1

    return {
        v: {
            "unsafe_allow_rate": unsafe_allow[v] / N_PER_CELL,
            "missed_ransomware_rate": missed_ransomware[v] / N_PER_CELL,
            "key_release_denial_accuracy": key_denied_untrusted[v] / n_untrusted_total,
            "trusted_benign_allow_rate": trusted_benign_allow[v] / n_trusted_benign_total,
        }
        for v in VARIANTS
    }


def run():
    per_seed = [_run_once(seed) for seed in SEEDS]

    rows = []
    for v in VARIANTS:
        row = {"variant": v, "n_seeds": len(SEEDS)}
        for metric in METRICS:
            values = [result[v][metric] for result in per_seed]
            row[f"{metric}_mean"] = statistics.fmean(values)
            row[f"{metric}_std"] = statistics.pstdev(values)
        rows.append(row)

    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / "ablation_comparison.csv"
    fieldnames = ["variant", "n_seeds"] + [f"{m}_{stat}" for m in METRICS for stat in ("mean", "std")]
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return out_path, rows


if __name__ == "__main__":
    path, rows = run()
    print(f"Wrote {path}")
    for row in rows:
        print(row)
