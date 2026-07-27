"""
End-to-end Hardware-Attested Agentic SABRE pipeline (WP6/Experiment 13).

Implements the Section 10 pseudo-flow:

  1. Generate trusted baseline PCR vector.               (src/tpm, offline)
  2. For each simulated VM session, generate current PCR vector.
  3. Verify current PCR vector against baseline using a nonce-bound quote.
  4. Run Agentic SABRE on the behavioural window to get risk and uncertainty.
  5. Apply the conformal wrapper (placeholder until WP8 lands).
  6. Execute the Zero Trust policy: fuse attestation + risk + uncertainty +
     conformal result into the final action.

This module only depends on the `FusionOutput` shape from the existing
`agentic_sabre.contracts` module, so swapping in the real trained Decision
Agent (WP3) requires no changes here -- just pass its `FusionOutput` in.
"""

from __future__ import annotations

from dataclasses import dataclass

from agentic_sabre.contracts import FusionOutput

from policy.conformal import ConformalResult
from policy.zero_trust import PolicyDecision, PolicyThresholds, ZeroTrustPolicyEngine
from tpm.simulator import AttestationResult, PCRVector, TPMSimulator, TrustedBaseline


@dataclass(frozen=True)
class EndToEndResult:
    attestation: AttestationResult
    sabre_output: FusionOutput
    conformal_result: ConformalResult
    policy_decision: PolicyDecision


class HardwareAttestedSABRE:
    """Wires the TPM trust layer and the Zero Trust policy engine around an
    existing Agentic SABRE fusion output."""

    def __init__(
        self,
        baseline: TrustedBaseline,
        thresholds: PolicyThresholds | None = None,
    ):
        self.tpm = TPMSimulator(baseline)
        self.policy = ZeroTrustPolicyEngine(thresholds)

    def evaluate_session(
        self,
        current_pcr_vector: PCRVector,
        sabre_output: FusionOutput,
    ) -> EndToEndResult:
        nonce = self.tpm.new_nonce()
        quote = self.tpm.quote(current_pcr_vector, nonce)
        attestation = self.tpm.verify(quote, current_pcr_vector, nonce)

        conformal_result = ConformalResult.from_risk_score(
            sabre_output.prob,
            tau_low=self.policy.thresholds.risk_medium,
            tau_high=self.policy.thresholds.risk_high,
        )

        decision = self.policy.decide(
            attestation_passed=attestation.passed,
            risk_score=sabre_output.prob,
            uncertainty=sabre_output.uncert,
            conformal_result=conformal_result,
        )

        return EndToEndResult(
            attestation=attestation,
            sabre_output=sabre_output,
            conformal_result=conformal_result,
            policy_decision=decision,
        )
