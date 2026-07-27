"""
Zero Trust policy engine (WP6).

Fuses four signals into one action, per the project plan's Section 11
decision table:

  - attestation status  (from src/tpm)
  - fused ransomware risk score       (from Agentic SABRE Decision Agent)
  - maximum epistemic uncertainty     (from Agentic SABRE agent score pool)
  - conformal prediction result       (from src/policy/conformal, WP8)

Actions: ALLOW, MONITOR, QUARANTINE, DENY_KEY, ESCALATE, ISOLATE. A single
decision can carry more than one action (e.g. deny key *and* isolate *and*
escalate), so `PolicyDecision.actions` is a set.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import FrozenSet

from .conformal import ConformalResult


class PolicyAction(str, Enum):
    ALLOW = "allow"
    MONITOR = "monitor"
    QUARANTINE = "quarantine"
    DENY_KEY = "deny_key"
    ESCALATE = "escalate"
    ISOLATE = "isolate"


class RiskLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class UncertaintyLevel(str, Enum):
    LOW = "low"
    HIGH = "high"


@dataclass(frozen=True)
class PolicyThresholds:
    """
    Risk/uncertainty cut points used to bucket the continuous SABRE outputs
    into the Low/Medium/High categories the Section 11 table is written in.

    Defaults are placeholders for a fresh, untuned system. WP4/Experiment 5
    (Bayesian TPE triage optimisation) should replace these with thresholds
    tuned on a validation split, following the existing
    `Policies/thresholds.py` budget-based approach in the SABRE baseline.
    """

    risk_medium: float = 0.4
    risk_high: float = 0.7
    uncertainty_high: float = 0.15

    def risk_level(self, risk_score: float) -> RiskLevel:
        if risk_score >= self.risk_high:
            return RiskLevel.HIGH
        if risk_score >= self.risk_medium:
            return RiskLevel.MEDIUM
        return RiskLevel.LOW

    def uncertainty_level(self, uncertainty: float) -> UncertaintyLevel:
        return (
            UncertaintyLevel.HIGH
            if uncertainty >= self.uncertainty_high
            else UncertaintyLevel.LOW
        )


@dataclass(frozen=True)
class PolicyDecision:
    actions: FrozenSet[PolicyAction]
    reason: str
    risk_level: RiskLevel
    uncertainty_level: UncertaintyLevel

    def allows(self, action: PolicyAction) -> bool:
        return action in self.actions


class ZeroTrustPolicyEngine:
    """Deterministic policy fusion per the plan's Section 11 table."""

    def __init__(self, thresholds: PolicyThresholds | None = None):
        self.thresholds = thresholds or PolicyThresholds()

    def decide(
        self,
        attestation_passed: bool,
        risk_score: float,
        uncertainty: float,
        conformal_result: ConformalResult,
    ) -> PolicyDecision:
        risk = self.thresholds.risk_level(risk_score)
        unc = self.thresholds.uncertainty_level(uncertainty)

        if not attestation_passed:
            return self._decide_untrusted(risk, unc, conformal_result)
        return self._decide_trusted(risk, unc, conformal_result)

    # -- Attestation PASS branch (Section 11, rows 1-4) ----------------------
    def _decide_trusted(
        self, risk: RiskLevel, unc: UncertaintyLevel, conformal_result: ConformalResult
    ) -> PolicyDecision:
        if risk is RiskLevel.LOW and unc is UncertaintyLevel.LOW:
            return PolicyDecision(
                frozenset({PolicyAction.ALLOW}),
                "attestation_pass_low_risk_low_uncertainty",
                risk,
                unc,
            )

        if risk is RiskLevel.MEDIUM:
            return PolicyDecision(
                frozenset({PolicyAction.MONITOR}),
                "attestation_pass_medium_risk",
                risk,
                unc,
            )

        if risk is RiskLevel.HIGH and unc is UncertaintyLevel.LOW and conformal_result.is_single_class:
            return PolicyDecision(
                frozenset({PolicyAction.QUARANTINE}),
                "attestation_pass_high_risk_low_uncertainty_single_class",
                risk,
                unc,
            )

        if risk is RiskLevel.HIGH and unc is UncertaintyLevel.HIGH:
            return PolicyDecision(
                frozenset({PolicyAction.ESCALATE}),
                "attestation_pass_high_risk_high_uncertainty_ambiguous",
                risk,
                unc,
            )

        # Low risk but high uncertainty, or any other combination not
        # explicitly tabulated: conservative default is to monitor.
        return PolicyDecision(
            frozenset({PolicyAction.MONITOR}),
            "attestation_pass_untabulated_combination_default_monitor",
            risk,
            unc,
        )

    # -- Attestation FAIL branch (Section 11, rows 5-7) ----------------------
    def _decide_untrusted(
        self, risk: RiskLevel, unc: UncertaintyLevel, conformal_result: ConformalResult
    ) -> PolicyDecision:
        if risk is RiskLevel.HIGH and unc is UncertaintyLevel.LOW:
            return PolicyDecision(
                frozenset({PolicyAction.DENY_KEY, PolicyAction.ISOLATE}),
                "attestation_fail_high_risk_low_uncertainty_ransomware_likely",
                risk,
                unc,
            )

        if risk is RiskLevel.HIGH and unc is UncertaintyLevel.HIGH:
            return PolicyDecision(
                frozenset({PolicyAction.DENY_KEY, PolicyAction.ISOLATE, PolicyAction.ESCALATE}),
                "attestation_fail_high_risk_high_uncertainty_ambiguous_ood",
                risk,
                unc,
            )

        # Any attestation failure at minimum denies sensitive key release
        # (Section 11 row: Fail / Any / Any / Any -> Deny sensitive key release).
        return PolicyDecision(
            frozenset({PolicyAction.DENY_KEY}),
            "attestation_fail_default_deny_key",
            risk,
            unc,
        )
