"""
Minimal conformal-result representation used by the Zero Trust policy engine.

WP8/Experiment 11 implements the full Mondrian conformal predictor over the
Decision Agent's calibrated risk score. Until that lands, this module gives
the policy engine (WP6) a stable, typed input shape to depend on, and a
threshold-based stand-in (`ConformalResult.from_risk_score`) so the rest of
the pipeline is runnable end-to-end today.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import FrozenSet


class ConformalLabel(str, Enum):
    BENIGN = "benign"
    RANSOMWARE = "ransomware"


@dataclass(frozen=True)
class ConformalResult:
    """A conformal prediction set: one label (confident), both (ambiguous/OOD),
    or neither (should not happen for a well-calibrated predictor, but modelled
    for completeness as "ambiguous" too)."""

    prediction_set: FrozenSet[ConformalLabel] = field(
        default_factory=lambda: frozenset({ConformalLabel.BENIGN})
    )

    @property
    def is_single_class(self) -> bool:
        return len(self.prediction_set) == 1

    @property
    def is_ambiguous(self) -> bool:
        return len(self.prediction_set) != 1

    @property
    def single_label(self) -> ConformalLabel | None:
        if self.is_single_class:
            return next(iter(self.prediction_set))
        return None

    @staticmethod
    def from_risk_score(risk_score: float, tau_low: float, tau_high: float) -> "ConformalResult":
        """
        Placeholder coverage rule standing in for the Mondrian conformal
        predictor (WP8): scores below tau_low -> {benign}, above tau_high ->
        {ransomware}, in between -> ambiguous {benign, ransomware}.
        """
        if risk_score < tau_low:
            return ConformalResult(frozenset({ConformalLabel.BENIGN}))
        if risk_score >= tau_high:
            return ConformalResult(frozenset({ConformalLabel.RANSOMWARE}))
        return ConformalResult(frozenset({ConformalLabel.BENIGN, ConformalLabel.RANSOMWARE}))
