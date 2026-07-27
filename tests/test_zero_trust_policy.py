from policy.conformal import ConformalResult, ConformalLabel
from policy.zero_trust import PolicyAction, ZeroTrustPolicyEngine


def test_pass_low_risk_low_uncertainty_allows():
    engine = ZeroTrustPolicyEngine()
    conformal = ConformalResult(frozenset({ConformalLabel.BENIGN}))

    decision = engine.decide(
        attestation_passed=True, risk_score=0.05, uncertainty=0.02, conformal_result=conformal
    )

    assert decision.actions == frozenset({PolicyAction.ALLOW})


def test_pass_high_risk_low_uncertainty_single_class_quarantines():
    engine = ZeroTrustPolicyEngine()
    conformal = ConformalResult(frozenset({ConformalLabel.RANSOMWARE}))

    decision = engine.decide(
        attestation_passed=True, risk_score=0.9, uncertainty=0.02, conformal_result=conformal
    )

    assert decision.actions == frozenset({PolicyAction.QUARANTINE})


def test_pass_high_risk_high_uncertainty_escalates_not_autocontain():
    engine = ZeroTrustPolicyEngine()
    conformal = ConformalResult(frozenset({ConformalLabel.BENIGN, ConformalLabel.RANSOMWARE}))

    decision = engine.decide(
        attestation_passed=True, risk_score=0.9, uncertainty=0.9, conformal_result=conformal
    )

    assert decision.actions == frozenset({PolicyAction.ESCALATE})
    assert PolicyAction.QUARANTINE not in decision.actions


def test_fail_any_denies_key():
    engine = ZeroTrustPolicyEngine()
    conformal = ConformalResult(frozenset({ConformalLabel.BENIGN}))

    decision = engine.decide(
        attestation_passed=False, risk_score=0.05, uncertainty=0.02, conformal_result=conformal
    )

    assert PolicyAction.DENY_KEY in decision.actions


def test_fail_high_risk_low_uncertainty_denies_and_isolates():
    engine = ZeroTrustPolicyEngine()
    conformal = ConformalResult(frozenset({ConformalLabel.RANSOMWARE}))

    decision = engine.decide(
        attestation_passed=False, risk_score=0.9, uncertainty=0.02, conformal_result=conformal
    )

    assert decision.actions == frozenset({PolicyAction.DENY_KEY, PolicyAction.ISOLATE})


def test_fail_high_risk_high_uncertainty_denies_isolates_and_escalates():
    engine = ZeroTrustPolicyEngine()
    conformal = ConformalResult(frozenset({ConformalLabel.BENIGN, ConformalLabel.RANSOMWARE}))

    decision = engine.decide(
        attestation_passed=False, risk_score=0.9, uncertainty=0.9, conformal_result=conformal
    )

    assert decision.actions == frozenset(
        {PolicyAction.DENY_KEY, PolicyAction.ISOLATE, PolicyAction.ESCALATE}
    )
