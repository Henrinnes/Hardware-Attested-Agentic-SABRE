from agentic_sabre.contracts import FusionOutput

from pipeline.integration import HardwareAttestedSABRE
from policy.zero_trust import PolicyAction
from tpm.simulator import TrustedBaseline, measure


def _baseline():
    return TrustedBaseline(
        pcr_vector=measure(
            firmware_hash="fw-hash-v1",
            secure_boot_state="secure-boot-on",
            vm_policy_hash="vm-policy-hash-v1",
        )
    )


def test_trusted_platform_low_risk_allows():
    pipeline = HardwareAttestedSABRE(baseline=_baseline())
    current_pcr = measure(
        firmware_hash="fw-hash-v1",
        secure_boot_state="secure-boot-on",
        vm_policy_hash="vm-policy-hash-v1",
    )
    sabre_output = FusionOutput(prob=0.05, uncert=0.02)

    result = pipeline.evaluate_session(current_pcr, sabre_output)

    assert result.attestation.passed
    assert PolicyAction.ALLOW in result.policy_decision.actions


def test_untrusted_platform_denies_key_regardless_of_risk():
    pipeline = HardwareAttestedSABRE(baseline=_baseline())
    tampered_pcr = measure(
        firmware_hash="fw-hash-TAMPERED",
        secure_boot_state="secure-boot-on",
        vm_policy_hash="vm-policy-hash-v1",
    )
    sabre_output = FusionOutput(prob=0.05, uncert=0.02)

    result = pipeline.evaluate_session(tampered_pcr, sabre_output)

    assert not result.attestation.passed
    assert PolicyAction.DENY_KEY in result.policy_decision.actions


def test_trusted_platform_high_risk_high_uncertainty_escalates():
    pipeline = HardwareAttestedSABRE(baseline=_baseline())
    current_pcr = measure(
        firmware_hash="fw-hash-v1",
        secure_boot_state="secure-boot-on",
        vm_policy_hash="vm-policy-hash-v1",
    )
    sabre_output = FusionOutput(prob=0.95, uncert=0.9)

    result = pipeline.evaluate_session(current_pcr, sabre_output)

    assert result.attestation.passed
    assert PolicyAction.ESCALATE in result.policy_decision.actions
