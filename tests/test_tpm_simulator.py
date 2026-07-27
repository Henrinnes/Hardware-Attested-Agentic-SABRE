from tpm.simulator import TPMSimulator, TrustedBaseline, measure


def _good_pcr_vector():
    return measure(
        firmware_hash="fw-hash-v1",
        secure_boot_state="secure-boot-on",
        vm_policy_hash="vm-policy-hash-v1",
    )


def test_verify_passes_when_pcr_matches_baseline():
    baseline = TrustedBaseline(pcr_vector=_good_pcr_vector())
    tpm = TPMSimulator(baseline)

    current = _good_pcr_vector()
    nonce = tpm.new_nonce()
    quote = tpm.quote(current, nonce)
    result = tpm.verify(quote, current, nonce)

    assert result.passed
    assert result.reason == "pcr_matches_trusted_baseline"


def test_verify_fails_on_pcr_mismatch():
    baseline = TrustedBaseline(pcr_vector=_good_pcr_vector())
    tpm = TPMSimulator(baseline)

    tampered = measure(
        firmware_hash="fw-hash-TAMPERED",
        secure_boot_state="secure-boot-on",
        vm_policy_hash="vm-policy-hash-v1",
    )
    nonce = tpm.new_nonce()
    quote = tpm.quote(tampered, nonce)
    result = tpm.verify(quote, tampered, nonce)

    assert not result.passed
    assert result.reason == "pcr_mismatch_untrusted_platform"


def test_verify_fails_on_replayed_quote_with_wrong_nonce():
    baseline = TrustedBaseline(pcr_vector=_good_pcr_vector())
    tpm = TPMSimulator(baseline)

    current = _good_pcr_vector()
    old_quote = tpm.quote(current, tpm.new_nonce())
    fresh_nonce = tpm.new_nonce()

    result = tpm.verify(old_quote, current, fresh_nonce)

    assert not result.passed
    assert result.reason == "quote_invalid_or_replayed"


def test_key_release_requires_pass_and_low_risk():
    baseline = TrustedBaseline(pcr_vector=_good_pcr_vector())
    tpm = TPMSimulator(baseline)
    current = _good_pcr_vector()
    nonce = tpm.new_nonce()
    quote = tpm.quote(current, nonce)
    attestation = tpm.verify(quote, current, nonce)

    assert tpm.release_key(attestation, risk_score=0.1, risk_threshold=0.5)
    assert not tpm.release_key(attestation, risk_score=0.9, risk_threshold=0.5)
