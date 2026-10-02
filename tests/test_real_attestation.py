import hashlib
import os
import shutil
import socket
import struct

import pytest

from tpm.real_attestation import (
    TPMA_DECRYPT,
    TPMA_FIXEDPARENT,
    TPMA_FIXEDTPM,
    TPMA_RESTRICTED,
    TPMA_SIGN,
    ContainmentRecord,
    RealQuote,
    Tpm2ToolsBackend,
    Tpm2Verifier,
    parse_attest,
    parse_pcr_listing,
    parse_public,
)

AK_ATTRS = TPMA_FIXEDTPM | TPMA_FIXEDPARENT | TPMA_RESTRICTED | TPMA_SIGN


def _public(attributes: int, body: bytes = b"\x00" * 16) -> bytes:
    """A minimal TPM2B_PUBLIC: RSA type, SHA-256 nameAlg, given attributes."""
    tpmt = struct.pack(">HHI", 0x0001, 0x000B, attributes) + body
    return struct.pack(">H", len(tpmt)) + tpmt


def test_parse_public_computes_tpm_object_name():
    pub = _public(AK_ATTRS)
    _, attrs, name = parse_public(pub)
    assert attrs == AK_ATTRS
    assert name == "000b" + hashlib.sha256(pub[2:]).hexdigest()


def test_restricted_signing_key_is_accepted_as_ak():
    assert Tpm2Verifier.check_ak_attributes(_public(AK_ATTRS)) is None


def test_unrestricted_signing_key_is_rejected_as_ak():
    weak = AK_ATTRS & ~TPMA_RESTRICTED | TPMA_DECRYPT
    assert Tpm2Verifier.check_ak_attributes(_public(weak)) == "ak_not_restricted_fixed_signing_key"


def test_decrypt_capable_key_is_rejected_as_ak():
    assert Tpm2Verifier.check_ak_attributes(_public(AK_ATTRS | TPMA_DECRYPT)) == "ak_has_decrypt_attribute"


def test_parse_pcr_listing_reads_only_sha256_bank():
    text = """pcrs:
  sha1:
    0 : 0x1111111111111111111111111111111111111111
  sha256:
    0 : 0xABCDEF0000000000000000000000000000000000000000000000000000000000
    15: 0x0000000000000000000000000000000000000000000000000000000000000000
sig: 86bbeb80
"""
    assert parse_pcr_listing(text) == {
        0: "abcdef" + "0" * 58,
        15: "0" * 64,
    }


def test_parse_attest_reads_header_and_clock_info():
    signer, extra = b"\x00\x0b" + b"\x11" * 32, bytes.fromhex("ab" * 16)
    msg = (struct.pack(">IH", 0xFF544347, 0x8018)
           + struct.pack(">H", len(signer)) + signer
           + struct.pack(">H", len(extra)) + extra
           + struct.pack(">QIIB", 123456, 7, 3, 1) + b"\x00" * 8)
    header = parse_attest(msg)
    assert (header.magic, header.type, header.extra_data) == (0xFF544347, 0x8018, extra)
    assert (header.clock, header.reset_count, header.restart_count, header.safe) == (123456, 7, 3, True)


def test_containment_record_persists_until_remediated(tmp_path):
    ek = b"ek-public-area"
    ContainmentRecord(tmp_path / "c.json").contain(ek, "quarantine", reset_count=4)
    reopened = ContainmentRecord(tmp_path / "c.json")  # e.g. after a verifier restart
    assert reopened.entry(ek)["reset_count"] == 4
    assert reopened.entry(b"another-platform") is None
    assert reopened.remediate(ek, "reimaged by operator")
    assert reopened.entry(ek) is None
    assert not reopened.remediate(ek, "again")
    assert [e["event"] for e in ContainmentRecord(tmp_path / "c.json")._load()["history"]] == ["contain", "remediate"]


# -- Against a live swtpm (skipped when none is listening) --------------------

SWTPM_PORT = int(os.environ.get("SWTPM_PORT", "2321"))


def _swtpm_available() -> bool:
    if not shutil.which("tpm2_quote"):
        return False
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("localhost", SWTPM_PORT)) == 0


requires_swtpm = pytest.mark.skipif(not _swtpm_available(), reason="no swtpm on localhost")


@pytest.fixture(scope="module")
def backend(tmp_path_factory):
    return Tpm2ToolsBackend(f"swtpm:host=localhost,port={SWTPM_PORT}",
                            work_dir=tmp_path_factory.mktemp("tpm"))


@requires_swtpm
def test_verifier_judges_quoted_pcrs_not_live_ones(backend):
    backend.attester.reset_pcr(16)
    backend.extend_pcr(16, "genuine")
    expected = backend.read_pcr(16)
    nonce = backend.new_nonce()
    quote = backend.quote([16], nonce)

    # Tampering after the quote must not change the verdict on that quote.
    backend.extend_pcr(16, "tampered-after-quote")
    assert backend.verify(quote, [16], nonce, {16: expected}).passed


@requires_swtpm
def test_replayed_quote_claiming_fresh_nonce_is_rejected(backend):
    old = backend.quote([16], backend.new_nonce())
    fresh = backend.new_nonce()
    replayed = RealQuote(old.message, old.signature, old.pcrs, fresh)
    result = backend.verify(replayed, [16], fresh)
    assert not result.passed
    assert result.reason == "quote_signature_nonce_or_pcr_digest_invalid"


@requires_swtpm
def test_quote_without_tpm_generated_header_is_rejected(backend):
    nonce = backend.new_nonce()
    genuine = backend.quote([16], nonce)
    for header in (b"\x00\x00\x00\x00", struct.pack(">IH", 0xFF544347, 0x8017)):
        altered = RealQuote(header + genuine.message[len(header):], genuine.signature, genuine.pcrs, nonce)
        result = backend.verify(altered, [16], nonce)
        assert not result.passed
        assert result.reason == "not_a_tpm_generated_quote"


@requires_swtpm
def test_contained_platform_fails_attestation_until_remediated(backend, tmp_path):
    verifier = backend.verifier
    verifier.containment = ContainmentRecord(tmp_path / "containment.json")
    try:
        nonce = backend.new_nonce()
        trusted = backend.verify(backend.quote([16], nonce), [16], nonce)
        assert trusted.passed and isinstance(trusted.reset_count, int)

        # Matching PCRs (as after a reboot clears PCR 15) do not restore trust.
        verifier.record_containment("quarantine", trusted)
        nonce = backend.new_nonce()
        result = backend.verify(backend.quote([16], nonce), [16], nonce)
        assert not result.passed
        assert result.reason == "platform_contained_pending_remediation"
        assert verifier.wrap_key(result, os.urandom(32), risk_score=0.1) is None

        assert verifier.record_remediation("reimaged")
        nonce = backend.new_nonce()
        assert backend.verify(backend.quote([16], nonce), [16], nonce).passed
    finally:
        verifier.containment = None


@requires_swtpm
def test_credential_released_to_attester_unwraps_to_same_key(backend):
    nonce = backend.new_nonce()
    attestation = backend.verify(backend.quote([16], nonce), [16], nonce)
    key = os.urandom(32)
    blob = backend.verifier.wrap_key(attestation, key, risk_score=0.1)
    assert backend.attester.activate_credential(blob) == key
    assert backend.verifier.wrap_key(attestation, key, risk_score=0.9) is None
