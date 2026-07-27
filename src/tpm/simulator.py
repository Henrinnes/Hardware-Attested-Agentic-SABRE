"""
TPM/vTPM trust layer simulator (WP5).

Models the security decision functions a real TPM 2.0 / vTPM provides,
without pretending to be a full hardware TPM (per project plan Section 10):

  - PCR vector: measured platform state (firmware, boot, VM policy hashes).
  - Trusted baseline: known-good platform profile held by the verifier.
  - Quote: signed/hashed evidence of the current PCR state, bound to a nonce
    to prevent replay.
  - Verifier: checks a quote against the trusted baseline.
  - Key release: gates access to a workload secret on attestation + risk.

Swappable for `swtpm`/`tpm2-tools` or a Raspberry Pi + TPM 2.0 module later
(WP9) without changing any calling code, since callers only depend on the
dataclasses and `TPMSimulator` interface below.
"""

from __future__ import annotations

import hashlib
import hmac
import os
from dataclasses import dataclass, field
from typing import Dict, Optional


PCRIndex = int

# Conventional PCR roles used throughout this project (not a real TPM PCR
# allocation policy, just a simulation convention documented here once).
PCR_FIRMWARE = 0
PCR_SECURE_BOOT = 7
PCR_VM_POLICY = 11


@dataclass(frozen=True)
class PCRVector:
    """Measured platform state: PCR index -> hash digest (hex string)."""

    registers: Dict[PCRIndex, str] = field(default_factory=dict)

    def digest(self) -> str:
        """Stable combined digest of all registers, sorted by index."""
        h = hashlib.sha256()
        for idx in sorted(self.registers):
            h.update(idx.to_bytes(4, "big"))
            h.update(self.registers[idx].encode("utf-8"))
        return h.hexdigest()

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PCRVector):
            return NotImplemented
        return self.digest() == other.digest()


def measure(firmware_hash: str, secure_boot_state: str, vm_policy_hash: str,
            extra: Optional[Dict[PCRIndex, str]] = None) -> PCRVector:
    """Build a PCR vector from platform measurements."""
    registers = {
        PCR_FIRMWARE: firmware_hash,
        PCR_SECURE_BOOT: secure_boot_state,
        PCR_VM_POLICY: vm_policy_hash,
    }
    if extra:
        registers.update(extra)
    return PCRVector(registers=registers)


@dataclass(frozen=True)
class TrustedBaseline:
    """Known-good platform profile, stored by the verifier out-of-band."""

    pcr_vector: PCRVector
    label: str = "trusted-baseline"

    def matches(self, candidate: PCRVector) -> bool:
        return self.pcr_vector.digest() == candidate.digest()


@dataclass(frozen=True)
class Quote:
    """Nonce-bound evidence of the current PCR state: quote = H(PCR || nonce)."""

    pcr_digest: str
    nonce: str
    value: str

    @staticmethod
    def create(pcr_vector: PCRVector, nonce: str) -> "Quote":
        digest = pcr_vector.digest()
        value = hashlib.sha256(f"{digest}:{nonce}".encode("utf-8")).hexdigest()
        return Quote(pcr_digest=digest, nonce=nonce, value=value)

    def is_valid_for(self, pcr_vector: PCRVector, nonce: str) -> bool:
        expected = hashlib.sha256(
            f"{pcr_vector.digest()}:{nonce}".encode("utf-8")
        ).hexdigest()
        return hmac.compare_digest(expected, self.value)


@dataclass(frozen=True)
class AttestationResult:
    """Outcome of verifying a quote against the trusted baseline."""

    passed: bool
    reason: str
    pcr_digest: str


class TPMSimulator:
    """
    Ties measurement, quoting, verification, and key release together.

    Usage:
        tpm = TPMSimulator(baseline)
        nonce = tpm.new_nonce()
        quote = tpm.quote(current_pcr_vector, nonce)
        result = tpm.verify(quote, current_pcr_vector, nonce)
        allowed = tpm.release_key(result, risk_score=0.2, risk_threshold=0.5)
    """

    def __init__(self, baseline: TrustedBaseline):
        self.baseline = baseline

    @staticmethod
    def new_nonce() -> str:
        return os.urandom(16).hex()

    def quote(self, pcr_vector: PCRVector, nonce: str) -> Quote:
        return Quote.create(pcr_vector, nonce)

    def verify(self, quote: Quote, pcr_vector: PCRVector, nonce: str) -> AttestationResult:
        if not quote.is_valid_for(pcr_vector, nonce):
            return AttestationResult(
                passed=False,
                reason="quote_invalid_or_replayed",
                pcr_digest=pcr_vector.digest(),
            )
        if not self.baseline.matches(pcr_vector):
            return AttestationResult(
                passed=False,
                reason="pcr_mismatch_untrusted_platform",
                pcr_digest=pcr_vector.digest(),
            )
        return AttestationResult(
            passed=True,
            reason="pcr_matches_trusted_baseline",
            pcr_digest=pcr_vector.digest(),
        )

    def release_key(
        self,
        attestation: AttestationResult,
        risk_score: float,
        risk_threshold: float = 0.5,
    ) -> bool:
        """Release the workload secret only if attestation passed and risk is low."""
        return attestation.passed and risk_score < risk_threshold
