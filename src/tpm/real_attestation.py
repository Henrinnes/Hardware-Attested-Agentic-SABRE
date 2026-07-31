"""
Real TPM 2.0 attestation backend via swtpm + tpm2-tools (WP9), swapped in
for TPMSimulator exactly as its own docstring says it should be: callers
depend only on the measure/quote/verify/release-key contract, not on how
it is implemented.

Requires a running swtpm instance (see scripts/install_swtpm_unprivileged.sh
for an unprivileged install) and tpm2-tools on PATH. All TPM interaction is
via subprocess calls to the real tpm2-tools CLI -- no TPM protocol is
reimplemented here, so correctness rests on tpm2-tools' own, independently
audited implementation, not on us.

Known swtpm/tpm2-tools interop quirk this module works around: tpm2_create
reloads its parent context internally and does not flush it afterward, so
repeated create/load cycles exhaust the TPM's (small, e.g. 3-slot)
transient object memory unless explicitly flushed between steps. Every
public method here flushes transient handles before returning.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Optional


class Tpm2ToolsError(RuntimeError):
    """A tpm2-tools subprocess call failed; message includes its stderr."""


@dataclass(frozen=True)
class RealQuote:
    """A real, signed TPM2_Quote: PCR digest + nonce + RSA signature."""

    message_path: Path
    signature_path: Path
    pcrs_path: Path
    nonce: str


@dataclass(frozen=True)
class RealAttestationResult:
    passed: bool
    reason: str


class Tpm2ToolsBackend:
    """
    Real drop-in for TPMSimulator, backed by an actual TPM 2.0 command
    sequence against swtpm via tpm2-tools.

    Usage mirrors the simulator:
        tpm = Tpm2ToolsBackend(tcti="swtpm:host=localhost,port=2321")
        tpm.extend_pcr(0, "measured-firmware-v1")
        nonce = tpm.new_nonce()
        quote = tpm.quote(pcr_indices=[0], nonce=nonce)
        result = tpm.verify(quote, pcr_indices=[0], nonce=nonce)
        allowed = tpm.release_key(result, risk_score=0.2, risk_threshold=0.5)
    """

    def __init__(self, tcti: str, work_dir: Optional[Path] = None):
        self.tcti = tcti
        self._work_dir = Path(work_dir) if work_dir else Path(tempfile.mkdtemp(prefix="tpm2_"))
        self._work_dir.mkdir(parents=True, exist_ok=True)
        self._ak_ctx = self._work_dir / "ak.ctx"
        self._ak_pem = self._work_dir / "ak.pem"
        self._primary_ctx = self._work_dir / "primary.ctx"
        self._ensure_ak()

    def _run(self, *args: str) -> str:
        proc = subprocess.run(
            list(args), capture_output=True, text=True, timeout=30
        )
        if proc.returncode != 0:
            raise Tpm2ToolsError(f"{' '.join(args)}\n{proc.stderr}")
        return proc.stdout

    def _flush(self) -> None:
        subprocess.run(
            ["tpm2_flushcontext", "-t", "-T", self.tcti],
            capture_output=True, text=True, timeout=30,
        )

    def _ensure_ak(self) -> None:
        """Create (or reuse, if already present) a persistent attestation key."""
        if self._ak_ctx.exists() and self._ak_pem.exists():
            return
        priv = self._work_dir / "ak.priv"
        pub = self._work_dir / "ak.pub"
        self._run("tpm2_createprimary", "-T", self.tcti, "-C", "o", "-c", str(self._primary_ctx), "-Q")
        self._flush()
        self._run("tpm2_create", "-T", self.tcti, "-C", str(self._primary_ctx),
                   "-u", str(pub), "-r", str(priv), "-Q")
        self._flush()
        self._run("tpm2_load", "-T", self.tcti, "-C", str(self._primary_ctx),
                   "-u", str(pub), "-r", str(priv), "-c", str(self._ak_ctx), "-Q")
        self._flush()
        self._run("tpm2_readpublic", "-T", self.tcti, "-c", str(self._ak_ctx),
                   "-o", str(self._ak_pem), "-f", "pem", "-Q")
        self._flush()

    @staticmethod
    def new_nonce() -> str:
        return os.urandom(16).hex()

    def extend_pcr(self, index: int, measurement: str) -> None:
        """Real TPM2_PCR_Extend: measurement is hashed and folded into PCR[index]."""
        import hashlib
        digest = hashlib.sha256(measurement.encode("utf-8")).hexdigest()
        self._run("tpm2_pcrextend", "-T", self.tcti, f"{index}:sha256={digest}")
        self._flush()

    def read_pcr(self, index: int) -> str:
        out = self._run("tpm2_pcrread", "-T", self.tcti, f"sha256:{index}")
        self._flush()
        # Parse the hex value from tpm2_pcrread's YAML-ish output.
        for line in out.splitlines():
            line = line.strip()
            if line.startswith(f"{index} :"):
                return line.split(":", 1)[1].strip().lower().replace("0x", "")
        raise Tpm2ToolsError(f"could not parse PCR {index} from: {out}")

    def quote(self, pcr_indices: Iterable[int], nonce: str) -> RealQuote:
        idx_list = ",".join(str(i) for i in pcr_indices)
        msg = self._work_dir / f"quote_{nonce}.msg"
        sig = self._work_dir / f"quote_{nonce}.sig"
        pcrs = self._work_dir / f"quote_{nonce}.pcrs"
        self._run("tpm2_quote", "-T", self.tcti, "-c", str(self._ak_ctx),
                   "-l", f"sha256:{idx_list}", "-q", nonce,
                   "-m", str(msg), "-s", str(sig), "-o", str(pcrs), "-g", "sha256", "-Q")
        self._flush()
        return RealQuote(message_path=msg, signature_path=sig, pcrs_path=pcrs, nonce=nonce)

    def verify(self, quote: RealQuote, pcr_indices: Iterable[int], nonce: str,
               expected_pcr_hex: Optional[Dict[int, str]] = None) -> RealAttestationResult:
        """
        Independently verify a quote: signature validity (via tpm2_checkquote,
        which itself checks the nonce is bound into the signed message) AND,
        if given, that each measured PCR matches an expected trusted value --
        the real-hardware analogue of TrustedBaseline.matches().
        """
        if nonce != quote.nonce:
            return RealAttestationResult(False, "nonce mismatch (replay)")
        try:
            self._run("tpm2_checkquote", "-u", str(self._ak_pem),
                      "-m", str(quote.message_path), "-s", str(quote.signature_path),
                      "-f", str(quote.pcrs_path), "-q", nonce)
        except Tpm2ToolsError as e:
            return RealAttestationResult(False, f"signature/nonce check failed: {e}")

        if expected_pcr_hex:
            for idx, expected in expected_pcr_hex.items():
                actual = self.read_pcr(idx)
                if actual.lower() != expected.lower():
                    return RealAttestationResult(False, f"PCR {idx} mismatch (tampered)")
        return RealAttestationResult(True, "quote and PCR state verified")

    def release_key(self, attestation: RealAttestationResult, risk_score: float,
                     risk_threshold: float = 0.5) -> bool:
        return attestation.passed and risk_score < risk_threshold

    def timed_quote_roundtrip(self, pcr_indices: Iterable[int] = (0,)) -> float:
        """Wall-clock seconds for a full real quote+verify round-trip."""
        nonce = self.new_nonce()
        t0 = time.perf_counter()
        q = self.quote(pcr_indices, nonce)
        self.verify(q, pcr_indices, nonce)
        return time.perf_counter() - t0
