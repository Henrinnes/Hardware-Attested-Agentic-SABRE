"""
Real TPM 2.0 attestation backend via swtpm + tpm2-tools (WP9), swapped in
for TPMSimulator exactly as its own docstring says it should be: callers
depend only on the measure/quote/verify/release-key contract, not on how
it is implemented.

All TPM interaction is via subprocess calls to the real tpm2-tools CLI -- no
TPM protocol is reimplemented here, so correctness rests on tpm2-tools' own,
independently audited implementation, not on us.

The backend is split along the real trust boundary:

  - `Tpm2Attester` runs on the platform being attested and is the only
    party that talks to its TPM. It runs commands through a `Runner`, so
    the TPM can be local (`LocalRunner`, e.g. a host swtpm) or inside a
    VM (`SshRunner`, e.g. a QEMU guest's vTPM at /dev/tpmrm0).
  - `Tpm2Verifier` runs on the relying party. It never reads the
    attester's TPM: everything it decides is derived from the signed
    quote, the attestation key's public area, and the trusted baseline.

Attestation key (AK) requirements, checked by the verifier at enrollment:

  - The AK is a *restricted* signing key (`tpm2_createak`). A restricted key
    refuses to sign any externally supplied data that begins with
    TPM_GENERATED_VALUE, so it cannot sign a fabricated TPMS_ATTEST; an
    unrestricted key can, which makes its "quotes" forgeable.
  - The AK is bound to the TPM's endorsement key (EK) by credential
    activation (TPM2_MakeCredential / TPM2_ActivateCredential): the verifier
    encrypts a challenge to the EK and the AK's name, and only the TPM that
    holds both can recover it. The same mechanism delivers released keys,
    so a released key is usable only inside the attested TPM.

Known swtpm/tpm2-tools interop quirk this module works around: with no
resource manager (a raw swtpm socket), tpm2-tools leaves transient objects
and sessions loaded, exhausting the TPM's small (e.g. 3-slot) transient
memory unless explicitly flushed. Against such TCTIs every public method
flushes transient handles before returning; through the kernel resource
manager (/dev/tpmrm0) this is unnecessary and skipped.
"""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import struct
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


# Persistent handles in the owner-provisioned range conventionally used for
# the EK and AK (TCG EK Credential Profile / TPM 2.0 Keys for Device Identity).
EK_HANDLE = "0x81010001"
AK_HANDLE = "0x81010002"

# TPMA_OBJECT bits (TPM 2.0 Part 2, Table 31).
TPMA_FIXEDTPM = 1 << 1
TPMA_FIXEDPARENT = 1 << 4
TPMA_RESTRICTED = 1 << 16
TPMA_DECRYPT = 1 << 17
TPMA_SIGN = 1 << 18

# TPMS_ATTEST header (TPM 2.0 Part 2, Tables 7 and 19): every structure a TPM
# signs about its own state starts with TPM_GENERATED_VALUE, then the type.
TPM_GENERATED_VALUE = 0xFF544347
TPM_ST_ATTEST_QUOTE = 0x8018

TPM_ALG_SHA256 = 0x000B


class Tpm2ToolsError(RuntimeError):
    """A tpm2-tools subprocess call failed; message includes its stderr."""


# -- Command runners ----------------------------------------------------------

class LocalRunner:
    """Runs commands and file I/O on this machine."""

    def run(self, args: Sequence[str], stdin: Optional[bytes] = None) -> bytes:
        proc = subprocess.run(list(args), input=stdin, capture_output=True, timeout=60)
        if proc.returncode != 0:
            raise Tpm2ToolsError(f"{shlex.join(args)}\n{proc.stderr.decode(errors='replace')}")
        return proc.stdout

    def read_bytes(self, path: str) -> bytes:
        return Path(path).read_bytes()

    def write_bytes(self, path: str, data: bytes) -> None:
        Path(path).write_bytes(data)

    def make_work_dir(self, path: Optional[str]) -> str:
        if path is None:
            return tempfile.mkdtemp(prefix="tpm2_")
        Path(path).mkdir(parents=True, exist_ok=True)
        return path


class SshRunner:
    """
    Runs commands and file I/O on a remote host (e.g. a VM) over SSH, as
    root via sudo since /dev/tpmrm0 is root/tss-only. Uses SSH connection
    multiplexing so per-command latency is one channel open, not a full
    SSH handshake.
    """

    def __init__(self, host: str, port: int = 22, user: str = "ubuntu",
                 key_path: Optional[str] = None, sudo: bool = True):
        self.sudo = sudo
        control = Path(tempfile.gettempdir()) / f"sabre-ssh-{user}@{host}:{port}"
        self._ssh = [
            "ssh", "-p", str(port),
            "-o", "BatchMode=yes",
            "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null",
            "-o", "LogLevel=ERROR",
            "-o", "ControlMaster=auto",
            "-o", f"ControlPath={control}",
            "-o", "ControlPersist=120",
        ]
        if key_path:
            self._ssh += ["-i", key_path]
        self._ssh.append(f"{user}@{host}")

    def run(self, args: Sequence[str], stdin: Optional[bytes] = None) -> bytes:
        remote = shlex.join(args)
        if self.sudo:
            remote = "sudo " + remote
        proc = subprocess.run(self._ssh + [remote], input=stdin, capture_output=True, timeout=120)
        if proc.returncode != 0:
            raise Tpm2ToolsError(f"[remote] {shlex.join(args)}\n{proc.stderr.decode(errors='replace')}")
        return proc.stdout

    def read_bytes(self, path: str) -> bytes:
        return self.run(["cat", path])

    def write_bytes(self, path: str, data: bytes) -> None:
        self.run(["sh", "-c", f"cat > {shlex.quote(path)}"], stdin=data)

    def make_work_dir(self, path: Optional[str]) -> str:
        path = path or "/var/lib/sabre-tpm"
        self.run(["install", "-d", "-m", "700", path])
        return path


# -- Data types ---------------------------------------------------------------

@dataclass(frozen=True)
class AttesterIdentity:
    """Public areas (TPM2B_PUBLIC, TSS format) of the attester's EK and AK."""

    ek_public: bytes
    ak_public: bytes


@dataclass(frozen=True)
class RealQuote:
    """A real, signed TPM2_Quote: TPMS_ATTEST message, signature, PCR values."""

    message: bytes
    signature: bytes
    pcrs: bytes
    nonce: str


@dataclass(frozen=True)
class RealAttestationResult:
    passed: bool
    reason: str
    quoted_pcrs: Dict[int, str] = field(default_factory=dict)
    reset_count: Optional[int] = None


@dataclass(frozen=True)
class AttestHeader:
    """Leading fields of a TPMS_ATTEST (TPM 2.0 Part 2, Table 131)."""

    magic: int
    type: int
    extra_data: bytes
    clock: int
    reset_count: int
    restart_count: int
    safe: bool


def parse_attest(message: bytes) -> AttestHeader:
    """
    Parse magic, type, extraData and clockInfo from a marshalled TPMS_ATTEST.
    resetCount is incremented by every TPM Reset (e.g. a reboot) and is not
    obfuscated for keys in the endorsement hierarchy, such as an AK created
    under the EK by tpm2_createak.
    """
    magic, typ = struct.unpack_from(">IH", message, 0)
    off = 6
    (n,) = struct.unpack_from(">H", message, off)  # qualifiedSigner
    off += 2 + n
    (n,) = struct.unpack_from(">H", message, off)  # extraData
    extra = message[off + 2:off + 2 + n]
    off += 2 + n
    clock, reset, restart, safe = struct.unpack_from(">QIIB", message, off)
    return AttestHeader(magic, typ, extra, clock, reset, restart, bool(safe))


class ContainmentRecord:
    """
    The verifier's own record of contained platforms, keyed by EK.

    PCR 15 makes a containment verdict binding only until the next reboot,
    and a guest adversary can reboot. This record survives reboots (and
    verifier restarts): a platform in it fails attestation however its PCRs
    read, until an operator records remediation.
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def platform_id(ek_public: bytes) -> str:
        return hashlib.sha256(ek_public).hexdigest()

    def _load(self) -> dict:
        if self.path.exists():
            return json.loads(self.path.read_text())
        return {"contained": {}, "history": []}

    def _save(self, data: dict) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2))
        os.replace(tmp, self.path)

    def entry(self, ek_public: bytes) -> Optional[dict]:
        return self._load()["contained"].get(self.platform_id(ek_public))

    def contain(self, ek_public: bytes, reason: str, reset_count: Optional[int]) -> None:
        data = self._load()
        pid = self.platform_id(ek_public)
        data["contained"][pid] = {"reason": reason, "reset_count": reset_count, "since": time.time()}
        data["history"].append({"platform": pid, "event": "contain", "reason": reason, "time": time.time()})
        self._save(data)

    def remediate(self, ek_public: bytes, note: str) -> bool:
        """Record operator-confirmed remediation; returns False if not contained."""
        data = self._load()
        pid = self.platform_id(ek_public)
        if data["contained"].pop(pid, None) is None:
            return False
        data["history"].append({"platform": pid, "event": "remediate", "note": note, "time": time.time()})
        self._save(data)
        return True


def parse_public(tpm2b_public: bytes) -> Tuple[int, int, str]:
    """
    Return (nameAlg, objectAttributes, name_hex) of a TPM2B_PUBLIC. The name
    is nameAlg || H_nameAlg(TPMT_PUBLIC), which is how the TPM itself names
    the object, so it binds the verifier's view of the key to the TPM's.
    """
    (size,) = struct.unpack(">H", tpm2b_public[:2])
    tpmt_public = tpm2b_public[2:2 + size]
    _, name_alg, attributes = struct.unpack(">HHI", tpmt_public[:8])
    if name_alg != TPM_ALG_SHA256:
        raise ValueError(f"unsupported nameAlg 0x{name_alg:04x}")
    name = struct.pack(">H", name_alg) + hashlib.sha256(tpmt_public).digest()
    return name_alg, attributes, name.hex()


def parse_pcr_listing(text: str) -> Dict[int, str]:
    """Parse the `sha256:\\n  N : 0x...` listing printed by tpm2_pcrread/checkquote."""
    pcrs: Dict[int, str] = {}
    in_sha256 = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.endswith(":") and not stripped[:-1].strip().isdigit():
            in_sha256 = stripped == "sha256:"
            continue
        if in_sha256 and ":" in stripped:
            idx, value = (s.strip() for s in stripped.split(":", 1))
            if idx.isdigit() and value.lower().startswith("0x"):
                pcrs[int(idx)] = value[2:].lower()
    return pcrs


# -- Attester -----------------------------------------------------------------

class Tpm2Attester:
    """
    The attested platform's side: provisions the EK/AK, extends and reads
    PCRs, produces quotes, activates credentials, and seals/unseals secrets
    to a PCR policy. Holds no trust decisions.
    """

    def __init__(self, runner=None, tcti: Optional[str] = None, work_dir: Optional[str] = None):
        self.runner = runner or LocalRunner()
        self.tcti = tcti
        self._tcti_args = ["-T", tcti] if tcti else []
        # Only the kernel resource manager flushes transient objects for us.
        self._needs_flush = not (tcti or "").startswith("device:/dev/tpmrm")
        self.work_dir = self.runner.make_work_dir(work_dir)

    def _path(self, name: str) -> str:
        return f"{self.work_dir}/{name}"

    def _tpm(self, tool: str, *args: str, stdin: Optional[bytes] = None) -> bytes:
        return self.runner.run([tool, *self._tcti_args, *args], stdin=stdin)

    def _flush(self) -> None:
        if not self._needs_flush:
            return
        for kind in ("-t", "-s"):
            try:
                self._tpm("tpm2_flushcontext", kind)
            except Tpm2ToolsError:
                pass

    def _persistent_handles(self) -> List[str]:
        out = self._tpm("tpm2_getcap", "handles-persistent").decode()
        return [line.strip("- ").strip().lower() for line in out.splitlines() if line.strip()]

    def provision(self) -> AttesterIdentity:
        """Create (or reuse) a persistent EK and a restricted AK under it."""
        handles = self._persistent_handles()
        try:
            if EK_HANDLE not in handles:
                self._tpm("tpm2_createek", "-c", EK_HANDLE, "-G", "rsa", "-Q")
                self._flush()
            if AK_HANDLE not in handles:
                ak_ctx = self._path("ak.ctx")
                self._tpm("tpm2_createak", "-C", EK_HANDLE, "-c", ak_ctx,
                          "-G", "rsa", "-g", "sha256", "-s", "rsassa",
                          "-u", self._path("ak.pub"), "-n", self._path("ak.name"),
                          "-r", self._path("ak.priv"))
                self._flush()
                self._tpm("tpm2_evictcontrol", "-C", "o", "-c", ak_ctx, AK_HANDLE, "-Q")
                self._flush()
            for handle, name in ((EK_HANDLE, "ek.pub"), (AK_HANDLE, "ak.pub")):
                self._tpm("tpm2_readpublic", "-c", handle, "-o", self._path(name), "-Q")
                self._flush()
        finally:
            self._flush()
        return AttesterIdentity(
            ek_public=self.runner.read_bytes(self._path("ek.pub")),
            ak_public=self.runner.read_bytes(self._path("ak.pub")),
        )

    def extend_pcr(self, index: int, measurement: str) -> None:
        """Real TPM2_PCR_Extend: measurement is hashed and folded into PCR[index]."""
        digest = hashlib.sha256(measurement.encode("utf-8")).hexdigest()
        self._tpm("tpm2_pcrextend", f"{index}:sha256={digest}")
        self._flush()

    def reset_pcr(self, index: int) -> bool:
        """Attempt TPM2_PCR_Reset; True if the TPM allowed it."""
        try:
            self._tpm("tpm2_pcrreset", str(index))
            return True
        except Tpm2ToolsError:
            return False
        finally:
            self._flush()

    def read_pcrs(self, indices: Iterable[int]) -> Dict[int, str]:
        sel = ",".join(str(i) for i in indices)
        out = self._tpm("tpm2_pcrread", f"sha256:{sel}").decode()
        self._flush()
        return parse_pcr_listing(out)

    def read_pcr(self, index: int) -> str:
        pcrs = self.read_pcrs([index])
        if index not in pcrs:
            raise Tpm2ToolsError(f"could not read PCR {index}")
        return pcrs[index]

    def quote(self, pcr_indices: Iterable[int], nonce: str) -> RealQuote:
        quote, _ = self.timed_quote(pcr_indices, nonce)
        return quote

    def timed_quote(self, pcr_indices: Iterable[int], nonce: str) -> Tuple[RealQuote, float]:
        """Quote, also returning seconds spent in tpm2_quote on the attester itself."""
        sel = ",".join(str(i) for i in pcr_indices)
        msg, sig, pcrs = self._path("quote.msg"), self._path("quote.sig"), self._path("quote.pcrs")
        cmd = shlex.join(["tpm2_quote", *self._tcti_args, "-c", AK_HANDLE,
                          "-l", f"sha256:{sel}", "-q", nonce, "-g", "sha256",
                          "-m", msg, "-s", sig, "-o", pcrs, "-Q"])
        # Time on the attester so remote-transport latency is excluded.
        out = self.runner.run(["sh", "-c", f"s=$(date +%s%N); {cmd} || exit $?; e=$(date +%s%N); echo $((e-s))"])
        self._flush()
        quote = RealQuote(
            message=self.runner.read_bytes(msg),
            signature=self.runner.read_bytes(sig),
            pcrs=self.runner.read_bytes(pcrs),
            nonce=nonce,
        )
        return quote, int(out.decode().split()[-1]) / 1e9

    def activate_credential(self, credential_blob: bytes) -> bytes:
        """TPM2_ActivateCredential with the AK and EK (EK auth via PolicySecret)."""
        blob, out, session = self._path("cred.blob"), self._path("cred.out"), self._path("ek.session")
        self.runner.write_bytes(blob, credential_blob)
        try:
            self._tpm("tpm2_startauthsession", "--policy-session", "-S", session)
            self._tpm("tpm2_policysecret", "-S", session, "-c", "e", "-Q")
            self._tpm("tpm2_activatecredential", "-c", AK_HANDLE, "-C", EK_HANDLE,
                      "-i", blob, "-o", out, "-P", f"session:{session}", "-Q")
            return self.runner.read_bytes(out)
        finally:
            try:
                self._tpm("tpm2_flushcontext", session)
            except Tpm2ToolsError:
                pass
            self.runner.run(["rm", "-f", out, blob])
            self._flush()

    def _primary(self) -> str:
        """Owner-hierarchy storage primary; deterministic, so recreated on demand."""
        ctx = self._path("srk.ctx")
        self._tpm("tpm2_createprimary", "-C", "o", "-g", "sha256", "-G", "ecc", "-c", ctx, "-Q")
        return ctx

    def seal(self, label: str, secret: bytes, pcr_indices: Iterable[int]) -> None:
        """Seal `secret` to the current values of `pcr_indices` (PolicyPCR)."""
        sel = "sha256:" + ",".join(str(i) for i in pcr_indices)
        policy, secret_path = self._path(f"{label}.policy"), self._path(f"{label}.in")
        try:
            primary = self._primary()
            self._tpm("tpm2_createpolicy", "--policy-pcr", "-l", sel, "-L", policy, "-Q")
            self._flush()
            self.runner.write_bytes(secret_path, secret)
            self._tpm("tpm2_create", "-C", primary, "-L", policy, "-i", secret_path,
                      "-u", self._path(f"{label}.pub"), "-r", self._path(f"{label}.priv"),
                      "-a", "fixedtpm|fixedparent|noda", "-Q")
        finally:
            self.runner.run(["rm", "-f", secret_path])
            self._flush()

    def unseal(self, label: str, pcr_indices: Iterable[int]) -> bytes:
        """Unseal; raises Tpm2ToolsError if the PCR policy is not satisfied."""
        sel = "sha256:" + ",".join(str(i) for i in pcr_indices)
        ctx = self._path(f"{label}.ctx")
        try:
            primary = self._primary()
            self._tpm("tpm2_load", "-C", primary, "-u", self._path(f"{label}.pub"),
                      "-r", self._path(f"{label}.priv"), "-c", ctx, "-Q")
            return self._tpm("tpm2_unseal", "-c", ctx, "-p", f"pcr:{sel}")
        finally:
            self._flush()


# -- Verifier -----------------------------------------------------------------

class Tpm2Verifier:
    """
    The relying party: enrolls an attester's AK, verifies its quotes against
    a trusted PCR baseline using only signed evidence, and releases keys
    wrapped so that only the enrolled TPM can unwrap them.
    """

    def __init__(self, work_dir: Optional[Path] = None,
                 containment: Optional[ContainmentRecord] = None):
        self.work_dir = Path(work_dir) if work_dir else Path(tempfile.mkdtemp(prefix="tpm2_verifier_"))
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.containment = containment
        self.identity: Optional[AttesterIdentity] = None
        self.ak_name: Optional[str] = None
        self._ak_pem = self.work_dir / "ak.pem"

    def _run(self, *args: str) -> str:
        proc = subprocess.run(list(args), capture_output=True, text=True, timeout=60)
        if proc.returncode != 0:
            raise Tpm2ToolsError(f"{shlex.join(args)}\n{proc.stderr}")
        return proc.stdout

    @staticmethod
    def check_ak_attributes(ak_public: bytes) -> Optional[str]:
        """Return why `ak_public` is unfit as an attestation key, or None if fit."""
        _, attrs, _ = parse_public(ak_public)
        required = TPMA_RESTRICTED | TPMA_SIGN | TPMA_FIXEDTPM | TPMA_FIXEDPARENT
        if attrs & required != required:
            return "ak_not_restricted_fixed_signing_key"
        if attrs & TPMA_DECRYPT:
            return "ak_has_decrypt_attribute"
        return None

    def make_credential(self, secret: bytes, identity: Optional[AttesterIdentity] = None) -> bytes:
        """TPM2_MakeCredential (in software): `secret` encrypted to EK + AK name."""
        identity = identity or self.identity
        if identity is None:
            raise Tpm2ToolsError("no attester identity")
        _, _, ak_name = parse_public(identity.ak_public)
        with tempfile.TemporaryDirectory(dir=self.work_dir) as tmp:
            ek, sec, blob = (Path(tmp) / n for n in ("ek.pub", "secret", "cred.blob"))
            ek.write_bytes(identity.ek_public)
            sec.write_bytes(secret)
            self._run("tpm2_makecredential", "-T", "none", "-e", str(ek), "-s", str(sec),
                      "-n", ak_name, "-o", str(blob))
            return blob.read_bytes()

    def enroll(self, identity: AttesterIdentity, attester: Tpm2Attester) -> RealAttestationResult:
        """
        Accept the AK only if it is a restricted signing key that the TPM
        holding `identity.ek_public` can prove it holds (credential
        activation). The EK public key itself is trusted on first use here;
        in deployment it is checked against the manufacturer's EK certificate.
        """
        problem = self.check_ak_attributes(identity.ak_public)
        if problem:
            return RealAttestationResult(False, problem)
        challenge = os.urandom(32)
        try:
            answer = attester.activate_credential(self.make_credential(challenge, identity))
        except Tpm2ToolsError:
            return RealAttestationResult(False, "credential_activation_failed")
        if answer != challenge:
            return RealAttestationResult(False, "credential_activation_wrong_secret")

        ak_tss = self.work_dir / "ak.pub"
        ak_tss.write_bytes(identity.ak_public)
        self._ak_pem.write_text(self._run("tpm2_print", "-t", "TPM2B_PUBLIC", "-f", "pem", str(ak_tss)))
        self.identity = identity
        self.ak_name = parse_public(identity.ak_public)[2]
        return RealAttestationResult(True, "ak_enrolled")

    @staticmethod
    def new_nonce() -> str:
        return os.urandom(16).hex()

    def verify(self, quote: RealQuote, nonce: str,
               expected_pcr_hex: Optional[Dict[int, str]] = None) -> RealAttestationResult:
        """
        Verify the quote's signature under the enrolled AK, that the signed
        extraData equals `nonce` (replay), that the reported PCR values hash
        to the signed pcrDigest (tpm2_checkquote does all three), and then
        compare those *quoted* PCR values with the trusted baseline. Nothing
        here reads the attester's TPM, and `quote.nonce` is ignored: only
        the nonce the verifier itself issued counts.
        """
        if self.identity is None:
            return RealAttestationResult(False, "no_enrolled_ak")
        # A restricted AK signs data starting with TPM_GENERATED_VALUE only
        # when the TPM built it; require that header and the quote type.
        if len(quote.message) < 6 or struct.unpack(">IH", quote.message[:6]) != (
                TPM_GENERATED_VALUE, TPM_ST_ATTEST_QUOTE):
            return RealAttestationResult(False, "not_a_tpm_generated_quote")
        with tempfile.TemporaryDirectory(dir=self.work_dir) as tmp:
            msg, sig, pcrs = (Path(tmp) / n for n in ("quote.msg", "quote.sig", "quote.pcrs"))
            msg.write_bytes(quote.message)
            sig.write_bytes(quote.signature)
            pcrs.write_bytes(quote.pcrs)
            try:
                out = self._run("tpm2_checkquote", "-u", str(self._ak_pem), "-g", "sha256",
                                "-m", str(msg), "-s", str(sig), "-f", str(pcrs), "-q", nonce)
            except Tpm2ToolsError:
                return RealAttestationResult(False, "quote_signature_nonce_or_pcr_digest_invalid")

        quoted = parse_pcr_listing(out)
        reset_count = parse_attest(quote.message).reset_count
        for idx, expected in (expected_pcr_hex or {}).items():
            if idx not in quoted:
                return RealAttestationResult(False, f"pcr_{idx}_not_quoted", quoted, reset_count)
            if quoted[idx] != expected.lower():
                return RealAttestationResult(False, f"pcr_{idx}_mismatch_untrusted_platform", quoted, reset_count)
        # A reboot clears the containment PCR; the verifier's record does not.
        if self.containment is not None and self.containment.entry(self.identity.ek_public) is not None:
            return RealAttestationResult(False, "platform_contained_pending_remediation", quoted, reset_count)
        return RealAttestationResult(True, "quote_verified_pcrs_match_baseline", quoted, reset_count)

    def record_containment(self, reason: str, attestation: RealAttestationResult) -> None:
        """Record a containment verdict for the enrolled platform (needs a ContainmentRecord)."""
        if self.containment is None or self.identity is None:
            raise Tpm2ToolsError("no containment record or no enrolled attester")
        self.containment.contain(self.identity.ek_public, reason, attestation.reset_count)

    def record_remediation(self, note: str) -> bool:
        if self.containment is None or self.identity is None:
            raise Tpm2ToolsError("no containment record or no enrolled attester")
        return self.containment.remediate(self.identity.ek_public, note)

    def release_key(self, attestation: RealAttestationResult, risk_score: float,
                    risk_threshold: float = 0.5) -> bool:
        return attestation.passed and risk_score < risk_threshold

    def wrap_key(self, attestation: RealAttestationResult, key: bytes, risk_score: float,
                 risk_threshold: float = 0.5) -> Optional[bytes]:
        """
        Release `key` (at most 32 bytes) as a credential blob that only the
        enrolled TPM can unwrap, iff `release_key` allows it; else None.
        """
        if not self.release_key(attestation, risk_score, risk_threshold):
            return None
        return self.make_credential(key)


# -- Single-host convenience wrapper -----------------------------------------

class Tpm2ToolsBackend:
    """
    Real drop-in for TPMSimulator, with attester and verifier on one host
    against a local swtpm via tpm2-tools.

    Usage mirrors the simulator:
        tpm = Tpm2ToolsBackend(tcti="swtpm:host=localhost,port=2321")
        tpm.extend_pcr(0, "measured-firmware-v1")
        nonce = tpm.new_nonce()
        quote = tpm.quote(pcr_indices=[0], nonce=nonce)
        result = tpm.verify(quote, pcr_indices=[0], nonce=nonce,
                            expected_pcr_hex={0: baseline_pcr0})
        allowed = tpm.release_key(result, risk_score=0.2, risk_threshold=0.5)
    """

    def __init__(self, tcti: str, work_dir: Optional[Path] = None):
        self.tcti = tcti
        work_dir = Path(work_dir) if work_dir else Path(tempfile.mkdtemp(prefix="tpm2_"))
        self.attester = Tpm2Attester(LocalRunner(), tcti=tcti, work_dir=str(work_dir / "attester"))
        self.verifier = Tpm2Verifier(work_dir / "verifier")
        result = self.verifier.enroll(self.attester.provision(), self.attester)
        if not result.passed:
            raise Tpm2ToolsError(f"AK enrollment failed: {result.reason}")

    new_nonce = staticmethod(Tpm2Verifier.new_nonce)

    def extend_pcr(self, index: int, measurement: str) -> None:
        self.attester.extend_pcr(index, measurement)

    def read_pcr(self, index: int) -> str:
        return self.attester.read_pcr(index)

    def quote(self, pcr_indices: Iterable[int], nonce: str) -> RealQuote:
        return self.attester.quote(pcr_indices, nonce)

    def verify(self, quote: RealQuote, pcr_indices: Iterable[int], nonce: str,
               expected_pcr_hex: Optional[Dict[int, str]] = None) -> RealAttestationResult:
        return self.verifier.verify(quote, nonce, expected_pcr_hex)

    def release_key(self, attestation: RealAttestationResult, risk_score: float,
                    risk_threshold: float = 0.5) -> bool:
        return self.verifier.release_key(attestation, risk_score, risk_threshold)

    def timed_quote_roundtrip(self, pcr_indices: Iterable[int] = (0,)) -> float:
        """Wall-clock seconds for a full real quote+verify round-trip."""
        nonce = self.new_nonce()
        t0 = time.perf_counter()
        q = self.quote(pcr_indices, nonce)
        self.verify(q, pcr_indices, nonce)
        return time.perf_counter() - t0
