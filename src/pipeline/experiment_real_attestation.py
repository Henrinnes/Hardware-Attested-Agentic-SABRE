"""
Real attestation validation against a live swtpm instance (Task 24):
happy-path quote/verify, replay detection, PCR-tampering detection,
forged-PCR-report detection, attestation-key forgery resistance, and real
TPM2_Quote round-trip latency -- replacing the AAAI paper's honest
disclaimer ("our attestation cost is two in-memory SHA-256 hashes, not a
real TPM 2.0 command round-trip") with an actual measured number.

Every detection verdict comes from the verifier's view only: the signed
quote, the enrolled AK, and the trusted baseline. The verifier never reads
the attester's TPM.

Requires a running swtpm instance reachable at the given TCTI string; see
scripts/install_swtpm_unprivileged.sh to set one up with no root access.
This script does not start swtpm itself (a long-running daemon is out of
scope for a one-shot experiment script) -- start it separately, e.g.:

  swtpm socket --tpm2 --tpmstate dir=/tmp/tpmstate \
      --ctrl type=tcp,port=2322 --server type=tcp,port=2321 \
      --flags not-need-init,startup-clear &
"""

from __future__ import annotations

import csv
import hashlib
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from tpm.real_attestation import (  # noqa: E402
    AttesterIdentity,
    RealQuote,
    Tpm2ToolsBackend,
    Tpm2ToolsError,
    Tpm2Verifier,
)

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
TCTI = "swtpm:host=localhost,port=2321"
N_LATENCY_TRIALS = 50
N_DETECTION_TRIALS = 500
# PCR 16 is the resettable debug PCR, so each trial can start from a known
# state without restarting swtpm.
PCR = 16


def _baseline(tpm: Tpm2ToolsBackend, i: int) -> tuple[str, RealQuote]:
    """Reset PCR 16, measure a genuine value, and return it with a genuine quote of it."""
    tpm.attester.reset_pcr(PCR)
    tpm.extend_pcr(PCR, f"genuine-measurement-{i}")
    nonce = tpm.new_nonce()
    return tpm.read_pcr(PCR), tpm.quote([PCR], nonce)


def happy_path(tpm: Tpm2ToolsBackend) -> bool:
    expected, _ = _baseline(tpm, 0)
    nonce = tpm.new_nonce()
    quote = tpm.quote(pcr_indices=[PCR], nonce=nonce)
    result = tpm.verify(quote, pcr_indices=[PCR], nonce=nonce, expected_pcr_hex={PCR: expected})
    return result.passed


def replay_detection(tpm: Tpm2ToolsBackend, n_trials: int = N_DETECTION_TRIALS) -> float:
    """A genuine quote recorded under an old nonce, replayed against a fresh
    nonce, must be rejected. The quote's own nonce field is attacker-
    controlled, so the replayed quote claims the fresh nonce; only the
    signed extraData can reveal the replay."""
    detected = 0
    for i in range(n_trials):
        expected, old_quote = _baseline(tpm, i)
        fresh_nonce = tpm.new_nonce()
        replayed = RealQuote(old_quote.message, old_quote.signature, old_quote.pcrs, fresh_nonce)
        result = tpm.verify(replayed, pcr_indices=[PCR], nonce=fresh_nonce,
                            expected_pcr_hex={PCR: expected})
        detected += not result.passed
    return detected / n_trials


def pcr_tamper_detection(tpm: Tpm2ToolsBackend, n_trials: int = N_DETECTION_TRIALS) -> float:
    """The platform is tampered (an unexpected measurement extended) BEFORE
    it is quoted; the verifier must reject on the quoted PCR value alone.
    This is the real-hardware analogue of the simulator's partial-PCR-
    corruption test."""
    detected = 0
    for i in range(n_trials):
        expected, _ = _baseline(tpm, i)
        tpm.extend_pcr(PCR, "attacker-tampered-measurement")
        nonce = tpm.new_nonce()
        quote = tpm.quote(pcr_indices=[PCR], nonce=nonce)
        result = tpm.verify(quote, pcr_indices=[PCR], nonce=nonce, expected_pcr_hex={PCR: expected})
        detected += not result.passed
    return detected / n_trials


def forged_pcr_report_detection(tpm: Tpm2ToolsBackend, n_trials: int = N_DETECTION_TRIALS) -> float:
    """A tampered platform returns a genuine, fresh quote but swaps in the
    PCR values recorded from an earlier trusted quote. The values no longer
    hash to the signed pcrDigest, so verification must fail."""
    detected = 0
    for i in range(n_trials):
        expected, trusted_quote = _baseline(tpm, i)
        tpm.extend_pcr(PCR, "attacker-tampered-measurement")
        nonce = tpm.new_nonce()
        quote = tpm.quote(pcr_indices=[PCR], nonce=nonce)
        forged = RealQuote(quote.message, quote.signature, trusted_quote.pcrs, nonce)
        result = tpm.verify(forged, pcr_indices=[PCR], nonce=nonce, expected_pcr_hex={PCR: expected})
        detected += not result.passed
    return detected / n_trials


def _create_unrestricted_signing_key(tpm: Tpm2ToolsBackend) -> tuple[str, bytes]:
    """The original backend's 'AK': a plain tpm2_create key (sign|decrypt, not restricted)."""
    a = tpm.attester
    primary = a._primary()
    pub, priv, ctx = a._path("weak.pub"), a._path("weak.priv"), a._path("weak.ctx")
    a._tpm("tpm2_create", "-C", primary, "-u", pub, "-r", priv, "-Q")
    a._flush()
    a._tpm("tpm2_load", "-C", primary, "-u", pub, "-r", priv, "-c", ctx, "-Q")
    a._flush()
    return ctx, Path(pub).read_bytes()


def _forge_quote(tpm: Tpm2ToolsBackend, signing_ctx: str, nonce: str,
                 expected: str, trusted_pcrs: bytes) -> RealQuote:
    """
    Fabricate a quote claiming PCR 16 == `expected` while it actually holds a
    tampered value: take a genuine TPMS_ATTEST for the right nonce, overwrite
    its trailing pcrDigest with the baseline digest, and sign the result with
    `signing_ctx` via TPM2_Sign. Raises Tpm2ToolsError if the TPM refuses.
    """
    a = tpm.attester
    msg, sig = a._path("forged.msg"), a._path("forged.sig")
    a._tpm("tpm2_quote", "-c", signing_ctx, "-l", f"sha256:{PCR}", "-q", nonce,
           "-g", "sha256", "-m", msg, "-s", a._path("unused.sig"), "-Q")
    a._flush()
    baseline_digest = hashlib.sha256(bytes.fromhex(expected)).digest()
    message = Path(msg).read_bytes()
    Path(msg).write_bytes(message[:-32] + baseline_digest)
    try:
        a._tpm("tpm2_sign", "-c", signing_ctx, "-g", "sha256", "-s", "rsassa", "-o", sig, msg)
    finally:
        a._flush()
    return RealQuote(Path(msg).read_bytes(), Path(sig).read_bytes(), trusted_pcrs, nonce)


def ak_forgery(tpm: Tpm2ToolsBackend, n_trials: int = N_DETECTION_TRIALS) -> dict:
    """
    Why the AK must be restricted. With an unrestricted signing key enrolled
    as the AK (as in the original backend), a compromised platform can sign
    a fabricated quote reporting the trusted baseline, and a verifier that
    accepts such a key is fooled. A restricted AK makes the TPM refuse to
    sign it, and enrollment refuses unrestricted keys outright.
    """
    weak_ctx, weak_pub = _create_unrestricted_signing_key(tpm)
    naive = Tpm2Verifier(tpm.verifier.work_dir / "naive")
    naive.identity = AttesterIdentity(ek_public=b"", ak_public=weak_pub)
    naive._ak_pem.write_text(naive._run("tpm2_print", "-t", "TPM2B_PUBLIC", "-f", "pem",
                                        tpm.attester._path("weak.pub")))

    weak_accepted = restricted_refused = 0
    for i in range(n_trials):
        expected, trusted_quote = _baseline(tpm, i)
        tpm.extend_pcr(PCR, "attacker-tampered-measurement")
        nonce = tpm.new_nonce()
        forged = _forge_quote(tpm, weak_ctx, nonce, expected, trusted_quote.pcrs)
        weak_accepted += naive.verify(forged, nonce, {PCR: expected}).passed
        try:
            _forge_quote(tpm, "0x81010002", nonce, expected, trusted_quote.pcrs)
        except Tpm2ToolsError:
            restricted_refused += 1
    return {
        "unrestricted_ak_rejected_at_enrollment":
            Tpm2Verifier.check_ak_attributes(weak_pub) is not None,
        "unrestricted_ak_forgery_accepted_rate": weak_accepted / n_trials,
        "restricted_ak_forgery_refused_rate": restricted_refused / n_trials,
    }


def latency(tpm: Tpm2ToolsBackend, n_trials: int = N_LATENCY_TRIALS) -> list[float]:
    times = []
    for _ in range(n_trials):
        times.append(tpm.timed_quote_roundtrip(pcr_indices=[0]))
    return times


def run():
    RESULTS_DIR.mkdir(exist_ok=True)
    try:
        tpm = Tpm2ToolsBackend(tcti=TCTI)
    except Tpm2ToolsError as e:
        print(f"Could not connect to swtpm at {TCTI}: {e}")
        print("Start swtpm first (see scripts/install_swtpm_unprivileged.sh).")
        sys.exit(1)

    print("Happy path (measure -> extend -> quote -> verify) ...")
    happy = happy_path(tpm)
    print(f"  passed: {happy}")

    print(f"Replay detection over {N_DETECTION_TRIALS} trials ...")
    replay_rate = replay_detection(tpm)
    print(f"  detection rate: {replay_rate:.2%}")

    print(f"PCR tamper detection over {N_DETECTION_TRIALS} trials ...")
    tamper_rate = pcr_tamper_detection(tpm)
    print(f"  detection rate: {tamper_rate:.2%}")

    print(f"Forged PCR report detection over {N_DETECTION_TRIALS} trials ...")
    forged_rate = forged_pcr_report_detection(tpm)
    print(f"  detection rate: {forged_rate:.2%}")

    print(f"AK forgery (unrestricted vs restricted) over {N_DETECTION_TRIALS} trials ...")
    forgery = ak_forgery(tpm)
    for k, v in forgery.items():
        print(f"  {k}: {v}")

    print(f"Real quote+verify round-trip latency over {N_LATENCY_TRIALS} trials ...")
    times = latency(tpm)
    times_us = sorted(t * 1e6 for t in times)
    mean_us = statistics.fmean(times_us)
    median_us = statistics.median(times_us)
    p95_us = times_us[int(0.95 * len(times_us))]
    p99_us = times_us[int(0.99 * len(times_us))]
    print(f"  median={median_us:.1f}us mean={mean_us:.1f}us p95={p95_us:.1f}us p99={p99_us:.1f}us")

    out_path = RESULTS_DIR / "real_attestation.csv"
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["metric", "value"])
        writer.writeheader()
        writer.writerow({"metric": "happy_path_passed", "value": happy})
        writer.writerow({"metric": "replay_detection_rate", "value": replay_rate})
        writer.writerow({"metric": "replay_n_trials", "value": N_DETECTION_TRIALS})
        writer.writerow({"metric": "pcr_tamper_detection_rate", "value": tamper_rate})
        writer.writerow({"metric": "pcr_tamper_n_trials", "value": N_DETECTION_TRIALS})
        writer.writerow({"metric": "forged_pcr_report_detection_rate", "value": forged_rate})
        writer.writerow({"metric": "forged_pcr_report_n_trials", "value": N_DETECTION_TRIALS})
        for k, v in forgery.items():
            writer.writerow({"metric": k, "value": v})
        writer.writerow({"metric": "ak_forgery_n_trials", "value": N_DETECTION_TRIALS})
        writer.writerow({"metric": "quote_roundtrip_median_us", "value": median_us})
        writer.writerow({"metric": "quote_roundtrip_mean_us", "value": mean_us})
        writer.writerow({"metric": "quote_roundtrip_p95_us", "value": p95_us})
        writer.writerow({"metric": "quote_roundtrip_p99_us", "value": p99_us})
        writer.writerow({"metric": "quote_roundtrip_n_trials", "value": N_LATENCY_TRIALS})

    print(f"Wrote {out_path}")
    return out_path


if __name__ == "__main__":
    run()
