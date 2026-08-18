"""
Real attestation validation against a live swtpm instance (Task 24):
happy-path quote/verify, replay detection, PCR-tampering detection, and
real TPM2_Quote round-trip latency -- replacing the AAAI paper's honest
disclaimer ("our attestation cost is two in-memory SHA-256 hashes, not a
real TPM 2.0 command round-trip") with an actual measured number.

Requires a running swtpm instance reachable at the given TCTI string; see
scripts/install_swtpm_unprivileged.sh to set one up with no root access.
This script does not start swtpm itself (a long-running daemon is out of
scope for a one-shot experiment script) -- start it separately, e.g.:

  swtpm socket --tpm2 --tpmstate dir=/tmp/tpmstate \
      --ctrl type=tcp,port=2322 --server type=tcp,port=2321 \
      --flags not-need-init &
"""

from __future__ import annotations

import csv
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from tpm.real_attestation import Tpm2ToolsBackend, Tpm2ToolsError  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
TCTI = "swtpm:host=localhost,port=2321"
N_LATENCY_TRIALS = 50
N_DETECTION_TRIALS = 500


def happy_path(tpm: Tpm2ToolsBackend) -> bool:
    tpm.extend_pcr(0, "measured-firmware-v1")
    baseline_pcr = tpm.read_pcr(0)
    nonce = tpm.new_nonce()
    quote = tpm.quote(pcr_indices=[0], nonce=nonce)
    result = tpm.verify(quote, pcr_indices=[0], nonce=nonce, expected_pcr_hex={0: baseline_pcr})
    return result.passed


def replay_detection(tpm: Tpm2ToolsBackend, n_trials: int = N_DETECTION_TRIALS) -> float:
    """A quote recorded from a genuine session, replayed against a fresh
    nonce, must be rejected on nonce mismatch alone (before any signature
    check even matters)."""
    detected = 0
    for _ in range(n_trials):
        old_nonce = tpm.new_nonce()
        quote = tpm.quote(pcr_indices=[0], nonce=old_nonce)
        fresh_nonce = tpm.new_nonce()
        result = tpm.verify(quote, pcr_indices=[0], nonce=fresh_nonce)
        if not result.passed:
            detected += 1
    return detected / n_trials


def pcr_tamper_detection(tpm: Tpm2ToolsBackend, n_trials: int = N_DETECTION_TRIALS) -> float:
    """Quote a genuine PCR state, then tamper it (extend an unexpected
    measurement) before checking against the ORIGINAL expected value --
    the real-hardware analogue of the simulator's partial-PCR-corruption
    test. Uses PCR 1 so it does not interfere with PCR 0's running state
    used elsewhere in this script."""
    detected = 0
    for i in range(n_trials):
        tpm.extend_pcr(1, f"genuine-measurement-{i}")
        expected = tpm.read_pcr(1)
        nonce = tpm.new_nonce()
        quote = tpm.quote(pcr_indices=[1], nonce=nonce)
        tpm.extend_pcr(1, "attacker-tampered-measurement")  # PCR changes irreversibly
        result = tpm.verify(quote, pcr_indices=[1], nonce=nonce, expected_pcr_hex={1: expected})
        if not result.passed:
            detected += 1
    return detected / n_trials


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
        writer.writerow({"metric": "quote_roundtrip_median_us", "value": median_us})
        writer.writerow({"metric": "quote_roundtrip_mean_us", "value": mean_us})
        writer.writerow({"metric": "quote_roundtrip_p95_us", "value": p95_us})
        writer.writerow({"metric": "quote_roundtrip_p99_us", "value": p99_us})
        writer.writerow({"metric": "quote_roundtrip_n_trials", "value": N_LATENCY_TRIALS})

    print(f"Wrote {out_path}")
    return out_path


if __name__ == "__main__":
    run()
