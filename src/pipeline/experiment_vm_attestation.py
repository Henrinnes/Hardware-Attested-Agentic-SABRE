"""
Attestation-gated key release inside a real VM (WP9): closes the "nothing
ran inside a VM" gap of experiment_real_attestation.py, whose swtpm is a
bare host process with hand-extended PCRs.

Here the attester is a QEMU/KVM guest (scripts/vtpm_vm/) whose vTPM holds a
real measured UEFI Secure Boot chain -- OVMF firmware (PCR 0), option ROMs
(PCR 2), shim/GRUB/kernel (PCR 4), Secure Boot policy (PCR 7) -- plus PCR 15,
which this project reserves as a one-way *containment* register. PCR 15 is
unused by Ubuntu 24.04 and, unlike the debug PCRs 16/23, cannot be reset
from software, so once SABRE extends it nothing in the guest can undo that
until the next reboot.

Key release is enforced twice, both by the TPM rather than by a flag:

  1. Remote release: the verifier checks a quote over BASELINE_PCRS, asks
     the Zero Trust policy engine, and if allowed wraps a workload key with
     TPM2_MakeCredential to the guest's EK + AK, so only that TPM can
     unwrap it (TPM2_ActivateCredential).
  2. Local release: a second workload key is sealed in the guest to a
     PolicyPCR over BASELINE_PCRS, so the guest TPM itself refuses to
     unseal it if the boot chain or containment state differs.

Subcommands (run in order by scripts/vtpm_vm/run_vm_experiment.sh):

  enroll   provision EK/AK in the guest, enroll the AK (restricted key +
           credential activation), record the trusted baseline from a
           verified quote, and seal the local workload key
  check    N trials of quote -> verify -> policy -> both key releases,
           labelled with the boot condition (e.g. secure_boot_off)
  attacks  replay, forged PCR report, impostor TPM, then SABRE-triggered
           containment (PCR 15) and an attempt to reset it; the verifier
           also records the containment against the guest's EK
  check    (after an unremediated reboot) PCR 15 is clear again, but the
           verifier's record still denies release
  remediate  operator confirms remediation; the record is cleared

State (enrolled identity, baseline, keys) lives in data/vm_attestation/,
which is not tracked in git. Results are appended to
results/vm_attestation.csv and results/vm_attestation_latency.csv.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from policy import ConformalLabel, ConformalResult, PolicyAction, ZeroTrustPolicyEngine  # noqa: E402
from tpm.real_attestation import (  # noqa: E402
    AttesterIdentity,
    ContainmentRecord,
    LocalRunner,
    RealQuote,
    SshRunner,
    Tpm2Attester,
    Tpm2ToolsError,
    Tpm2Verifier,
)

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "results"
STATE_DIR = ROOT / "data" / "vm_attestation"
STATE_FILE = STATE_DIR / "state.json"
CONTAINMENT_FILE = STATE_DIR / "verifier" / "containment.json"
GUEST_TCTI = "device:/dev/tpmrm0"
GUEST_WORK_DIR = "/var/lib/sabre-tpm"

PCR_CONTAINMENT = 15
BASELINE_PCRS = [0, 2, 4, 7, PCR_CONTAINMENT]
SEALED_LABEL = "workload-key"
N_TRIALS = 100

# SABRE outputs used to drive the policy engine. BENIGN is a confident
# low-risk window; RANSOMWARE a confident high-risk one, which on a trusted
# platform yields QUARANTINE and therefore triggers containment.
BENIGN = dict(risk_score=0.10, uncertainty=0.05,
              conformal_result=ConformalResult(frozenset({ConformalLabel.BENIGN})))
RANSOMWARE = dict(risk_score=0.92, uncertainty=0.05,
                  conformal_result=ConformalResult(frozenset({ConformalLabel.RANSOMWARE})))
CONTAINMENT_ACTIONS = {PolicyAction.QUARANTINE, PolicyAction.ISOLATE, PolicyAction.DENY_KEY}

RESULT_FIELDS = ["boot", "scenario", "n_trials", "attestation_pass_rate",
                 "remote_key_release_rate", "sealed_key_unseal_rate", "detail"]
LATENCY_FIELDS = ["boot", "n_trials", "tpm_quote_median_ms", "tpm_quote_p95_ms",
                  "end_to_end_median_ms", "end_to_end_p95_ms"]


def _guest(args) -> Tpm2Attester:
    runner = SshRunner(args.host, args.port, args.user, args.ssh_key)
    return Tpm2Attester(runner, tcti=GUEST_TCTI, work_dir=GUEST_WORK_DIR)


def _load_state() -> dict:
    if not STATE_FILE.exists():
        sys.exit(f"{STATE_FILE} not found: run the 'enroll' subcommand first")
    return json.loads(STATE_FILE.read_text())


def _verifier(state: dict) -> Tpm2Verifier:
    """Rebuild the verifier from enrolled state without re-enrolling."""
    verifier = Tpm2Verifier(STATE_DIR / "verifier", ContainmentRecord(CONTAINMENT_FILE))
    identity = AttesterIdentity(bytes.fromhex(state["ek_public"]), bytes.fromhex(state["ak_public"]))
    verifier.identity = identity
    verifier._ak_pem.write_text(state["ak_pem"])
    return verifier


def _append(path: Path, fields: list[str], rows: list[dict]) -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if new:
            writer.writeheader()
        writer.writerows(rows)


def _ms_stats(seconds: list[float]) -> tuple[float, float]:
    ms = sorted(s * 1e3 for s in seconds)
    return statistics.median(ms), ms[int(0.95 * (len(ms) - 1))]


# -- enroll -------------------------------------------------------------------

def enroll(args) -> None:
    guest = _guest(args)
    identity = guest.provision()
    CONTAINMENT_FILE.unlink(missing_ok=True)  # a fresh enrolment starts uncontained
    verifier = Tpm2Verifier(STATE_DIR / "verifier")
    result = verifier.enroll(identity, guest)
    print(f"AK enrollment: {result.reason}")
    if not result.passed:
        sys.exit(1)

    # The trusted baseline is taken from a verified quote of a known-good
    # boot, not read directly, so it is exactly what later quotes report.
    nonce = verifier.new_nonce()
    baseline = verifier.verify(guest.quote(BASELINE_PCRS, nonce), nonce)
    if not baseline.passed:
        sys.exit(f"baseline quote failed: {baseline.reason}")

    sealed_key = os.urandom(32)
    guest.seal(SEALED_LABEL, sealed_key, BASELINE_PCRS)

    STATE_DIR.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps({
        "ek_public": identity.ek_public.hex(),
        "ak_public": identity.ak_public.hex(),
        "ak_pem": verifier._ak_pem.read_text(),
        "baseline": baseline.quoted_pcrs,
        "sealed_key_sha256": hashlib.sha256(sealed_key).hexdigest(),
        "release_key": os.urandom(32).hex(),
    }, indent=2))
    STATE_FILE.chmod(0o600)
    for idx in BASELINE_PCRS:
        print(f"  baseline PCR {idx:2d}: {baseline.quoted_pcrs[idx]}")
    print(f"Enrolled; state in {STATE_FILE}")


# -- check --------------------------------------------------------------------

def _trial(guest: Tpm2Attester, verifier: Tpm2Verifier, state: dict,
           engine: ZeroTrustPolicyEngine) -> dict:
    """One full attestation-gated release against the guest, as the relying party sees it."""
    baseline = {int(k): v for k, v in state["baseline"].items()}
    release_key = bytes.fromhex(state["release_key"])

    t0 = time.perf_counter()
    nonce = verifier.new_nonce()
    quote, tpm_seconds = guest.timed_quote(BASELINE_PCRS, nonce)
    attestation = verifier.verify(quote, nonce, baseline)
    decision = engine.decide(attestation.passed, **BENIGN)
    blob = None
    if decision.allows(PolicyAction.ALLOW):
        blob = verifier.wrap_key(attestation, release_key, BENIGN["risk_score"])
    released = blob is not None and guest.activate_credential(blob) == release_key
    e2e_seconds = time.perf_counter() - t0

    try:
        unsealed = guest.unseal(SEALED_LABEL, BASELINE_PCRS)
        unsealed_ok = hashlib.sha256(unsealed).hexdigest() == state["sealed_key_sha256"]
    except Tpm2ToolsError:
        unsealed_ok = False

    # Hardware evidence alone: quote valid and PCRs at baseline, whatever the record says.
    hw_ok = attestation.passed or attestation.reason == "platform_contained_pending_remediation"
    return dict(passed=attestation.passed, reason=attestation.reason, released=released, hw_ok=hw_ok,
                reset_count=attestation.reset_count,
                unsealed=unsealed_ok, tpm_s=tpm_seconds, e2e_s=e2e_seconds,
                decision=sorted(a.value for a in decision.actions))


def _check_rows(boot: str, scenario: str, trials: list[dict]) -> dict:
    n = len(trials)
    reasons = sorted({t["reason"] for t in trials})
    decisions = sorted({"+".join(t["decision"]) for t in trials})
    resets = sorted({str(t["reset_count"]) for t in trials})
    return dict(boot=boot, scenario=scenario, n_trials=n,
                attestation_pass_rate=sum(t["passed"] for t in trials) / n,
                remote_key_release_rate=sum(t["released"] for t in trials) / n,
                sealed_key_unseal_rate=sum(t["unsealed"] for t in trials) / n,
                detail=f"reasons={'|'.join(reasons)}; policy={'|'.join(decisions)}; "
                       f"quote_matches_baseline_rate={sum(t['hw_ok'] for t in trials) / n:.2f}; "
                       f"reset_count={'|'.join(resets)}")


def check(args) -> None:
    state = _load_state()
    guest, verifier, engine = _guest(args), _verifier(state), ZeroTrustPolicyEngine()
    print(f"[{args.boot}] {args.trials} attestation-gated release trials ...")
    trials = [_trial(guest, verifier, state, engine) for _ in range(args.trials)]
    row = _check_rows(args.boot, "benign_workload", trials)
    print(f"  {row}")
    tpm_med, tpm_p95 = _ms_stats([t["tpm_s"] for t in trials])
    e2e_med, e2e_p95 = _ms_stats([t["e2e_s"] for t in trials])
    print(f"  tpm2_quote in guest: median={tpm_med:.1f}ms p95={tpm_p95:.1f}ms; "
          f"end-to-end: median={e2e_med:.1f}ms p95={e2e_p95:.1f}ms")
    _append(RESULTS_DIR / "vm_attestation.csv", RESULT_FIELDS, [row])
    _append(RESULTS_DIR / "vm_attestation_latency.csv", LATENCY_FIELDS, [dict(
        boot=args.boot, n_trials=len(trials), tpm_quote_median_ms=tpm_med, tpm_quote_p95_ms=tpm_p95,
        end_to_end_median_ms=e2e_med, end_to_end_p95_ms=e2e_p95)])


# -- attacks ------------------------------------------------------------------

def attacks(args) -> None:
    state = _load_state()
    guest, verifier, engine = _guest(args), _verifier(state), ZeroTrustPolicyEngine()
    baseline = {int(k): v for k, v in state["baseline"].items()}
    release_key = bytes.fromhex(state["release_key"])
    n, rows = args.trials, []

    def row(scenario, passes, released, unsealed, detail):
        r = dict(boot=args.boot, scenario=scenario, n_trials=n,
                 attestation_pass_rate=passes / n, remote_key_release_rate=released / n,
                 sealed_key_unseal_rate=unsealed, detail=detail)
        print(f"  {r}")
        rows.append(r)

    print(f"[{args.boot}] replay: old genuine quote presented for a fresh nonce ...")
    passes = 0
    for _ in range(n):
        old = guest.quote(BASELINE_PCRS, verifier.new_nonce())
        fresh = verifier.new_nonce()
        passes += verifier.verify(RealQuote(old.message, old.signature, old.pcrs, fresh),
                                  fresh, baseline).passed
    row("replay_old_quote", passes, 0, "", "verdict from signed extraData only")

    print(f"[{args.boot}] forged PCR report: fresh quote of an altered PCR, baseline values swapped in ...")
    # Tamper the resettable application PCR 23 rather than a boot PCR, so this
    # scenario leaves the platform's real state intact for later scenarios.
    pcrs = BASELINE_PCRS + [23]
    expected = {**baseline, 23: "00" * 32}
    guest.reset_pcr(23)
    trusted = guest.quote(pcrs, verifier.new_nonce())
    passes = 0
    for i in range(n):
        guest.extend_pcr(23, f"tamper-{i}")
        nonce = verifier.new_nonce()
        quote = guest.quote(pcrs, nonce)
        forged = RealQuote(quote.message, quote.signature, trusted.pcrs, nonce)
        passes += verifier.verify(forged, nonce, expected).passed
        guest.reset_pcr(23)
    row("forged_pcr_report", passes, 0, "", "baseline PCR values substituted for quoted ones")

    if args.impostor_tcti:
        print(f"[{args.boot}] impostor TPM ({args.impostor_tcti}) tries to unwrap a key released to the guest ...")
        impostor = Tpm2Attester(LocalRunner(), tcti=args.impostor_tcti,
                                work_dir=str(STATE_DIR / "impostor"))
        impostor.provision()
        unwrapped = 0
        for _ in range(n):
            nonce = verifier.new_nonce()
            attestation = verifier.verify(guest.quote(BASELINE_PCRS, nonce), nonce, baseline)
            blob = verifier.wrap_key(attestation, release_key, BENIGN["risk_score"])
            try:
                unwrapped += impostor.activate_credential(blob) == release_key
            except Tpm2ToolsError:
                pass
        row("impostor_tpm_unwrap", n, unwrapped, "",
            "released blob intercepted and presented to a different TPM")

    print(f"[{args.boot}] SABRE flags ransomware on a trusted platform -> containment ...")
    nonce = verifier.new_nonce()
    attestation = verifier.verify(guest.quote(BASELINE_PCRS, nonce), nonce, baseline)
    decision = engine.decide(attestation.passed, **RANSOMWARE)
    print(f"  policy on attested platform: {sorted(a.value for a in decision.actions)} ({decision.reason})")
    if not decision.actions & CONTAINMENT_ACTIONS:
        sys.exit("policy did not call for containment; aborting before extending PCR 15")
    guest.extend_pcr(PCR_CONTAINMENT, f"sabre-containment:{decision.reason}")
    verifier.record_containment(decision.reason, attestation)
    print(f"  verifier recorded containment at resetCount={attestation.reset_count}")
    reset_allowed = guest.reset_pcr(PCR_CONTAINMENT)
    print(f"  PCR {PCR_CONTAINMENT} reset by guest root allowed: {reset_allowed}")

    trials = [_trial(guest, verifier, state, engine) for _ in range(n)]
    contained = _check_rows(args.boot, "post_containment", trials)
    contained["detail"] += (f"; trigger={'+'.join(sorted(a.value for a in decision.actions))}"
                            f"; pcr{PCR_CONTAINMENT}_reset_allowed={reset_allowed}")
    after = engine.decide(False, **RANSOMWARE)
    contained["detail"] += f"; policy_if_still_flagged={'+'.join(sorted(a.value for a in after.actions))}"
    print(f"  {contained}")
    rows.append(contained)

    _append(RESULTS_DIR / "vm_attestation.csv", RESULT_FIELDS, rows)


# -- remediate ----------------------------------------------------------------

def remediate(args) -> None:
    """Operator confirms the guest was remediated; clears the verifier's record."""
    verifier = _verifier(_load_state())
    if not verifier.record_remediation(args.note):
        sys.exit("platform was not contained")
    print(f"Remediation recorded: {args.note}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=["enroll", "check", "attacks", "remediate"])
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=2222)
    parser.add_argument("--user", default="ubuntu")
    parser.add_argument("--ssh-key", required=True, help="private key for the guest (VM_DIR/vm_key)")
    parser.add_argument("--boot", default="secure_boot_on", help="label for the current boot condition")
    parser.add_argument("--trials", type=int, default=N_TRIALS)
    parser.add_argument("--impostor-tcti", help="TCTI of a second TPM for the impostor scenario, "
                        "e.g. swtpm:host=localhost,port=2321")
    parser.add_argument("--note", default="guest re-imaged and verified by operator",
                        help="remediation evidence recorded by 'remediate'")
    args = parser.parse_args()
    {"enroll": enroll, "check": check, "attacks": attacks, "remediate": remediate}[args.command](args)


if __name__ == "__main__":
    main()
