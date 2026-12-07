#!/usr/bin/env bash
# Run the full experiment_vm_attestation.py sequence against the guest in
# VM_DIR, rebooting it into each boot condition:
#
#   1. Secure Boot on   enroll AK + baseline, seal key; benign release trials
#   2. Secure Boot off  same disk and TPM, different measured boot
#   3. Secure Boot on   back to the trusted boot
#   4. attacks          replay, forged PCR report, impostor TPM, containment
#                       (PCR 15 extended and recorded by the verifier)
#   5. reboot           unremediated reboot: PCR 15 is clear again, but the
#                       verifier's containment record still denies release
#   6. remediate        operator confirms remediation; release resumes
#
# Usage: bash scripts/vtpm_vm/run_vm_experiment.sh VM_DIR [IMPOSTOR_TCTI] [TRIALS]
# IMPOSTOR_TCTI is a second TPM for the impostor scenario, e.g. a host swtpm
# at swtpm:host=localhost,port=2321 (see experiment_real_attestation.py).
set -euo pipefail

VM_DIR="$(realpath "${1:?usage: $0 VM_DIR [IMPOSTOR_TCTI] [TRIALS]}")"
IMPOSTOR_TCTI="${2:-}"
TRIALS="${3:-100}"
HERE="$(dirname "$(realpath "$0")")"
ROOT="$(realpath "$HERE/../..")"
PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"

experiment() {
  "$PYTHON" "$ROOT/src/pipeline/experiment_vm_attestation.py" "$@" \
    --ssh-key "$VM_DIR/vm_key" --trials "$TRIALS"
}

boot() {
  bash "$HERE/stop_vm.sh" "$VM_DIR"
  bash "$HERE/start_vm.sh" "$VM_DIR" "$@"
  bash "$HERE/wait_for_vm.sh" "$VM_DIR"
}

rm -f "$ROOT/results/vm_attestation.csv" "$ROOT/results/vm_attestation_latency.csv"

boot
experiment enroll
experiment check --boot secure_boot_on

boot --no-secure-boot
experiment check --boot secure_boot_off

boot
experiment check --boot secure_boot_on_rebooted
experiment attacks --boot secure_boot_on_rebooted ${IMPOSTOR_TCTI:+--impostor-tcti "$IMPOSTOR_TCTI"}

boot
experiment check --boot rebooted_after_containment

experiment remediate
experiment check --boot after_remediation

echo "Results: $ROOT/results/vm_attestation.csv, $ROOT/results/vm_attestation_latency.csv"
