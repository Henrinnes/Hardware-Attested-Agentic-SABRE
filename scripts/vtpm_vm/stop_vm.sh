#!/usr/bin/env bash
# Power the guest off cleanly and wait for QEMU (and with it swtpm) to exit.
# Usage: bash scripts/vtpm_vm/stop_vm.sh VM_DIR
set -euo pipefail

VM_DIR="${1:?usage: $0 VM_DIR}"
ssh -i "$VM_DIR/vm_key" -p 2222 -o BatchMode=yes -o StrictHostKeyChecking=no \
  -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR ubuntu@localhost 'sudo poweroff' || true
for _ in $(seq 60); do
  pgrep -f "qemu-system.*-name tpm-vm" >/dev/null || exit 0
  sleep 1
done
echo "VM did not power off within 60s" >&2
exit 1
