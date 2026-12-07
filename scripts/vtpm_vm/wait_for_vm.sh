#!/usr/bin/env bash
# Block until the guest accepts SSH and has finished booting.
# Usage: bash scripts/vtpm_vm/wait_for_vm.sh VM_DIR
set -euo pipefail

VM_DIR="${1:?usage: $0 VM_DIR}"
for _ in $(seq 60); do
  if ssh -i "$VM_DIR/vm_key" -p 2222 -o BatchMode=yes -o ConnectTimeout=3 \
      -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR \
      ubuntu@localhost 'timeout 90 systemctl is-system-running --wait >/dev/null 2>&1; true'; then
    exit 0
  fi
  sleep 3
done
echo "VM did not come up within 180s" >&2
exit 1
