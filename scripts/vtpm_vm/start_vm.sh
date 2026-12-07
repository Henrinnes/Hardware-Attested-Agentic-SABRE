#!/usr/bin/env bash
# Boot the guest built by create_vm.sh, in the background.
#   SSH:     ssh -i VM_DIR/vm_key -p 2222 ubuntu@localhost
#   Console: VM_DIR/console.log
#
# Usage: bash scripts/vtpm_vm/start_vm.sh VM_DIR [--no-secure-boot]
#
# --no-secure-boot boots the same disk and TPM state with non-Secure-Boot
# OVMF firmware, which changes the measured boot (PCRs 0 and 7) -- the
# boot-tampering scenario of experiment_vm_attestation.py.
set -euo pipefail

VM_DIR="${1:?usage: $0 VM_DIR [--no-secure-boot]}"
cd "$VM_DIR"

firmware=(
  -machine q35,smm=on
  -global driver=cfi.pflash01,property=secure,value=on
  -drive if=pflash,format=raw,unit=0,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.secboot.fd
)
if [[ "${2:-}" == "--no-secure-boot" ]]; then
  firmware=(
    -machine q35
    -drive if=pflash,format=raw,unit=0,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd
  )
fi

extra_disks=()
if [[ -f data.qcow2 ]]; then
  extra_disks=(
    -drive if=none,id=data0,format=qcow2,file=data.qcow2
    -device virtio-blk-pci,drive=data0,serial=data0
  )
fi

swtpm socket --tpm2 --tpmstate dir=tpm \
  --ctrl type=unixio,path=tpm/swtpm-sock \
  --log file=tpm/swtpm.log \
  --pid file=tpm/swtpm.pid --daemon
for _ in $(seq 50); do [[ -S tpm/swtpm-sock ]] && break; sleep 0.1; done

qemu-system-x86_64 \
  -name tpm-vm -enable-kvm -cpu host -smp 2 -m 2048 \
  "${firmware[@]}" \
  -drive if=pflash,format=raw,unit=1,file=OVMF_VARS.fd \
  -chardev socket,id=chrtpm,path=tpm/swtpm-sock \
  -tpmdev emulator,id=tpm0,chardev=chrtpm \
  -device tpm-crb,tpmdev=tpm0 \
  -drive if=virtio,format=qcow2,file=disk.qcow2 \
  -drive if=virtio,format=raw,file=seed.img \
  "${extra_disks[@]}" \
  -netdev user,id=net0,hostfwd=tcp:127.0.0.1:2222-:22 \
  -device virtio-net-pci,netdev=net0 \
  -display none -serial file:console.log \
  -pidfile qemu.pid -daemonize
