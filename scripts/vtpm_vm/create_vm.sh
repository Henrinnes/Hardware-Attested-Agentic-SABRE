#!/usr/bin/env bash
# Build the QEMU/KVM guest used by experiment_vm_attestation.py: Ubuntu 24.04
# cloud image, UEFI Secure Boot (OVMF, Microsoft keys), and a swtpm-backed
# TPM 2.0 that the firmware, shim, GRUB and kernel measure the boot into.
#
# Needs (Ubuntu 24.04 host): qemu-system-x86 qemu-utils ovmf swtpm swtpm-tools
# cloud-image-utils, and read/write access to /dev/kvm.
#
# Usage: bash scripts/vtpm_vm/create_vm.sh VM_DIR
set -euo pipefail

VM_DIR="${1:?usage: $0 VM_DIR}"
IMAGE_URL="https://cloud-images.ubuntu.com/noble/current"
IMAGE="noble-server-cloudimg-amd64.img"

mkdir -p "$VM_DIR/tpm"
cd "$VM_DIR"

if [[ ! -f "$IMAGE" ]]; then
  wget -q "$IMAGE_URL/$IMAGE" "$IMAGE_URL/SHA256SUMS"
  grep " \*\?$IMAGE\$" SHA256SUMS | sha256sum -c -
fi

qemu-img create -q -f qcow2 -F qcow2 -b "$IMAGE" disk.qcow2 20G
cp /usr/share/OVMF/OVMF_VARS_4M.ms.fd OVMF_VARS.fd
ssh-keygen -q -t ed25519 -N '' -f vm_key -C tpm-vm

cat > user-data <<CLOUD
#cloud-config
hostname: tpm-vm
users:
  - name: ubuntu
    sudo: ALL=(ALL) NOPASSWD:ALL
    shell: /bin/bash
    ssh_authorized_keys:
      - $(cat vm_key.pub)
packages: [tpm2-tools]
CLOUD
cloud-localds seed.img user-data

swtpm_setup --tpm2 --tpmstate "$VM_DIR/tpm" --create-ek-cert --create-platform-cert \
  --lock-nvram --overwrite >/dev/null

echo "VM created in $VM_DIR; start it with: bash $(dirname "$0")/start_vm.sh $VM_DIR"
