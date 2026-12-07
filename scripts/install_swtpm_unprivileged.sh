#!/usr/bin/env bash
# Install swtpm + libtpms into a user-writable prefix with no root/sudo
# access required. Useful on shared machines where the account is not in
# the sudoers file (as on the dev host this project was built on).
#
# tpm2-tools itself and the swtpm TCTI library are assumed already present
# system-wide (they were on the reference host); this script only fetches
# the two packages that were missing: swtpm and libtpms0.
#
# Usage:
#   bash scripts/install_swtpm_unprivileged.sh [PREFIX]
# Then, in any shell that needs swtpm:
#   source <(bash scripts/install_swtpm_unprivileged.sh --env)
set -euo pipefail

PREFIX="${1:-$HOME/.local/swtpm-prefix}"

if [[ "${1:-}" == "--env" ]]; then
  # Print shell exports for sourcing, given an already-installed PREFIX.
  PREFIX="${2:-$HOME/.local/swtpm-prefix}"
  LIBDIR="$PREFIX/usr/lib/$(uname -m)-linux-gnu"
  echo "export LD_LIBRARY_PATH=\"$LIBDIR:$LIBDIR/swtpm:\${LD_LIBRARY_PATH:-}\""
  echo "export PATH=\"$PREFIX/usr/bin:\$PATH\""
  exit 0
fi

WORKDIR="$(mktemp -d)"
trap 'rm -rf "$WORKDIR"' EXIT

echo "Downloading swtpm + libtpms0 (no root required for apt-get download) ..."
cd "$WORKDIR"
apt-get download swtpm libtpms0

mkdir -p "$PREFIX"
for deb in *.deb; do
  echo "Extracting $deb into $PREFIX ..."
  dpkg-deb -x "$deb" "$PREFIX"
done
# Note: dpkg-deb -x already extracts the SONAME symlink (libtpms.so.0 ->
# libtpms.so.0.9.3) exactly as shipped in the package -- no manual symlink
# fixup needed or wanted here.

echo "Done. swtpm binary: $PREFIX/usr/bin/swtpm"
echo "Verify with:"
echo "  eval \"\$(bash $0 --env $PREFIX)\""
echo "  $PREFIX/usr/bin/swtpm --version"
