#!/usr/bin/env bash
# Install a minimal but complete LaTeX toolchain (pdflatex + bibtex) into a
# user-writable prefix with no root/sudo access required -- same technique
# as install_swtpm_unprivileged.sh: apt-get download + dpkg-deb -x need no
# root, but skip Debian's postinst/tex-common maintainer scripts, which
# normally build the format files (.fmt), the kpathsea filename database
# (ls-R), and the fmtutil.cnf aggregation. This script redoes those three
# steps manually.
#
# Usage:
#   bash scripts/install_texlive_unprivileged.sh [PREFIX]
# Then, in any shell that needs it:
#   source <(bash scripts/install_texlive_unprivileged.sh --env [PREFIX])
set -euo pipefail

# Absolute path to this script: it re-invokes itself with --env after cd-ing
# into a temp dir, where a relative $0 would no longer resolve.
SELF="$(readlink -f "$0")"
DEFAULT_PREFIX="$HOME/.local/texlive-prefix"

if [[ "${1:-}" == "--env" ]]; then
  PREFIX="${2:-$DEFAULT_PREFIX}"
  cat <<EOF
export PATH="$PREFIX/usr/bin:\$PATH"
export TEXMFCNF="$PREFIX/usr/share/texmf/web2c"
export TEXMFROOT="$PREFIX/usr/share/texlive"
export TEXMFDIST="$PREFIX/usr/share/texlive/texmf-dist"
export TEXMFVAR="$PREFIX/texmf-var"
export TEXMFSYSVAR="$PREFIX/texmf-var"
export PERL5LIB="$PREFIX/usr/share/texlive/tlpkg:$PREFIX/usr/share/texlive/texmf-dist/scripts/texlive"
export PDFLATEX_FMT="$PREFIX/texmf-var/web2c/pdftex/pdflatex.fmt"
EOF
  exit 0
fi

PREFIX="${1:-$DEFAULT_PREFIX}"
PACKAGES=(
  fonts-lmodern lmodern libapache-pom-java libcommons-parent-java libcommons-logging-java
  libpotrace0 libptexenc1 libteckit0 libtexlua53-5 libzzip-0-13t64 tex-common
  preview-latex-style t1utils texlive-binaries texlive-base
  texlive-fonts-recommended texlive-latex-base libfontbox-java libpdfbox-java
  texlive-latex-recommended texlive-pictures texlive-latex-extra
  texlive-publishers
)

WORKDIR="$(mktemp -d)"
trap 'rm -rf "$WORKDIR"' EXIT
cd "$WORKDIR"

echo "Downloading ${#PACKAGES[@]} packages (no root required for apt-get download) ..."
apt-get download "${PACKAGES[@]}"

mkdir -p "$PREFIX"
for deb in *.deb; do
  echo "Extracting $deb ..."
  dpkg-deb -x "$deb" "$PREFIX"
done

echo "Removing broken symlinks that normally point at Debian-maintainer-script"
echo "output we skipped (/var/lib/texmf/...) ..."
find "$PREFIX" -xtype l -delete

echo "Folding non-texlive-tree packages (e.g. lmodern.sty ships under"
echo "/usr/share/texmf, not /usr/share/texlive/texmf-dist) into the tree"
echo "kpathsea actually searches ..."
if [[ -d "$PREFIX/usr/share/texmf" ]]; then
  cp -rn "$PREFIX/usr/share/texmf/." "$PREFIX/usr/share/texlive/texmf-dist/" 2>/dev/null || true
fi

echo "Building the kpathsea filename database (mktexlsr) ..."
eval "$(bash "$SELF" --env "$PREFIX")"
perl "$PREFIX/usr/share/texlive/texmf-dist/scripts/texlive/mktexlsr.pl" \
  "$PREFIX/usr/share/texlive/texmf-dist"

echo "Aggregating fmtutil.cnf fragments (normally done by tex-common's postinst) ..."
mkdir -p "$PREFIX/my-config"
cat "$PREFIX"/var/lib/tex-common/fmtutil-cnf/texlive/*.cnf > "$PREFIX/my-config/fmtutil.cnf"

echo "Aggregating updmap.cfg fragments the same way (font map registration,"
echo "e.g. lmodern's Map lm.map -- otherwise pdftex falls back to unscalable"
echo "Metafont bitmap fonts for lmmi/lmsy/etc and fails on font expansion) ..."
cat "$PREFIX/usr/share/texlive/texmf-dist/web2c/updmap-hdr.cfg" \
    "$PREFIX"/var/lib/tex-common/fontmap-cfg/texlive/*.cfg \
    "$PREFIX"/var/lib/tex-common/fontmap-cfg/texmf/*.cfg \
    > "$PREFIX/my-config/updmap.cfg"
perl "$PREFIX/usr/share/texlive/texmf-dist/scripts/texlive/updmap.pl" -sys \
  --cnffile "$PREFIX/my-config/updmap.cfg"

echo "Building the pdflatex format file ..."
mkdir -p "$PREFIX/texmf-var/web2c"
perl "$PREFIX/usr/share/texlive/texmf-dist/scripts/texlive/fmtutil.pl" -sys \
  --cnffile "$PREFIX/my-config/fmtutil.cnf" \
  --fmtdir "$PREFIX/texmf-var/web2c" \
  --byfmt pdflatex

echo "Done. Verify with:"
echo "  eval \"\$(bash $0 --env $PREFIX)\""
echo "  pdflatex -interaction=nonstopmode -fmt=\$PDFLATEX_FMT yourfile.tex"
echo "  bibtex.original yourfile   # for the bibliography pass"
