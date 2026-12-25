#!/bin/bash
# Fetch Fermion's compiled Neutrino-2 runtime and its licences into a folder.
#
# It is published only inside the fermion-research wheel. The wheel and each file taken from
# it are pinned by SHA-256, so a changed upload stops the build instead of shipping.
#
# Usage: packaging/fetch-neutrino.sh <folder>
set -euo pipefail

OUT="${1:?usage: fetch-neutrino.sh <folder>}"
WHEEL="fermion_research-0.3.34-py3-none-any.whl"
URL="https://files.pythonhosted.org/packages/50/4d/e4f7952a92209945d6546e1e17e88be55d14fbb80e6775f2425e87d356d1/$WHEEL"
WHEEL_SHA="d1967cbfb32143a1116201efdcf2915072cedfb11eb712f338c563066d23b06b"

mkdir -p "$OUT"
cat > "$OUT/SHA256SUMS" <<SUMS
b44a318d4e9c6912ad15ef9abe62e9d8ad088a6caea206821511de06aebf8e89  libfermion_n2.dylib
7acc4a1acfbc7593747ff3eb64f4f1839bd07d0c5af35760595847803cb0b756  fermion_n2.metallib
e5dc9119b6363e5428f0258812e1d05c5ce6afab3674acc8dde1b9ad02c18486  fermion_n2_m32.metallib
SUMS
if (cd "$OUT" && shasum -a 256 -c SHA256SUMS >/dev/null 2>&1) \
    && [ -f "$OUT/LICENSE-NEUTRINO-2.md" ] && [ -f "$OUT/NOTICE-NEUTRINO-2" ]; then
    exit 0
fi

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
curl --fail --silent --show-error --location --output "$TMP/$WHEEL" "$URL"
echo "$WHEEL_SHA  $TMP/$WHEEL" | shasum -a 256 -c - >/dev/null
unzip -q -o -j "$TMP/$WHEEL" \
    'fermion/_neutrino2/native/libfermion_n2.dylib' \
    'fermion/_neutrino2/native/fermion_n2.metallib' \
    'fermion/_neutrino2/native/fermion_n2_m32.metallib' \
    '*/licenses/LICENSE-NEUTRINO-2.md' '*/licenses/NOTICE-NEUTRINO-2' \
    -d "$OUT"
(cd "$OUT" && shasum -a 256 -c SHA256SUMS >/dev/null)
