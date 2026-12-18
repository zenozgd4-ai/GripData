#!/usr/bin/env bash
# Build the static landing page into _site/ (used by .github/workflows/pages.yml).
# Regenerates the live demo with `gripdata demo` so the page always shows the current viewer.
set -euo pipefail
OUT="${1:-_site}"
TMP="$(mktemp -d)"
rm -rf "$OUT" && mkdir -p "$OUT/demo"
cp site/index.html "$OUT/"
cp docs/demo.gif "$OUT/"
gripdata demo --no-view -o "$TMP"
R="$TMP/refined"
cp "$R/viewer.html" "$R/oqs_report.html" "$OUT/demo/"
mkdir -p "$OUT/demo/dataset"
cp -r "$R/dataset/videos" "$OUT/demo/dataset/"
touch "$OUT/.nojekyll"
echo "site built in $OUT"
