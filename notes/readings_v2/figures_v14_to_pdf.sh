#!/bin/bash
# Paper v1.4 (26 Nov 2026): print the two SVG figures that make_figures_v14.py writes to PDF for tectonic, with
# headless Google Chrome on the Mac, as was done for v1.4. Each SVG is wrapped in an HTML page whose @page size is the
# SVG's own width and height, so the PDF page is the figure at its drawn size. The HTML pages go to a scratch folder given
# as the second argument (it must exist); nothing else is written but the two PDFs beside the SVGs.
# Usage (from the repo root): bash notes/readings_v2/figures_v14_to_pdf.sh paper/figures SCRATCH_DIR
set -euo pipefail
FIGS=${1:?figure folder}
TMP=${2:?scratch folder}
CHROME="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
[[ -x "$CHROME" ]] || { echo "no Chrome at $CHROME" >&2; exit 2; }
[[ -d "$TMP" ]] || { echo "no scratch folder $TMP" >&2; exit 2; }
for f in fig_alpha fig_k2; do
  svg="$FIGS/$f.svg"
  w=$(grep -o 'width="[0-9]*"' "$svg" | head -1 | tr -dc 0-9)
  h=$(grep -o 'height="[0-9]*"' "$svg" | head -1 | tr -dc 0-9)
  html="$TMP/$f.html"
  printf '<!doctype html><html><head><meta charset="utf-8"><style>@page{size:%spx %spx;margin:0}html,body{margin:0;padding:0}svg{display:block}</style></head><body>' "$w" "$h" > "$html"
  cat "$svg" >> "$html"
  printf '</body></html>' >> "$html"
  "$CHROME" --headless --disable-gpu --no-pdf-header-footer --print-to-pdf="$FIGS/$f.pdf" "file://$html" 2>/dev/null
  echo "$f: ${w} x ${h} px -> $FIGS/$f.pdf"
done
