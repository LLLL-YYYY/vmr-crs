#!/bin/sh
set -eu
cd "$(dirname "$0")/../paper"
if [ -n "${XELATEX_FORMAT:-}" ]; then
  xelatex -fmt="$XELATEX_FORMAT" -interaction=nonstopmode -halt-on-error manuscript.tex
  xelatex -fmt="$XELATEX_FORMAT" -interaction=nonstopmode -halt-on-error manuscript.tex
else
  xelatex -interaction=nonstopmode -halt-on-error manuscript.tex
  xelatex -interaction=nonstopmode -halt-on-error manuscript.tex
fi
