#!/bin/bash
# Build the poster: plots from ../slides/data.py, then LuaLaTeX twice (TikZ page anchors). Seconds; login node is fine.
set -e
cd "$(dirname "$0")"
source ~/miniconda3/etc/profile.d/conda.sh && conda activate simbench
python figures.py > /dev/null
rsvg-convert -f pdf -o figs/ista.pdf ../slides/assets/ista.svg
rsvg-convert -f pdf -o figs/neurips.pdf assets/neurips.svg
for i in 1 2; do lualatex -interaction=nonstopmode -halt-on-error poster.tex > /dev/null; done
rm -f poster.aux poster.log
echo "poster.pdf"
