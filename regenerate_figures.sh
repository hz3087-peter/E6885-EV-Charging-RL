#!/bin/sh
set -eu
cd "$(dirname "$0")"
mkdir -p report/figures
python -B -m src.final_figures
