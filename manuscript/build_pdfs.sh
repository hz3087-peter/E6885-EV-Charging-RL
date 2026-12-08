#!/bin/sh
# Build both manuscript artifacts with a local TeX Live installation.
set -eu
source_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
mkdir -p "${1:-$source_dir/build}"
out_dir=$(CDPATH= cd -- "${1:-$source_dir/build}" && pwd)
export SOURCE_DATE_EPOCH=${SOURCE_DATE_EPOCH:-1796745600}
export FORCE_SOURCE_DATE=1
export TEXINPUTS="$source_dir:${TEXINPUTS:-}"
build() {
    job=$1
    input=$2
    for pass in 1 2 3; do
        pdflatex -interaction=nonstopmode -halt-on-error -file-line-error -no-shell-escape \
            -output-directory="$out_dir" -jobname="$job" "$input" > "$out_dir/$job-pass-$pass.log" 2>&1 || {
            tail -40 "$out_dir/$job-pass-$pass.log"
            return 1
        }
    done
}
cd "$source_dir"
build final_report main.tex
cd "$source_dir/supplementary"
build final_supplement supplement.tex
