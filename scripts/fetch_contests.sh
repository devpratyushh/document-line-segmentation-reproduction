#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
if [ "$#" -eq 0 ]; then set -- 2009 2010; fi
for year in "$@"; do
    case "$year" in
        2009) evaluator=HandSegmCont2009Eval_v2.rar ;;
        2010) evaluator=HandSegmCont2010Eval.rar ;;
        *) echo "Choose 2009 or 2010" >&2; exit 2 ;;
    esac
    dir="data/raw/$year"
    mkdir -p "$dir"
    for archive in images_test.rar gt_lines_test.rar "$evaluator"; do
        target="$dir/$archive"
        if [ ! -f "$target" ]; then
            curl --fail --location --silent --show-error --retry 2 \
                "https://users.iit.demokritos.gr/~bgat/HandSegmCont$year/Benchmark/$archive" --output "$target.part"
            mv "$target.part" "$target"
        fi
    done
    awk -v dir="$dir/" 'index($2, dir) == 1' data/contest-sha256.txt | shasum -a 256 -c
done
