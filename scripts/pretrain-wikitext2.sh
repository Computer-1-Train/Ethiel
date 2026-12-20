#!/usr/bin/env bash
# Run from any directory. With a checkpoint present, resume its original schedule.
set -euo pipefail
cd "$(dirname "$0")/.."
run=${1:-run/wikitext2}
b=./build/ethiel
if [[ ! -x "$b" ]]; then
    echo 'Build first: make -j2' >&2
    exit 1
fi
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
mkdir -p "$run/source"
commit=d5678bc8ac0cdd79dbd5e44d4130271018bcec4e
if [[ ! -s "$run/source/README" || ! -s "$run/source/train.txt" || ! -s "$run/source/valid.txt" || ! -s "$run/source/test.txt" ]]; then
    src=$(mktemp -d "$run/source-download.XXXXXX")
    trap 'rm -rf -- "$src"' EXIT
    curl --fail --silent --show-error --location --retry 2 --max-time 90 \
        "https://codeload.github.com/pytorch/examples/tar.gz/$commit" |
        tar -xz --strip-components=4 -C "$src" --wildcards '*/word_language_model/data/wikitext-2/*'
    for f in README train.txt valid.txt test.txt; do
        test -s "$src/$f"
        mv -- "$src/$f" "$run/source/$f"
    done
fi
printf 'Corpus: WikiText-2 (pytorch/examples@%s)\n' "$commit"
checkpoint="$run/pretrain.ethckpt"
tok=(--tokenizer "$run/tokenizer.ethtok")
common=("${tok[@]}" --data "$run/train.ethdata" --val "$run/valid.ethdata" --out "$checkpoint" --eval-limit 128)
if [[ ! -f "$checkpoint" ]]; then
    if [[ ! -f "${tok[1]}" ]]; then
        "$b" tokenizer --input "$run/source/train.txt" --out "${tok[1]}" --vocab 2048 --max-bytes 524288
    fi
    # Prepare only the official train/validation splits. Leave test.txt untouched.
    for split in train valid; do
        "$b" prepare --phase pretrain "${tok[@]}" --input "$run/source/$split.txt" \
            --context 256 --out "$run/$split.ethdata"
    done
    # Commit a recovery point immediately and verify real-data validation before continuing.
    "$b" pretrain "${common[@]}" --config configs/wikitext2-cpu.conf --until 1
fi
"$b" resume "${common[@]}" --from "$checkpoint" --save-every 25 --eval-every 250 --log-every 5
