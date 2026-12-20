#!/usr/bin/env bash
# Fetch the official split files from the pinned PyTorch Examples mirror.
set -euo pipefail
[[ $# == 1 ]] || { echo 'Usage: fetch-wikitext2.sh SOURCE_DIR' >&2; exit 2; }
out=$1
commit=d5678bc8ac0cdd79dbd5e44d4130271018bcec4e
mkdir -p -- "$out"
if [[ ! -s "$out/README" || ! -s "$out/train.txt" || ! -s "$out/valid.txt" || ! -s "$out/test.txt" ]]; then
    src=$(mktemp -d "$out/.download.XXXXXX")
    trap 'rm -rf -- "$src"' EXIT
    curl --fail --silent --show-error --location --retry 2 --max-time 90 \
        "https://codeload.github.com/pytorch/examples/tar.gz/$commit" |
        tar -xz --strip-components=4 -C "$src" --wildcards '*/word_language_model/data/wikitext-2/*'
    for f in README train.txt valid.txt test.txt; do test -s "$src/$f"; done
    for f in README train.txt valid.txt test.txt; do mv -- "$src/$f" "$out/$f"; done
fi
printf 'Corpus: WikiText-2 (pytorch/examples@%s)\n' "$commit"
