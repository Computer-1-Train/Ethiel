#!/usr/bin/env bash
# Build and audit the 20-way WikiText-2 training input. Does not start training.
set -euo pipefail
cd "$(dirname "$0")/.."
work=${1:-run/wikitext2-matrix}
b=${ETHIEL_BINARY:-./build/ethiel}
test -x "$b" || { echo 'Build first: make -j2' >&2; exit 1; }
mkdir -p -- "$work"
scripts/fetch-wikitext2.sh "$work/source"
{
    printf 'split\tbytes\traw_rows\tnonblank_rows\twhitespace_delimited_words\n'
    for split in train valid test; do
        src="$work/source/$split.txt"
        read -r rows words bytes < <(LC_ALL=C wc -lwc < "$src")
        nonblank=$(LC_ALL=C awk 'NF {n++} END {print n+0}' "$src")
        printf '%s\t%s\t%s\t%s\t%s\n' "$split" "$bytes" "$rows" "$nonblank" "$words"
    done
} | tee "$work/source-stats.tsv"
# Publish the dataset directory only after the strict audit has passed.
if [[ -e "$work/dataset" ]]; then
    echo "Prepared dataset already exists: $work/dataset (use a new work directory to rebuild)" >&2
    exit 1
fi
build=$(mktemp -d "$work/.prepare.XXXXXX")
trap 'rm -rf -- "$build"' EXIT
mkdir -- "$build/dataset"
tok="$build/dataset/tokenizer.ethtok"
"$b" tokenizer --input "$work/source/train.txt" --out "$tok" --vocab 2048 --max-bytes 524288
args=(prepare --phase pretrain --tokenizer "$tok" --context 256)
"$b" "${args[@]}" --input "$work/source/train.txt" --out "$build/reference.ethdata"
phase="$build/dataset/pretrain"
"$b" shard-data --tokenizer "$tok" --data "$build/reference.ethdata" --out "$phase" --count 20
"$b" "${args[@]}" --input "$work/source/valid.txt" --out "$phase/validation.ethdata"
"$b" "${args[@]}" --input "$work/source/test.txt" --out "$phase/test.ethdata"
ETHIEL_BINARY="$b" node scripts/hub/seal-dataset.mjs pretrain "$tok" "$phase" "$build/reference.ethdata" 20 1
cat > "$build/dataset/WIKITEXT2-SOURCE.md" <<'PROVENANCE'
# WikiText-2 source and attribution

Corpus: WikiText-2, derived from Wikipedia articles. See the [upstream dataset card and license](https://huggingface.co/datasets/Salesforce/wikitext). Splits were obtained from [PyTorch Examples at a pinned revision](https://github.com/pytorch/examples/tree/d5678bc8ac0cdd79dbd5e44d4130271018bcec4e/word_language_model/data/wikitext-2).

Ethiel fitted a 2,048-token byte BPE vocabulary on the official training split, prepared 256-position windows and balanced the training records across 20 files. Official validation and test splits were preserved as separate prepared files. See `pretrain/dataset-manifest.json` and the accompanying shard audit.
PROVENANCE
mv -- "$build/reference.ethdata" "$work/reference.ethdata"
mv -- "$build/dataset" "$work/dataset"
printf 'Verified matrix input: %s/dataset\n' "$work"
