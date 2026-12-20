#!/usr/bin/env bash
# Convert the upstream processed Parquet splits and reuse the verified seed tokenizer.
set -euo pipefail
cd "$(dirname "$0")/.."
work=${1:-run/wikitext103-matrix}
b=${ETHIEL_BINARY:-./build/ethiel}
mkdir -p "$work"
work=$(realpath -- "$work")
test ! -e "$work/dataset"
tmp=$(mktemp -d "$work/.prepare.XXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
mkdir "$tmp/dataset" "$tmp/source"
repo=https://huggingface.co/datasets/Salesforce/wikitext
api=https://huggingface.co/api/datasets/Salesforce/wikitext
variant=wikitext-103-v1
get() { curl --fail --silent --show-error --location --retry 4 --max-time 600 "$@"; }
revision=${WIKITEXT_SOURCE_REVISION:-$(get "$api" | jq -er .sha)}
[[ $revision =~ ^[0-9a-f]{40}$ ]]
get "$api/tree/$revision/$variant?recursive=true" > "$tmp/tree.json"
get "https://github.com/duckdb/duckdb/releases/download/v1.4.4/duckdb_cli-linux-amd64.zip" -o "$tmp/duckdb.zip"
printf 'ea79eae4233f1aba9a020c8a61877de38a789bc62cdd37485d3589cd77dc0d3e  %s\n' "$tmp/duckdb.zip" | sha256sum --check --status
unzip -q "$tmp/duckdb.zip" -d "$tmp"
printf 'split\tbytes\trows\twords\n' > "$work/source-stats.tsv"
for split in train validation test; do
    mapfile -t files < <(jq -r --arg s "$split" '.[] | select(.type=="file") | .path | select(test("^wikitext-103-v1/"+$s+"-[0-9]+-of-[0-9]+\\.parquet$"))' "$tmp/tree.json" | sort)
    (( ${#files[@]} > 0 )) || { echo "No upstream Parquet files for $split at $revision" >&2; exit 1; }
    for i in "${!files[@]}"; do
        item=${files[$i]}
        [[ $item =~ ^wikitext-103-v1/[a-z]+-([0-9]+)-of-([0-9]+)\.parquet$ ]]
        (( 10#${BASH_REMATCH[1]} == i && 10#${BASH_REMATCH[2]} == ${#files[@]} ))
        get "$repo/resolve/$revision/$item" -o "$tmp/source/${item##*/}"
    done
    # One VARCHAR per physical line. Upstream text values are lines; strip their
    # terminal newline but fail on any embedded newline rather than changing rows.
    (
        cd "$tmp/source"
        "$tmp/duckdb" -batch -bail -list -noheader -c "SELECT CASE WHEN contains(line, chr(10)) OR contains(line, chr(13)) THEN error('embedded line break in WikiText row') ELSE line END FROM (SELECT rtrim(coalesce(text,''), chr(13)||chr(10)) AS line FROM read_parquet('$split-*.parquet'));" > "$split.txt"
    )
    read -r rows words bytes < <(LC_ALL=C wc -lwc < "$tmp/source/$split.txt")
    printf '%s\t%s\t%s\t%s\n' "$split" "$bytes" "$rows" "$words" >> "$work/source-stats.tsv"
    if [[ $split == train ]]; then (( rows >= 1000000 && words >= 90000000 )); fi
done
cat "$work/source-stats.tsv"
tok="$tmp/dataset/tokenizer.ethtok"
# Reuse the exact WikiText-2 pilot tokenizer so the embedding vocabulary is unchanged.
ETHIEL_DATASET=wikitext-2 node --input-type=module - "$tok" <<'JS'
import {openInputStore} from './scripts/hub/input-store.mjs';
import {readManifest, downloadTokenizer} from './scripts/hub/download-input.mjs';
const data=openInputStore('60e4ab33d6a7aefdf368f1b728aa1bf9e4c58dbc');
const {manifest}=await readManifest(data,'pretrain');
await downloadTokenizer(data,manifest,process.argv[2]);
JS
ref="$tmp/reference.ethdata"
phase="$tmp/dataset/pretrain"
args=(prepare --phase pretrain --tokenizer "$tok" --context 256)
"$b" "${args[@]}" --input "$tmp/source/train.txt" --out "$ref"
"$b" shard-data --tokenizer "$tok" --data "$ref" --out "$phase" --count 20
for split in validation test; do
    "$b" "${args[@]}" --input "$tmp/source/$split.txt" --out "$phase/$split.ethdata"
done
# Equal row quotas (maximum gap one) and no more than one full window of target skew.
ETHIEL_BINARY="$b" node scripts/hub/seal-dataset.mjs pretrain "$tok" "$phase" "$ref" 20 256
cat > "$tmp/dataset/WIKITEXT103-SOURCE.md" <<PROVENANCE
# WikiText-103 v1 (processed) source

Source: [Salesforce/wikitext at $revision]($repo/tree/$revision/$variant).
Variant: wikitext-103-v1 (processed, not the raw variant). Original train, validation and test splits preserved.
Reuses the seed model's byte BPE tokenizer. Ethiel prepared 256-position windows and verified exact-once allocation across 20 training files. See the dataset manifest and shard audit. See the upstream dataset card for attribution and licensing.
PROVENANCE
mv -- "$tmp/dataset" "$work/dataset"
