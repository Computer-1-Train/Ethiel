#!/usr/bin/env bash
# Prepare per-worker input files to upload to a Hugging Face dataset repository.
set -euo pipefail
if [[ $# != 8 ]]; then
    echo 'Usage: stage-matrix-data.sh PHASE TOKENIZER TRAIN VALIDATION TEST CONTEXT WORKERS OUT_DIR' >&2
    exit 2
fi
phase=$1 tok=$2 train=$3 validation=$4 test=$5 context=$6 workers=$7 out=$8
[[ $phase == pretrain || $phase == sft ]] || { echo 'Expected pretrain or sft' >&2; exit 2; }
[[ $workers =~ ^([2-9]|1[0-9]|20)$ ]] || { echo 'Expected 2..20 workers' >&2; exit 2; }
for file in "$tok" "$train" "$validation" "$test"; do test -s "$file"; done
for pair in 'train validation' 'train test' 'validation test'; do
    read -r a b <<< "$pair"
    if cmp -s -- "${!a}" "${!b}"; then echo "Duplicate source splits: $a and $b" >&2; exit 1; fi
done
bin=${ETHIEL_BINARY:-"$(dirname "$0")/../build/ethiel"}
mkdir -p -- "$out"
if [[ -e $out/$phase ]]; then echo "Phase already exists: $out/$phase" >&2; exit 1; fi
if [[ -e $out/tokenizer.ethtok ]]; then cmp -- "$tok" "$out/tokenizer.ethtok"; fi
work=$(mktemp -d "$out/.stage.XXXXXX")
trap 'rm -rf -- "$work"' EXIT
args=(prepare --phase "$phase" --tokenizer "$tok" --context "$context")
"$bin" "${args[@]}" --input "$train" --out "$work/reference.ethdata"
"$bin" shard-data --tokenizer "$tok" --data "$work/reference.ethdata" --out "$work/compiled" --count "$workers"
"$bin" "${args[@]}" --input "$validation" --out "$work/compiled/validation.ethdata"
"$bin" "${args[@]}" --input "$test" --out "$work/compiled/test.ethdata"
ETHIEL_BINARY="$bin" node "$(dirname "$0")/hub/seal-dataset.mjs" "$phase" "$tok" "$work/compiled" "$work/reference.ethdata" "$workers"
if [[ ! -e $out/tokenizer.ethtok ]]; then cp -- "$tok" "$out/tokenizer.ethtok"; fi
mv -- "$work/compiled" "$out/$phase"
