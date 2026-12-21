#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir "$work/prepared"
bin=./build/ethiel
tok="$work/prepared/tokenizer.ethtok"
"$bin" tokenizer --input examples/pretrain.txt --out "$tok" --vocab 320
"$bin" init --tokenizer "$tok" --config configs/tiny-pretrain.conf --out "$work/base.ethckpt"
for split in train validation; do
    input=examples/sft.tsv
    [[ $split != validation ]] || input=examples/sft-val.tsv
    "$bin" filter-sft --tokenizer "$tok" --context 64 < "$input" > "$work/$split.tsv"
    cmp "$input" "$work/$split.tsv"
    "$bin" prepare --tokenizer "$tok" --phase sft --context 64 --input "$work/$split.tsv" --out "$work/prepared/$split.ethdata"
done
[[ -z $("$bin" filter-sft --tokenizer "$tok" --context 2 < examples/sft.tsv) ]]
node --input-type=module - "$work" <<'JS'
import {fileFacts} from './scripts/hub/dataset-metadata.mjs';
import {writeFile} from 'node:fs/promises';
const root=process.argv[2], d=root+'/prepared';
await writeFile(d+'/manifest.json',JSON.stringify({schema:'ethiel.sft-pilot.v1',
  baseCheckpoint:await fileFacts(root+'/base.ethckpt'),tokenizer:await fileFacts(d+'/tokenizer.ethtok'),
  subsets:{train:await fileFacts(d+'/train.ethdata'),validation:await fileFacts(d+'/validation.ethdata')}}));
JS
pilot=(node scripts/hub/control-sft-loss.mjs "$work/prepared" "$work/base.ethckpt" configs/tiny-sft.conf "$work/results")
# Force a plateau after three evaluation checkpoints; the best real loss still wins.
SFT_EVAL_EVERY=2 SFT_MIN_DELTA=100 "${pilot[@]}"
SFT_EVAL_EVERY=2 SFT_MIN_DELTA=100 "${pilot[@]}"
if SFT_EVAL_EVERY=3 SFT_MIN_DELTA=100 "${pilot[@]}"; then exit 1; fi
node --input-type=module - "$work/results" <<'JS'
import {readFile,readdir} from 'node:fs/promises';
import assert from 'node:assert/strict';
const d=process.argv[2], j=JSON.parse(await readFile(d+'/controller.json','utf8'));
assert.equal(j.stopReason,'validation-plateau');
assert.equal(j.step,6);
assert.equal(j.history.length,4);
assert.equal(j.bestLoss,Math.min(...j.history.map(x=>x.valNll)));
assert(j.assistantTokens>0);
assert.equal((await readdir(d)).filter(f=>/^optimizer-.+\.ethckpt$/.test(f)).length,1);
assert((await readFile(d+'/loss.svg','utf8')).includes('<svg'));
JS
# Pause after one checkpoint, then reload the saved optimizer and continue.
pilot[-1]="$work/resume-results"
SFT_EVAL_EVERY=18 SFT_MAX_CHECKS=1 "${pilot[@]}" | grep -F "Paused at step 18"
SFT_EVAL_EVERY=18 "${pilot[@]}"
node --input-type=module - "$work/resume-results/controller.json" <<'JS'
import {readFile} from 'node:fs/promises';
import assert from 'node:assert/strict';
const j=JSON.parse(await readFile(process.argv[2],'utf8'));
assert.equal(j.step,36);
assert.equal(j.stopReason,'step-ceiling');
assert.equal(j.history.length,3);
JS
printf 'SFT controller test passed\n'
