#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
node --input-type=module <<'JS'
import assert from 'node:assert/strict';
import {stageOneBSchedule,stageOneBWindow} from './scripts/hub/stage-one-b.mjs';
const manifest={training:[{stats:{records:971}},{stats:{records:1001}}]};
const s=stageOneBSchedule(manifest,500,50);
assert.equal(s.rounds,3);
assert.deepEqual(s.windows.map(x=>x[0]),[{recordOffset:0,steps:323},{recordOffset:323,steps:324},{recordOffset:647,steps:324}]);
assert.deepEqual(s.windows.map(x=>x[1]),[{recordOffset:0,steps:333},{recordOffset:333,steps:334},{recordOffset:667,steps:334}]);
assert.throws(()=>stageOneBWindow(971,3,4));
assert.throws(()=>stageOneBSchedule(manifest,500,400));
JS
w=$(mktemp -d)
trap 'rm -rf "$w"' EXIT
b=./build/ethiel
"$b" tokenizer --input examples/pretrain.txt --out "$w/tok" --vocab 320 >/dev/null
t=(--tokenizer "$w/tok")
"$b" init "${t[@]}" --config configs/tiny-pretrain.conf --out "$w/base"
for i in 0 1; do
  steps=$((i+2))
  sed -e "s/^steps=.*/steps=$steps/" -e 's/^batch=.*/batch=1/' configs/tiny-pretrain.conf > "$w/worker-$i.conf"
  for j in 0 1 2 3; do echo "Distinct record $j for worker $i."; done > "$w/worker-$i.txt"
  "$b" prepare "${t[@]}" --phase pretrain --context 64 --input "$w/worker-$i.txt" --out "$w/worker-$i.data" >/dev/null
  "$b" pretrain "${t[@]}" --config "$w/worker-$i.conf" --data "$w/worker-$i.data" --from "$w/base" \
      --out "$w/worker-$i.part" --parts 2 --part "$i" --round 1 --record-offset 1 --log-every 0
  echo "$w/worker-$i.part" >> "$w/parts"
done
args=(assemble "${t[@]}" --manifest "$w/parts" --phase pretrain --base "$w/base" --parts 2 --round 1 --step 3 --out "$w/merged")
if "$b" "${args[@]}"; then exit 1; fi
if "$b" "${args[@]}" --owner-steps '3,2'; then exit 1; fi
"$b" "${args[@]}" --owner-steps '2,3'
"$b" inspect "${t[@]}" --checkpoint "$w/merged" | grep 'step=3 optimizer=0'
echo 'Stage 1B exact cursor schedule and unequal-step assembly tests passed'
