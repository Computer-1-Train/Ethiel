#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# Force CLI protocol output to stdout even when the integration fixture runs inside Actions.
unset GITHUB_OUTPUT GITHUB_STEP_SUMMARY
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
b=./build/ethiel
w=$(mktemp -d)
trap 'rm -rf "$w"' EXIT
export ETHIEL_TEST_HUB="$w/hub" HF_INPUT_REPO='tests/data' HF_REPO_ID='tests/models'
export HF_STATE_BRANCH=main SERIES=local PHASE=pretrain
export DATA_REVISION=0123456789012345678901234567890123456789
export WORKERS=2 ROUNDS=2 MAX_WINDOWS=3 TRAIN_SECONDS=20
h=(node scripts/hub/orchestrate.mjs)
d="$ETHIEL_TEST_HUB/dataset/$HF_INPUT_REPO/$DATA_REVISION"
r="$ETHIEL_TEST_HUB/model/$HF_REPO_ID/main/runs/$SERIES"
"$b" tokenizer --input examples/pretrain.txt --out "$w/tokenizer.ethtok" --vocab 320
printf '%s\n' 'This is a separate test document.' > "$w/test.txt"
printf 'user:What grows in a garden?\tassistant:Flowers.\n' > "$w/test.tsv"
./scripts/stage-matrix-data.sh pretrain "$w/tokenizer.ethtok" examples/pretrain.txt examples/pretrain-val.txt "$w/test.txt" 64 2 "$d"
./scripts/stage-matrix-data.sh sft "$w/tokenizer.ethtok" examples/sft.tsv examples/sft-val.tsv "$w/test.tsv" 64 2 "$d"
sed "s/^steps=24$/steps=500000/" configs/tiny-pretrain.conf > "$w/time.conf"
"$b" pretrain --config "$w/time.conf" --tokenizer "$w/tokenizer.ethtok" --data "$d/pretrain/train-00.ethdata" \
    --out "$w/timed.ethckpt" --seconds 1 --save-every 0 --log-every 0 | grep -E '^handoff step=[1-9][0-9]*$'
"$b" inspect --tokenizer "$w/tokenizer.ethtok" --checkpoint "$w/timed.ethckpt" | grep -F 'optimizer=1'
# Multiple tensors assigned to each owner exercise real multi-file indexes.
cat > "$w/pretrain.conf" <<'CFG'
context=100000
dim=128
layers=3
heads=4
kv_heads=2
hidden=352
steps=3
batch=1
warmup=1
CFG
export ETHIEL_CONFIG="$w/pretrain.conf" ROUND=1 WINDOW=1
"${h[@]}" plan | grep -F 'matrix={"include":[{"worker":0,"shard":0},{"worker":1,"shard":1}]}'
if WORKER=0 DATA_SHARD=1 "${h[@]}" worker; then exit 1; fi
[[ ! -e "$r/pretrain/round-0001/worker-00/state.json" ]]
fetch=(node scripts/hub/download-input.mjs worker "$w/downloaded")
mv "$d/pretrain/train-01.ethdata" "$w/train-01.hidden"
WORKER=0 DATA_SHARD=0 "${fetch[@]}"
cmp "$d/pretrain/train-00.ethdata" "$w/downloaded/train.ethdata"
mv "$w/train-01.hidden" "$d/pretrain/train-01.ethdata"
cp "$d/pretrain/train-00.ethdata" "$w/train-00.ok"
cp "$d/pretrain/train-01.ethdata" "$d/pretrain/train-00.ethdata"
if WORKER=0 DATA_SHARD=0 "${h[@]}" worker; then exit 1; fi
[[ ! -e "$r/pretrain/round-0001/worker-00/state.json" ]]
mv "$w/train-00.ok" "$d/pretrain/train-00.ethdata"
for ext in ethckpt ethpart ethdata safetensors; do
    grep -Fx "*.$ext filter=lfs diff=lfs merge=lfs -text" "$ETHIEL_TEST_HUB/model/$HF_REPO_ID/main/.gitattributes"
done
node scripts/hub/verify-input-revision.mjs "$DATA_REVISION" pretrain 2
cp "$r/pretrain/round-0001/allocation.json" "$w/allocation.first.json"
# Force a clean one-step interruption to simulate the trainer returning a time-boxed handoff.
cat > "$w/one-step" <<'SH'
#!/usr/bin/env bash
set -euo pipefail
args=("$@")
if [[ $1 == pretrain ]]; then
    for ((i=1;i<${#args[@]};i++)); do
        if [[ ${args[i]} == --until ]]; then args[i+1]=1; break; fi
    done
fi
exec ./build/ethiel "${args[@]}"
SH
chmod +x "$w/one-step"
WORKER=0 DATA_SHARD=0 ETHIEL_BINARY="$w/one-step" "${h[@]}" worker
WORKER=1 DATA_SHARD=$(( ROUND % WORKERS )) "${h[@]}" worker
"${h[@]}" finish | grep -Fx 'next_window=2'
export WINDOW=2
"${h[@]}" plan | grep -F 'matrix={"include":[{"worker":0,"shard":0}]}'
cmp "$w/allocation.first.json" "$r/pretrain/round-0001/allocation.json"
WORKER=0 DATA_SHARD=$(( (ROUND - 1) % WORKERS )) "${h[@]}" worker
"${h[@]}" finish | grep -Fx 'next_round=2'
export ROUND=2 WINDOW=1
"${h[@]}" plan | grep -F 'matrix={"include":[{"worker":0,"shard":1},{"worker":1,"shard":0}]}'
WORKER=0 DATA_SHARD=$(( (ROUND - 1) % WORKERS )) "${h[@]}" worker
WORKER=1 DATA_SHARD=$(( ROUND % WORKERS )) "${h[@]}" worker
"${h[@]}" finish | grep -Fx 'next_round=0'
"${h[@]}" test
p="$r/pretrain/published"
shopt -s nullglob
shards=("$p"/*.safetensors)
(( ${#shards[@]} == WORKERS ))
args=(eval --tokenizer "$p/tokenizer.ethtok" --data "$d/pretrain/test.ethdata")
"$b" "${args[@]}" --checkpoint "$p/model.safetensors.index.json" > "$w/sharded"
"$b" "${args[@]}" --checkpoint "$r/pretrain/round-0002/global.ethckpt" > "$w/native"
cmp "$w/native" "$w/sharded"
mv "${shards[0]}" "$w/missing"
if "$b" "${args[@]}" --checkpoint "$p/model.safetensors.index.json"; then exit 1; fi
mv "$w/missing" "${shards[0]}"
export PHASE=sft ROUNDS=1 ROUND=1
cat > "$w/sft.conf" <<'CFG'
steps=2
batch=1
warmup=1
CFG
export ETHIEL_CONFIG="$w/sft.conf"
"${h[@]}" plan | grep -F 'matrix={"include":[{"worker":0,"shard":0},{"worker":1,"shard":1}]}'
WORKER=0 DATA_SHARD=$(( (ROUND - 1) % WORKERS )) "${h[@]}" worker
WORKER=1 DATA_SHARD=$(( ROUND % WORKERS )) "${h[@]}" worker
"${h[@]}" finish | grep -Fx 'next_round=0'
"${h[@]}" test
printf 'Matrix workflow integration test passed\n'
# This full 20-job fixture uses the hardcoded model-repo input namespace, with no repo variables.
unset HF_INPUT_REPO HF_REPO_ID HF_STATE_REPO
export SERIES=twenty PHASE=pretrain WORKERS=20 ROUNDS=1 ROUND=1 WINDOW=1
export DATA_REVISION=1123456789012345678901234567890123456789
export ETHIEL_CONFIG="$w/twenty.conf"
sed -e 's/^steps=24$/steps=1/' -e 's/^warmup=2$/warmup=1/' configs/tiny-pretrain.conf > "$ETHIEL_CONFIG"
for i in {0..19}; do printf 'Training document from source %02d.\n' "$i"; done > "$w/twenty.txt"
staged="$w/default-stage"
repo_dir="$ETHIEL_TEST_HUB/model/Nexuss0781/ethiel"
./scripts/stage-matrix-data.sh pretrain "$w/tokenizer.ethtok" "$w/twenty.txt" examples/pretrain-val.txt "$w/test.txt" 64 20 "$staged" >/dev/null
node scripts/hub/upload-input.mjs "$staged" >/dev/null
test -f "$repo_dir/main/inputs/wikitext-2/pretrain/dataset-manifest.json"
test ! -e "$repo_dir/main/tokenizer.ethtok"
# Snapshot main at a fake immutable commit in the filesystem Hub fixture.
mkdir -p "$repo_dir/$DATA_REVISION"
cp -r -- "$repo_dir/main/inputs" "$repo_dir/$DATA_REVISION/"
node scripts/hub/verify-input-revision.mjs "$DATA_REVISION" pretrain 20 >/dev/null
"${h[@]}" plan | grep -Fx "matrix=$(node -e 'console.log(JSON.stringify({include:Array.from({length:20},(_,worker)=>({worker,shard:worker}))}))')"
for i in {0..19}; do WORKER="$i" DATA_SHARD="$i" "${h[@]}" worker >/dev/null; done
"${h[@]}" finish | grep -Fx 'next_round=0'
p="$repo_dir/main/runs/$SERIES/pretrain/published"
shards=("$p"/model-*-of-00020.safetensors)
(( ${#shards[@]} == 20 ))
[[ ! -e "$p/global.ethckpt" ]]
"${h[@]}" test
printf '20-owner indexed model publication passed\n'
# Production: bootstrap from pilot, publish every round, and continue across series.
export ETHIEL_DATASET=wikitext-103-v1 MODEL_CHANNEL=production
export SERIES=production-fixture ROUNDS=2 TRAIN_PUBLISH_STEPS=1
cp "$ETHIEL_CONFIG" "$w/production.conf"
sed -i 's/^steps=1$/steps=2/' "$w/production.conf"
export ETHIEL_CONFIG="$w/production.conf"
pilot="$repo_dir/main/runs/wikitext2-first-test-20261220/pretrain/round-0001"
mkdir -p "$pilot"
cp "$repo_dir/main/runs/twenty/pretrain/round-0001/global.ethckpt" "$pilot/global.ethckpt"
node scripts/hub/upload-input.mjs "$staged" >/dev/null
cp -r "$repo_dir/main/inputs/wikitext-103-v1" "$repo_dir/$DATA_REVISION/inputs/"
canonical="$repo_dir/main/models"
prod="$repo_dir/main/checkpoints/$SERIES/pretrain"
round_workers() {
    "${h[@]}" plan | grep -F '"worker":19,"shard":19'
    for i in {0..19}; do WORKER="$i" DATA_SHARD="$i" "${h[@]}" worker >/dev/null; done
}
round_workers
cmp "$pilot/global.ethckpt" "$prod/initial.ethckpt"
"${h[@]}" finish | grep -Fx 'next_round=2'
cmp "$prod/round-0001/global.ethckpt" "$canonical/checkpoint.ethckpt"
shards=("$canonical"/model-*-of-00020.safetensors)
(( ${#shards[@]} == 20 ))
"${h[@]}" test
export ROUND=2
round_workers
"${h[@]}" finish | grep -Fx 'next_round=0'
cmp "$prod/round-0002/global.ethckpt" "$canonical/checkpoint.ethckpt"
grep -F '"recordOffset":4' "$prod/round-0002/worker-00/state.json"
export SERIES=production-next ROUND=1 ROUNDS=1
"${h[@]}" plan | grep -F '"worker":19,"shard":19'
next="$repo_dir/main/checkpoints/$SERIES/pretrain"
cmp "$canonical/checkpoint.ethckpt" "$next/initial.ethckpt"
grep -F '"startOffset":8' "$next/plan.json"
printf 'Production checkpoint and data cursor continuity passed\n'
# Source mode: the fixture repository holds Parquet; only range metadata is published.
export ETHIEL_INPUT_MODE=source MODEL_CHANNEL=experiment SERIES=source-fixture ROUNDS=1 ROUND=1 WINDOW=1 WORKERS=2
export DATA_REVISION=3123456789012345678901234567890123456789
node tests/source-ranges.mjs "$w" "$w/tokenizer.ethtok"
node scripts/hub/plan-source-ranges.mjs publish "$w/ranges.json"
source_main="$repo_dir/main/inputs/source-ranges"
[[ $(find "$source_main" -type f | wc -l) -eq 1 ]]
test -f "$source_main/pretrain/dataset-manifest.json"
mkdir -p "$repo_dir/$DATA_REVISION/inputs"
cp -r "$source_main" "$repo_dir/$DATA_REVISION/inputs/"
"${h[@]}" plan | grep -F 'matrix={"include":[{"worker":0,"shard":0},{"worker":1,"shard":1}]}'
WORKER=0 DATA_SHARD=0 node scripts/hub/download-input.mjs worker "$w/source-a" > "$w/source-entry.json"
WORKER=0 DATA_SHARD=0 node scripts/hub/download-input.mjs worker "$w/source-b" > /dev/null
cmp "$w/source-a/train.ethdata" "$w/source-b/train.ethdata"
WORKER=0 DATA_SHARD=0 ETHIEL_BINARY="$w/one-step" "${h[@]}" worker
WORKER=1 DATA_SHARD=1 "${h[@]}" worker
"${h[@]}" finish | grep -Fx 'next_window=2'
export WINDOW=2
"${h[@]}" plan | grep -F 'matrix={"include":[{"worker":0,"shard":0}]}'
WORKER=0 DATA_SHARD=0 "${h[@]}" worker | grep -F 'starting_step=1'
"${h[@]}" finish | grep -Fx 'next_round=0'
"${h[@]}" test
[[ $(find "$source_main" -type f | wc -l) -eq 1 ]]
printf 'Source-range worker, resume, and separate evaluation passed with metadata-only publication\n'
# Exercise the actual production profile route with tiny routed weights and no Hub traffic.
export MODEL_CHANNEL=production MODEL_PROFILE=moe-wikipedia HF_STATE_REPO=tests/moe-model
unset TRAIN_PUBLISH_STEPS
export SERIES=moe-source-fixture ROUND=1 WINDOW=1 ROUNDS=1
printf '\nexperts=4\nexperts_per_token=2\nrouter_aux=0.01\n' >> "$ETHIEL_CONFIG"
"${h[@]}" plan | grep -F 'Fresh MoE initialization'
WORKER=0 DATA_SHARD=0 ETHIEL_BINARY="$w/one-step" "${h[@]}" worker | grep -F 'routed_expert_slots='
WORKER=1 DATA_SHARD=1 "${h[@]}" worker
"${h[@]}" finish | grep -Fx 'next_window=2'
export WINDOW=2
"${h[@]}" plan | grep -F 'matrix={"include":[{"worker":0,"shard":0}]}'
WORKER=0 DATA_SHARD=0 "${h[@]}" worker | grep -F 'starting_step=1'
"${h[@]}" finish | grep -Fx 'next_round=0'
"${h[@]}" test
moe="$ETHIEL_TEST_HUB/model/$HF_STATE_REPO/main/models"
"$b" inspect --tokenizer "$moe/tokenizer.ethtok" --checkpoint "$moe/model.safetensors.index.json" | grep -F 'experts=4 experts_per_token=2'
export SERIES=moe-source-next WINDOW=1
"${h[@]}" plan | grep -F 'Production bootstrap checkpoint: models/checkpoint.ethckpt'
cmp "$moe/checkpoint.ethckpt" "$ETHIEL_TEST_HUB/model/$HF_STATE_REPO/main/checkpoints/$SERIES/pretrain/initial.ethckpt"
printf 'Production MoE direct source, sparse checkpoint resume, indexed evaluation and continuation passed\n'
