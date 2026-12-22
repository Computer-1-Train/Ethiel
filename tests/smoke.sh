#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
b=./build/ethiel
d=$(mktemp -d)
trap 'rm -rf "$d"' EXIT
t=(--tokenizer "$d/t.ethtok")
"$b" tokenizer --input examples/pretrain.txt --out "$d/t.ethtok" --vocab 320
for phase in pretrain sft; do
    ext=txt
    [[ $phase != sft ]] || ext=tsv
    for split in "$phase" "$phase-val"; do
        "$b" prepare "${t[@]}" --phase "$phase" --input "examples/$split.$ext" --out "$d/$split.ethdata" --context 64
    done
done
count=$("$b" pretrain-lengths "${t[@]}" < examples/pretrain.txt | awk '{sum+=$1} END {print sum}')
"$b" dataset-info "${t[@]}" --data "$d/pretrain.ethdata" | grep -E " targets=$count "
p=("${t[@]}" --data "$d/pretrain.ethdata")
v=(--val "$d/pretrain-val.ethdata" --eval-every 0 --log-every 0)
"$b" pretrain "${p[@]}" "${v[@]}" --config configs/tiny-pretrain.conf --out "$d/pre.ethckpt"
"$b" pretrain "${p[@]}" "${v[@]}" --config configs/tiny-pretrain.conf --until 11 --out "$d/partial.ethckpt"
"$b" resume "${p[@]}" "${v[@]}" --from "$d/partial.ethckpt" --out "$d/resume.ethckpt"
cmp "$d/pre.ethckpt" "$d/resume.ethckpt"
s=("${t[@]}" --data "$d/sft.ethdata")
"$b" eval "${s[@]}" --checkpoint "$d/pre.ethckpt" > "$d/before"
"$b" finetune "${s[@]}" --from "$d/pre.ethckpt" --config configs/tiny-sft.conf --out "$d/sft.ethckpt" --val "$d/sft-val.ethdata" --eval-every 0 --log-every 0
"$b" eval "${s[@]}" --checkpoint "$d/sft.ethckpt" > "$d/after"
awk -F 'nll=' 'FNR==NR {initial=$2+0; next} {final=$2+0} END {if (!(initial>0 && final>0 && final<initial)) exit 1; print "SFT train NLL:",initial,"->",final}' "$d/before" "$d/after"
"$b" export "${t[@]}" --checkpoint "$d/sft.ethckpt" --out "$d/weights.ethckpt"
"$b" inspect "${t[@]}" --checkpoint "$d/weights.ethckpt" | grep 'optimizer=0.*context=100000'
q=("${t[@]}" --prompt 'What color is a clear sky?' --max-new 8 --temperature 0)
"$b" chat "${q[@]}" --checkpoint "$d/sft.ethckpt" > "$d/chat-a"
"$b" chat "${q[@]}" --checkpoint "$d/weights.ethckpt" > "$d/chat-b"
cmp "$d/chat-a" "$d/chat-b"
"$b" export "${t[@]}" --checkpoint "$d/sft.ethckpt" --out "$d/model.safetensors"
"$b" inspect "${t[@]}" --checkpoint "$d/model.safetensors" | grep 'optimizer=0.*context=100000'
"$b" chat "${q[@]}" --checkpoint "$d/model.safetensors" > "$d/chat-st"
cmp "$d/chat-a" "$d/chat-st"
"$b" export "${t[@]}" --checkpoint "$d/model.safetensors" --out "$d/roundtrip.safetensors"
cmp "$d/model.safetensors" "$d/roundtrip.safetensors"
cp "$d/model.safetensors" "$d/truncated.safetensors"
truncate -s -1 "$d/truncated.safetensors"
if "$b" inspect "${t[@]}" --checkpoint "$d/truncated.safetensors"; then exit 1; fi
"$b" generate "${t[@]}" --checkpoint "$d/pre.ethckpt" --prompt 'Addis Ababa' --max-new 4 --temperature 0 >/dev/null
printf 'Hello\nAgain\n/reset\n/quit\n' | "$b" chat "${t[@]}" --checkpoint "$d/weights.ethckpt" --max-new 2 --temperature 0 > "$d/interactive"
[[ $(grep -c 'assistant>' "$d/interactive") == 2 ]]
if "$b" resume "${s[@]}" --from "$d/pre.ethckpt" --out "$d/invalid"; then exit 1; fi
if "$b" resume "${s[@]}" --from "$d/weights.ethckpt" --out "$d/invalid"; then exit 1; fi
cp "$d/weights.ethckpt" "$d/broken"
truncate -s -1 "$d/broken"
if "$b" inspect "${t[@]}" --checkpoint "$d/broken"; then exit 1; fi
if "$b" prepare "${t[@]}" --input examples/sft.tsv --phase sft --out "$d/invalid" --context 2; then exit 1; fi
[[ ! -e "$d/invalid" && ! -e "$d/invalid.tmp" ]]
echo 'pipeline smoke test passed'

"$b" shard-data "${t[@]}" --data "$d/pretrain.ethdata" --out "$d/shards" --count 2
shard_check=(verify-shards "${t[@]}" --data "$d/pretrain.ethdata" --dir "$d/shards" --count 2)
"$b" "${shard_check[@]}" | grep -F 'missing=0 duplicates=0 changed=0'
cp "$d/shards/train-shards.tsv" "$d/map-ok"
awk 'NR==2 {first=$0} NR==3 {$0=first} {print}' "$d/map-ok" > "$d/shards/train-shards.tsv"
if "$b" "${shard_check[@]}"; then exit 1; fi
cp "$d/map-ok" "$d/shards/train-shards.tsv"
cp "$d/shards/train-00.ethdata" "$d/shards/train-99.ethdata"
if "$b" "${shard_check[@]}"; then exit 1; fi
rm "$d/shards/train-99.ethdata"
mv "$d/shards/train-00.ethdata" "$d/swap.ethdata"
mv "$d/shards/train-01.ethdata" "$d/shards/train-00.ethdata"
mv "$d/swap.ethdata" "$d/shards/train-01.ethdata"
if "$b" "${shard_check[@]}"; then exit 1; fi
echo 'training shard verification tests passed'
