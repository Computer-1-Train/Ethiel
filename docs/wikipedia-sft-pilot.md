# Ethiel conversational SFT pilot (not a production promotion)

## Prepared data

The **Prepare Ethiel conversational fine-tuning data** workflow only reads pinned ranges from [`HuggingFaceTB/smol-smoltalk`](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk/tree/f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc), and uses the verified tokenizer from `Ethiel-7B-351`. It writes the `ethiel-smoltalk-sft-prepared` Actions artifact: tokenizer, `train.ethdata` (5,000 conversations), `validation.ethdata` (500), `test.ethdata` (200), and a manifest with source row positions, input hashes, and target-token counts. It never republishes the original Parquet data. The artifact expires after 30 days; the workflow can recreate the same selection from the pins.

The two held-out sets come from the source's test split. Deduplication excludes normalized first-user prompt repeats across all three sets; it does not claim semantic deduplication. Examples that exceed 256 next-token positions using Ethiel's tokenizer and native chat formatting are excluded rather than truncated. Only assistant tokens and assistant end-of-turn markers are scored. Keep test data out of model selection; its 200 conversations are not a substitute for separate human review of generation quality.

## Run only after approval

Use a CPU machine with OpenBLAS and enough RAM and disk for the full model, gradients, and optimizer. In a fresh build directory/checkout run `make -j4 BLAS=1` (changing the `BLAS` flag on a previously built checkout requires rebuilding). Download and extract the prepared Actions artifact to `run/smol-sft/data`. Download `checkpoint.ethckpt` from the immutable [Stage 1 archive](https://huggingface.co/Nexuss0781/ethiel/tree/284e1a77adb63b736c96967647930e9e45ea9a12/Ethiel-7B-351) to `run/smol-sft/base.ethckpt`. Do not download the duplicate indexed weights. The controller refuses changed or unchecked inputs.

```bash
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 SFT_MAX_CHECKS=1 \
  node scripts/hub/control-sft-loss.mjs run/smol-sft/data \
  run/smol-sft/base.ethckpt configs/wikipedia-sft-pilot.conf run/smol-sft/pilot
```

`SFT_MAX_CHECKS=1` pauses after the first training evaluation, so an operator can check throughput and resource use. Omit it to keep going; rerunning uses the most recent journaled optimizer checkpoint from the selected run directory. For a shorter resource test, `SFT_CHUNK_SECONDS` places a soft wall-clock bound on each training segment and saves partial progress; it does **not** limit validation or starting checkpoint I/O. If a process is killed and leaves `controller.lock/` behind, verify the old process is gone before removing the lock and resuming. Persist the entire run directory if moving to another machine. This is a single coherent model update, not the 20-owner pretraining matrix. This command does not upload anything or change `models/`.

## Decision rules and outputs

- Evaluate the frozen base on the full 500-example validation set first. Then score that **same** validation set every 100 training updates. Training points are token-weighted means over the corresponding update interval. Both curves are in nats per assistant target, plotted against cumulative assistant targets processed.
- A gain of at least **0.01 nats/target** against the last significant improvement resets patience. Stop after **three** checks without such a gain, or at the safety ceiling of 5,000 optimizer steps. The ceiling is not a predicted convergence point.
- `controller.json` tracks the latest resumable optimizer state and the lowest actual validation NLL. `loss.csv` and `loss.svg` show the curves. The best fine-tuned snapshot is separate and has no optimizer; if none beats the starting validation score, the selected model remains the base and there is no best SFT snapshot. No test result is used for early stopping.
- After selection, use `ethiel eval` with `test.ethdata` once, then run `ethiel chat` with the selected checkpoint on separate unseen prompts. Check coherence, factual correctness, following instructions, and a second turn before considering model publication. A good loss curve alone is not a release gate.

```bash
./build/ethiel eval --tokenizer run/smol-sft/data/tokenizer.ethtok \
  --data run/smol-sft/data/test.ethdata --checkpoint PATH_TO_SELECTED_CHECKPOINT
./build/ethiel chat --tokenizer run/smol-sft/data/tokenizer.ethtok \
  --checkpoint PATH_TO_SELECTED_CHECKPOINT --prompt 'Explain why the sky looks blue in two short sentences.'
```
