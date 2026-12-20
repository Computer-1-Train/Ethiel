# Ethiel

Ethiel is a **C++20, CPU-only training and inference framework** for a decoder-only Transformer initialized from scratch. It covers byte-level tokenizer training, next-token pretraining, supervised conversation fine-tuning, evaluation, checkpoint and optimizer resume, weights export, and cached text/chat generation. It uses no Python, GPU runtime, or remote model API.

**Status:** The end-to-end pipeline is verified on a 28,672-parameter example. The architecture supports a configured context of up to **100,000 tokens**; this is not a claim of useful 100k recall, a full-length training benchmark, or frontier-model performance. No large pretrained checkpoint or production corpus is included. The bundled data is synthetic demonstration material, not a model release.

## Build and verify

```sh
make -j2
make test
./build/ethiel --help
```

Requirements: a 64-bit Linux environment, GNU Make, Bash for the smoke test, and a C++20 compiler (tested with GCC 12). The default build uses OpenMP. For a serial build, use `make clean && make OPENMP=0`. For the optional CPU OpenBLAS projection kernels, install `libopenblas-dev` and run `make clean && make BLAS=1`. Set `OMP_NUM_THREADS` or pass `--threads N`; set `OPENBLAS_NUM_THREADS` separately for the BLAS backend. Start with `OPENBLAS_NUM_THREADS=1` to avoid competing thread pools, then benchmark. Clean before changing build flags.

`make test` runs a dense attention oracle, finite-difference gradients through every trainable tensor, shifted/masked loss, causality, KV-cache equivalence, and a synthetic-cache decode at position 99,999 with overflow rejection. The shell smoke test trains both stages, checks that interrupted/resumed and uninterrupted checkpoints match byte-for-byte, exercises validation and chat, and verifies that an exported model yields identical greedy output. Bitwise reproduction assumes the same binary, CPU math backend, thread settings, and inputs.

## Run the whole pipeline

Run from the repository root. This example produces **toy weights** in the ignored `run/` directory. The transcript is not a capability benchmark, and answers are not expected to be reliable.

```sh
mkdir -p run
export OMP_NUM_THREADS=2
E=./build/ethiel
T=run/ethiel.ethtok

# 1. Fit the tokenizer on training documents only.
$E tokenizer --input examples/pretrain.txt --out "$T" --vocab 320

# 2. Prepare train and validation records independently.
for phase in pretrain sft; do
  case "$phase" in pretrain) ext=txt ;; sft) ext=tsv ;; esac
  for split in "$phase" "$phase-val"; do
    $E prepare --phase "$phase" --tokenizer "$T" --context 64 \
      --input "examples/$split.$ext" --out "run/$split.ethdata"
  done
done

# 3. Train from random weights. --until is an optional absolute stopping step.
$E pretrain --config configs/tiny-pretrain.conf --tokenizer "$T" \
  --data run/pretrain.ethdata --val run/pretrain-val.ethdata \
  --until 12 --out run/pretrain.ethckpt
$E resume --from run/pretrain.ethckpt --tokenizer "$T" \
  --data run/pretrain.ethdata --val run/pretrain-val.ethdata --out run/pretrain.ethckpt

# 4. Initialize from pretrained weights and run assistant-only SFT.
$E finetune --config configs/tiny-sft.conf --tokenizer "$T" \
  --from run/pretrain.ethckpt --data run/sft.ethdata --val run/sft-val.ethdata \
  --out run/sft.ethckpt

# 5. Evaluate and export inference weights. Keep the tokenizer and weights together.
$E eval --tokenizer "$T" --checkpoint run/sft.ethckpt --data run/sft-val.ethdata
$E export --tokenizer "$T" --checkpoint run/sft.ethckpt --out run/chat.ethckpt
$E inspect --tokenizer "$T" --checkpoint run/chat.ethckpt

# 6. One-shot chat (omit --prompt for an interactive session).
$E chat --tokenizer "$T" --checkpoint run/chat.ethckpt \
  --prompt "What color is a clear sky?" --temperature 0 --max-new 16
```

Use `generate` for plain-text continuation; it stops on the document-end token. `chat` applies the same role template used in SFT and stops on end-of-turn. Interactive chat preserves the session KV cache; `/reset` clears it and `/quit` exits. Inputs that leave no generation room are rejected, not silently truncated. `temperature=0` is greedy; `top-k=0` disables the top-k cutoff, `top-p=1` disables the nucleus cutoff. Context includes all role markers, the prompt, history, and generated tokens.

## Data and training configuration

- **Pretraining and BPE:** UTF-8 text with one document per physical line, without an implicit line separator inside a record. BPE operates on bytes and can round-trip arbitrary byte strings. `--vocab` is a ceiling: the actual size may be smaller if there are no more eligible pairs (`--min-count`). Fitting uses at most `--max-bytes` from the start of the input; supply a representative, train-only sample. A merge may not create a token longer than 4,096 bytes. Role and boundary IDs cannot be formed by encoding ordinary text.
- **Conversation SFT:** One conversation per physical line. Separate fields with **actual tabs**, and write `role:text` for each field. Optionally start with `system`, then alternate `user` and `assistant`, ending with `assistant`. Encode embedded linefeeds, carriage returns, tabs and backslashes as `\n`, `\r`, `\t` and `\\` respectively. The loss is applied to assistant text and its end-of-turn token, not user/system text or role markers. See `examples/sft.tsv` for the exact format.
- **Prepared data:** Binary records carry a phase, declared context, tokenizer fingerprint, record count, and a content fingerprint. `prepare` wraps pretraining documents in BOS/EOS and splits overlength documents with a one-token overlap, supervising each target exactly once. Overlength conversations fail with a source-line diagnostic rather than silently dropping targets. A training record can contain up to `context + 1` IDs: the last ID is a label and is never passed to the model as context. The trainer indexes prepared files on startup and fetches records by offset; it does not hold the whole tokenized corpus in RAM. Preparation keeps one text record in memory at a time. Keep prepared files immutable while using them. Do not use untrusted binary artifacts as inputs.
- **Architecture config (`pretrain` only):** `context`, `dim`, `layers`, `heads`, `kv_heads`, `hidden`, `theta`, `eps` (RMSNorm), `init_std`. Vocabulary is derived from the tokenizer. Head width must be even, `dim` must divide evenly into `heads`, and `heads` must be a multiple of `kv_heads`. Set `kv_heads=heads` for ordinary multi-head attention.
- **Optimizer config (`pretrain` and `finetune`):** `steps`, `batch` (sequences accumulated per update), `warmup`, `lr`, `min_lr`, `beta1`, `beta2`, `adam_eps`, `decay`, `clip`, `seed`. The schedule uses linear warmup and cosine decay. Accumulated gradients are normalized by the number of supervised tokens; AdamW applies decoupled weight decay to matrices only. `clip=0` disables global gradient clipping. The validation metric is token-weighted negative log likelihood and `exp(NLL)` perplexity, with the prepared data's phase-specific mask.
- **Checkpointing:** `--save-every N` and `--eval-every N` set update intervals; `0` disables intermediate saves or evals. The final checkpoint is always written; final validation runs if `--val` is given. `--eval-limit` caps the number of records read per training validation. `resume` preserves optimizer moments, shuffling cursor (derived from step), seed and schedule, and rejects a different prepared training dataset. Choose the total schedule before starting and use `--until` for planned interruptions. `finetune` carries over weights and architecture, resetting optimizer state. Checkpoints use a temporary sibling file and rename on completion, with one writer per destination. Keep backups: this is not a power-loss durability or distributed checkpoint protocol.

## Architecture and the 100k budget

Each pre-norm residual block uses RMSNorm, causal scaled dot-product attention with grouped query heads, RoPE on queries and keys, and a SwiGLU feed-forward network. A final RMSNorm feeds a tied token embedding/output matrix. Training uses float32, recomputes block internals during backpropagation, and computes the vocabulary loss in bounded chunks. The attention kernel uses online softmax and recomputes probabilities in backward instead of materializing a quadratic score matrix. Inference stores rotated keys and values and supports chunked prefill.

Those choices reduce memory traffic and storage, **not the quadratic compute of dense attention**. A 100k sequence has 5,000,050,000 causal query/key position pairs **per head per layer**. With the 256-wide, six-layer example in `configs/cpu-100k-pretrain.conf`, score and value operations alone cost roughly 31 trillion floating-point operations for one 100k forward pass, before projections, softmax, or training backward. Activation boundaries take about `4 × sequence_length × width × layers` bytes, plus active block workspaces, weights, gradients, and optimizer moments. The float32 KV cache for that configuration is about 293 MiB at 100k tokens (`2 × 4 × context × layers × kv_heads × head_width` bytes), excluding temporary memory. Both examples set the architecture limit to 100k, but the verified demo trains on short records.

For a real run, start with `configs/cpu-100k-pretrain.conf` and `configs/cpu-sft.conf` as tunable starting points, not optimal defaults. Profile tokens/sec, peak RSS and storage at progressively longer lengths before committing to hardware or a schedule. Use properly licensed, quality-filtered and deduplicated train/validation/test corpora; hold out independent conversation and long-context retrieval/multi-document tasks. Evaluate loss and answer quality across context lengths, not just at short lengths. This is a single-node implementation: it does not provide distributed training, preference optimization, inference serving, production safety evaluations, or a frontier checkpoint.

## WikiText-2 pretraining baseline

```sh
make -j2
set -o pipefail
mkdir -p run/wikitext2
./scripts/pretrain-wikitext2.sh 2>&1 | tee -a run/wikitext2/training.log
```

The runner fetches the WikiText-2 files mirrored by [PyTorch Examples at a pinned revision](https://github.com/pytorch/examples/tree/d5678bc8ac0cdd79dbd5e44d4130271018bcec4e/word_language_model/data/wikitext-2). The corpus comes from Wikipedia articles; retain the [WikiText dataset attribution and license](https://huggingface.co/datasets/Salesforce/wikitext) when using or redistributing the data. It fits a 2,048-token vocabulary from the training split, initializes the 4,754,688-parameter model configured in `configs/wikitext2-cpu.conf`, and uses the official validation split. The official test file is downloaded but not used for fitting or validation. The model is configured for up to 100,000 tokens, but this baseline uses training windows of at most 256 input tokens. It is language-model pretraining, not instruction fine-tuning.

The first checkpoint is saved at step 1 and subsequent checkpoints every 25 steps and at the end of the 3,000-step schedule. Validation during training uses the first 128 prepared validation records for a quick, comparable signal. To resume the same run, rerun the command above after the previous process has stopped. To score the full validation split, run `./build/ethiel eval --threads 2 --tokenizer run/wikitext2/tokenizer.ethtok --checkpoint run/wikitext2/pretrain.ethckpt --data run/wikitext2/valid.ethdata`. Data, logs, and checkpoints are intentionally kept out of Git.

## Safetensors weights

Export a snapshot of any saved checkpoint by giving `export` an output path ending in `.safetensors`. This does not stop or modify an active training run.

```sh
./build/ethiel export --tokenizer run/wikitext2/tokenizer.ethtok \
  --checkpoint run/wikitext2/pretrain.ethckpt --out run/wikitext2/model.safetensors
./build/ethiel inspect --tokenizer run/wikitext2/tokenizer.ethtok \
  --checkpoint run/wikitext2/model.safetensors
```

The export is a standard little-endian F32 Safetensors container with Ethiel tensor names, an interleaved RoPE layout, and a single tied token-embedding/output tensor. Model geometry, source training phase and step, and tokenizer fingerprint are recorded in its metadata. Generic Safetensors readers can read the tensor arrays, but the file alone is not a drop-in Transformers model or a tokenizer. Keep the matching `.ethtok` file. Ethiel reads native `.safetensors` weights directly in `inspect`, `eval`, `generate`, `chat`, and as the starting weights for `finetune`. Keep the original `.ethckpt` to `resume` training with optimizer state.
