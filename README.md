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

For a real run, start with `configs/cpu-100k-pretrain.conf` and `configs/cpu-sft.conf` as tunable starting points, not optimal defaults. Profile tokens/sec, peak RSS and storage at progressively longer lengths before committing to hardware or a schedule. Use properly licensed, quality-filtered and deduplicated train/validation/test corpora; hold out independent conversation and long-context retrieval/multi-document tasks. Evaluate loss and answer quality across context lengths, not just at short lengths. The CPU kernels run on one node per worker; the Actions workflow below adds round-based parameter assembly, not synchronized gradient reduction or activation sharding. Ethiel does not provide preference optimization, inference serving, production safety evaluations, or a frontier checkpoint.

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

## GitHub Actions: 20 CPU workers with checkpoint handoff

This is **round-based, partition-owned optimization of one model**. The coordinator initializes one canonical model. It assigns complete parameter tensors to workers deterministically by size. Every worker reads the same round base, freezes all tensors outside its assignment, and runs the forward and backward pass on its assigned data. It uploads an `.ethpart` containing only its owned tensors, plus their AdamW state if it paused. When a round finishes, the coordinator requires every partition exactly once and rejects stale bases, mismatched plans, partial updates and corrupt payloads. It copies each finished tensor to its designated slot; it does not average weights. The next round starts from that one canonical checkpoint and rotates the data partitions across owners, with fresh local AdamW moments. A timed resume within a round instead restores the same owner’s optimizer and step. This is a block-coordinate procedure with synchronization at round boundaries, not conventional per-step synchronized or tensor-parallel training.

Public standard Linux runner availability, quotas, concurrency, and hardware are subject to GitHub's limits and policies. A nominal twenty 4-vCPU/16-GB runners are twenty independent machines, **not** one 80-core/320-GB machine. Each worker must fit the complete model and its CPU activation workspace, plus gradients and optimizer state for its owned tensors. The coordinator reassembles into one model in memory. Keep disk space for the base, prepared data, the finished partitions (together approximately one weight set), and the new checkpoint/export. The shipped profiles are small; profile before scaling. The 100k architecture setting does not mean a 100k training window is practical on these runners.

### Set up the Hub and prepare data

1. The standard Actions workflows use `Nexuss0781/ethiel` directly. Prepared WikiText-2 inputs live under `inputs/wikitext-2/`; job checkpoints and model releases live under `runs/`. Confirm redistribution rights before staging any other corpus in this repository.
2. In **GitHub → Settings → Secrets and variables → Actions**, add the `HF_TOKEN` **repository secret** with read and write access to `Nexuss0781/ethiel`. No `HF_INPUT_REPO` variable is required or used by these workflows. For model output, `HF_REPO_ID` (or `HF_STATE_REPO`) and `HF_STATE_BRANCH` are optional overrides; the default output is `Nexuss0781/ethiel` on `main`. Do not put tokens into the repository or workflow inputs.
3. Stage the disjoint splits using the same tokenizer for both phases. Fit that tokenizer using only pretraining's training text, not on validation or test. Use at least 20 training records per phase for a full matrix. Split by source document/conversation before preparation; if upstream records are fragments of the same source, curate the splits to prevent leakage. `stage-matrix-data.sh` prepares the training split first, then assigns whole prepared records to balance record counts and supervised tokens. All windows stay inside the training split; validation and test are prepared separately.

```bash
make -j4
./build/ethiel tokenizer --input corpus/train.txt --vocab 2048 --out corpus/tokenizer.ethtok
scripts/stage-matrix-data.sh pretrain corpus/tokenizer.ethtok \
  corpus/train.txt corpus/validation.txt corpus/test.txt 256 20 run/actions-input
scripts/stage-matrix-data.sh sft corpus/tokenizer.ethtok \
  corpus/instructions-train.tsv corpus/instructions-validation.tsv corpus/instructions-test.tsv \
  512 20 run/actions-input
npm ci --ignore-scripts --prefix scripts/hub
# Set HF_TOKEN in your shell before uploading to the default model repository.
node scripts/hub/upload-input.mjs run/actions-input
```

You can stage and upload pretraining first and add SFT later. The uploader prints a commit ID after it publishes the `.ethdata` partitions. The workflow requires this **immutable, 40-character dataset revision**, not `main`. Each worker downloads only its own `phase/train-NN.ethdata`, the shared tokenizer, the canonical round base, and its own partition checkpoint if resuming. The coordinator reads only validation, and the held-out test workflow reads test only. If a later SFT upload changes the dataset commit, dispatch SFT and its test with the new revision, using the same tokenizer and series.

### Dispatch, resume and test

After the workflow is on the default branch, run **Actions → Matrix training → Run workflow**. Choose a new `series`, `phase=pretrain`, and the dataset SHA. Start with `round=1`, `window=1` and leave `source_sha` blank. Defaults are 20 workers, four rounds, and at most eight workflow windows per round; use two workers with two staged partitions to pilot the setup. The checked-in profiles in `configs/actions-pretrain.conf` and `configs/actions-sft.conf` control the local update schedules (150 and 80 steps per worker per round by default). The first dispatch persists the immutable plan, including the Git commit, dataset revision, round count, and worker count.

- Each worker uses a **4 h 45 min soft training window** (including its input downloads within the runner script). It finishes the current optimizer update, writes a checkpoint, uploads before the **350-minute hard job timeout**, and exits. The margin covers setup, checkpointing and upload; an unusually long single update, slow upload, or forced cancellation can still hit the hard limit. A successful handoff atomically commits its payload and marker to the model repository. A forced failure can lose work since the last successful Hub upload; use **Re-run failed jobs** to continue from the last uploaded checkpoint. Successful jobs remove temporary files; GitHub build artifacts are not used for checkpoint transport. Hugging Face commit history can retain historical uploads even when a worker's current checkpoint is replaced.
- Once a workflow window ends cleanly, the coordinator dispatches a new window **only for unfinished workers**. A round is assembled only after all expected partitions reach the same local update target. Successful rounds automatically start the next round. Once the configured window cap is hit, the series stops with an explicit error rather than looping indefinitely. Diagnose the job limits and use a new series if the immutable plan must change. If only the dispatch job fails, rerun it or dispatch the exact next round/window with the original inputs and Git SHA.
- The final model is published under `runs/<series>/<phase>/published/`. It includes `model.safetensors.index.json`, `model-00001-of-00020.safetensors` through `model-00020-of-00020.safetensors` for a 20-worker run, `tokenizer.ethtok` and validation metadata. This workflow writes one Safetensors file per owner, preserving the partition’s tensor membership; these files are all parts of the same model. The canonical `.ethckpt` is internal to the round and is not duplicated in the published bundle. Load the index directly with `ethiel inspect`, `eval`, `generate`, or `chat`; keep all shard files beside it. The index is standard in structure but tensor names and layout remain native to Ethiel. The step embedded in these weights is the last **local** step; `result.json` identifies the completed round.
- To fine-tune, dispatch **Matrix training** again with `phase=sft`, `round=1`, `window=1`, and the same `series` after pretraining is published. SFT uses the canonical checkpoint behind the published pretraining model and assistant-only supervision; later SFT rounds start from the previous SFT checkpoint. For held-out evaluation, separately dispatch **Test published model** with the same phase and dataset revision used for that phase. It evaluates the published indexed model and records NLL and perplexity in the Actions summary.

The local protocol test (`npm ci --ignore-scripts --prefix scripts/hub && bash tests/actions.sh`) simulates Hub storage without credentials. It checks timed checkpointing, selective resume, multiple rounds, indexed model equivalence, missing shard rejection, SFT, and held-out testing. A real Actions run additionally requires the Hub repositories and credentials above.

### Balanced WikiText-2 input for the 20-job matrix

```bash
make -j2
scripts/prepare-wikitext2-matrix.sh run/wikitext2-matrix
```

This downloads the same pinned WikiText-2 mirror as the baseline, inventories each official split, fits the tokenizer on the training split, and prepares 256-position training windows. It writes `source-stats.tsv` (raw bytes, physical rows, nonblank rows and whitespace-delimited words) and the upload-ready `dataset/` directory. A raw source row is not a model record: long rows become multiple windows. The script keeps the mirror's whitespace-only rows to match the earlier WikiText-2 baseline.

The C++ `shard-data` command balances **whole prepared records**: it sets per-shard row quotas, assigns longer records first to the shard with the fewest supervised targets, and refines the allocation with swaps. `verify-shards` reopens the reference and every output file, then checks every token and loss mask against its source ordinal. It rejects extra files, changed records, missing/duplicated assignments, row spread above one, or a token spread above the optional `--max-target-gap`. Token counts are a workload proxy, not a guarantee of equal compute or topic mix. Exact token equality is not always achievable for other datasets without splitting records.

On the pinned WikiText-2 inputs, all **41,819** training records and **3,444,588** supervised targets are covered exactly once. Each of the 20 shards has **2,090–2,091 records** and **172,229–172,230 targets**. Validation and test are separate files. To repeat the strict audit:

```bash
r=run/wikitext2-matrix
./build/ethiel verify-shards --tokenizer "$r/dataset/tokenizer.ethtok" \
  --data "$r/reference.ethdata" --dir "$r/dataset/pretrain" --count 20 --max-target-gap 1
```

Use **Prepare WikiText-2 matrix dataset** in GitHub Actions to prepare, audit, and upload these files. The workflow uses the built-in WikiText-2 destination and needs an `HF_TOKEN` secret with write access to `Nexuss0781/ethiel`. It reports the resulting dataset commit SHA in the job summary; use that SHA for **Matrix training → pretrain**, with `workers=20`. This preparation workflow does not start training automatically. For a local upload instead, use `node scripts/hub/upload-input.mjs run/wikitext2-matrix/dataset` after installing its Node dependencies and setting the Hub environment variables outside chat.

### Job-to-shard assignments and the verified downloader

Preparation now seals each phase with `dataset-manifest.json`. It records the tokenizer SHA-256, phase and context, reference coverage audit, and each split file's relative name, byte size, SHA-256, record count, supervised target count, and Ethiel dataset identity. Re-stage older datasets that do not have this manifest; the planner refuses to guess filenames or train on an unsealed revision.

The planner pins both the dataset commit SHA and the manifest SHA-256. Before launching the matrix, it writes `runs/<series>/<phase>/round-NNNN/allocation.json` to the model repository. Each matrix entry explicitly carries a worker ID and a data-shard ID; both are visible in the job name. In round 1, worker `00` receives `train-00.ethdata`, worker `01` receives `train-01.ethdata`, and so on. At the start of a **new round**, the data assignment rotates by one (`shard = (worker + round - 1) mod workers`), while ownership of model tensors stays fixed. An interrupted worker receives the **same shard** on every continuation window in its round. Its recovery marker includes its shard ID, dataset identity and manifest hash.

Workers, consolidation, and held-out testing all use `scripts/hub/download-input.mjs`: workers fetch only their assigned training file; consolidation fetches validation; testing fetches test. Each uses the pinned revision, validates file size and SHA-256, and checks the prepared file's phase, context, record count, target count and identity against the manifest before using it. These checks verify the selected dataset file, not its suitability or training quality. The published model metadata also records the input repository, revision, and manifest hash used in training.

Standalone tools also accept an optional `HF_INPUT_REPO=owner/repo` override for a separate Hugging Face dataset repository. Do not set it when targeting the built-in Actions location.

To check exactly the download a worker receives without starting training, set `DATA_REVISION`, `PHASE`, and the appropriate `HF_TOKEN` in your shell, then:

```bash
make -j2
npm ci --ignore-scripts --prefix scripts/hub
ROUND=1 WORKER=7 DATA_SHARD=7 node scripts/hub/download-input.mjs worker run/worker-07-input
node scripts/hub/download-input.mjs validation run/validation-input
node scripts/hub/download-input.mjs test run/test-input
```

### Pretraining launch checklist

1. Confirm the `Nexuss0781/ethiel` write/read smoke test passes. The same token must be able to write prepared inputs at `inputs/wikitext-2/` and, by default, checkpoints under `runs/`.
2. Run **Prepare WikiText-2 matrix dataset**. It audits the 20 local partitions, publishes the sealed inputs, and reads **all 20 training shards, the validation split and the test split** back from the exact uploaded commit using the training downloader. Use only the verified dataset SHA from the job summary. The temporary CI artifact can be used for inspection; completed training jobs use the Hub, not CI artifacts, for handoff.
3. Run **Matrix training** on the code revision that performed the verified preparation. Enter a new series, `phase=pretrain`, `workers=20`, `round=1`, `window=1` and the verified `dataset_revision`. Start with one round if piloting real data; choose the final number of rounds before creating the series because it is part of the immutable plan. Read the planner's assignment summary and check validation after consolidation before assuming the experimental partitioned optimizer is learning well.
4. Run **Test published model** separately after selecting a completed pretraining run. These are workflow and dataset checks, not a certification of frontier quality or 100k-context training.

### Production channel: processed WikiText-103

The **Prepare processed WikiText-103** workflow takes the upstream `wikitext-103-v1` (processed, not `-raw-`) Parquet splits at a pinned Hub commit. It reuses the pilot tokenizer, prepares 256-position records, and audits all 20 training files against the reference: every record must occur exactly once, shard sizes differ by at most one record, and the target-count gap must be at most one 256-token window. It uploads the sealed input to `Nexuss0781/ethiel/inputs/wikitext-103-v1/` and reads all files back at a pinned commit before announcing the training revision.

Run **Matrix training** with `dataset=wikitext-103-v1`, `channel=production`, that `dataset_revision`, `phase=pretrain`, `workers=20`, and a unique `series` for each new stage. Production fixes worker `i` to shard `i` and advances a persisted record cursor across rounds and stages on the same input revision. Each worker downloads only its assigned training shard and the common base. The initial production stage bootstraps from the verified WikiText-2 pilot rather than reinitializing. A later stage bootstraps from `models/checkpoint.ethckpt` and verifies its checksum against `models/result.json`.

- **`models/`** is the stable current publication: all 20 FP32 Safetensors shards, their index, the tokenizer, canonical `checkpoint.ethckpt`, and `result.json`. Each validated round promotes the entire set in one Hub commit; a stale promotion is rejected. Load `models/model.safetensors.index.json` for inference or use `models/checkpoint.ethckpt` as the canonical training base.
- **`checkpoints/<series>/pretrain/`** holds the plan, verified assignments, per-worker recovery snapshots, and assembled round history. Workers publish recoverable optimizer state every 1,000 local steps and before a time-boxed handoff. Rerunning a failed worker uses the latest stored snapshot. Completing a round carries forward the weights and data cursor, but begins a fresh local optimizer schedule for the next round.
- The workflow dispatches the next window or round until the configured stage completes, then dispatches **Test published model**. Start a new production series when you want to extend that stage; it keeps the same `models/` path. This does not establish long-context model quality; training inputs are still at most 256 positions.

### Direct Hugging Face Parquet input (metadata only)

Use **Prepare Parquet range metadata** for future pretraining on a public Hugging Face dataset that already has Parquet files. Supply `source_repo`, its immutable `source_revision`, and the folder containing `train[-00000-of-00000].parquet` and, if provided by the source, corresponding `validation` and `test` files. The planner reads only Parquet trailers and footers. It publishes a small JSON manifest under `inputs/source-ranges/pretrain/`, then verifies its read-back. It does not upload Parquet, `.ethdata`, or a second tokenizer copy. The manifest pins the tokenizer already used by the production checkpoint.

Start **Matrix training** with `input_mode=source`, `phase=pretrain`, and `dataset_revision` set to the **commit holding the published manifest**, not the upstream corpus commit. Choose `channel=production` to continue the canonical model, and match `workers` to the manifest. The same mode and manifest are passed through automatic continuation and held-out evaluation. For local or custom source selection, run:

```bash
node scripts/hub/plan-source-ranges.mjs plan source.json range-manifest.json
node scripts/hub/plan-source-ranges.mjs publish range-manifest.json
```

Example `source.json` (replace the revision before running):

```json
{
  "source": {"repo":"Salesforce/wikitext", "revision":"<40-character upstream commit>", "column":"text"},
  "prefix":"wikitext-103-v1", "workers":20, "context":256
}
```

Each assignment records file paths and half-open, zero-based row and row-group ranges. Training row counts differ by at most one; assignment does not imply token balance. Jobs read only the selected text column in overlapping groups using verified HTTP `206` byte ranges. A boundary group can be shared by two jobs; `200` full-file fallback is rejected. The C++ preprocessor streams the selected rows into temporary, tokenized `.ethdata`; only its integrity metadata and the training checkpoint persist. Checkpoint resume regenerates the same rows and rejects a changed prepared-data fingerprint.

For a train-only source, `heldOutRows` explicitly reserves two disjoint tails (one validation and one test). Row disjointness alone does not flag duplicate articles or protect a pre-existing benchmark from contamination; choose or curate the source before a full Wikipedia run. Existing `sealed` jobs continue using their original prepared files and pinned manifests.

### English Wikipedia MoE profile (manual launch only)

`configs/production-wikipedia-moe.conf` is a 12-layer decoder with shared GQA attention and **10 SwiGLU experts per layer, top 2 per token**. With the existing 2,048-token vocabulary it has **351,085,056 total parameters** and **77,406,720 nominal active parameters** per token, including the shared weights. CPU kernels group the routed tokens per expert, run only selected expert FFNs, and train the router with an auxiliary load-balancing gradient. Training logs include expert dispatch counts; reported perplexity remains next-token cross-entropy. Experts are model components, not the 20 data workers or the 20 storage shards.

The first MoE stage is **fresh initialization**, not a hidden conversion of the 4.75M dense checkpoint. Checkpoints and indexed Safetensors encode the architecture, and MoE resumes from its own model checkpoints. The dense checkpoint remains protected until its WikiText-103 stage reaches the final round; it is still accessible at its immutable Hub revision after a MoE publication. Subsequent stages with the same MoE profile continue from `models/checkpoint.ethckpt`. Normal dense runs and historical dense files remain compatible.

**Plan English Wikipedia MoE input** reads footers for `wikimedia/wikipedia/20231101.en` and produces a metadata artifact with 20 balanced **article-count** assignments and separate row hold-outs. It does not download or upload the corpus and cannot start training. This is an English Wikipedia snapshot, not a live dump; compressed bytes and token counts are not interchangeable. Confirm the desired snapshot in the artifact. On approval, publish its `range-manifest.json` using `plan-source-ranges.mjs publish`, then start **Matrix training** with `model_profile=moe-wikipedia`, `input_mode=source`, `channel=production`, `phase=pretrain`, 20 workers, and the immutable manifest commit. Use a new series name. Each completed round promotes a single indexed 20-shard bundle to `models/` as before.

The full-size profile needs a measured CPU throughput, memory, disk and validation-time preflight before committing to a full-corpus schedule. One default round is 500 optimizer updates per worker; neither one round nor the default number of rounds is a full Wikipedia pass. The 100k context is a model limit, not what is exercised by the 256-token training windows. CI covers small MoE training, routing, checkpoint recovery, assembly, and inference, not full-corpus training or target model quality.

**Two-stage corpus plan.** The first stage is the pinned 11.63 GB `20231101.en` Parquet snapshot. The metadata-only **Prepare English Wikipedia stage 1** workflow probes all 20 assignments plus validation and test, publishes the canonical input manifest and a separate stage-1 manifest, and records both corpus stages in `inputs/source-ranges/wikipedia/campaign.json`. Only metadata is uploaded. Use the exact commit from the workflow's read-back for later training. The remaining second-stage source is intentionally unset until its overlap with stage 1 has been audited by page ID. A *corpus stage* can span many synchronization rounds; 500 steps per round does not consume the whole snapshot in one round.

**Preparing the Stage 2 delta.** `prepare-wikipedia-stage-two.yml` uses the newer Answer.AI English Wikipedia article snapshot and scans the `id` / `page_id` columns, not the bodies. It excludes every page ID in the pinned Stage 1 data (including Stage 1 hold-outs) and duplicate IDs within Stage 2. A versioned manifest records the remaining row-selection bitmaps and 20 balanced assignments. Jobs read selected rows from source Parquet and skip excluded rows before tokenization. This guarantees disjoint page IDs, not disjoint text between different pages. The metadata workflow does not launch training or mark Stage 1 as having completed a full pass.
