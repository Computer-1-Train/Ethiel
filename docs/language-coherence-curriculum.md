# Language coherence curriculum

The target is intelligible English prose, comprehension of a supplied passage, and following the user's instructions—not a factual trivia score. Data preparation is read-only against the upstream datasets. It does not dispatch training, promote `models/`, or overwrite the Wikipedia manifests.

## Continued pretraining: about 50 million Ethiel target tokens

| Source | Target share | Why it is included |
|---|---:|---|
| Cosmopedia v2 | 50% | Structured expository prose and explanations; filter out unusual audience labels, and do not train on the synthesis prompts. |
| TinyStories | 30% | Short narratives with simple sentence structure and event order. Limit its share to avoid making all outputs childlike. |
| FineWeb-Edu sample-10BT | 20% | Real educational web prose, not more synthetic text. Require score ≥3 and English confidence ≥0.9. |

Each of 20 assignments contains all three sources. The 2.5M-target budget per assignment is based on the same pinned C++ tokenizer and 256-position windows used for preparation, not upstream token counts or file size. The planner leaves at most 2,048 targets of slack per source/assignment to keep documents intact. Its held-out selections are reserved first. The audit rejects repeated physical rows and identical normalized documents across every assignment and holdout. This is exact deduplication, not a semantic or cross-campaign overlap guarantee. TinyStories uses its official validation Parquet for heldouts; other sources reserve files outside the training assignments. FineWeb-Edu is filtered web text, not human-verified prose.

## Final instruction tuning: separate corpus

- **3,000 Tülu 3 Personas Instruction Following** examples for following stated constraints and answering in the requested format.
- **2,000 SQuAD** examples converted to passage → question → grounded answer, to teach using supplied text rather than memorized facts. SQuAD article titles are kept within one SFT split. Since its passages come from Wikipedia, don't use the SQuAD holdout as proof that the prose was unseen during Stage 1 pretraining.
- **500 validation + 200 test** from disjoint ranges. The SFT tokenizer is unchanged; the limit is 512 positions to accommodate the passage, prompt, and answer without truncation. The native SFT mask scores assistant tokens only. These are source examples, not automatically a measure of multi-turn ability.

The output is three JSON files in the isolated Hub path `inputs/language-coherence/v1/` plus a CI artifact. Each JSON selection records exact source files, half-open row ranges, bitmaps, tokenizer hash, expected prepared records, target tokens and native SHA-256. Only metadata is published; the original Parquet files and temporary prepared text/data are not copied to the Hub. Source licenses remain distinct: ODC-BY (Cosmopedia, FineWeb-Edu, Tülu), CDLA-Sharing-1.0 (TinyStories), and CC-BY-SA-4.0 (SQuAD). Preserve source attribution and check obligations before distributing derived data.

## Prepare a local worker assignment or held-out data

Download `pretrain.json` or `sft.json` from the published immutable revision. The materializer only reads the selected Parquet ranges and refuses to emit data unless its bytes match the audited SHA-256. The existing single-source Wikipedia training workflow is not implicitly pointed at this new schema.

```bash
make -j4
npm ci --ignore-scripts --prefix scripts/hub
# Requires HF_TOKEN for the pinned model tokenizer, not for the public Parquet sources.
node scripts/hub/prepare-language-coherence.mjs materialize pretrain.json worker-0 run/coherence/worker-0.ethdata
node scripts/hub/prepare-language-coherence.mjs materialize pretrain.json validation run/coherence/validation.ethdata
node scripts/hub/prepare-language-coherence.mjs materialize sft.json train run/coherence/sft/train.ethdata
node scripts/hub/prepare-language-coherence.mjs materialize sft.json validation run/coherence/sft/validation.ethdata
node scripts/hub/prepare-language-coherence.mjs materialize sft.json test run/coherence/sft/test.ethdata
```

## Training and release order (separate approval)

1. Resume from the archived **Stage 1 base**, not the 100-step chat trial. Run continued pretraining on the coherence mix. Track actual unique records consumed and fixed prose holdout loss. Compare raw completions for coherence, topic continuity, repetition, and whether pronouns and events make sense.
2. If pretraining is sharded, assemble the chosen pretrained weights **internally** before SFT. Fine-tune one whole model to avoid independently changing disjoint tensors against different versions of the model. Bind the SFT controller to that exact selected base hash once it exists. Keep the existing loss patience and evaluate generated answers, including original passages and short follow-ups.
3. Only after SFT and a held-out evaluation should we package the final indexed Safetensors and consider promoting `models/`. No intermediate pretraining checkpoint should take over production just because its loss fell.

## Stage 1B matrix

The existing **Matrix training** workflow now accepts the `coherence` input mode. Until a separate launch is approved, run only **Stage 1B read-only readiness**. It checks all cursor ranges, rebuilds two of the 20 mixed assignments, and loads the pinned native Stage 1 checkpoint after checksum verification. It does not invoke `pretrain`, publish weights, or dispatch any workflow. The final independent `Test published model` job has a Stage 1B native-candidate route; it does not require a production promotion.

When explicitly authorized, run Matrix training from the current Arena branch with `series=wikipedia-en-moe-stage01b-coherence`, `phase=pretrain`, `channel=experiment`, `model_profile=moe-wikipedia`, `input_mode=coherence`, `dataset_revision=358b84dfb565982d640a725fc0fdacd058417fcc`, `workers=20`, `round=1`, `window=1`, and `coherence_approval=START-STAGE-1B`. The `rounds` UI value is ignored for coherence: the planner calculates it from the largest verified assignment and the 500-update cap. No other series or dataset revision is accepted for this mode.

Each worker keeps its own weight partition and prepared-data assignment. For its native record count `N` and the campaign's `R` rounds, round `r` consumes permutation positions `[floor(N×(r−1)/R), floor(N×r/R))` at batch size 1. The seed is fixed, so these positions form one shuffled pass without a wrap or repeat. Slightly unequal worker step counts are expected; the assembler validates each one against the plan, in addition to checking that all parts share the base, round and phase and own disjoint tensors. Workers checkpoint at least at step 250 or before the time limit if unfinished. Fully completed workers are not repeated; if a window fails, retry it with the same source commit and inputs to pick up only missing work.

Consolidated round checkpoints and the final native candidate live at `runs/wikipedia-en-moe-stage01b-coherence/pretrain/round-*/global.ethckpt`, not `models/`. Full validation is tracked at each consolidation. After the last round, a separate test workflow evaluates the pinned candidate and records three raw, fixed-seed completion comparisons against Stage 1. This matrix neither starts final SFT nor publishes a final indexed bundle; the chosen native candidate is the input for that later, whole-model SFT step.

## Stage 1B final SFT and paired evaluation

The `Matrix training` workflow routes `phase=sft`, `series=stage1b-final-sft-launch`, `window=1`, `dataset_revision=initial` and `coherence_approval=START-STAGE-1B-SFT` to the separate whole-model job. It verifies the immutable Round 24 checkpoint and rebuilds the pinned Tülu/SQuAD inputs from their source rows. One CPU job updates the whole model (no shard averaging). The controller validates every 250 updates using assistant tokens only, stops after three checks without a cumulative 0.01-nat improvement or 5,000 updates, and selects the lowest validation NLL, including the untuned base as a fallback. The step limit permits at most one pass; a time-boxed window is a pause, not a stopping decision. Continuation windows pin the source commit and immutable optimizer handoff.

After selection, a four-job matrix compares the same two checkpoints on SFT validation, the unseen SFT test, the Stage 1B prose test (forgetting check), and deterministic answer probes with expected behaviors. This does not promote the candidate or start Wikipedia Stage 2. Loss, coverage, and raw answers should be considered together.
