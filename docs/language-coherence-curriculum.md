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
