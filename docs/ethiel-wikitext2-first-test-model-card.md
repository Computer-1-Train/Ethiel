# Ethiel WikiText‑2: first-test model card

**Release:** `wikitext2-first-test-20261220 / pretrain / round 1`
**Date:** 2026-12-20 (UTC)
**Status:** Experimental base language model. Training, publishing, and held-out loading verified; not a production or instruction-tuned release.

## Model metadata

| Field | Value |
|---|---|
| Architecture | Dense, decoder-only causal Transformer; grouped-query attention, RoPE, RMSNorm, gated feed-forward layers, tied token embeddings and output weights |
| Parameters | 4,754,688 across 56 named tensors |
| Dimensions | 6 layers; width 256; feed-forward width 704; 8 query heads and 2 key/value heads |
| Tokenizer | 2,048-token byte-level BPE, fitted on the training split; published as `tokenizer.ethtok` |
| Weights | One model in 20 indexed FP32 Safetensors files; 19,018,752 bytes of raw weight data, excluding file headers, index, and tokenizer |
| Configured context | 100,000 tokens, including prompt and generated tokens; **not** an evaluated long-context capability |
| Prepared input length | At most 256 input tokens per record for training, validation, and test |
| Runtime | Native Ethiel C++20 CPU loader; the tensor names and metadata are not a drop-in Hugging Face Transformers model |

## Training and provenance

- Started from random initialization and trained for next-token prediction on English WikiText‑2 (Wikipedia prose). No conversation fine-tuning was applied.
- One round on 20 CPU workers, 150 local optimizer updates per worker, batch size 4. Each worker used a different data shard and owned a disjoint set of whole tensors. The final model assembled those tensor sets without averaging.
- The prepared training corpus contained 41,819 records and 3,444,588 supervised targets across 20 shards. These are dataset totals, not the number of targets consumed by the short run. The official validation and test splits were kept separate.
- Training source: `aaffcb47fd5f3c604a6fc3fb71d13b59030fb268` (`configs/actions-pretrain.conf`). Pinned dataset revision: `60e4ab33d6a7aefdf368f1b728aa1bf9e4c58dbc` under `Nexuss0781/ethiel/inputs/wikitext-2/`. See the [upstream WikiText dataset card](https://huggingface.co/datasets/Salesforce/wikitext) for provenance and licensing.

## Verified evaluation

| Split | Prepared records | Scored targets | Mean NLL (nats/token) | Perplexity |
|---|---:|---:|---:|---:|
| Validation | 4,219 | 340,153 | 7.35560 | 1,564.93 |
| Held-out test | 4,859 | 377,477 | 7.35634 | 1,566.10 |

Validation was measured during consolidation. The independent test workflow downloaded the **published** index, weight shards, and matching tokenizer and scored the official test split. These perplexity values use Ethiel’s own tokenizer; they are not directly comparable with results using another vocabulary or preprocessing scheme.

## Current capabilities and limits

- **Verified:** all 20 workers completed training; consolidation and publication succeeded; an independent workflow loaded the published model and scored held-out next-token predictions.
- **Intended experimental use:** CPU inference, plain-text continuation experiments, and further fine-tuning with Ethiel. Generation quality, chat, instruction following, and factual reliability were not validated for this release.
- **Context:** 100,000 tokens is the configured limit, not a demonstrated effective context. This run used windows of at most 256 tokens. Full-length prefill performance, memory use, and recall have not been demonstrated for this checkpoint.
- **Operational limit:** no worker needed the five-hour checkpoint handoff during this run. The run does not establish production readiness, deployment performance, or safety.

[Published model bundle](https://huggingface.co/Nexuss0781/ethiel/tree/main/runs/wikitext2-first-test-20261220/pretrain/published) · [Training run](https://github.com/nexuss0781/Ethiel/actions/runs/50609804390) · [Held-out evaluation](https://github.com/nexuss0781/Ethiel/actions/runs/50610417100)
