# Tokenizers

Run from 2026-11-15 to 2026-11-17. Does a tokenizer that `cpu-language-model-autoresearch` adopted in its one-hour runs also help this line's longer runs?

The tokenizers:

- v1: the line's tokenizer, a BPE of 8,192 tokens made on FineWeb-Edu.
- mix: 8,192 tokens made on the training mixture instead.
- v2: as mix, with each digit a token of its own and punctuation apart from letters.
- v2x16k: as v2, with 16,384 tokens.

Each run is the line's recipe (hybrid-pairs, width 256, the rates falling to zero at the planned end) with only the tokenizer changed. Scores are bits per byte, so tokenizers compare fairly. The figures below are the evaluation's measure: the mean of the eleven categories' rates of improvement on v1, with the continuous caches unless the model is said to stand alone.

## 4 hours

Four runs at once on one 8-vCPU server, two processors each.

| | selection | reserve | model alone |
|---|---|---|---|
| mix | +0.30% | +0.30% | +0.29% |
| v2 | +0.62% | +0.62% | +0.65% |
| v2x16k | +1.32% | +1.30% | +0.92% |

## 16 hours

- v1 and v2x16k at once on one 4-vCPU server, two processors each (620M and 610M tokens): v2x16k +0.73% on the selection, +0.66% on the reserve, +0.35% for the model alone. It is better in ten categories; math is worse (-0.4% with the caches, -0.7% alone).
- v2 against v1 on the same 2-vCPU machine, run on different days (440M and 446M tokens): +0.17% on the selection, +0.15% on the reserve, +0.09% alone.

## 32 hours

v1 and v2x16k one after the other on the same 2-vCPU machine (lab), 32 hours planned, rate 0.25 (1,095M and 1,057M tokens): v2x16k +0.71% on the selection, +0.35% for the model alone. With the caches it is better in ten categories (math -0.5%); alone, math (-0.6%), code (-0.2%) and news (-1.2%) are worse.

## Findings

- 16,384 tokens help most. The gain halves from 4 to 16 hours, then holds from 16 to 32 hours, and agrees on the reserve.
- The gains of v2 at 8,192 tokens nearly vanish at 16 hours.
- Beside one corpus index, v2x16k keeps its gain ([corpus-index-one-slice](corpus-index-one-slice.md)).
