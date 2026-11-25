# Tokenizers

Run from 2026-11-15 to 2026-11-17. Does a tokenizer that the loop adopted in its one-hour runs also help the line's longer runs?

The tokenizers:

- v1: the line's tokenizer, a BPE of 8,192 tokens made on FineWeb-Edu.
- mix: 8,192 tokens made on the training mixture instead.
- v2: as mix, with each digit a token of its own and punctuation apart from letters.
- v2x16k: as v2, with 16,384 tokens.

Each run is the line's recipe (hybrid-pairs at width 256, its rates falling to zero at the planned end) with only the tokenizer changed. Scores are bits per byte, so tokenizers compare fairly. Each figure is the evaluation's gain on v1, with the continuous caches unless the model alone is named ([terms](../README.md#terms)).

## 4 hours

Four runs at once on one 8-vCPU server, two processors each.

| | selection | reserve | model alone |
|---|---|---|---|
| mix | +0.33% | +0.33% | +0.39% |
| v2 | +0.70% | +0.69% | +0.81% |
| v2x16k | +1.33% | +1.30% | +1.02% |

## 16 hours

- v1 and v2x16k at once on one 4-vCPU server, two processors each (620M and 610M tokens): v2x16k +0.75% on the selection, +0.61% on the reserve, +0.49% for the model alone. With the caches, it is better in every category but math (-0.4%). Alone, it is worse in math (-0.7%) and news (-1.4%). Paloma's text gains 0.6% (0.3% alone).
- v2 against v1 on the same 2-vCPU machine, run on different days (440M and 446M tokens): +0.24% on the selection, +0.17% on the reserve, +0.19% alone, all of it in the questions. Paloma's text is 0.2% worse.

## 32 hours

v1 and v2x16k one after the other on the same 2-vCPU machine (lab), 32 hours planned, rate 0.25 (1,095M and 1,057M tokens): v2x16k +0.75% on the selection (+0.62% on the reserve), +0.47% for the model alone. With the caches, it is better in every category but math (-0.5%). Alone, it is worse in math (-0.6%), code (-0.2%) and news (-1.2%).

## Findings

- 16,384 tokens help most. The gain halves from 4 to 16 hours, then holds from 16 to 32 hours, a little smaller on the reserve.
- v2 at 8,192 tokens gains in the questions alone (Paloma's text is 0.1% to 0.2% worse), and its gain falls from 0.7% at 4 hours to 0.2% at 16 hours.
- Beside one corpus index, v2x16k keeps its gain ([corpus-index-one-slice](corpus-index-one-slice.md)).
