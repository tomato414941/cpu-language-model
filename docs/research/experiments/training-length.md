# Training length

How much does the line's model gain from learning longer, when its rates fall to zero at the planned end of each run? Gains are the evaluation's, on the selection unless the reserve is named ([terms](../README.md#terms)).

## Width 256, 8 to 32 hours

Run from 2026-11-13 to 2026-11-16. Each run is the line's recipe (hybrid-pairs at width 256, v1, the same data mixture), planned for its length, on main or lab:

| run | machine | tokens |
|---|---|---|
| 8 hours, rate 0.5 | main | 224M |
| 16 hours, rate 0.5 | lab | 546M |
| 16 hours, rate 0.25 | main | 446M |
| 32 hours, rate 0.25 | lab | 1,095M |

- 16 hours (rate 0.5) gain on 8 hours: +1.79% with the caches, +1.91% for the model alone.
- 32 hours gain on 16 hours (rate 0.5), on the same machine: +1.54% with the caches, +1.64% for the model alone. They are better in every category, by 0.4% to 2.6%.
- Rate 0.25 and rate 0.5 are the same at 16 hours (-0.06%).
- At 8 hours, rate 1.0 of the recipe was 1.7% worse than rate 0.5.

## Width 256 with 6 layers, 64 hours

Run from 2026-11-17 to 19 on a 2-vCPU OVHcloud VPS, with v2x16k at rate 0.25 (1,085M tokens, peak memory 2.7 GB). It is compared with the same recipe learned for 32 hours on main (597M tokens, [model-size](model-size.md)).

- It gains 1.54% with the caches (1.67% on the reserve) and 1.65% for the model alone (1.83%).
- It is better in every category, most in stem_qa (+4.3%) and math (+2.2%).
- It is level with the 32-hour models one step larger: 8 layers (+0.01% alone) and width 320 (-0.03%).

## Width 384 with 8 layers, 32 hours

32 hours gain 2.14% with the caches and 2.24% for the model alone on 16 hours, in every category. Each run learned on two processors of an 8-vCPU server of the same type ([model-size](model-size.md)).

## Widths 384 and 448, 64 hours

Three models learned for 64 hours, three at once on one 8-vCPU server, two processors each, from 2026-11-18 to 21 ([model-size](model-size.md)). Each is compared with its own run of 32 hours on another server of the same type. The reserve's gains are in brackets.

| model | with the caches | model alone | the form that writes |
|---|---|---|---|
| width 384, 8 layers | +1.69% (+1.72%) | +1.80% (+1.90%) | +1.46% (+1.53%) |
| width 384, 10 layers | +1.76% (+1.79%) | +1.79% (+1.85%) | +1.50% (+1.58%) |
| width 448, 8 layers | +1.97% (+1.92%) | +2.05% (+1.95%) | +1.71% (+1.62%) |

Width 384 with 8 layers gains most in code (+4.2%, +3.8% on the reserve). It gains least in stem_qa and nonstem_qa (-0.1% to +1.1%).

## Width 384 with 8 layers, 128 hours

Run from 2026-11-18 to 24 on the four processors of a 4-vCPU OVHcloud VPS (1,657M tokens, 845M of them by 64 hours). It is compared with its run of 64 hours above (733M tokens).

| | with the caches | model alone | the form that writes |
|---|---|---|---|
| selection | +1.45% | +1.51% | +1.28% |
| reserve | +1.47% | +1.50% | +1.22% |

- It is better in every category, most in code (+3.0%, +3.1% on the reserve) and stem_qa (+2.7%, +3.1%), least in nonstem_qa (+0.5%, +0.3%).
- It read 2.3 times the tokens of the 64-hour run, and still gained less than that run did on 32 hours.
- Of the data on that VPS, it read the news 1.02 times over and every other source in part: 30% of FineWeb-Edu's documents, 32% of FineMath's, 36% of InfiWebMath's and 41% of the educational code's. The five other sets of text are each given as many batches as the news, and they hold 8 to 18 times its compressed bytes.
- Text read a second time was under a tenth of a percent of all it read.

## Findings

- Each doubling of the learning time still gains. At width 256, it gains 1.5% to 1.9% from 8 to 64 hours. At width 384 with 8 layers, it gains 2.1% to 2.2% from 16 to 32 hours and 1.45% to 1.5% from 64 to 128 hours. At widths 384 and 448, it gains 1.8% to 2.05% from 32 to 64 hours.
- At width 384 with 8 layers, the gain of a doubling shrinks: 2.24%, 1.80% and 1.51% for the model alone.
- The gain goes to the model itself, which is what runs when the model writes ([writing](writing.md)).
- At 64 hours, 6 layers reach what 8 layers or width 320 reach at 32 hours.
