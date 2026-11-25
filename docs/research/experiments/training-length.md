# Training length

Run from 2026-11-13 to 2026-11-16. How much does the line's model gain from learning longer, when its rates fall to zero at the planned end of each run?

The runs: the line's recipe (hybrid-pairs, width 256, the v1 tokenizer, the same data mixture), each planned for its length, on two 2-vCPU machines of the same type; machine B reads about a fifth more tokens an hour than machine A.

| run | machine | tokens |
|---|---|---|
| 8 hours, rate 0.5 | A | 224M |
| 16 hours, rate 0.5 | B | 546M |
| 16 hours, rate 0.25 | A | 446M |
| 32 hours, rate 0.25 | B | 1,095M |

The evaluation's measure on the selection, knowledge-en-part-2 (the five categories of what a model answers, and Paloma's text read as one aggregate, which counts as much as the five together; [model-size](model-size.md)), each run scored again from its recording on 2026-11-19. Under the eleven categories' mean rate used before, the gains differ by 0.14 points at most.

- 16 hours (rate 0.5) on 8 hours: +1.79% with the continuous caches, +1.91% for the model alone.
- 32 hours on 16 hours (rate 0.5), on the same machine: +1.54% with the caches, +1.64% for the model alone, better in every category by 0.4% to 2.6%.
- Rate 0.25 and rate 0.5 at 16 hours: the same (-0.06%).
- At 8 hours, rate 1.0 of the recipe was 1.7% worse than rate 0.5.

With the 16,384-token tokenizer, width 256 with 6 layers (rate 0.25) learned for 64 hours on a 2-vCPU OVHcloud VPS (run from 2026-11-17 to 19; 1,085M tokens, peak memory 2.7 GB), against the same recipe learned for 32 hours on main (597M tokens; [model-size](model-size.md)): +1.54% with the caches (+1.67% on the reserve), +1.65% for the model alone (+1.83%), better in every category, most in stem_qa (+4.3%) and math (+2.2%). It is level with the 32-hour models one step larger: 8 layers (+0.01% alone) and width 320 (-0.03%).

At width 384 with 8 layers, 32 hours gain 2.14% with the caches and 2.24% for the model alone on 16 hours, in every category (on the selection; each run on two processors of an 8-vCPU server of the same type; [model-size](model-size.md)).

Three models at width 384 and 448 learned for 64 hours too (run from 2026-11-18 to 21, three at once on one 8-vCPU server, two processors each; [model-size](model-size.md)), each against its own run of 32 hours on another server of the same type:

| model | with the caches | model alone | the form that writes |
|---|---|---|---|
| width 384, 8 layers | +1.69% (+1.72%) | +1.80% (+1.90%) | +1.46% (+1.53%) |
| width 384, 10 layers | +1.76% (+1.79%) | +1.79% (+1.85%) | +1.50% (+1.58%) |
| width 448, 8 layers | +1.97% (+1.92%) | +2.05% (+1.95%) | +1.71% (+1.62%) |

The reserve's gains are in brackets. Width 384 with 8 layers gains most in code (+4.2%; +3.8% on the reserve) and least in stem_qa and nonstem_qa (-0.1% to +1.1%).

Width 384 with 8 layers learned for 128 hours as well, on the four processors of a 4-vCPU OVHcloud VPS (run from 2026-11-18 to 24; 1,657M tokens, 845M of them by 64 hours), against its run of 64 hours above (733M tokens): +1.45% with the caches (+1.47% on the reserve), +1.51% for the model alone (+1.50%) and +1.28% in the form that writes (+1.22%), better in every category, most in code (+3.0%; +3.1%) and stem_qa (+2.7%; +3.1%), least in nonstem_qa (+0.5%; +0.3%). It read 2.3 times the tokens of the 64-hour run and still gained less than that run did on 32 hours. Of the data on that VPS, it read the news 1.02 times over and every other source in part: 30% of FineWeb-Edu's documents, 32% of FineMath's, 36% of InfiWebMath's and 41% of the educational code's, while the five other sets of text, each given as many batches as the news, hold 8 to 18 times its compressed bytes. Text read a second time was under a tenth of a percent of all it read.

Finding: each doubling of the learning time still gains 1.5% to 1.9% from 8 to 64 hours at width 256, 2.1% to 2.2% from 16 to 32 hours at width 384 with 8 layers, 1.8% to 2.05% from 32 to 64 hours at widths 384 and 448, and 1.45% to 1.5% from 64 to 128 hours at width 384 with 8 layers. At that width the gain of a doubling shrinks: 2.24%, 1.80% and 1.51% for the model alone. The gain goes to the model itself, which is what runs when the model writes ([writing](writing.md)). At 64 hours, 6 layers reach what 8 layers or width 320 reach at 32 hours.
