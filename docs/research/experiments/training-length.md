# Training length

Run from 2026-11-13 to 2026-11-16. How much does the line's model gain from learning longer, when its rates fall to zero at the planned end of each run?

The runs: the line's recipe (hybrid-pairs, width 256, the v1 tokenizer, the same data mixture), each planned for its length, on two 2-vCPU machines of the same type; machine B reads about a fifth more tokens an hour than machine A.

| run | machine | tokens |
|---|---|---|
| 8 hours, rate 0.5 | A | 224M |
| 16 hours, rate 0.5 | B | 546M |
| 16 hours, rate 0.25 | A | 446M |
| 32 hours, rate 0.25 | B | 1,095M |

The evaluation's measure on the selection:

- 16 hours (rate 0.5) on 8 hours: +1.73% with the continuous caches, +1.91% for the model alone.
- 32 hours on 16 hours (rate 0.5), on the same machine: +1.68% with the caches, +1.78% for the model alone, better in all eleven categories by 0.5% to 2.6%.
- Rate 0.25 and rate 0.5 at 16 hours: the same (+0.01%).
- At 8 hours, rate 1.0 of the recipe was 1.7% worse than rate 0.5.

Finding: each doubling of the learning time still gains about 1.7% at these lengths, and the gain goes to the model itself, which is what runs when the model writes ([writing](writing.md)).
