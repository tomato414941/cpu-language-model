# One corpus index of several sources

Run on 2026-11-15. Should several sources go into one corpus index, whose counts then cover all of them, or stay apart with their predictions merged?

Four unlike sources at about 400M tokens each (FineWeb-Edu, Cosmopedia v2 with only 338M, FineMath 4+, the Common Pile's code), beside the line's 16-hour model (rate 0.25) with the continuous caches. The evaluation's measure on the model with the caches, at the best prior weight:

| | selection | reserve |
|---|---|---|
| one corpus index of all four | +2.85% | +2.94% |
| the four indexes read as one (predictions merged, `mixing.as_one`) | +2.74% | +2.83% |
| the four side by side, each a predictor | +2.70% | +2.76% |

Counting the sources together is about 0.1% better than merging their predictions, on both sides.
