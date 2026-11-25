# One corpus index of several sources

Run on 2026-11-15. Should several sources go into one corpus index, whose counts then cover all of them, or stay apart with their predictions merged?

Four unlike sources of about 400M tokens each were indexed: FineWeb-Edu, Cosmopedia v2 with only 338M, FineMath 4+ and the Common Pile's code. They were mixed beside the line's 16-hour model (rate 0.25) with the continuous caches. Gains are the evaluation's on the model with the caches, at the best prior weight ([terms](../README.md#terms)).

| | selection | reserve |
|---|---|---|
| one corpus index of all four | +2.82% | +2.87% |
| the four indexes read as one (predictions merged, `mixing.as_one`) | +2.70% | +2.75% |
| the four side by side, each a predictor | +2.67% | +2.70% |

Counting the sources together is about 0.1% better than merging their predictions, on both sides.
