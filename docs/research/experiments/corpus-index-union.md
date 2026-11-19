# One corpus index of several sources

Run on 2026-11-15. Should several sources go into one corpus index, whose counts then cover all of them, or stay apart with their predictions merged?

Four unlike sources at about 400M tokens each (FineWeb-Edu, Cosmopedia v2 with only 338M, FineMath 4+, the Common Pile's code), beside the line's 16-hour model (rate 0.25) with the continuous caches. The evaluation's measure on the model with the caches, at the best prior weight: knowledge-en-part-2 (the five categories of what a model answers, and Paloma's text read as one aggregate, which counts as much as the five together; [model-size](model-size.md)), scored again from the recordings and the saved predictions on 2026-11-19. Under the eleven categories' mean rate used before, the gains were 0.03 to 0.08 points higher.

| | selection | reserve |
|---|---|---|
| one corpus index of all four | +2.82% | +2.87% |
| the four indexes read as one (predictions merged, `mixing.as_one`) | +2.70% | +2.75% |
| the four side by side, each a predictor | +2.67% | +2.70% |

Counting the sources together is about 0.1% better than merging their predictions, on both sides.
