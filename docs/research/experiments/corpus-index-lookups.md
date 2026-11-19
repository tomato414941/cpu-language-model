# Corpus index lookups

Run on 2026-11-14. A lookup samples the tokens that followed each matched history to estimate the next token's probability. Can fewer samples, or exact counts, make it cheaper without losing the gain?

## Samples

Gains are the evaluation's measure on the model alone, knowledge-en-part-2 (the five categories of what a model answers, and Paloma's text read as one aggregate, which counts as much as the five together; [model-size](model-size.md)), scored again from the recordings and the saved predictions on 2026-11-19. Under the eleven categories' mean rate used before, they were 0.3 to 0.6 points higher where they gain, and the conclusions were the same.

Four slices of 1.6B tokens (wikimedia-other, stackv2-html, doab, pubmed), mixed together at 0.05 each beside the line's model, predicting the selection's 11.3M positions on an 8-vCPU server:

| samples per order | gain of the four together | seconds a slice |
|---|---|---|
| 256 | +4.26% | 66-72 |
| 64 | +3.97% | 40-43 |
| 32 | +3.77% | 36-37 |
| 16 | +3.51% | 35-36 |

Fewer samples lose 0.3% to 0.75% and save at most half the time: 256 stays.

## Exact counts

One Wikipedia slice of 1.5B tokens, scored alone and at 0.1 beside the model (gain on the model alone; the continuous caches give +1.32%):

| | alone | at 0.1 |
|---|---|---|
| sampled, 256 samples | -99.7% | +3.51% |
| exact counts, Dirichlet prior 256 | -75.8% | +2.96% |
| exact counts, prior 1,024 | -72.2% | +2.47% |
| exact counts, prior 4,096 | -72.6% | +1.98% |

Exact counts predict better alone and worse in the mixture: the sampled estimate's strong belief in rare long matches is what the mixture uses.
