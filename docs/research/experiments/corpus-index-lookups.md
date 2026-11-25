# Corpus index lookups

Run on 2026-11-14. A lookup samples the tokens that followed each matched history to estimate the next token's probability. Can fewer samples, or exact counts, make it cheaper without losing the gain?

Gains are the evaluation's on the model alone ([terms](../README.md#terms)).

## Samples

Four slices of 1.6B tokens (wikimedia-other, stackv2-html, doab, pubmed) were mixed together at 0.05 each beside the line's model. They predicted the selection's 11.3M positions on an 8-vCPU server:

| samples per order | gain of the four together | seconds a slice |
|---|---|---|
| 256 | +4.26% | 66-72 |
| 64 | +3.97% | 40-43 |
| 32 | +3.77% | 36-37 |
| 16 | +3.51% | 35-36 |

Fewer samples lose 0.3% to 0.75% and save at most half the time. 256 samples stay.

## Exact counts

One Wikipedia slice of 1.5B tokens was scored alone and at 0.1 beside the model. The continuous caches give +1.32% on the same model.

| | alone | at 0.1 |
|---|---|---|
| sampled, 256 samples | -99.7% | +3.51% |
| exact counts, Dirichlet prior 256 | -75.8% | +2.96% |
| exact counts, prior 1,024 | -72.2% | +2.47% |
| exact counts, prior 4,096 | -72.6% | +1.98% |

Exact counts predict better alone and worse in the mixture. The mixture uses the sampled estimate's strong belief in rare long matches.
