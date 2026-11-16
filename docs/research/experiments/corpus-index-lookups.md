# Corpus index lookups

Run on 2026-11-14. A lookup samples the tokens that followed each matched history to estimate the next token's probability. Can fewer samples, or exact counts, make it cheaper without losing the gain?

## Samples

Four slices of 1.6B tokens (wikimedia-other, stackv2-html, doab, pubmed), mixed together at 0.05 each beside the line's model, predicting the selection's 11.3M positions on an 8-vCPU server:

| samples per order | gain of the four together | seconds a slice |
|---|---|---|
| 256 | +4.82% | 66-72 |
| 64 | +4.51% | 40-43 |
| 32 | +4.30% | 36-37 |
| 16 | +4.03% | 35-36 |

Fewer samples lose 0.3% to 0.8% and save at most half the time: 256 stays.

## Exact counts

One Wikipedia slice of 1.5B tokens, scored alone and at 0.1 beside the model (gain on the model alone; the continuous caches give +1.64%):

| | alone | at 0.1 |
|---|---|---|
| sampled, 256 samples | -100.6% | +4.06% |
| exact counts, Dirichlet prior 256 | -78.2% | +3.45% |
| exact counts, prior 1,024 | -73.9% | +2.91% |
| exact counts, prior 4,096 | -73.5% | +2.39% |

Exact counts predict better alone and worse in the mixture: the sampled estimate's strong belief in rare long matches is what the mixture uses.
