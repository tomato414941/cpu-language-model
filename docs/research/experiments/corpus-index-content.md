# What to put in the index that runs

Run on 2026-11-16. A machine with 16 GB of memory holds one corpus index of 1.6B tokens beside the model. What should those tokens be?

Two corpus indexes of 1.6B tokens, built with the v2x16k tokenizer, each beside the v2x16k 16-hour model (see [tokenizers](tokenizers.md)) in the form that writes: the model by itself and the index under the online mixer, without the continuous caches (see [writing](writing.md)). The evaluation's measure on the model by itself, knowledge-en-part-2 (the five categories of what a model answers, and Paloma's text read as one aggregate, which counts as much as the five together; [model-size](model-size.md)), scored again from the recordings and the saved predictions on 2026-11-19. Under the eleven categories' mean rate used before, the gains were 0.07 to 0.2 points higher in this form and 0.6 points higher with the caches as well.

| index | selection | reserve |
|---|---|---|
| FineWeb-Edu, 1.6B tokens | +1.98% | +1.91% |
| FineWeb-Edu, stackv2-html, wikimedia-other and doab, 400M tokens each, in one index | +2.24% | +2.21% |

- The four sources were the ones that gained most as indexes of their own ([corpus-index-sources](corpus-index-sources.md)). In one index of the same size they beat FineWeb-Edu alone by about 0.3% on both sides, most in code (+1.9% against +0.2%).
- Neither helps math (+0.3% at most).
- With the continuous caches as well, the four sources give +3.60% / +3.54%, against +3.36% / +3.26%.

## How big

The same four sources in equal shares, at four sizes, in the same form (the smaller indexes hold the start of the larger ones' text). An index takes 6 bytes a token, so the size sets the memory that the machine needs beside the model:

| tokens | index on disk | selection | reserve |
|---|---|---|---|
| 0.2B | 1.2 GB | +0.92% | +0.95% |
| 0.4B | 2.4 GB | +1.29% | +1.30% |
| 0.8B | 4.8 GB | +1.70% | +1.67% |
| 1.6B | 9.6 GB | +2.24% | +2.21% |

Each doubling still adds 0.35% to 0.55%. A 2-vCPU machine with 4 GB of memory holds about 0.2B tokens beside the model (+0.9%); one with 16 GB holds 1.6B (+2.2%).
