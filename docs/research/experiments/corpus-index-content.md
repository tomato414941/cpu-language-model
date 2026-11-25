# What to put in the index that runs

Run on 2026-11-16. A machine with 16 GB of memory holds one corpus index of 1.6B tokens beside the model. What should those tokens be?

Two corpus indexes of 1.6B tokens were built with v2x16k. Each was scored beside the v2x16k 16-hour model ([tokenizer-runs](tokenizer-runs.md)) in the form that writes ([writing](writing.md)). Gains are the evaluation's on the model alone ([terms](../README.md#terms)).

| index | selection | reserve |
|---|---|---|
| FineWeb-Edu, 1.6B tokens | +1.98% | +1.91% |
| FineWeb-Edu, stackv2-html, wikimedia-other and doab, 400M tokens each, in one index | +2.24% | +2.21% |

- The four sources were the ones that gained most as indexes of their own ([corpus-index-sources](corpus-index-sources.md)). In one index of the same size, they beat FineWeb-Edu alone by about 0.3% on both sides, most in code (+1.9% against +0.2%).
- Neither index helps math (+0.3% at most).
- With the continuous caches as well, the four sources gain 3.60% and 3.54% on the selection and the reserve, against 3.36% and 3.26% for FineWeb-Edu.

## How big

The same four sources in equal shares were indexed at four sizes and scored in the same form. The smaller indexes hold the start of the larger ones' text. An index takes 6 bytes a token, so its size sets the memory that the machine needs beside the model:

| tokens | index on disk | selection | reserve |
|---|---|---|---|
| 0.2B | 1.2 GB | +0.92% | +0.95% |
| 0.4B | 2.4 GB | +1.29% | +1.30% |
| 0.8B | 4.8 GB | +1.70% | +1.67% |
| 1.6B | 9.6 GB | +2.24% | +2.21% |

Each doubling still adds 0.35% to 0.55%. A 2-vCPU machine with 4 GB of memory holds about 0.2B tokens beside the model (+0.9%). One with 16 GB holds 1.6B (+2.2%).
