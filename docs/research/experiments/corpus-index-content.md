# What to put in the index that runs

Run on 2026-11-16. A machine with 16 GB of memory holds one corpus index of 1.6B tokens beside the model. What should those tokens be?

Two corpus indexes of 1.6B tokens, built with the v2x16k tokenizer, each beside the v2x16k 16-hour model (see [tokenizers](tokenizers.md)) in the form that writes: the model by itself and the index under the online mixer, without the continuous caches (see [writing](writing.md)). The evaluation's measure on the model by itself:

| index | selection | reserve |
|---|---|---|
| FineWeb-Edu, 1.6B tokens | +2.16% | +2.07% |
| FineWeb-Edu, stackv2-html, wikimedia-other and doab, 400M tokens each, in one index | +2.44% | +2.38% |

- The four sources were the ones that gained most as indexes of their own ([corpus-index-sources](corpus-index-sources.md)). In one index of the same size they beat FineWeb-Edu alone by about 0.3% on both sides, most in code (+1.9% against +0.2%).
- Neither helps math (+0.3% at most).
- With the continuous caches as well, the four sources give +4.21% / +4.18%, against +3.98% / +3.91%.
