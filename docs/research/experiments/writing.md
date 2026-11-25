# Writing

Run on 2026-11-16. What happens when the line's model writes text (`write.py`), with the predictors that the evaluation mixes beside it, and what does each cost?

The v2x16k 16-hour model (see [tokenizers](tokenizers.md)) continued four prompts (a history, photosynthesis, a question about the seasons, a Python function) by 200 tokens at temperature 0.8 on one 8-vCPU server, in four forms:

| form | the text | tokens a second | peak memory |
|---|---|---|---|
| the model alone | grammatical-looking, without sense | 81-88 | 0.9 GB |
| with the continuous caches | repeats the prompt's words ("city of city of city") | 29-31 | 0.9 GB |
| with one corpus index (1.6B FineWeb-Edu tokens, prior 0.1) | as the model alone | 15-20 | 4.3-4.6 GB |
| with both | repeats again | 16-19 | 4.1-4.3 GB |

- At first the mixer and the caches also learned from the tokens the model wrote. They counted each of its choices as right, and every form with them fell into repeating one word ("who who who"). Since then `write.py` lets them learn from and remember the prompt alone (`parts.OnlineMixture`'s `following`). The caches still repeat the prompt's words.
- So the continuous caches, which gain 1.0% to 1.9% in the evaluation, harm writing: they are left out when the model writes.
- The corpus index does not harm writing; whether it improves the text cannot be seen at this quality.
- No form writes text with sense. What lacks is the model itself.

## The score of what writes

The same model and the same corpus index, scored in the form that writes (`mixing.py models --plain` with the index's saved predictions: the model by itself and the index, under the online mixer, without the caches). The evaluation's measure on the model by itself, knowledge-en-part-2 (the five categories of what a model answers, and Paloma's text read as one aggregate, which counts as much as the five together; [model-size](model-size.md)), scored again from the recordings and the saved predictions on 2026-11-19. Under the eleven categories' mean rate used before, the gains were 0.16 to 0.65 points higher, most where the caches stand beside the model.

| | selection | reserve |
|---|---|---|
| with the corpus index (the form that writes) | +1.98% | +1.91% |
| with the continuous caches | +1.44% | +1.42% |
| with both | +3.36% | +3.26% |

The index's prior weight hardly matters (0.05 to 0.2 give the same): the mixer finds its weight as it reads. The model that runs scores 1.576 bits per byte on the selection and 1.584 on the reserve (the mean of the eleven categories).

With the index of four sources (FineWeb-Edu, stackv2-html, wikimedia-other and doab, 1.6B tokens; [corpus-index-content](corpus-index-content.md)) instead, the form that writes scores 1.572 on the selection and 1.579 on the reserve with that 16-hour model. With the model of the same recipe learned for 32 hours on lab (2026-11-17, 1,057M tokens), it scores 1.558 and 1.565. The scores are the mean of the eleven categories, as above, and the gains knowledge-en-part-2's. The index adds 2.11% and 1.97% to the 32-hour model by itself (2.29% and 2.13% by the eleven categories' mean rate), and the form that writes gains 0.82% from 16 to 32 hours on both (0.89%).

With width 256 and 6 layers learned for 32 hours on main (597M tokens), the form that writes scores 1.547 on the selection and 1.555 on the reserve, 0.88% and 0.82% better than the 4-layer model of 32 hours; the 6 layers are worse in stem_qa (-2.8%) and nonstem_qa (-1.1%) and better in code (+5.0%) and math (+2.3%).

With 8 layers learned for 32 hours on lab (563M tokens), the form that writes scores 1.524 on the selection and 1.530 on the reserve, 1.58% and 1.79% better than the 6-layer model of 32 hours and better in every category, most in code (+3.6% and +3.8%) and math (+3.5%).

With width 320 and 6 layers learned for 32 hours on main (442M tokens), the form that writes scores 1.521 on the selection and 1.526 on the reserve, 1.62% and 1.82% better than width 256 with 6 layers and level with 8 layers (+0.03% and +0.02%): better in stem_qa (+1.9% and +1.7%) and nonstem_qa (+2.6% and +2.8%), worse in math (-1.7% and -1.6%) and code (-1.5% and -1.8%), and 0.1% worse in Paloma's text.

With 6 layers learned for 64 hours on a 2-vCPU OVHcloud VPS (1,085M tokens; [training-length](training-length.md)), the form that writes scores 1.524 on the selection and 1.530 on the reserve, 1.43% and 1.55% better than the 6 layers of 32 hours and a little behind 8 layers (-0.16% and -0.26%) and width 320 (-0.20% and -0.28%) of 32 hours.

With width 384 and 8 layers learned for 32 hours on two processors of an 8-vCPU server (run on 2026-11-18 and 19, 355M tokens; [model-size](model-size.md)), the form that writes scores 1.490 on the selection and 1.495 on the reserve. That is better in every category than 8 layers at width 256 of 32 hours (by 2.32% and 2.27%) and than width 320 with 6 layers (by 2.28% and 2.24%). With 10 layers at width 384 (290M tokens), it scores 1.489 and 1.494: 0.34% and 0.33% better than 8 layers, but worse in nonstem_qa and news. With width 448 and 8 layers (280M tokens), it scores 1.495 and 1.499, 0.38% and 0.31% worse.

The same three learned for 64 hours (run from 2026-11-18 to 21; [model-size](model-size.md)). With width 384 and 8 layers (733M tokens), the form that writes scores 1.470 on the selection and 1.475 on the reserve, 1.46% and 1.53% better than at 32 hours. With 10 layers (600M tokens), it scores 1.465 and 1.470, 0.37% better than 8 layers on both; with width 448 (580M tokens), 1.472 and 1.478, 0.13% and 0.22% worse.

Width 384 with 8 layers learned for 128 hours (1,657M tokens; [training-length](training-length.md)): the form that writes scores 1.452 on the selection and 1.458 on the reserve, 1.28% and 1.22% better than at 64 hours.

## How fast it writes

Run on 2026-11-18 on one 8-vCPU server: the 6-layer model of 32 hours writes 200 tokens after each of four prompts, alone and with a corpus index of 1.6B FineWeb-Edu tokens held in memory (under the online mixer, at 0.1), each form reading each token once and keeping each position's computation (write.py's default since `GPT.step`: the attention's keys and values, the convolutions' running sums) or reading the whole row again for each token (`--recompute`):

| form | kept | read again | peak memory |
|---|---|---|---|
| the model alone, temperature 0 / 0.8 | 351 / 322 tokens a second | 98 / 96 | 0.9 GB |
| with the corpus index, temperature 0 / 0.8 | 183 / 134 | 39 / 35 | 4.4 GB |

The two ways write the same texts, all sixteen pairs. Keeping each position's computation writes 3.4 times as fast alone and 4 to 5 times as fast with the index.
