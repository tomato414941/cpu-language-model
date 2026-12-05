# Writing

Run on 2026-11-16. What happens when the line's model writes text (`write.py`) with the predictors that the evaluation mixes beside it, and what does each cost?

The v2x16k 16-hour model ([tokenizer-runs](tokenizer-runs.md)) continued four prompts by 200 tokens at temperature 0.8 on one 8-vCPU server, in four forms. The prompts were a history, photosynthesis, a question about the seasons and a Python function.

| form | the text | tokens a second | peak memory |
|---|---|---|---|
| the model alone | grammatical-looking, without sense | 81-88 | 0.9 GB |
| with the continuous caches | repeats the prompt's words ("city of city of city") | 29-31 | 0.9 GB |
| with one corpus index (1.6B FineWeb-Edu tokens, prior 0.1) | as the model alone | 15-20 | 4.3-4.6 GB |
| with both | repeats again | 16-19 | 4.1-4.3 GB |

At first, the mixer and the caches also learned from the tokens that the model wrote. They counted each of its choices as right, and every form with them fell into repeating one word ("who who who"). Since then, `write.py` lets them learn from the prompt alone and remember only the prompt (`parts.OnlineMixture`'s `following`). The caches still repeat the prompt's words.

## The score of the form that writes

The same model and the same corpus index were scored in the form that writes (`mixing.py models --plain` with the index's saved predictions). Gains are the evaluation's, on the model alone ([terms](../README.md#terms)).

| | selection | reserve |
|---|---|---|
| with the corpus index (the form that writes) | +1.98% | +1.91% |
| with the continuous caches | +1.44% | +1.42% |
| with both | +3.36% | +3.26% |

The index's prior weight hardly matters. Weights from 0.05 to 0.2 give the same, because the mixer finds the index's weight as it reads.

## Later models in the form that writes

Each later model was scored in the form that writes with an index of four sources in place of FineWeb-Edu alone: FineWeb-Edu, stackv2-html, wikimedia-other and doab, 1.6B tokens in all ([corpus-index-content](corpus-index-content.md)). The bits per byte are knowledge-en-1's mean of eleven categories, on the selection and the reserve. The gains are the evaluation's, on the selection and the reserve.

| model | hours | machine | tokens | bits per byte | against | gain |
|---|---|---|---|---|---|---|
| width 256, 4 layers | 16 | | | 1.572, 1.579 | | |
| width 256, 4 layers | 32 | lab | 1,057M | 1.558, 1.565 | the same model at 16 hours | +0.82%, +0.82% |
| width 256, 6 layers | 32 | main | 597M | 1.547, 1.555 | width 256, 4 layers, 32 hours | +0.88%, +0.82% |
| width 256, 8 layers | 32 | lab | 563M | 1.524, 1.530 | width 256, 6 layers, 32 hours | +1.58%, +1.79% |
| width 320, 6 layers | 32 | main | 442M | 1.521, 1.526 | width 256, 6 layers, 32 hours | +1.62%, +1.82% |
| width 256, 6 layers | 64 | 2-vCPU VPS | 1,085M | 1.524, 1.530 | the same model at 32 hours | +1.43%, +1.55% |
| width 384, 8 layers | 32 | 8-vCPU server | 355M | 1.490, 1.495 | width 256, 8 layers, 32 hours | +2.32%, +2.27% |
| width 384, 10 layers | 32 | 8-vCPU server | 290M | 1.489, 1.494 | width 384, 8 layers, 32 hours | +0.34%, +0.33% |
| width 448, 8 layers | 32 | 8-vCPU server | 280M | 1.495, 1.499 | width 384, 8 layers, 32 hours | -0.38%, -0.31% |
| width 384, 8 layers | 64 | 8-vCPU server | 733M | 1.470, 1.475 | the same model at 32 hours | +1.46%, +1.53% |
| width 384, 10 layers | 64 | 8-vCPU server | 600M | 1.465, 1.470 | width 384, 8 layers, 64 hours | +0.37%, +0.37% |
| width 448, 8 layers | 64 | 8-vCPU server | 580M | 1.472, 1.478 | width 384, 8 layers, 64 hours | -0.13%, -0.22% |
| width 384, 8 layers | 128 | 4-vCPU VPS | 1,657M | 1.452, 1.458 | the same model at 64 hours | +1.28%, +1.22% |
| width 384, 10 layers | 128 | 4-vCPU VPS | 1,225M | 1.444, 1.449 | width 384, 8 layers, 128 hours | +0.66%, +0.81% |

- With the index of FineWeb-Edu alone, the 16-hour model scores 1.576 and 1.584 bits per byte.
- The four-source index adds 2.11% (1.97% on the reserve) to the 32-hour model of width 256 with 4 layers alone.
- Width 256 with 6 layers is worse than 4 layers in stem_qa (-2.8%) and nonstem_qa (-1.1%), and better in code (+5.0%) and math (+2.3%).
- Width 256 with 8 layers is better than 6 layers in every category, most in code (+3.6%, +3.8%) and math (+3.5%).
- Width 320 with 6 layers is level with 8 layers at width 256 (+0.03%, +0.02%). It is better in stem_qa (+1.9%, +1.7%) and nonstem_qa (+2.6%, +2.8%), worse in math (-1.7%, -1.6%) and code (-1.5%, -1.8%), and 0.1% worse in Paloma's text.
- 6 layers at 64 hours are a little behind 8 layers (-0.16%, -0.26%) and width 320 (-0.20%, -0.28%) of 32 hours.
- Width 384 with 8 layers at 32 hours is also better than width 320 with 6 layers (+2.28%, +2.24%), in every category.
- Width 384 with 10 layers at 32 hours is worse than 8 layers in nonstem_qa and news.
- Width 384 with 10 layers at 128 hours is better than 8 layers in every evaluated category, most in math (+1.7%, +1.6% on the reserve) and code (+1.2%, +1.0%).

## How fast it writes

Run on 2026-11-18 on one 8-vCPU server. The 6-layer model of 32 hours wrote 200 tokens after each of four prompts, alone and with a corpus index of 1.6B FineWeb-Edu tokens held in memory (under the online mixer, at 0.1). Each form either kept each position's computation and read each token once, or read the whole row again for each token (`--recompute`). Keeping is `write.py`'s default since `GPT.step`. It keeps the attention's keys and values and the convolutions' running sums.

| form | kept | read again | peak memory |
|---|---|---|---|
| the model alone, temperature 0 / 0.8 | 351 / 322 tokens a second | 98 / 96 | 0.9 GB |
| with the corpus index, temperature 0 / 0.8 | 183 / 134 | 39 / 35 | 4.4 GB |

The two ways write the same texts, all sixteen pairs.

## Findings

- The continuous caches, which gain 1.0% to 1.9% in the evaluation, harm writing. They are left out when the model writes.
- The corpus index does not harm writing. Whether it improves the text cannot be seen at this quality.
- No form writes text with sense. What lacks is the model itself.
- In the evaluation, the form that writes scores 2.0% better than the model alone, more than the caches add (1.4%).
- The form that writes orders the later models as the model alone does, and 128 hours still gain 1.28% on 64.
- Keeping each position's computation writes 3.4 times as fast alone and 4 to 5 times as fast with the index.
