# Model size

## At 4 hours

Run on 2026-11-14. In a one-hour budget a wider model lost (width 320: -2.65% in `cpu-language-model-autoresearch`). Does a larger model pay at a longer budget, on CPUs where every extra operation costs tokens read?

Four runs at once on one 8-vCPU server, two processors each, 4 hours, rate 0.3 of the recipe falling from the start, the v1 tokenizer. The evaluation's measure on the selection, on width 256 with 4 layers:

| model | compute a token | tokens | peak memory | with the caches | model alone |
|---|---|---|---|---|---|
| width 256, 4 layers | 1 | 159M | 2.2 GB | base | base |
| width 320 | 1.4 | 119M | 2.5 GB | +0.19% | +0.30% |
| width 384 | 1.9 | 90M | 2.8 GB | -0.16% | -0.16% |
| width 256, 6 layers | 1.5 | 115M | 2.4 GB | +0.24% | +0.39% |

The same day, product-key memory layers (a table of 262,144 or 1,048,576 rows, eight rows read a token) against width 256 with 4 layers, on the same terms: -0.65% (262,144 rows), -0.75% (1,048,576 rows), -0.50% (6 layers with 262,144 rows). The memory slows each update, so fewer tokens are read in the 4 hours.

## At 16 hours

Width 256 with 6 layers (run on 2026-11-15 and 16) against 4 layers (run on 2026-11-14), each alone on the same 2-vCPU server (main), 16 hours planned, rate 0.25 of the recipe falling from the start, the v1 tokenizer. The evaluation's measure on the selection:

| model | compute a token | tokens | with the caches | model alone |
|---|---|---|---|---|
| width 256, 4 layers | 1 | 446M | base | base |
| width 256, 6 layers | 1.5 | 306M | +0.98% | +1.28% |

The model alone with 6 layers is better in all eleven categories, most in math (+3.4%) and code (+2.3%).

With the 16,384-token tokenizer (run on 2026-11-17): four runs at once on one 8-vCPU server, two processors each, the same recipe, against width 256 with 6 layers:

| model | tokens | peak memory | with the caches | model alone |
|---|---|---|---|---|
| width 256, 6 layers | 372M | 2.5 GB | base | base |
| width 256, 8 layers | 289M | 2.7 GB | +0.65% | +0.76% |
| width 320, 6 layers | 268M | 2.9 GB | +0.74% | +0.93% |
| width 384, 6 layers | 206M | 3.3 GB | +1.22% | +1.43% |

Width 384 with 6 layers is better alone in all eleven categories; 8 layers lose 3.1% in stem_qa while gaining most in math and code.

A second run of three at once on the same terms, against width 384 with 6 layers:

| model | tokens | peak memory | with the caches | model alone |
|---|---|---|---|---|
| width 384, 6 layers | 237M | 3.3 GB | base | base |
| width 512, 6 layers | 148M | 4.2 GB | -0.03% | -0.04% |
| width 384, 8 layers | 183M | 3.6 GB | +0.92% | +1.11% |

At width 384, 8 layers are better alone in all eleven categories, stem_qa (+2.2%) and nonstem_qa (+2.1%) among the most.

At 32 hours with the 16,384-token tokenizer, width 256 with 6 layers (main, 597M tokens) against 4 layers (lab, 1,057M tokens), on two machines of the same type: +0.61% with the caches, +0.86% for the model alone. The 6 layers gain most in code (+5.2%) and math (+2.3%) and lose in stem_qa (-2.4%) and nonstem_qa (-1.2%).

Width 256 with 8 layers learned for 32 hours on lab too (run on 2026-11-17 and 18; 563M tokens, peak memory 2.7 GB). Against 4 layers on the same machine: +2.04% with the caches, +2.38% for the model alone. Against 6 layers: +1.45% and +1.54%, better alone in all eleven categories, most in code (+3.6%) and math (+3.5%). Lab reads faster than main, where the 6 layers learned: with a third more computation a token, the 8 layers still read only 6% fewer tokens. At 16 hours, 8 layers had gained 0.65% and 0.76% on 6.

Findings:

- A little more computation a token (1.4 to 1.5 times) gains about 0.2% at 4 hours, where it lost at one hour, and about 1% at 16 hours, though it reads a third fewer tokens: the longer the training, the larger the best model.
- At width 256, 8 layers gain about twice as much on 6 at 32 hours (1.5%) as at 16 hours (0.7 to 0.8%).
- At 16 hours the gains keep growing with the model: width 384 with 6 layers, reading 45% fewer tokens than width 256, is 1.4% better alone, and 8 layers at width 384 another 1.1%. Widening from 256 to 384 pays before deepening; beyond 384, width 512 gains nothing at 16 hours while 8 layers do.
- Training memory limits the size on the 4 GB machines: width 384 with 6 layers peaks at 3.3 GB, too close to the 3.4 GB that such a machine leaves free, and 8 layers at 3.6 GB.
- The memory layers do not pay at 4 hours. Whether they pay at longer budgets is not measured.
