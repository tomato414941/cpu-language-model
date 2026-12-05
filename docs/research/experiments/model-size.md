# Model size

Which size of the line's model gains most at each training length? Gains are the evaluation's, on the selection unless the reserve is named ([terms](../README.md#terms)). Under knowledge-en-1, only width 512 against width 384 at 16 hours had the other sign (-0.03%).

## At 4 hours

Run on 2026-11-14. In a one-hour budget a wider model lost (width 320: -2.65% in the loop). Does a larger model pay at a longer budget, on CPUs where every extra operation costs tokens read?

Four runs learned at once on one 8-vCPU server, two processors each, for 4 hours, at rate 0.3 of the recipe falling from the start, with v1. They are compared with width 256 with 4 layers:

| model | compute a token | tokens | peak memory | with the caches | model alone |
|---|---|---|---|---|---|
| width 256, 4 layers | 1 | 159M | 2.2 GB | base | base |
| width 320 | 1.4 | 119M | 2.5 GB | +0.22% | +0.33% |
| width 384 | 1.9 | 90M | 2.8 GB | -0.16% | -0.17% |
| width 256, 6 layers | 1.5 | 115M | 2.4 GB | +0.24% | +0.38% |

The same day, product-key memory layers ran on the same terms against width 256 with 4 layers. A layer's table had 262,144 or 1,048,576 rows, and eight rows were read a token. With the caches and alone, the layers lost 0.74% and 0.94% (262,144 rows), 0.87% and 0.97% (1,048,576 rows), and 0.53% and 0.74% (6 layers with 262,144 rows). The memory slows each update, so fewer tokens are read in the 4 hours.

## At 16 hours

Width 256 with 6 layers (run on 2026-11-15 and 16) is compared with 4 layers (run on 2026-11-14). Each learned alone on main, 16 hours planned, at rate 0.25 of the recipe falling from the start, with v1:

| model | compute a token | tokens | with the caches | model alone |
|---|---|---|---|---|
| width 256, 4 layers | 1 | 446M | base | base |
| width 256, 6 layers | 1.5 | 306M | +1.02% | +1.25% |

The model alone with 6 layers is better in every category, most in math (+3.4%) and code (+2.3%).

With v2x16k (run on 2026-11-17), four runs learned at once on one 8-vCPU server, two processors each, with the same recipe. They are compared with width 256 with 6 layers:

| model | tokens | peak memory | with the caches | model alone |
|---|---|---|---|---|
| width 256, 6 layers | 372M | 2.5 GB | base | base |
| width 256, 8 layers | 289M | 2.7 GB | +0.63% | +0.75% |
| width 320, 6 layers | 268M | 2.9 GB | +0.74% | +0.92% |
| width 384, 6 layers | 206M | 3.3 GB | +1.23% | +1.46% |

Width 384 with 6 layers is better alone in every category. 8 layers lose 3.1% in stem_qa and gain most in math and code.

A second group of three learned at once on the same terms. They are compared with width 384 with 6 layers:

| model | tokens | peak memory | with the caches | model alone |
|---|---|---|---|---|
| width 384, 6 layers | 237M | 3.3 GB | base | base |
| width 512, 6 layers | 148M | 4.2 GB | +0.08% | +0.08% |
| width 384, 8 layers | 183M | 3.6 GB | +0.99% | +1.16% |

At width 384, 8 layers are better alone in every category, most in stem_qa (+2.2%) and nonstem_qa (+2.1%). Width 512 is a little better in the questions and a little worse in Paloma's text. It is level with width 384.

## At 32 hours

With v2x16k, width 256 with 6 layers (main, 597M tokens) is compared with 4 layers (lab, 1,057M tokens): +0.66% with the caches, +0.89% for the model alone. The 6 layers gain most in code (+5.2%) and math (+2.3%), and lose in stem_qa (-2.4%) and nonstem_qa (-1.2%).

Width 256 with 8 layers learned for 32 hours on lab too (run on 2026-11-17 and 18, 563M tokens, peak memory 2.7 GB).

- Against 4 layers on the same machine, it gains 2.16% with the caches and 2.49% for the model alone.
- Against 6 layers, it gains 1.51% and 1.63%. It is better alone in every category, most in code (+3.6%) and math (+3.5%).
- Lab reads faster than main, where the 6 layers learned. With a third more computation a token, the 8 layers still read only 6% fewer tokens.
- At 16 hours, 8 layers had gained 0.63% and 0.75% on 6.

Width 320 with 6 layers learned for 32 hours on main (run on 2026-11-17 to 19, 442M tokens, peak memory 3.0 GB).

- Against width 256 with 6 layers on the same machine, it gains 1.57% with the caches and 1.67% for the model alone. It is better alone in every category, most in stem_qa (+3.7%) and nonstem_qa (+3.3%).
- Against 8 layers at width 256, it gains 0.06% and 0.03% (0.10% and 0.06% on the reserve). It is level, though it read 22% fewer tokens on the slower machine.
- It is better than 8 layers in stem_qa (+1.8%) and nonstem_qa (+2.7%), worse in math (-1.7%) and code (-1.3%), and 0.1% worse in Paloma's text.

Three runs learned at once on one 8-vCPU server, two processors each, as at 16 hours (run on 2026-11-18 and 19). They are compared with width 384 with 8 layers:

| model | compute a token | tokens | peak memory | with the caches | model alone |
|---|---|---|---|---|---|
| width 384, 8 layers | 1 | 355M | 3.7 GB | base | base |
| width 384, 10 layers | 1.24 | 290M | 4.0 GB | +0.16% | +0.30% |
| width 448, 8 layers | 1.29 | 280M | 4.1 GB | -0.45% | -0.40% |

- The reserve gives the same: +0.16% and +0.31% for 10 layers, -0.34% and -0.29% for width 448.
- The 10 layers gain in code (+2.3%) and gen_qa (+1.1%), and lose in nonstem_qa (-2.2%) and news (-2.1%). Under knowledge-en-1, where news counts, they would be level (+0.03% and +0.07%).
- Width 448 loses in math (-1.8%) and nonstem_qa (-2.2%), and is level in Paloma's text.

Width 384 with 8 layers at 32 hours is better alone than the same model at 16 hours by 2.24% (2.14% with the caches), in every category. It is also better, in every category, than the earlier models that learned on other machines with two processors each:

- by 2.50% alone (2.27% with the caches) than 8 layers at width 256 of 32 hours,
- by 2.46% (2.20%) than width 320 with 6 layers of 32 hours,
- by 2.48% (2.24%) than 6 layers at width 256 learned for 64 hours.

It read 355M tokens, against their 563M, 442M and 1,085M.

Width 256 with 6 layers learned again for 32 hours, on two processors of a 4-vCPU OVHcloud VPS (run on 2026-11-18 to 20, 547M tokens, against main's 597M).

- It scores 0.16% better alone than main's run (0.25% on the reserve), and 0.17% and 0.25% better with the caches.
- It is 2.2% to 2.7% better in stem_qa, 1.0% worse in news and 0.1% worse in Paloma's text.
- Two runs of the same recipe on two machines thus differ by about 0.2%, as much as 10 layers gain on 8 at width 384.

Beside it on the same VPS, the same model learned with a product-key memory layer of 262,144 rows. Eight rows were read a token, and the layer added 67M parameters in tables.

- Against the model without it, it scores -0.18% with the caches and -0.17% for the model alone (-0.21% and -0.14% on the reserve). It is a little worse in most categories.
- It read 478M tokens, 13% fewer, and peaked at 3.3 GB against 2.5 GB.

## At 64 hours

The three models of the 32-hour table learned for 64 hours, three at once on one 8-vCPU server, two processors each (run from 2026-11-18 to 21). They are compared with width 384 with 8 layers:

| model | compute a token | tokens | peak memory | with the caches | model alone |
|---|---|---|---|---|---|
| width 384, 8 layers | 1 | 733M | 3.9 GB | base | base |
| width 384, 10 layers | 1.24 | 600M | 4.3 GB | +0.22% | +0.28% |
| width 448, 8 layers | 1.29 | 580M | 4.5 GB | -0.16% | -0.13% |

- The reserve gives the same: +0.22% and +0.25% for 10 layers, -0.14% and -0.24% for width 448.
- The 10 layers gain in stem_qa (+3.2%, +2.7% on the reserve), and lose in nonstem_qa (-0.6%, -1.1%) and code (-0.9%, -0.5%). At 32 hours they gained in code and gen_qa instead.
- Width 448 loses in nonstem_qa (-1.0%, -1.2%) and math (-0.9%, -1.0%), and gains 0.2% in Paloma's text.

Each model gains 1.8% to 2.05% alone on its run of 32 hours ([training-length](training-length.md)). Width 384 with 8 layers of 64 hours is better than 6 layers at width 256 of 64 hours by 4.22% alone and 3.88% with the caches (4.33% and 3.91% on the reserve). It is better in every category, most in code (+9.1%) and math (+6.9%), though it read 733M tokens against their 1,085M.

## At 128 hours

Width 384 with 10 layers learned for 128 hours on the four processors of the same 4-vCPU OVHcloud VPS as the 8-layer 128-hour run (run from 2026-11-25 to 30, with the same pre-loop-findings recipe, v2x16k and rate 0.25; stopped at 99.09 hours on 2026-11-29 and resumed from its saved state). They are compared with width 384 with 8 layers at 128 hours ([training-length](training-length.md)):

| model | compute a token | tokens | peak memory | with the caches | model alone |
|---|---|---|---|---|---|
| width 384, 8 layers | 1 | 1,657M | 4.0 GB | base | base |
| width 384, 10 layers | 1.24 | 1,225M | 4.4 GB | +0.62% | +0.67% |

- The reserve gives a slightly larger gain: +0.72% with the caches and +0.78% for the model alone.
- In the form that writes (with the four-source corpus index), 10 layers gain +0.66% on the selection and +0.81% on the reserve ([writing](writing.md)).
- The model alone with 10 layers gains most in math (+1.7%, +1.5% on the reserve) and code (+1.3%, +1.0%), gains in nonstem_qa (+0.9%, +1.2%), gen_qa (+0.4%, +1.4%) and Paloma's text (+0.5%, +0.5%), and is level in stem_qa (-0.3%, +0.1%).
- Mixing the 8-layer and 10-layer 128-hour models together with the caches and corpus index gains +1.57% on the selection and +1.65% on the reserve over 8 layers with the caches and index.

## Findings

- A little more computation a token (1.4 to 1.5 times) gains about 0.2% at 4 hours, where it lost at one hour, and about 1% at 16 hours, though it reads a third fewer tokens. The longer the training, the larger the best model.
- At width 256, 8 layers gain more than twice as much on 6 at 32 hours (1.5% to 1.6%) as at 16 hours (0.6% to 0.75%).
- At 32 hours, widening from 256 to 320 gains as much as deepening from 6 to 8 layers (1.6% to 1.7% alone). The width gains in the questions, the depth in math and code.
- Learning 6 layers for 64 hours instead of 32 gains as much as either ([training-length](training-length.md)).
- At 16 hours, the gains keep growing with the model. Width 384 with 6 layers reads 45% fewer tokens than width 256 and is 1.5% better alone. 8 layers at width 384 gain another 1.2%. Widening from 256 to 384 pays before deepening. Beyond 384, width 512 gains next to nothing at 16 hours, while 8 layers do.
- At 32 hours, width 384 with 8 layers is 2.2% to 2.5% better than every smaller model of 32 hours, and than 6 layers at width 256 learned twice as long. Beyond it the gains stop. 10 layers add 0.2% to 0.3% for 24% more computation a token, and width 448 loses 0.3% to 0.45%.
- At 64 hours the order holds. 10 layers add 0.2% to 0.4% at width 384, in other categories than at 32 hours, and width 448 loses 0.1% to 0.25%.
- At 128 hours on the same machine, 10 layers pull clearly ahead of 8: +0.62% to +0.81% across all three scoring forms on selection and reserve, even though they read 26% fewer tokens (1,225M against 1,657M).
- Training memory limits the size on the 4 GB machines. Width 384 with 6 layers peaks at 3.3 GB, too close to the 3.4 GB that such a machine leaves free, and 8 layers peak at 3.6 GB.
- Two runs of the same recipe on two machines differ by about 0.2%. At 32 and 64 hours the 0.2% to 0.3% lead of 10 layers over 8 sat near that noise floor; by 128 hours the lead reaches 0.6% to 0.8% and is clear.
- The memory layers do not pay. They lose 0.5% to 1% at 4 hours and 0.1% to 0.2% at 32 hours, slowing each update and taking 0.8 GB more memory.
