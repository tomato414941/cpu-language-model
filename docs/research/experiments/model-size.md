# Model size

Gains are the evaluation's measure, knowledge-en-part-2: the rates of the five categories of what a model answers, each counting once, and of Paloma's text read as one aggregate (each domain weighed by its bytes, as Paloma weighs them), counting as much as the five together. Every run here was scored again by it from its recording on 2026-11-19, and the runs learned since (widths 384 and 448 at 32 and 64 hours, the memory layer and the second run of 6 layers at 32 hours) were scored by it from the start. Under the eleven categories' mean rate used before (knowledge-en-1), the gains differ by 0.26 points at most, and only width 512 against 384 at 16 hours changes its sign (-0.03% then).

## At 4 hours

Run on 2026-11-14. In a one-hour budget a wider model lost (width 320: -2.65% in `cpu-language-model-autoresearch`). Does a larger model pay at a longer budget, on CPUs where every extra operation costs tokens read?

Four runs at once on one 8-vCPU server, two processors each, 4 hours, rate 0.3 of the recipe falling from the start, the v1 tokenizer. The evaluation's measure on the selection, on width 256 with 4 layers:

| model | compute a token | tokens | peak memory | with the caches | model alone |
|---|---|---|---|---|---|
| width 256, 4 layers | 1 | 159M | 2.2 GB | base | base |
| width 320 | 1.4 | 119M | 2.5 GB | +0.22% | +0.33% |
| width 384 | 1.9 | 90M | 2.8 GB | -0.16% | -0.17% |
| width 256, 6 layers | 1.5 | 115M | 2.4 GB | +0.24% | +0.38% |

The same day, product-key memory layers (a table of 262,144 or 1,048,576 rows, eight rows read a token) against width 256 with 4 layers, on the same terms, with the caches and alone: -0.74% and -0.94% (262,144 rows), -0.87% and -0.97% (1,048,576 rows), -0.53% and -0.74% (6 layers with 262,144 rows). The memory slows each update, so fewer tokens are read in the 4 hours.

## At 16 hours

Width 256 with 6 layers (run on 2026-11-15 and 16) against 4 layers (run on 2026-11-14), each alone on the same 2-vCPU server (main), 16 hours planned, rate 0.25 of the recipe falling from the start, the v1 tokenizer. The evaluation's measure on the selection:

| model | compute a token | tokens | with the caches | model alone |
|---|---|---|---|---|
| width 256, 4 layers | 1 | 446M | base | base |
| width 256, 6 layers | 1.5 | 306M | +1.02% | +1.25% |

The model alone with 6 layers is better in every category, most in math (+3.4%) and code (+2.3%).

With the 16,384-token tokenizer (run on 2026-11-17): four runs at once on one 8-vCPU server, two processors each, the same recipe, against width 256 with 6 layers:

| model | tokens | peak memory | with the caches | model alone |
|---|---|---|---|---|
| width 256, 6 layers | 372M | 2.5 GB | base | base |
| width 256, 8 layers | 289M | 2.7 GB | +0.63% | +0.75% |
| width 320, 6 layers | 268M | 2.9 GB | +0.74% | +0.92% |
| width 384, 6 layers | 206M | 3.3 GB | +1.23% | +1.46% |

Width 384 with 6 layers is better alone in every category; 8 layers lose 3.1% in stem_qa while gaining most in math and code.

A second run of three at once on the same terms, against width 384 with 6 layers:

| model | tokens | peak memory | with the caches | model alone |
|---|---|---|---|---|
| width 384, 6 layers | 237M | 3.3 GB | base | base |
| width 512, 6 layers | 148M | 4.2 GB | +0.08% | +0.08% |
| width 384, 8 layers | 183M | 3.6 GB | +0.99% | +1.16% |

At width 384, 8 layers are better alone in every category, stem_qa (+2.2%) and nonstem_qa (+2.1%) among the most. Width 512 is a little better in the questions and a little worse in Paloma's text: level with width 384.

## At 32 hours

With the 16,384-token tokenizer, width 256 with 6 layers (main, 597M tokens) against 4 layers (lab, 1,057M tokens), on two machines of the same type: +0.66% with the caches, +0.89% for the model alone. The 6 layers gain most in code (+5.2%) and math (+2.3%) and lose in stem_qa (-2.4%) and nonstem_qa (-1.2%).

Width 256 with 8 layers learned for 32 hours on lab too (run on 2026-11-17 and 18; 563M tokens, peak memory 2.7 GB). Against 4 layers on the same machine: +2.16% with the caches, +2.49% for the model alone. Against 6 layers: +1.51% and +1.63%, better alone in every category, most in code (+3.6%) and math (+3.5%). Lab reads faster than main, where the 6 layers learned: with a third more computation a token, the 8 layers still read only 6% fewer tokens. At 16 hours, 8 layers had gained 0.63% and 0.75% on 6.

Width 320 with 6 layers learned for 32 hours on main (run on 2026-11-17 to 19; 442M tokens, peak memory 3.0 GB). Against width 256 with 6 layers on the same machine: +1.57% with the caches, +1.67% for the model alone, better alone in every category, most in stem_qa (+3.7%) and nonstem_qa (+3.3%). Against 8 layers at width 256: +0.06% and +0.03% (+0.10% and +0.06% on the reserve), level though it read 22% fewer tokens on the slower machine: better in stem_qa (+1.8%) and nonstem_qa (+2.7%), worse in math (-1.7%) and code (-1.3%), and 0.1% worse in Paloma's text.

Three runs at once on one 8-vCPU server, two processors each, as at 16 hours (run on 2026-11-18 and 19), against width 384 with 8 layers:

| model | compute a token | tokens | peak memory | with the caches | model alone |
|---|---|---|---|---|---|
| width 384, 8 layers | 1 | 355M | 3.7 GB | base | base |
| width 384, 10 layers | 1.24 | 290M | 4.0 GB | +0.16% | +0.30% |
| width 448, 8 layers | 1.29 | 280M | 4.1 GB | -0.45% | -0.40% |

The reserve gives the same: +0.16% and +0.31%, -0.34% and -0.29%. The 10 layers gain in code (+2.3%) and gen_qa (+1.1%) and lose in nonstem_qa (-2.2%) and news (-2.1%). Under the eleven categories' mean rate, where news counts, they would be level (+0.03% and +0.07%). Width 448 loses in math (-1.8%) and nonstem_qa (-2.2%) and is level in Paloma's text.

Width 384 with 8 layers at 32 hours is better alone than the same model at 16 hours by 2.24% (2.14% with the caches), in every category. It is also better, in every category, than the earlier models that learned on other machines with two processors each: by 2.50% alone (2.27% with the caches) than 8 layers at width 256 of 32 hours, by 2.46% (2.20%) than width 320 with 6 layers of 32 hours, and by 2.48% (2.24%) than 6 layers at width 256 learned for 64 hours. It read 355M tokens, against their 563M, 442M and 1,085M.

Width 256 with 6 layers learned again for 32 hours, on two processors of a 4-vCPU OVHcloud VPS (run on 2026-11-18 to 20; 547M tokens, against main's 597M), scores 0.16% better alone than main's run (0.25% on the reserve; with the caches 0.17% and 0.25%). It is 2.2% to 2.7% better in stem_qa, 1.0% worse in news and 0.1% worse in Paloma's text. Two runs of the same recipe on two machines thus differ by about 0.2%, as much as 10 layers gain on 8 at width 384.

Beside it on the same VPS, the same model with a product-key memory layer of 262,144 rows (eight rows read a token; 67M more parameters in tables), against it: -0.18% with the caches, -0.17% for the model alone (-0.21% and -0.14% on the reserve), a little worse in most categories. It read 478M tokens, 13% fewer, and peaked at 3.3 GB against 2.5 GB.

## At 64 hours

The three models of the 32-hour table learned for 64 hours, three at once on one 8-vCPU server, two processors each (run from 2026-11-18 to 21), against width 384 with 8 layers:

| model | compute a token | tokens | peak memory | with the caches | model alone |
|---|---|---|---|---|---|
| width 384, 8 layers | 1 | 733M | 3.9 GB | base | base |
| width 384, 10 layers | 1.24 | 600M | 4.3 GB | +0.22% | +0.28% |
| width 448, 8 layers | 1.29 | 580M | 4.5 GB | -0.16% | -0.13% |

The reserve gives the same: +0.22% and +0.25%, -0.14% and -0.24%. The 10 layers gain in stem_qa (+3.2%; +2.7% on the reserve) and lose in nonstem_qa (-0.6%; -1.1%) and code (-0.9%; -0.5%); at 32 hours they gained in code and gen_qa instead. Width 448 loses in nonstem_qa (-1.0%; -1.2%) and math (-0.9%; -1.0%) and gains 0.2% in Paloma's text.

Each model gains 1.8% to 2.05% alone on its run of 32 hours ([training-length](training-length.md)). Width 384 with 8 layers of 64 hours is better than 6 layers at width 256 of 64 hours by 4.22% alone (3.88% with the caches; 4.33% and 3.91% on the reserve), in every category, most in code (+9.1%) and math (+6.9%), though it read 733M tokens against their 1,085M.

## Findings

- A little more computation a token (1.4 to 1.5 times) gains about 0.2% at 4 hours, where it lost at one hour, and about 1% at 16 hours, though it reads a third fewer tokens: the longer the training, the larger the best model.
- At width 256, 8 layers gain more than twice as much on 6 at 32 hours (1.5 to 1.6%) as at 16 hours (0.6 to 0.75%).
- At 32 hours, widening from 256 to 320 gains as much as deepening from 6 to 8 layers (1.6 to 1.7% alone), the width in the questions, the depth in math and code.
- Learning 6 layers for 64 hours instead of 32 gains as much as either ([training-length](training-length.md)).
- At 16 hours the gains keep growing with the model: width 384 with 6 layers, reading 45% fewer tokens than width 256, is 1.5% better alone, and 8 layers at width 384 another 1.2%. Widening from 256 to 384 pays before deepening; beyond 384, width 512 gains next to nothing at 16 hours while 8 layers do.
- At 32 hours, width 384 with 8 layers is 2.2% to 2.5% better than every smaller model of 32 hours, and than 6 layers at width 256 learned twice as long. Beyond it the gains stop: 10 layers add 0.2% to 0.3% for 24% more computation a token, and width 448 loses 0.3% to 0.45%.
- At 64 hours the order holds: 10 layers add 0.2% to 0.4% at width 384, in other categories than at 32 hours, and width 448 loses 0.1% to 0.25%.
- Training memory limits the size on the 4 GB machines: width 384 with 6 layers peaks at 3.3 GB, too close to the 3.4 GB that such a machine leaves free, and 8 layers at 3.6 GB.
- Two runs of the same recipe on two machines differ by about 0.2%, so a gain of that size, as 10 layers' on 8 at width 384, is not settled by one pair of runs.
- The memory layers do not pay: they lose 0.5% to 1% at 4 hours and 0.1% to 0.2% at 32 hours, slowing each update and taking 0.8 GB more memory.
