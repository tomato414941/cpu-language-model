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

Findings:

- A little more computation a token (1.4 to 1.5 times) gains about 0.2% at 4 hours, where it lost at one hour, and about 1% at 16 hours, though it reads a third fewer tokens: the longer the training, the larger the best model.
- The memory layers do not pay at 4 hours. Whether they pay at longer budgets is not measured.
