# Understanding Warmup-Stable-Decay Learning Rates

Wen, Li, Wang, Hall, Liang, Ma, Understanding Warmup-Stable-Decay Learning Rates: A River Valley Loss Landscape Perspective (arXiv 2410.05192, 2024-10).

- Explains why a constant rate shows little progress until it is lowered: the loss landscape is a river valley, and a high rate keeps the model bouncing between the hillsides while it moves along the river; the decay brings it down to the river.
- On models of 0.1B to 1.2B parameters, decay phases of 8% to 12% of the training give the same result.
- Going on at the high rate from the decayed model is slightly better than going back to the model before the decay.

Read: the paper's text (2026-11-13).
