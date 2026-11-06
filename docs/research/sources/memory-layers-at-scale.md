# Memory Layers at Scale

Berges, Oğuz, Haziza, Yih, Zettlemoyer, Ghosh, Memory Layers at Scale (arXiv 2412.09764, 2024-12).

- Memory layers add parameters without adding FLOPs, through a trainable key-value lookup. Sparsely activated, they complement the compute-heavy dense feed-forward layers.
- On downstream tasks, models with the improved memory layer beat dense models with more than twice the compute budget, and mixture-of-experts models matched for both compute and parameters. The gains are largest on factual tasks.
- The implementation is fully parallelizable. Scaling laws are shown up to 128B memory parameters, pretrained on 1 trillion tokens, against base models of up to 8B parameters.

Read: the abstract only.
