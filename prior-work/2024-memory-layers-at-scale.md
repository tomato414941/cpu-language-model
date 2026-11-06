# Memory Layers at Scale

- Authors: Vincent-Pierre Berges, Barlas Oğuz, Daniel Haziza, Wen-tau Yih, Luke Zettlemoyer, Gargi Ghosh
- Published: arXiv, December 2024
- Link: https://arxiv.org/abs/2412.09764
- Hardware: GPUs

## Method

Memory layers use a trainable key-value lookup to add parameters without adding FLOPs: sparsely activated memory beside the compute-heavy dense feed-forward layers. The paper improves the product-key memory layer and makes it fully parallel.

## Findings

- Models with the memory layer outperform dense models with more than twice the compute budget, and mixture-of-experts models matched for both compute and parameters.
- The gains are largest on factual tasks.
- Scaling laws are shown up to 128B memory parameters, pretrained on 1 trillion tokens, with base models up to 8B parameters.

## Relevance here

Evidence that sparse memory capacity beats dense compute at equal FLOPs. A candidate for the sparse part of a CPU-shaped model, where RAM rather than compute limits the memory's size.
