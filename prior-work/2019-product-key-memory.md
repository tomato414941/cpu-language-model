# Large Memory Layers with Product Keys

- Authors: Guillaume Lample, Alexandre Sablayrolles, Marc'Aurelio Ranzato, Ludovic Denoyer, Hervé Jégou
- Published: NeurIPS 2019
- Link: https://arxiv.org/abs/1907.05242
- Hardware: GPUs

## Method

A memory layer inside a Transformer. A query is matched against product keys: two small sets of sub-keys whose combinations index a very large table, which gives an exact top-k search at low cost. Only the k selected value rows are read and updated.

## Findings

- Adds up to a billion parameters with negligible computational overhead.
- On language modelling with up to 30 billion words, a 12-layer model with the memory beats a 24-layer baseline Transformer and is twice as fast at inference.

## Relevance here

A candidate for the large, sparse part of a CPU-shaped model: each token touches a few rows of a big table, so the table's size is limited by RAM rather than by compute.
