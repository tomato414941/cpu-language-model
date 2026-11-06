# Scaling Embedding Layers in Language Models (SCONE)

- Authors: Da Yu, Edith Cohen, Badih Ghazi, Yangsibo Huang, Pritish Kamath, Ravi Kumar, Daogao Liu, Chiyuan Zhang
- Published: NeurIPS 2025
- Link: https://arxiv.org/abs/2502.01637
- Hardware: accelerators for training; the n-gram embeddings are kept in off-accelerator memory at inference

## Method

The vocabulary stays the same, and embeddings are added for a set of frequent n-grams. They give each input token a contextualized representation and are learned by a separate model during training, then precomputed and stored off the accelerator, where inference only looks them up.

## Findings

- Two new ways to scale at fixed inference cost: more n-gram embeddings, and a larger model to learn them.
- A model with 1B accelerator-resident parameters outperforms a 1.9B-parameter baseline across diverse corpora, with about half the inference FLOPS and accelerator memory.

## Relevance here

Gives table rows only to frequent n-grams instead of hashing every n-gram. The exact n-gram counting of this project (`ngram.py`) can choose those n-grams without hash collisions.
