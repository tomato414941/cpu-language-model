# Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models (Engram)

- Authors: Xin Cheng, Rui Tian, Wangding Zeng, Damai Dai, et al. (DeepSeek-AI)
- Published: arXiv, January 2026
- Link: https://arxiv.org/abs/2601.07372
- Hardware: GPUs; the memory tables can sit in host memory

## Method

Engram is a conditional memory module that modernizes classic n-gram embeddings for O(1) lookup. It complements mixture-of-experts: experts add computation per token, Engram adds static memory per token.

## Findings

- A U-shaped scaling law tells how to split sparse capacity between experts and memory.
- Scaled to 27B parameters, Engram beats a mixture-of-experts baseline with the same parameters and FLOPs: MMLU +3.4, CMMLU +4.0, BBH +5.0, ARC-Challenge +3.7, HumanEval +3.0, MATH +2.4.
- Lookups take local dependencies off attention, which raises long-context retrieval (Multi-Query NIAH from 84.2 to 97.0).
- Deterministic addressing allows prefetching the tables from host memory with negligible overhead.

## Relevance here

The planned input-side table follows Engram's n-gram lookup. Engram already keeps its tables in host memory; in a CPU-only system, the whole model lives there.
