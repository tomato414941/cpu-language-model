# Infini-gram: Scaling Unbounded n-gram Language Models to a Trillion Tokens

- Authors: Jiacheng Liu, Sewon Min, Luke Zettlemoyer, Yejin Choi, Hannaneh Hajishirzi
- Published: COLM 2024
- Link: https://arxiv.org/abs/2401.17377
- Hardware: no accelerator needed; the engine queries suffix arrays

## Method

An ∞-gram language model with backoff: n may be arbitrarily large. Instead of precomputed count tables, an engine built on suffix arrays computes the counts and probabilities of any n-gram with millisecond latency.

## Findings

- Built on 5 trillion tokens, the largest n-gram model so far.
- The ∞-gram model predicts the next token correctly 47% of the time, and combined with neural LLMs it greatly reduces their perplexity.

## Relevance here

A way to tables larger than fixed-order counts: unbounded n-gram statistics from suffix arrays, built and queried without accelerators. A candidate to replace the 4-gram table of the first experiment.
