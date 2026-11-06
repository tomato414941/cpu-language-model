# N-Grammer: Augmenting Transformers with latent n-grams

- Authors: Aurko Roy, Rohan Anil, et al.
- Published: arXiv, July 2022
- Link: https://arxiv.org/abs/2207.06366
- Hardware: accelerators (GPU/TPU)

## Method

The token embeddings are clustered into discrete codes, consecutive codes form bigram IDs, and the IDs are looked up in an embedding table whose vectors are combined with the token embeddings. The n-grams are built from this latent representation, not from raw tokens.

## Findings

- On C4 language modelling and SuperGLUE text classification, it outperforms strong baselines, including the Transformer and the Primer.

## Relevance here

Earlier evidence that n-gram embedding tables help a Transformer. Clustering before forming n-grams keeps the table small; hashing raw tokens is the alternative.
