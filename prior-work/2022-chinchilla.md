# Training Compute-Optimal Large Language Models (Chinchilla)

- Authors: Jordan Hoffmann, Sebastian Borgeaud, Arthur Mensch, et al.
- Published: NeurIPS 2022 (arXiv, March 2022)
- Link: https://arxiv.org/abs/2203.15556
- Hardware: accelerators (TPUs)

## Method

Over 400 language models, from 70 million to over 16 billion parameters, trained on 5 to 500 billion tokens, to find the best split of a fixed compute budget between model size and training tokens.

## Findings

- For compute-optimal training, model size and training tokens should grow equally: double the model, double the tokens. This is about 20 tokens per parameter (Chinchilla: 70B parameters, 1.4T tokens).
- Chinchilla uses the compute of Gopher (280B) with 4 times more data, and outperforms Gopher, GPT-3, Jurassic-1 and Megatron-Turing NLG on a wide range of tasks.

## Relevance here

Used to size dense baselines: a CPU-time budget fixes the compute, and the compute-optimal model sees about 20 tokens per parameter. The rule was fitted on models of 70M parameters and up, larger than the models here.
