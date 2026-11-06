# N-gram Is Back: Residual Learning of Neural Text Generation with n-gram Language Model

- Authors: Huayang Li, Deng Cai, Jin Xu, Taro Watanabe
- Published: Findings of EMNLP 2022
- Link: https://arxiv.org/abs/2210.14431
- Hardware: GPUs

## Method

A neural language model is trained to fit the residual between an n-gram language model and the data distribution. The neural model's output is combined with the n-gram distribution, so the neural part only has to learn what the n-gram model misses.

## Findings

- n-gram models already predict well on a large share of test cases, at low computational cost.
- The combination gains over standalone neural models on language modelling, machine translation and summarization.
- Switching to a domain-specific n-gram model adapts the system to a new domain without extra training.

## Relevance here

The residual model of the first experiment (`train.py --kind residual`) follows this idea: an n-gram model counted on the CPU, plus a small Transformer whose logits are added to the n-gram log-probabilities with a learned weight.
