# Nested Learning: The Illusion of Deep Learning Architectures

- Authors: Ali Behrouz, Meisam Razaviyayn, Peilin Zhong, Vahab Mirrokni
- Published: NeurIPS 2025 (longer version on arXiv, December 2025)
- Link: https://arxiv.org/abs/2512.24695

## Claim

A model is a set of nested, multi-level optimization problems, each with its own context flow and update rate. Known optimizers such as Adam and SGD with momentum are associative memories that compress gradients.

## Findings

- Proposes more expressive optimizers, a sequence model that learns its own update rule, and a continuum memory system that generalizes long- and short-term memory.
- Their combination, Hope, shows promising results in language modelling, knowledge incorporation, few-shot generalization, continual learning and long-context reasoning.

## Relevance here

The memory view this project takes: a model is a set of memories updated at different rates. An n-gram table is the simplest such memory, updated by counting one entry per token, which is cheap on CPUs; a small neural part trained by backpropagation is a slower level.
