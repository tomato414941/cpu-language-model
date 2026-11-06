# Nested Learning

Behrouz, Razaviyayn, Zhong, Mirrokni, Nested Learning: The Illusion of Deep Learning Architectures (arXiv 2512.24695, 2025-12; a version is published at NeurIPS 2025).

- Represents a model as a set of nested, multi-level or parallel optimization problems, each with its own context flow. Seen this way, deep learning methods learn by compressing their own context flow, and in-context learning emerges in large models.
- Gradient-based optimizers such as Adam and SGD with momentum are associative memories that compress the gradients. More expressive optimizers are built on this.
- Also presents a sequence model that learns its own update rule, and a continuum memory system that generalizes long- and short-term memory. Their combination, Hope, shows promising results in language modelling, knowledge incorporation, few-shot generalization, continual learning and long-context reasoning.

Read: the abstract only.
