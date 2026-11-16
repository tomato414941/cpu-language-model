# MiniCPM

Hu et al., MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies (arXiv 2404.06395, 2024-04).

- Proposes the warmup-stable-decay schedule: a constant rate, then a short decay that can start from any checkpoint.
- In its 36M-parameter experiments a decay over 10% of the training is enough, and 2.5% too short.
- Putting the wanted data, such as higher-quality text, into the decay phase helps.

Read: the paper's text (2026-11-13).
