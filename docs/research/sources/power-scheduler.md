# Power Scheduler

Shen et al., Power Scheduler: A Batch Size and Token Number Agnostic Learning Rate Scheduler (arXiv 2408.13359, 2024-08).

- The best constant learning rate falls as the number of training tokens grows, following a power law: for a 36M-parameter model, about 0.0128 at 2B tokens and 0.0008 at 256B tokens.
- From that law it builds a schedule that does not depend on the number of tokens or the batch size, and uses it with μP across model sizes.

Read: the paper's text (2026-11-13).
