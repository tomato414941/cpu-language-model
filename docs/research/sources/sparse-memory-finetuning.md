# Sparse memory finetuning

Lin, Zettlemoyer, Ghosh, Yih, Markosyan, Berges, Oğuz, Continual Learning via Sparse Memory Finetuning (arXiv 2510.15103, 2025-10).

- Forgetting may be hard to avoid because the trainable parameters are shared across all tasks. Memory layer models are sparsely updated by design.
- Only the memory slots that a new piece of knowledge activates much more than pretraining data does are updated, which reduces interference with the model's existing abilities.
- After learning new facts, NaturalQuestions F1 drops by 89% with full finetuning and 71% with LoRA, but only 11% with sparse memory finetuning, at the same level of new knowledge.

Read: the abstract only.
