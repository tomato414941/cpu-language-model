# Continual Learning via Sparse Memory Finetuning

- Authors: Jessy Lin, Luke Zettlemoyer, Gargi Ghosh, Wen-Tau Yih, Aram Markosyan, Vincent-Pierre Berges, Barlas Oğuz
- Published: arXiv, October 2025
- Link: https://arxiv.org/abs/2510.15103
- Hardware: GPUs

## Method

In a model with memory layers, only the memory slots that a new piece of knowledge activates much more than pretraining data does are updated. Sparse updates reduce the interference between new knowledge and existing abilities.

## Findings

- After learning new facts, NaturalQuestions F1 drops by 89% with full finetuning and 71% with LoRA, but only 11% with sparse memory finetuning, at the same level of new knowledge.

## Relevance here

Supports online, continual learning with sparse tables, which CPUs suit: updating only the rows that new data uses disturbs less of what the model already knows.
