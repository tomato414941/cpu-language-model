# Over-Tokenized Transformer: Vocabulary is Generally Worth Scaling

- Authors: Hongzhi Huang, Defa Zhu, Banggu Wu, Yutao Zeng, Ya Wang, Qiyang Min, Xun Zhou
- Published: ICML 2025
- Link: https://arxiv.org/abs/2501.16975
- Hardware: GPUs

## Method

The input and output vocabularies are decoupled. The input vocabulary is scaled up with multi-gram tokens built on top of the base tokenizer, kept manageable by hashing and matrix decomposition.

## Findings

- Training loss falls log-linearly as the input vocabulary grows, for every model size tried.
- With a large input vocabulary, a model matches a baseline twice its size at no additional cost.
- The paper also finds that a larger output vocabulary can hurt smaller models.

## Relevance here

The basis of the planned input-side n-gram table: capacity paid for with table lookups rather than computation. Also a reason not to grow the output vocabulary of small models.
