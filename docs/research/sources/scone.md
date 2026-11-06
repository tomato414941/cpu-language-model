# SCONE

Yu, Cohen, Ghazi, Huang, Kamath, Kumar, Liu, Zhang, Scaling Embedding Layers in Language Models (NeurIPS 2025, arXiv 2502.01637, 2025-02).

- Keeps the original vocabulary and adds embeddings for a set of frequent n-grams, which give each input token a contextualized representation. A separate model learns them during training.
- After training, the embeddings are precomputed and stored in off-accelerator memory. Looking them up at inference barely affects latency.
- Two new ways to scale while the accelerator's FLOPS and memory at inference stay fixed: more n-gram embeddings, and a larger model to learn them. With both, a model with 1B accelerator-resident parameters beats a 1.9B-parameter baseline across diverse corpora, with about half the inference FLOPS and accelerator memory.

Read: the abstract only.
