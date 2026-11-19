# Methods that look up tables

Methods that look up a table from the token or the few tokens before it, and add the rows to the model's computation or to its prediction. A lookup costs almost no arithmetic and spends memory instead, which suits a CPU better than dense computation does. `language-model-research` covers the same methods for its GPU line in [its topic](https://github.com/tomato414941/language-model-research/blob/main/docs/research/topics/engram.md).

## Counted tables

- [N-gram Is Back](../sources/ngram-is-back.md): a neural model learns the residual of an n-gram model. The residual model of the first experiment (`train.py --kind residual`) follows it: a 4-gram model counted on the CPU, and a small Transformer whose logits are added to the n-gram log-probabilities with a learned weight.
- A table counted from the text that training reads predicts that text better than new text ([measured](https://github.com/tomato414941/language-model-research/blob/main/docs/research/experiments/count-table-check.md) in `language-model-research`). The residual model takes each counted position's own occurrence out of the counts.
- [Infini-gram](https://github.com/tomato414941/language-model-research/blob/main/docs/research/sources/infini-gram.md): an n-gram model that uses the longest matching history, of any length, agrees with the next token 47% of the time. Mixed with large models it lowers their perplexity, less so for a model trained on the same text as the reference. The line's corpus indexes follow it (below).
- [COUNT](https://github.com/tomato414941/language-model/blob/main/docs/research/sources/count-ngram.md) keeps counted n-gram tables in main memory and adds the output embeddings of likely next tokens, weighted by frequency, to the input. It adds no learned parameters. At 60M–1B parameters, its gain in validation loss equals 46–89% more compute. It is the closest work to the input-side table planned here.

## Learned tables

- [Over-Tokenized Transformer](../sources/over-tokenized-transformer.md): training loss falls log-linearly as the input vocabulary of multi-gram tokens grows, and a model matches a baseline twice its size at no extra cost. The basis of the input-side table that the line's model reads (hybrid-pairs: hashed tables of token pairs in the input, 67M parameters at width 256): capacity paid for with lookups rather than computation.
- [N-Grammer](../sources/n-grammer.md): earlier evidence that adding n-grams helps a Transformer. It builds its n-grams from a discrete latent representation instead of the raw tokens.
- [SCONE](../sources/scone.md) gives embeddings only to frequent n-grams. The exact counting of `ngram.py` can choose those n-grams without hash collisions.
- [Engram](https://github.com/tomato414941/language-model-research/blob/main/docs/research/sources/engram.md) hashes the preceding two or three tokens to look up a learned table, and adds the result through a gate. A table of 100 billion parameters kept off the GPU slows it by 1.9% and 2.8%. The line's input-side table follows its lookup; in a CPU-only system, the whole model already lives in host memory.

## Memory layers

- [Product key memory](../sources/product-key-memory.md) and [Memory Layers at Scale](../sources/memory-layers-at-scale.md) put a large, sparsely activated key-value memory beside the dense layers, adding parameters but not FLOPs. A candidate for the large, sparse part of a CPU-shaped model, where RAM rather than arithmetic limits the size. Beside the line's model at 4 hours, product-key memory layers lost 0.5% to 0.75%: each update was slower, so fewer tokens were read ([model-size](../experiments/model-size.md)). Longer budgets are not measured. A mixture of experts is the other way to add parameters without computation ([`language-model-research`'s topic](https://github.com/tomato414941/language-model-research/blob/main/docs/research/topics/moe.md)); it is not tried here.

## Corpus indexes

A corpus index keeps a source's tokens and their suffix array, and predicts the next token from what followed the longest matching histories (`corpus_index.py`).

- One index of 1.6B FineWeb-Edu tokens adds about 2.7% beside the model and its caches ([corpus-index-one-slice](../experiments/corpus-index-one-slice.md)). Other sources add 0.2% to 1.8% each, most where their text resembles the evaluation's ([corpus-index-sources](../experiments/corpus-index-sources.md)).
- Several sources in one index beat the same sources kept apart by about 0.1% ([corpus-index-union](../experiments/corpus-index-union.md)).
- Sampling 256 followers an order is worth its time; exact counts predict better alone but worse in the mixture ([corpus-index-lookups](../experiments/corpus-index-lookups.md)).
- Reading the index while learning adds nothing on top of mixing it in afterwards ([index-suggestions](../experiments/index-suggestions.md)).
- An index takes 6 bytes a token and answers fast only from memory ([corpus-index-serving](../experiments/corpus-index-serving.md)). The evaluation's best configuration, 60 slices beside several models, cannot run on this project's machines; what can is the slices that fit one machine's memory.

Whether to use: one or a few slices that fit the machine that runs the model, chosen for the most gain per gigabyte. At 1.6B tokens, one index of several sources that gain most (FineWeb-Edu, stackv2-html, wikimedia-other, doab) beats FineWeb-Edu alone by about 0.3%, and each doubling of its size from 0.2B to 1.6B tokens adds 0.35% to 0.55% to the model that writes ([corpus-index-content](../experiments/corpus-index-content.md)).

## Updating only the rows used

- In [COUNT](https://github.com/tomato414941/language-model-research/blob/main/docs/research/sources/count-ngram.md), a trainable table runs at 4.4% of the speed when the whole table is updated, and at 96.3% when only the touched rows are.
- [Sparse memory finetuning](../sources/sparse-memory-finetuning.md): updating only the memory slots that new data uses forgets much less than full finetuning or LoRA. This supports online, continual learning with sparse tables.
- [Nested Learning](../sources/nested-learning.md) represents a model as nested optimization problems, each with its own context flow, and shows optimizers such as Adam to be associative memories. Read for this project: an n-gram table is the simplest such memory, written by counting one entry per token, which is cheap on a CPU; the small neural part trained by backpropagation is a slower level.
