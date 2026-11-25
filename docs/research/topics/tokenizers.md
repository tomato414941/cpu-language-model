# Tokenizers

Which tokenizer the line's models should read, as measured in bits per byte, which compares tokenizers fairly.

- v1, the line's first tokenizer, is a BPE of 8,192 tokens made on FineWeb-Edu.
- The loop adopted, in its one-hour runs, a tokenizer made on the training mixture, with each digit a token and punctuation apart from letters (v2). v2x16k is v2 with 16,384 tokens.
- At 4 hours, v2x16k is 1.33% better than v1, and v2 0.70%. At 16 hours, v2x16k is 0.75% better (0.61% on the reserve), and v2 only 0.24%, all of it in the questions. At 32 hours, v2x16k is still 0.75% better, 0.47% for the model alone ([tokenizer-runs](../experiments/tokenizer-runs.md)). The gains shrink from 4 to 16 hours and then hold.
- With v2x16k, math is a little worse (-0.4%). With the caches, every other category is better.
- The gain holds beside a corpus index built with the same tokenizer ([corpus-index-one-slice](../experiments/corpus-index-one-slice.md)).
- At width 256, the larger vocabulary nearly doubles the dense parameters (15.7M against 8.3M, in the embedding and the output). It does not double the computation a token, and it adds about 0.3 GB to a run's memory.

For stories, a tokenizer made on the training stories gains 3% to 4% at 4 hours over v1 ([stories](../experiments/stories.md)). `tokenizer.py --source` makes one on any training source.

Whether to use: v2x16k for models made from now on. A model and a corpus index read with one tokenizer, so changing it means building both again.

## H-Net

A model that reads bytes and learns its own chunks ([H-Net](https://github.com/tomato414941/language-model-research/blob/main/docs/research/topics/h-net.md)) would free the line from a tokenizer. It was looked at for CPUs on 2026-11-24 and is not tried here.

- Chunk counts that differ from row to row cost a GPU waits and padding, part of what slowed `language-model-research`'s H-Net. A CPU loses little to them.
- What bytes would save is small here. The line's output is already two-level: a router over 32 groups, then one group's 512 tokens. That output is 3% of a token's computation at width 384 with 8 layers (4.2e7 FLOPs).
- The outer layers run on every byte. In the first stage of a small reimplementation ([hnet-research](https://github.com/bigwolfeman/hnet-research), with four Mamba-2 blocks of width 256 on each side), they alone would take about twice the line's whole computation a token, if a token is about 4 bytes. Made of the line's own convolution blocks, they cost far less. On 2 vCPUs, one block on each side at width 128 adds 11% to 12% to a token's training time, and two on each side at width 256 add about half. A token is 3.51 bytes of the line's mixture ([h-net-speed](../experiments/h-net-speed.md)).
- It wins only with more computation than the line has. In that reimplementation (42M parameters, 12.58B bytes, 8e17 FLOPs), two stages beat BPE by 1.8% at the same FLOPs a byte, and one stage lost by 4.0%. The line's 128-hour run took 7.0e16 FLOPs.
- The line's tables of token pairs, its corpus indexes and its caches are keyed by tokens. H-Net's chunks are vectors without ids. So the tables do not attach as they are, and the indexes and caches would have to predict bytes.
- A trained model need not be dropped. [Bolmo](https://arxiv.org/abs/2512.15586) converts a token model in two stages. First the model's layers are frozen, and the outer layers learn to reproduce three things: chunk boundaries at its tokens (over 99% right), the states after its first four layers, and its probability of each next token. Only those four layers are backpropagated through. Then the whole model learns.
- In Bolmo, each byte also adds the embedding of the longest token that ends there, so the token model's embedding table is still read. Tables of token pairs could be read the same way. Bolmo 7B came close to its source model on standard benchmarks and far beyond it in character understanding. Bolmo 1B lost 3.2% on MMLU and gained 5.1% on Lambada.
- On a CPU, in `language-model-research`'s try of 2026-11-05, an H-Net with causal convolutions as its outer layers read about half as much text a second as a BPE model of 5M parameters.

Whether to use: not trained from scratch at the line's budgets. Outer layers of the line's convolutions are cheap enough. What is open is whether outer layers that small can reproduce a trained model. To keep a trained model, convert it as Bolmo does. Its first stage alone shows how close the outer layers come to the model.
