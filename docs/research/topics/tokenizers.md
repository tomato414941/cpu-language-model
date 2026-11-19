# Tokenizers

Which tokenizer the line's models should read, as measured in bits per byte, which compares tokenizers fairly.

- The line's tokenizer (v1) is a BPE of 8,192 tokens made on FineWeb-Edu.
- `cpu-language-model-autoresearch` adopted, in its one-hour runs, a tokenizer made on the training mixture, with each digit a token and punctuation apart from letters (v2).
- At 4 hours, v2 at 16,384 tokens is 1.33% better than v1, and v2 at 8,192 tokens 0.70%. At 16 hours, v2 at 16,384 tokens is 0.75% better (0.61% on the reserve), and v2 at 8,192 tokens only 0.24%, all of it in the questions; at 32 hours v2 at 16,384 tokens is still 0.75% better, 0.47% for the model alone ([tokenizers](../experiments/tokenizers.md)). The gains shrink from 4 to 16 hours and then hold.
- At 16,384 tokens math is a little worse (-0.4%); with the caches every other category is better.
- The gain holds beside a corpus index built with the same tokenizer ([corpus-index-one-slice](../experiments/corpus-index-one-slice.md)).
- The larger vocabulary nearly doubles the dense parameters (15.7M against 8.3M, in the embedding and the output) but not the computation a token, and adds about 0.3 GB to a run's memory.

For stories, a tokenizer made on the training stories gains 3% to 4% at 4 hours over the line's ([stories](../experiments/stories.md)); `tokenizer.py --source` makes one on any training source.

A model that reads bytes and learns its own chunks ([H-Net](https://github.com/tomato414941/language-model-research/blob/main/docs/research/topics/h-net.md)) would free the line from a tokenizer; it is not tried here.

Whether to use: v2 at 16,384 tokens for models made from now on. A model and a corpus index read with one tokenizer, so changing it means building both again.
