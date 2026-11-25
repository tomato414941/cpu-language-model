# One corpus index slice

Run on 2026-11-15. What does one corpus index of 1.6B tokens add beside the model, and does a 16,384-token tokenizer keep its gain beside it?

Two tokenizers were compared: v1 at 8,192 tokens and v2x16k at 16,384 ([tokenizer-runs](tokenizer-runs.md)). For each, one corpus index (`corpus_index.py`, the tokens and their suffix array) of 1.6B FineWeb-Edu tokens was built from the same 96 files. The index held 1,348,242 documents with v1 and 1,405,513 with v2x16k, whose tokens hold more text. Each index predicted the selection's positions for the 4-hour run of its own tokenizer. It was mixed in at a prior weight of 0.1 beside the model and the continuous caches (`mixing.py`).

Gains are the evaluation's on the selection ([terms](../README.md#terms)):

| | v1 | v2x16k |
|---|---|---|
| continuous caches, on the model alone | +1.57% | +1.88% |
| the index, on the model with the caches | +2.68% | +2.67% |

- One slice adds about 2.7%, the same for both tokenizers (+2.70% and +2.59% on the reserve). So v2x16k's own gain holds beside it.
- On an 8-vCPU server, a slice reads and tokenizes in about 8 minutes and sorts in about 2. It predicts the selection's 11.3M positions in a little over 1 minute ([corpus-index-lookups](corpus-index-lookups.md)).
- The slice takes 9.6 GB of disk, and the same in memory to answer at full speed ([corpus-index-serving](corpus-index-serving.md)).
