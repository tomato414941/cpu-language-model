# Instruction data and the evaluation

Checked on 2026-11-14. The Common Pile's data-provenance set gave a corpus index gain made mostly of questions ([corpus-index-sources](corpus-index-sources.md)). What does it hold, and does it overlap the evaluation?

Its files hold instruction data written by people (Dolly, Aya, OASST), Natural Questions' questions and answers (OIG) and the Flan collection, which includes datasets that the evaluation also asks. The share of documents that the evaluation's overlap test removes:

| part | removed |
|---|---|
| Flan's DROP (the same dataset as one of the evaluation's gen_qa tasks) | 11.7% |
| Flan's SQuAD, QuAC and summaries | 2.2-2.6% |
| Flan's and OIG's Natural Questions | 0.7% |
| Dolly, Aya, OASST, code | 0.1-0.5% |

The test removes documents that share the evaluation's text. Where a tenth matches, the rest of the same datasets in other formats likely slips through, and an index of them would answer the evaluation's questions from their own answers. The whole set (about 1B tokens, 0.14% of the data that may be used) is left out of training and corpus indexes.
