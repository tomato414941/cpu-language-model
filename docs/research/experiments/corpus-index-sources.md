# Corpus index sources from the Common Pile

Run on 2026-11-14. Which of the Common Pile's other sets pay as a corpus index?

Each of 19 sets as one corpus index of 1.6B tokens (the whole set where it is smaller), beside the line's 16-hour model (rate 0.5) with the continuous caches, at a prior weight of 0.1. The evaluation's measure on the selection, on the model with the caches:

| set | gain | where most |
|---|---|---|
| data-provenance | +2.06% | nonstem_qa +4.8, gen_qa +4.3 |
| wikimedia-other | +2.02% | nonstem_qa +3.4 |
| stackv2-html | +1.83% | code +3.3, posts +2.8, encyclopedia +2.7 |
| doab | +1.32% | stem_qa +4.3, encyclopedia +3.4, papers +3.0 |
| wikiteam | +1.16% | encyclopedia +3.2, nonstem_qa +2.7 |
| youtube | +0.97% | news +1.9, nonstem_qa +1.7, posts +1.7 |
| pubmed | +0.88% | stem_qa +5.4, papers +2.5 |
| github-archive | +0.79% | |
| pre-1929-books | +0.63% | |
| arxiv-papers | +0.62% | papers +3.8 |
| library-of-congress | +0.59% | |
| uspto | +0.49% | stem_qa +3.3 |
| usgpo | +0.48% | |
| biodiversity | +0.46% | |
| uk-hansard | +0.39% | |
| ubuntu-irc | +0.38% | |
| caselaw | +0.36% | |
| arxiv-abstracts | +0.27% | |
| regulations | +0.20% | |

- Each set helps most the categories that read text like its own. None helps math by more than 0.3%.
- data-provenance holds instruction data that overlaps the evaluation's question tasks, and its gain comes from the questions: it is left out of training and indexes ([instruction-data](instruction-data.md)).
- The FineWeb-Edu slice of [corpus-index-one-slice](corpus-index-one-slice.md) (+2.91%) was measured beside 4-hour models, so the two lists do not share a base.
