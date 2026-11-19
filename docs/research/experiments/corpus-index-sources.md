# Corpus index sources from the Common Pile

Run on 2026-11-14. Which of the Common Pile's other sets pay as a corpus index?

Each of 19 sets as one corpus index of 1.6B tokens (the whole set where it is smaller), beside the line's 16-hour model (rate 0.5) with the continuous caches, at a prior weight of 0.1. The evaluation's measure on the selection, on the model with the caches: knowledge-en-part-2 (the five categories of what a model answers, and Paloma's text read as one aggregate, which counts as much as the five together; [model-size](model-size.md)), scored again from the recording and the saved predictions on 2026-11-19. Under the eleven categories' mean rate used before, the gains differ by 0.33 points at most; the same five sets lead.

| set | gain | where most |
|---|---|---|
| data-provenance | +1.81% | nonstem_qa +4.8, gen_qa +4.3 |
| stackv2-html | +1.73% | code +3.3, posts +2.8, encyclopedia +2.7 |
| wikimedia-other | +1.69% | nonstem_qa +3.4 |
| doab | +1.26% | stem_qa +4.3, encyclopedia +3.4, papers +3.0 |
| wikiteam | +1.02% | encyclopedia +3.2, nonstem_qa +2.7 |
| pubmed | +0.93% | stem_qa +5.4, papers +2.5 |
| youtube | +0.85% | news +1.9, nonstem_qa +1.7, posts +1.7 |
| arxiv-papers | +0.74% | papers +3.8 |
| github-archive | +0.73% | |
| uspto | +0.57% | stem_qa +3.3 |
| arxiv-abstracts | +0.48% | |
| usgpo | +0.40% | |
| uk-hansard | +0.33% | |
| ubuntu-irc | +0.32% | |
| pre-1929-books | +0.31% | |
| library-of-congress | +0.31% | |
| caselaw | +0.28% | |
| biodiversity | +0.27% | |
| regulations | +0.18% | |

- Each set helps most the categories that read text like its own. None helps math by more than 0.3%.
- data-provenance holds instruction data that overlaps the evaluation's question tasks, and its gain comes from the questions: it is left out of training and indexes ([instruction-data](instruction-data.md)).
- The FineWeb-Edu slice of [corpus-index-one-slice](corpus-index-one-slice.md) (+2.68%) was measured beside 4-hour models, so the two lists do not share a base.
