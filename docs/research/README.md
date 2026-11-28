# Research records

Look here before researching something new.

- `sources/`: what one source by other people says (a paper, an article or a public record), one file each, ending with what was read. Not rewritten later.
- `topics/`: what is known about one theme and whether to use it, one file each, rewritten when new results arrive. Links go from here to the other two folders, not back.
- `experiments/`: one question that our own runs answer, one file each. A file adds its runs as they end, and its findings are rewritten to cover all of them.

The project's aim and frame are in the repository's README, which only the user changes. These notes do not restate them.

[Run and score the line's model](../run-and-score.md) gives the commands behind the experiments' figures.

[`language-model`](https://github.com/tomato414941/language-model/tree/main/docs/research) and [`language-model-research`](https://github.com/tomato414941/language-model-research/tree/main/docs/research) keep their records the same way. Link to their notes instead of copying them.

## Terms

The notes use these words in these senses only.

- The line: this repository's models and the way they learn (`learn.py`). Each sibling repository has a line of its own.
- hybrid-pairs: the line's model (`learn.py --model hybrid-pairs`). It mixes attention with convolutions (from 2026-11-28, with gated recurrent states in their place) and adds hashed tables of token pairs to its input ([tables](topics/tables.md)). It takes by itself the loop's findings that gained on it ([autoresearch-findings](experiments/autoresearch-findings.md)).
- The recipe: the settings that `learn.py` keeps for a model (`RECIPES`). Rate R runs the recipe's learning rates at R times their size (`--rate R`).
- The loop: `cpu-language-model-autoresearch`, which changes the line's model and keeps a change that gains in a one-hour run.
- v1 and v2x16k: the line's tokenizers ([tokenizers](topics/tokenizers.md)).
- The line's mixture: the training data's 24-entry interleaving in [Run and score the line's model](../run-and-score.md).
- The evaluation: knowledge-en-part-2, as `evaluation.py` describes it. It scores five categories of what a model answers, each counting once, and Paloma's text read as one aggregate, which counts as much as the five together.
- A gain: the evaluation's improvement of one run over another, in percent. A positive gain is better.
- The selection and the reserve: two parts of the evaluation's questions and text. Every measurement reads the selection. The reserve is read at milestones, to check results on questions that nothing was chosen on.
- knowledge-en-1: the measure before 2026-11-19, the mean rate of eleven categories. Every result from before that day was scored again by the evaluation from its recording. A note gives the old figure only where the two measures disagree in sign.
- The continuous caches: predictors that, while a text is scored, predict the tokens that followed earlier positions of the same text with similar final states (Grave et al.).
- A corpus index: a source's tokens and their suffix array, which predict the next token from what followed the longest matching histories (`corpus_index.py`). A slice is one corpus index of up to 1.6B tokens.
- The model alone, with the caches, and the form that writes: the three ways a model is scored. The form that writes is the model alone with one corpus index under the online mixer, the form that can write text ([writing](experiments/writing.md)).
- main and lab: the two 2-vCPU servers of one type that the line rented first. Lab reads about a fifth more tokens an hour than main.
