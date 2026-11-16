# Mixing predictors

How the line mixes other predictors with the model's, and which of them to use when the model writes.

- The gate learns, with the model, a weight for each part beside it at every position (`parts.Gate`).
- The online mixer goes on learning while it reads, as PAQ's mixers do: a bias on the weights moves after every token toward the predictors that were right (`parts.OnlineMixture`, `mixing.online_mixer`).
- Continuous caches (Grave et al.) predict the tokens that followed earlier positions of the same text with similar final hidden states. Beside the model they gain 1.5% to 2.4% in the evaluation.
- Corpus indexes predict from the training text's continuations of the longest matching histories ([tables](tables.md)), each at a prior weight.

When the model writes, what the mixer and the caches learn from must be the text given, not the model's own tokens: taught by its own choices, the mixture repeats them. Even so the caches make the text repeat the prompt's words, so writing leaves them out; a corpus index does not harm writing ([writing](../experiments/writing.md)).

In the evaluation, the form that writes (the model with one corpus index) scores 2.2% better than the model alone, more than the caches add (1.9%) ([writing](../experiments/writing.md)).

Whether to use: for writing, the model with a corpus index that fits in memory, under the online mixer learning from the prompt. For scoring given text, the caches as well.
