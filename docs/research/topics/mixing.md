# Mixing predictors

How the line mixes other predictors with the model's, and which of them to use when the model writes.

- The gate learns, with the model, a weight for each part beside it at every position (`parts.Gate`).
- The online mixer goes on learning while it reads, as PAQ's mixers do: a bias on the weights moves after every token toward the predictors that were right (`parts.OnlineMixture`, `mixing.online_mixer`).
- Continuous caches (Grave et al.) predict the tokens that followed earlier positions of the same text with similar final hidden states. Beside the model they gain 1.0% to 1.9% in the evaluation.
- Corpus indexes predict from the training text's continuations of the longest matching histories ([tables](tables.md)), each at a prior weight.

When the model writes, the mixer and the caches must learn from the text given, not from the model's own tokens. Taught by its own choices, the mixture repeats them. Even so, the caches make the text repeat the prompt's words, so writing leaves them out. A corpus index does not harm writing ([writing](../experiments/writing.md)).

In the evaluation, the form that writes scores 2.0% better than the model alone. The caches add 1.4% ([writing](../experiments/writing.md)).

Whether to use: for writing, the model with a corpus index that fits in memory, under the online mixer learning from the prompt. For scoring given text, the caches as well.
