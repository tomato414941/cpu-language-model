"""Parts that predict the next token beside the GPT, and the gate that mixes their predictions.

The main model is a set of parts. Every part gives a distribution over the next token at each position. A small gate
reads the GPT's final hidden state and each part's own features, and sets per-token weights; the model's prediction
is the weighted sum of the parts' distributions. Each part learns by its own rule (the GPT from its own loss, a cache
by counting), and only the gate learns from the mixture, so that a part can be added, replaced or removed without
retraining the others. A part enters with a weight near zero, so adding it barely changes the predictions, and a part
that fails (an error, or a value that is not finite) is left out of the sum, the others' weights scaled to fill in.
An OnlineMixture goes on learning while it reads, as PAQ's mixers do: the weights move toward the parts that have
been right in the row, and continuous caches over the GPT's hidden states join the parts, as can corpus indexes,
corpora kept whole and indexed (corpus_index.py).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

NEW_PART_BIAS = -5.0  # a new part's gate logit against the GPT's 0: a weight of about 0.7%


class DocumentCache:
    """The tokens seen so far in the same document, counted: p(w) = (count of w + 1/V) / (tokens counted + 1). A
    document starts at a BOS token, which is not counted itself. It needs no training, and it sees the whole document,
    beyond the GPT's attention window. Its feature is log(1 + tokens counted)."""

    name = "cache"
    features = 1

    def __init__(self, vocab, bos):
        self.vocab, self.bos = vocab, bos

    def target_log_probs(self, x, y):
        """log p(y_t | the tokens up to t), (B, T), and the features, (B, T, 1)."""
        document = torch.cumsum(x == self.bos, 1)
        earlier = torch.ones(x.size(1), x.size(1), dtype=torch.bool).tril()  # [t, s]: s <= t
        counted = (document[:, :, None] == document[:, None, :]) & earlier & (x != self.bos)[:, None, :]
        counts = ((x[:, None, :] == y[:, :, None]) & counted).sum(-1)
        seen = counted.sum(-1)
        return torch.log((counts + 1 / self.vocab) / (seen + 1)), torch.log1p(seen.float())[..., None]

    def log_probs(self, x):
        """log p(w | the tokens up to t) for every w, (B, T, V), and the features, (B, T, 1)."""
        B, T = x.shape
        bos = x == self.bos
        hot = F.one_hot(x, self.vocab).float()
        hot[bos] = 0
        counts = hot.cumsum(1)
        del hot
        positions = torch.arange(T).expand(B, T)
        start = torch.where(bos, positions, torch.zeros_like(positions)).cummax(1).values  # the document's BOS
        counts.sub_(counts.gather(1, start[..., None].expand(B, T, self.vocab)) * bos.gather(1, start)[..., None])
        seen = counts.sum(-1, keepdim=True)
        return counts.add_(1 / self.vocab).div_(seen + 1).log_(), torch.log1p(seen)


class MatchModel:
    """PAQ's match model: at each position, the longest earlier repeat (in the same document) of the tokens that end
    there, found by native/match.c, and the token that followed it. It predicts that token with a confidence learned
    per match length by counting its hits and misses during training; the other tokens share the rest, and with no
    match every token is equally likely. Its features: whether there is a match, and log(1 + its length)."""

    features = 2

    def __init__(self, vocab, bos, minlen=2, lengths=32):
        self.name = "match" if minlen == 2 else f"match{minlen}"
        self.vocab, self.bos, self.minlen = vocab, bos, minlen
        self.hits, self.trials = torch.zeros(lengths + 1), torch.zeros(lengths + 1)

    def _search(self, x):
        from native import match_predict
        predicted, length = match_predict(x, self.bos, self.minlen)
        return predicted, length.long().clamp(max=len(self.hits) - 1)

    def _parts(self, x):
        predicted, length = self._search(x)
        confidence = (self.hits[length] + 1) / (self.trials[length] + 2)
        matched = length > 0
        miss = torch.where(matched, torch.log((1 - confidence) / (self.vocab - 1)), -math.log(self.vocab))
        hit = torch.where(matched, torch.log(confidence), miss)
        features = torch.stack([matched.float(), torch.log1p(length.float())], -1)
        return predicted, hit, miss, features

    def target_log_probs(self, x, y):
        predicted, hit, miss, features = self._parts(x)
        return torch.where(predicted == y, hit, miss), features

    def log_probs(self, x):
        predicted, hit, miss, features = self._parts(x)
        out = miss[..., None].expand(*x.shape, self.vocab).clone()
        out.scatter_(-1, predicted.clamp(min=0)[..., None], hit[..., None])
        return out, features

    def update(self, x, y):
        """Count, per match length, how often the predicted token was the next one."""
        predicted, length = self._search(x)
        matched = length > 0
        self.trials.index_add_(0, length[matched], torch.ones(int(matched.sum())))
        self.hits.index_add_(0, length[matched], (predicted[matched] == y[matched]).float())

    def state_dict(self):
        return {"hits": self.hits, "trials": self.trials}

    def load_state_dict(self, state):
        self.hits, self.trials = state["hits"].clone(), state["trials"].clone()


class CountedNgrams:
    """Counted n-grams that keep counting while the model learns, as PAQ's context models do (native/ngram.c): for
    contexts of the last 1 to `orders` tokens, a hashed table keeps the counts of up to six next tokens per context
    in a fixed amount of memory, and the prediction interpolates from the unigram up through the orders whose context
    has been seen. Its features: log(1 + tokens counted) for each order's context."""

    name = "ngram"

    def __init__(self, vocab, bos, orders=4, buckets=1 << 21):
        from native import BUCKET_BYTES
        self.vocab, self.bos, self.orders, self.buckets = vocab, bos, orders, buckets
        self.features = orders
        self.tables = torch.zeros(orders * buckets * BUCKET_BYTES, dtype=torch.uint8)
        self.unigram = torch.zeros(vocab, dtype=torch.int64)

    def target_log_probs(self, x, y):
        from native import ngram_targets
        return ngram_targets(self.tables, self.buckets, self.orders, self.unigram, self.vocab, x, y, self.bos)

    def log_probs(self, x):
        from native import ngram_distributions
        return ngram_distributions(self.tables, self.buckets, self.orders, self.unigram, self.vocab, x, self.bos)

    def update(self, x, y):
        from native import ngram_update
        ngram_update(self.tables, self.buckets, self.orders, self.unigram, x, y, self.bos)

    def state_dict(self):
        return {"tables": self.tables, "unigram": self.unigram}

    def load_state_dict(self, state):
        self.tables, self.unigram = state["tables"].clone(), state["unigram"].clone()


PARTS = {"cache": DocumentCache, "match": MatchModel, "ngram": CountedNgrams,
         # match models that need a longer (or shorter) repeat before predicting, as PAQ keeps several
         "match1": lambda vocab, bos: MatchModel(vocab, bos, minlen=1),
         "match4": lambda vocab, bos: MatchModel(vocab, bos, minlen=4),
         "match8": lambda vocab, bos: MatchModel(vocab, bos, minlen=8)}


class Gate(nn.Module):
    """Per-token log-weights of the GPT and the parts. A part's logit reads the GPT's final hidden state and the part's
    features; the GPT's logit is 0. The parameters are kept per part name, so that parts can come and go."""

    def __init__(self, width, parts):
        super().__init__()
        self.names = [part.name for part in parts]
        self.logits = nn.ModuleDict({part.name: nn.Linear(width + part.features, 1) for part in parts})
        for logit in self.logits.values():
            nn.init.zeros_(logit.weight)
            nn.init.constant_(logit.bias, NEW_PART_BIAS)

    def forward(self, hidden, features, names=None):
        """Log-weights of the GPT and the parts `names` (all of the gate's by default), whose features are given in
        that order; leaving parts out renormalizes the weights of the rest."""
        logits = [torch.zeros(hidden.shape[:-1])]
        logits += [self.logits[name](torch.cat([hidden, feature], -1))[..., 0]
                   for name, feature in zip(names or self.names, features)]
        return F.log_softmax(torch.stack(logits, -1), -1)


def mix(log_weights, log_probs):
    """log of the weighted sum of the parts' probabilities. log_weights is (B, T, P); log_probs holds P tensors of
    (B, T) (the targets' log-probabilities) or of (B, T, V) (whole distributions). A part whose values are not all
    finite is left out, and the weights of the rest are scaled to sum to one."""
    kept = [i for i, lp in enumerate(log_probs) if torch.isfinite(lp).all()]
    if not kept:
        raise RuntimeError("every part failed")
    weights = log_weights[..., kept]
    weights = weights - torch.logsumexp(weights, -1, keepdim=True)
    result = None
    for column, i in enumerate(kept):
        weight = weights[..., column]
        term = log_probs[i] + (weight if log_probs[i].dim() == weight.dim() else weight[..., None])
        result = term if result is None else torch.logaddexp(result, term)
    return result


def part_outputs(parts, x, y=None):
    """Each part's log-probabilities (of the targets y, or of every token) and features. A part that raises gives
    log-probabilities that are not finite, so that mix leaves it out, and zero features."""
    outputs = []
    for part in parts:
        try:
            outputs.append(part.log_probs(x) if y is None else part.target_log_probs(x, y))
        except Exception as error:  # a failing part must not stop the model
            print(f"part {part.name} failed: {error!r}", flush=True)
            shape = (*x.shape, part.vocab) if y is None else x.shape
            outputs.append((torch.full(shape, float("nan")), torch.zeros(*x.shape, part.features)))
    return outputs


class Mixture(nn.Module):
    """The GPT, the parts and the gate as one model with the GPT's interface: log-probabilities of every next token,
    or the losses of the targets."""

    def __init__(self, model, parts, gate):
        super().__init__()
        self.model, self.parts, self.gate = model, parts, gate
        self.names = [part.name for part in parts]

    def forward(self, idx, targets=None, reduction="mean"):
        if targets is None:
            own, hidden = self.model(idx, hidden=True)
            outputs = part_outputs(self.parts, idx)
            return mix(self.gate(hidden, [f for _, f in outputs], self.names), [own] + [lp for lp, _ in outputs])
        losses, hidden = self.model(idx, targets, reduction="none", hidden=True)
        outputs = part_outputs(self.parts, idx, targets)
        mixed = mix(self.gate(hidden, [f for _, f in outputs], self.names),
                    [-losses.view(targets.shape)] + [lp for lp, _ in outputs])
        losses = -mixed.reshape(-1)
        if reduction == "none":
            return losses
        return losses.sum() if reduction == "sum" else losses.mean()


def continuous_cache(hidden, following, sharpness, vocab, floor=0.01, whole=False):
    """Grave et al.'s continuous cache over a row: a distribution over the tokens that followed the row's earlier
    positions, each weighted by exp(sharpness x the cosine of its final hidden state with this position's), mixed
    with `floor` spread over the vocabulary; with no earlier position to use, every token is equally likely.
    `following` (B, T) holds the token that follows each position, -1 where it is not known, and such a position is
    not used. The log-probability of each position's `following` (B, T), or with `whole`, of every token (B, T, V);
    hidden is (B, T, D)."""
    length = hidden.shape[1]
    unit = F.normalize(hidden.float(), dim=-1)
    usable = torch.ones(length, length, dtype=torch.bool).tril(-1) & (following >= 0)[:, None, :]
    scores = (sharpness * unit @ unit.transpose(1, 2)).masked_fill(~usable, float("-inf"))
    weights = torch.softmax(scores, -1).nan_to_num(0.0)  # all zero where no earlier position can be used
    spread = 1 - (1 - floor) * weights.sum(-1)  # floor, or all of it where no earlier position can be used
    if whole:
        index = following.clamp(min=0)[:, None, :].expand(-1, length, -1)
        p = torch.zeros(*following.shape, vocab).scatter_add_(2, index, weights)
        return torch.log((1 - floor) * p + spread[..., None] / vocab)
    p = (weights * (following[:, :, None] == following[:, None, :])).sum(-1)
    return torch.log((1 - floor) * p + spread / vocab)


def continuous_caches(hidden, following, sharpness, vocab, floor=0.01):
    """Continuous caches of several sharpnesses over a row, as `continuous_cache` gives each: the log-probability of
    each position's `following` under each, [(B, T)]. The cosines and the positions that count are worked out once
    for all of them, which a recording's long rows need: a cache's work grows with the square of a row's length."""
    length = hidden.shape[1]
    unit = F.normalize(hidden.float(), dim=-1)
    cosine = unit @ unit.transpose(1, 2)
    usable = torch.ones(length, length, dtype=torch.bool).tril(-1) & (following >= 0)[:, None, :]
    same = (usable & (following[:, :, None] == following[:, None, :])).float()
    # the best of a position's earlier ones at 0, and what cannot be used at minus infinity, whose weight is none
    cosine = torch.where(usable, cosine, float("-inf"))
    cosine -= cosine.amax(-1, keepdim=True).clamp_(min=-2.0)
    counted = usable.any(-1)  # elsewhere no earlier position can be used: every token is equally likely
    weights, found = torch.empty_like(cosine), []
    for each in sharpness:
        torch.mul(cosine, each, out=weights).exp_()
        p = torch.where(counted, (weights * same).sum(-1) / weights.sum(-1).clamp_(min=1e-30), 0.0)
        found.append(torch.log((1 - floor) * p + torch.where(counted, floor, 1.0) / vocab))
    return found


def remembering_caches(hidden, following, memory, remembered, sharpness, vocab, floor=0.01):
    """Continuous caches of several sharpnesses over one row (hidden (T, D), following (T,)) that also remember
    positions read before the row: `memory` (M, D), their final hidden states made unit length, and `remembered`
    (M,), the tokens that followed them (-1 where not known). With nothing remembered they are `continuous_caches`.
    The log-probability of each position's `following` under each, [(T,)]."""
    unit = F.normalize(hidden.float(), dim=-1)
    keys = torch.cat([memory.float(), unit])
    after = torch.cat([remembered, following])
    length, kept = len(following), len(remembered)
    usable = torch.cat([torch.ones(length, kept, dtype=torch.bool),
                        torch.ones(length, length, dtype=torch.bool).tril(-1)], 1) & (after >= 0)[None, :]
    same = (usable & (following[:, None] == after[None, :])).float()
    cosine = torch.where(usable, unit @ keys.T, float("-inf"))
    cosine -= cosine.amax(-1, keepdim=True).clamp_(min=-2.0)
    counted = usable.any(-1)
    found = []
    for each in sharpness:
        weights = (cosine * each).exp()
        p = torch.where(counted, (weights * same).sum(-1) / weights.sum(-1).clamp(min=1e-30), 0.0)
        found.append(torch.log((1 - floor) * p + torch.where(counted, floor, 1.0) / vocab))
    return found


def online_log_weights(log_weights, log_probs, rate, known):
    """The gate's log-weights (B, T, P), each position's moved by a bias that has learned from the row's earlier
    positions: after a position whose following token is known (`known`, (B, T)), the bias moves by `rate` times each
    predictor's share of that token's mixed probability minus the predictor's weight, the gradient of the token's
    log-probability under the mixture. log_probs (B, T, P) are the predictors' log-probabilities of that token."""
    bias = torch.zeros(log_weights.shape[0], log_weights.shape[2], dtype=torch.float64)
    moved = []
    for t in range(log_weights.shape[1]):
        weights = torch.log_softmax(log_weights[:, t].double() + bias, -1)
        moved.append(weights)
        share = torch.softmax(weights + log_probs[:, t].double(), -1)
        bias = bias + rate * (share - weights.exp()) * known[:, t, None]
    return torch.stack(moved, 1)


class OnlineMixture(nn.Module):
    """A Mixture that goes on learning while it reads a row, as PAQ's mixers do: a bias on the gate's logits starts at
    zero in each row and moves after every position (online_log_weights), so that the predictors that have been right
    in the row gain weight. Beside the GPT and the parts it mixes in a continuous cache of each sharpness
    (continuous_cache), which the gate does not weigh: each starts at weight `prior`, the gate's predictors sharing
    the rest. Each of `corpus_indexes` (corpus_index.CorpusIndex) is one more such predictor, starting at weight
    `corpus_index_prior`. It takes the token that follows each position from the input itself, so that positions that
    are read but not scored (a question before its answer) teach it too. Its interface is the GPT's."""

    def __init__(self, mixture, rate, sharpness=(), prior=0.0, floor=0.01, corpus_indexes=(), corpus_index_prior=0.1):
        super().__init__()
        self.mixture, self.rate, self.sharpness, self.prior, self.floor = mixture, rate, tuple(sharpness), prior, floor
        self.corpus_indexes, self.corpus_index_prior = tuple(corpus_indexes), corpus_index_prior

    def forward(self, idx, targets=None, reduction="mean", following=None):
        """As the GPT's; `following` (B, T) gives the token that follows each position instead of the input itself,
        -1 where it is not to be learned from or remembered (write.py's own tokens)."""
        mixture, whole = self.mixture, targets is None
        if following is None:
            following = torch.full_like(idx, -1)
            following[:, :-1] = idx[:, 1:]
        if not whole:
            targets = targets.view(idx.shape)
            following = torch.where(targets >= 0, targets, following)
        read = following.clamp(min=0)
        if whole:
            own, hidden = mixture.model(idx, hidden=True)
        else:
            losses, hidden = mixture.model(idx, read, reduction="none", hidden=True)
            own = -losses.view(idx.shape)
        outputs = part_outputs(mixture.parts, idx, None if whole else read)
        log_weights = mixture.gate(hidden, [feature for _, feature in outputs], mixture.names)
        vocab = mixture.model.config.vocab_size
        log_probs = [own] + [lp for lp, _ in outputs] + [
            continuous_cache(hidden, following, sharpness, vocab, self.floor, whole) for sharpness in self.sharpness]
        priors = [self.prior] * len(self.sharpness)
        for corpus_index in self.corpus_indexes:
            log_probs.append((corpus_index.log_probs(idx) if whole else corpus_index.target_log_probs(idx, read))[0])
            priors.append(self.corpus_index_prior)
        if priors:  # the predictors that the gate does not weigh, each at its prior weight
            beside = torch.tensor([math.log(prior) if prior > 0 else -math.inf for prior in priors])
            log_weights = torch.cat([log_weights + math.log(1 - sum(priors)), beside.expand(*idx.shape, -1)], -1)
        kept = [i for i, lp in enumerate(log_probs) if torch.isfinite(lp).all()]  # as mix leaves failed parts out
        if not kept:
            raise RuntimeError("every part failed")
        log_probs = [log_probs[i] for i in kept]
        log_weights = log_weights[..., kept]
        log_weights = log_weights - torch.logsumexp(log_weights, -1, keepdim=True)
        at = torch.stack([lp.gather(-1, read[..., None])[..., 0] if whole else lp for lp in log_probs], -1)
        mixed = mix(online_log_weights(log_weights, at, self.rate, following >= 0).float(), log_probs)
        if whole:
            return mixed
        losses = torch.where(targets >= 0, -mixed, torch.zeros_like(mixed)).reshape(-1)
        if reduction == "none":
            return losses
        return losses.sum() if reduction == "sum" else losses.sum() / (targets >= 0).sum()
