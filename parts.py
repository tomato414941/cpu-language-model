"""Parts that predict the next token beside the GPT, and the gate that mixes their predictions.

The main model is a set of parts. Every part gives a distribution over the next token at each position. A small gate
reads the GPT's final hidden state and each part's own features, and sets per-token weights; the model's prediction
is the weighted sum of the parts' distributions. Each part learns by its own rule (the GPT from its own loss, a cache
by counting), and only the gate learns from the mixture, so that a part can be added, replaced or removed without
retraining the others. A part enters with a weight near zero, so adding it barely changes the predictions, and a part
that fails (an error, or a value that is not finite) is left out of the sum, the others' weights scaled to fill in.
"""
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


PARTS = {"cache": DocumentCache}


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

    def forward(self, hidden, features):
        logits = [torch.zeros(hidden.shape[:-1])]
        logits += [self.logits[name](torch.cat([hidden, feature], -1))[..., 0]
                   for name, feature in zip(self.names, features)]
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

    def __init__(self, core, parts, gate):
        super().__init__()
        self.core, self.parts, self.gate = core, parts, gate

    def forward(self, idx, targets=None, reduction="mean"):
        if targets is None:
            core, hidden = self.core(idx, hidden=True)
            outputs = part_outputs(self.parts, idx)
            return mix(self.gate(hidden, [f for _, f in outputs]), [core] + [lp for lp, _ in outputs])
        losses, hidden = self.core(idx, targets, reduction="none", hidden=True)
        outputs = part_outputs(self.parts, idx, targets)
        mixed = mix(self.gate(hidden, [f for _, f in outputs]),
                    [-losses.view(targets.shape)] + [lp for lp, _ in outputs])
        losses = -mixed.reshape(-1)
        if reduction == "none":
            return losses
        return losses.sum() if reduction == "sum" else losses.mean()
