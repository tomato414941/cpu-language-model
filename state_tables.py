"""Tables read by the hidden state: a large memory that costs a few rows per token.

The n-gram tables give the model a row for the tokens just read. These give it a row for what it has made of the
whole text so far: the final hidden state is projected onto a few groups of directions, in each group the nearest
of some keys is found, and each pair of groups (a head) reads the row that its two keys name, of keys^2 rows. The
rows are added to the state that the head of the model predicts from. They start at zero, so a trained model given
tables predicts as before, and they learn from the loss with sparse gradients, as the n-gram tables do: an update
reads and writes only the rows that the batch's states named, whatever the tables' size.

The directions are fitted to the first states seen in training, some tens of thousands of them (their principal
components, scaled alike and turned at random), and the keys start at some of those states and then follow the states
that they are nearest to (a running k-means), so that each key is used as the states change with the model. Neither
learns from the loss: finding the nearest key has no gradient.
"""
import torch
from torch import nn


def fit(states, bits, seed=0):
    """The mean of `states` ((N, D)) and a projection ((D, bits)): the `bits` directions in which the states vary
    most, scaled so that they vary alike along each, and turned at random among themselves."""
    mean = states.mean(0, dtype=torch.float64)
    spread = torch.zeros(states.shape[1], states.shape[1], dtype=torch.float64)
    for some in states.split(1 << 16):   # a part of the states at a time, for the memory
        centered = some.double() - mean
        spread += centered.T @ centered
    variances, directions = torch.linalg.eigh(spread / len(states))
    most = torch.argsort(variances, descending=True)[:bits]
    scaled = directions[:, most] / variances[most].clamp(min=1e-12).sqrt()
    turn, _ = torch.linalg.qr(torch.randn(bits, bits, dtype=torch.float64,
                                          generator=torch.Generator().manual_seed(seed)))
    return mean.float(), (scaled @ turn).float()


class StateTables(nn.Module):
    """`heads` tables of keys^2 rows as wide as the states. A state's projection has 2 x heads groups of `dims`
    directions; head h reads the row named by the nearest keys of groups 2h and 2h + 1. `follow` is how far a key
    moves, at each training batch, toward the mean of the states nearest to it. The directions are fitted once
    training has shown `gather` states, and the tables add nothing until then."""

    def __init__(self, width, heads, keys, dims, follow=0.01, gather=1 << 15):
        super().__init__()
        if 2 * heads * dims > width:
            raise ValueError(f"{heads} state tables of two groups of {dims} directions need states of at least "
                             f"{2 * heads * dims} dimensions, not {width}")
        self.heads, self.keys, self.dims, self.follow = heads, keys, dims, follow
        self.gather, self.gathered = max(gather, keys, 2 * heads * dims), []
        self.register_buffer("mean", torch.zeros(width))
        self.register_buffer("directions", torch.zeros(width, 2 * heads * dims))
        self.register_buffer("centres", torch.zeros(2 * heads, keys, dims))   # the keys
        self.register_buffer("fitted", torch.zeros((), dtype=torch.bool))
        self.rows = nn.Embedding(heads * keys * keys, width, sparse=True)
        nn.init.zeros_(self.rows.weight)

    @torch.no_grad()
    def fit(self, states):
        """Fit the directions to these states ((N, D)), and start each group's keys at some of them."""
        mean, directions = fit(states, self.directions.shape[1])
        projected = ((states - mean) @ directions).view(len(states), 2 * self.heads, self.dims)
        generator = torch.Generator().manual_seed(0)
        for group in range(2 * self.heads):
            some = torch.randperm(len(states), generator=generator)[:self.keys]
            self.centres[group, :len(some)] = projected[some, group]
        self.mean.copy_(mean)
        self.directions.copy_(directions)
        self.fitted.fill_(True)

    @torch.no_grad()
    def named(self, states):
        """The row that each head reads for each state: (N, heads) from (N, D). In training, the keys then follow
        the states nearest to them."""
        projected = ((states - self.mean) @ self.directions).view(len(states), 2 * self.heads, self.dims)
        # the nearest key: the largest of q.k - |k|^2 / 2
        scores = torch.einsum("ngd,gkd->ngk", projected, self.centres) - 0.5 * self.centres.square().sum(-1)
        nearest = scores.argmax(-1)
        if self.training:
            keys = (nearest + torch.arange(2 * self.heads) * self.keys).reshape(-1)
            counts = torch.zeros(2 * self.heads * self.keys).index_add_(0, keys, torch.ones(len(keys)))
            sums = torch.zeros(2 * self.heads * self.keys, self.dims).index_add_(
                0, keys, projected.reshape(-1, self.dims))
            used = counts > 0
            centres = self.centres.view(-1, self.dims)
            centres[used] += self.follow * (sums[used] / counts[used, None] - centres[used])
        pairs = nearest.view(len(states), self.heads, 2)
        return pairs[..., 0] * self.keys + pairs[..., 1] + torch.arange(self.heads) * self.keys ** 2

    def forward(self, states):
        """What the tables add to the states, (B, T, D): nothing before the directions are fitted, which training
        does once it has shown enough states."""
        flat = states.reshape(-1, states.shape[-1])
        if not self.fitted:
            if not self.training:
                return torch.zeros_like(states)
            self.gathered.append(flat.detach().clone())
            if sum(len(some) for some in self.gathered) < self.gather:
                return torch.zeros_like(states)
            self.fit(torch.cat(self.gathered))
            self.gathered = []
        return self.rows(self.named(flat.detach())).sum(1).view(states.shape)
