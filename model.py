"""A small causal Transformer: rotary positions, tied input and output embeddings, and optionally another model's
log-probabilities added to its logits, so that it learns the residual of that model, or a large table looked up by
token pairs and added to every block's input."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def rotary(length, dim, base=10000.0):
    inverse = 1.0 / base ** (torch.arange(0, dim, 2).float() / dim)
    angles = torch.outer(torch.arange(length).float(), inverse)
    return angles.cos(), angles.sin()


def rotate(x, cos, sin):
    a, b = x.chunk(2, -1)
    return torch.cat((a * cos - b * sin, a * sin + b * cos), -1)


def pair_rows(tokens, previous, rows, vocab, eot):
    """Table rows for the (token before, token) pair at each position. `previous` holds the token before each row of
    `tokens`, or `vocab` where there is none. An end-of-text token ignores the token before it, so that every story
    starts from the same pair. The pairs are hashed into `rows` rows."""
    before = torch.cat([previous[:, None], tokens[:, :-1]], 1)
    before = torch.where(tokens == eot, vocab, before)
    x = before * (vocab + 1) + tokens  # under 2**32 for vocabularies under 65,536, so the products below fit in int64
    x = ((x >> 16) ^ x) * 0x45D9F3B & 0xFFFFFFFF
    x = ((x >> 16) ^ x) * 0x45D9F3B & 0xFFFFFFFF
    return ((x >> 16) ^ x) % rows


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv, self.out = nn.Linear(width, 3 * width, bias=False), nn.Linear(width, width, bias=False)
        self.up, self.down = nn.Linear(width, 4 * width, bias=False), nn.Linear(4 * width, width, bias=False)

    def forward(self, x, cos, sin):
        batch, length, width = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(batch, length, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        q, k = rotate(q, cos, sin), rotate(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(batch, length, width)
        x = x + self.out(y)
        return x + self.down(F.gelu(self.up(self.norm2(x))))


class Transformer(nn.Module):
    def __init__(self, vocab, width, depth, heads, length, prior=False, table_rows=0, eot=0):
        super().__init__()
        self.embed = nn.Embedding(vocab, width)
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(width)
        self.prior_weight = nn.Parameter(torch.ones(())) if prior else None
        # The table's gradients are sparse, so that an update touches only the rows a batch used. It starts at zero
        # and is added to each block's input with that block's weight.
        self.table = nn.Embedding(table_rows, width, sparse=True) if table_rows else None
        self.table_weight = nn.Parameter(torch.full((depth,), 0.1)) if table_rows else None
        self.eot = eot
        cos, sin = rotary(length, width // heads)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        for name, parameter in self.named_parameters():
            if name == "table.weight":
                nn.init.zeros_(parameter)
            elif parameter.dim() == 2:
                std = 0.02 / math.sqrt(2 * depth) if name.endswith(("out.weight", "down.weight")) else 0.02
                nn.init.normal_(parameter, std=std)

    def forward(self, tokens, prior=None, previous=None):
        """Next-token logits. `prior` (log-probabilities over the vocabulary, one row per position) is added with a
        learned weight. `previous` holds the token before each row, for the table's first pair (see pair_rows)."""
        length = tokens.shape[1]
        x = self.embed(tokens)
        extra = None
        if self.table is not None:
            vocab = self.embed.num_embeddings
            if previous is None:
                previous = torch.full((tokens.shape[0],), vocab)
            extra = self.table(pair_rows(tokens, previous, self.table.num_embeddings, vocab, self.eot))
        for i, block in enumerate(self.blocks):
            if extra is not None:
                x = x + self.table_weight[i] * extra
            x = block(x, self.cos[:length], self.sin[:length])
        logits = self.norm(x) @ self.embed.weight.T
        return logits if prior is None else logits + self.prior_weight * prior
