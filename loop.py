"""The model of cpu-language-model-autoresearch at commit b89f71a, for learn.py to train for as long as it trains
its other models: --model loop.

The code between the two banners below is the loop's train.py as it was at that commit, unchanged: the model (hashed
tables of token pairs in the input, normalized spellings and byte trigrams of each token's spelling, input-gated
recurrent memories and attention taking turns, MLPs mixing the previous position, saturating tanh maps before each
branch, a two-level output with a learned slope), its optimizer (Muon, Adam and sparse Adam) and the projection
that resolves conflicting gradients of the four sources of an update within each mixer and MLP. The constants it
reads are the loop's own at that commit. What learn.py and score.py call follows the second banner: the whole
distribution or the targets' losses with the final hidden states, the weights that are not tables, and the token
features made from this repository's tokenizer.
"""
import itertools
import math
import random
import re
import unicodedata
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim._functional import sparse_adam
from torch.optim.adamw import adamw

from gpt import SPARSE

# the loop's constants at that commit that its model and optimizer read
MIXER_PATTERN = "CACA"  # C: input-gated recurrent memory, A: attention
ROUTER_LR_SCALE = 2.0  # the output's router learns twice as fast as its tails
SHORT_WINDOW = 1024  # past tokens visible to attention
TRAIN_SEQ_LEN = 1024  # rows longer than this are attended in chunks of 128 queries
HEAD_DIM = 256  # one attention head for each 256 of the width
ATTENTION_DIM = 192  # the attention's width, whatever the model's

# ---------------------------------------------------------------------------
# The loop's code at b89f71a, unchanged
# ---------------------------------------------------------------------------


def token_key(piece):
    """Keep partial UTF-8 bytes distinct and group normalized, decodable spellings."""
    try:
        text = piece.decode('utf-8', errors='strict')
    except UnicodeDecodeError:
        return 'bytes', piece
    normalized = unicodedata.normalize('NFD', unicodedata.normalize('NFKC', text))
    normalized = ''.join(character for character in normalized
                         if unicodedata.category(character) != 'Mn').lower()
    normalized = re.sub(r'[ \t\r\n]+', ' ', normalized)
    if normalized != ' ':
        normalized = normalized.strip()
    return 'text', normalized or text

def memory_token_ids(pieces, special_ids=()):
    """Return the lowest original ID in each spelling group, followed by a distinct start sentinel."""
    pieces = tuple(pieces)
    special_ids = frozenset(special_ids)
    if not all(isinstance(piece, bytes) for piece in pieces):
        raise TypeError('Each token must provide its exact byte sequence.')
    if not all(isinstance(index, int) and 0 <= index < len(pieces) for index in special_ids):
        raise ValueError('A special token ID is outside the vocabulary.')
    representatives, mapping = {}, []
    for token_id, piece in enumerate(pieces):
        key = ('special', token_id) if token_id in special_ids else token_key(piece)
        mapping.append(representatives.setdefault(key, token_id))
    return mapping + [len(pieces)]


def configure_memory_ids(model, tokenizer):
    """Derive only auxiliary addresses from vocabulary bytes, inside measured training."""
    encoding = tokenizer.enc
    pieces = [encoding.decode_single_token_bytes(token) for token in range(tokenizer.get_vocab_size())]
    special = {encoding.encode_single_token(name) for name in encoding.special_tokens_set}
    mapping = memory_token_ids(pieces, special)
    model.memory_ids.copy_(torch.tensor(mapping, dtype=torch.long, device=model.memory_ids.device))
    return len(set(mapping[:-1]))


# ---------------------------------------------------------------------------
# GPT Model
# ---------------------------------------------------------------------------

def spelling_bags(pieces, special_ids=(), buckets=4096):
    """Map each token's exact bytes to a bag of boundary-aware byte trigrams."""
    import hashlib
    pieces = tuple(pieces)
    special_ids = frozenset(special_ids)
    if buckets <= 0 or not all(isinstance(piece, bytes) for piece in pieces):
        raise ValueError('Byte pieces and a positive bucket count are required.')
    if not all(isinstance(index, int) and 0 <= index < len(pieces) for index in special_ids):
        raise ValueError('A special token ID is outside the vocabulary.')
    indices, offsets = [], [0]
    for token, piece in enumerate(pieces):
        if token not in special_ids and piece:
            symbols = (256, *piece, 257)
            for start in range(len(piece)):
                gram = b''.join(symbol.to_bytes(2, 'little') for symbol in symbols[start:start + 3])
                digest = hashlib.blake2b(gram, digest_size=8, person=b'cpu-spelling').digest()
                indices.append(int.from_bytes(digest, 'little') % buckets)
        offsets.append(len(indices))
    return indices, offsets


def configure_spelling_ids(model, tokenizer):
    """Build static vocabulary features only inside the measured training budget."""
    encoding = tokenizer.enc
    pieces = [encoding.decode_single_token_bytes(token) for token in range(tokenizer.get_vocab_size())]
    special = {encoding.encode_single_token(name) for name in encoding.special_tokens_set}
    indices, offsets = spelling_bags(pieces, special, model.spelling_embed.num_embeddings)
    device = model.spelling_offsets.device
    model.spelling_indices = torch.tensor(indices, dtype=torch.long, device=device)
    model.spelling_offsets.copy_(torch.tensor(offsets, dtype=torch.long, device=device))
    return len(indices)


@dataclass
class GPTConfig:
    sequence_len: int = 2048
    vocab_size: int = 32768
    n_layer: int = 12
    n_head: int = 6
    n_kv_head: int = 6
    n_embd: int = 768
    attention_dim: int = 0  # zero retains the residual width
    window_pattern: str = "SSSL"


def norm(x):
    return F.rms_norm(x, (x.size(-1),))


def attention(q, k, v, window):
    """Causal attention over (B, T, H, D) tensors, each query seeing at most `window` earlier keys. The CPU has no
    flash-attention-3, so this uses PyTorch's attention; a window shorter than the sequence needs an explicit mask."""
    q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    T = q.size(2)
    gqa = k.size(1) != q.size(1)
    if window >= T:
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=gqa)
    elif T > TRAIN_SEQ_LEN:
        parts = []
        for start in range(0, T, 128):
            end = min(start + 128, T)
            left = max(0, start - window)
            queries = torch.arange(start, end, device=q.device)
            keys = torch.arange(left, end, device=q.device)
            mask = (keys[None, :] <= queries[:, None]) & (queries[:, None] - keys[None, :] <= window)
            parts.append(F.scaled_dot_product_attention(
                q[:, :, start:end], k[:, :, left:end], v[:, :, left:end],
                attn_mask=mask, enable_gqa=gqa,
            ))
        y = torch.cat(parts, dim=2)
    else:
        i = torch.arange(T, device=q.device)
        mask = (i[None, :] <= i[:, None]) & (i[:, None] - i[None, :] <= window)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=gqa)
    return y.transpose(1, 2)


def has_ve(layer_idx, n_layer):
    """Returns True if layer should have Value Embedding (alternating, last always included)."""
    return layer_idx % 2 == (n_layer - 1) % 2


def apply_rotary_emb(x, cos, sin):
    assert x.ndim == 4
    d = x.shape[3] // 2
    x1, x2 = x[..., :d], x[..., d:]
    y1 = x1 * cos + x2 * sin
    y2 = x1 * (-sin) + x2 * cos
    return torch.cat([y1, y2], 3)


def causal_projection_filter(x, weights):
    """Mix each projected channel with its two preceding positions."""
    mixed = x * weights[0]
    for lag in (1, 2):
        shifted = F.pad(x, (0, 0, lag, 0))[:, :x.size(1)]
        mixed = mixed + shifted * weights[lag]
    return mixed


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.n_embd = config.n_embd
        attention_dim = config.attention_dim or self.n_embd
        self.head_dim = attention_dim // self.n_head
        assert attention_dim % self.n_head == 0
        assert self.n_kv_head <= self.n_head and self.n_head % self.n_kv_head == 0
        self.c_q = nn.Linear(self.n_embd, self.n_head * self.head_dim, bias=False)
        self.c_k = nn.Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_v = nn.Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_proj = nn.Linear(self.n_head * self.head_dim, self.n_embd, bias=False)
        self.qkv_temporal = nn.Parameter(torch.empty(
            3, (self.n_head + 2 * self.n_kv_head) * self.head_dim))

    def forward(self, x, ve, cos_sin, window_size):
        B, T, C = x.size()
        q, k, v = self.c_q(x), self.c_k(x), self.c_v(x)
        filters = self.qkv_temporal.split((q.size(-1), k.size(-1), v.size(-1)), dim=-1)
        q = causal_projection_filter(q, filters[0]).view(B, T, self.n_head, self.head_dim)
        k = causal_projection_filter(k, filters[1]).view(B, T, self.n_kv_head, self.head_dim)
        v = causal_projection_filter(v, filters[2]).view(B, T, self.n_kv_head, self.head_dim)

        # Value residual (ResFormer): add value embeddings
        if ve is not None:
            ve = ve.view(B, T, self.n_kv_head, self.head_dim)
            v = v + ve

        cos, sin = cos_sin
        q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
        q, k = norm(q), norm(k)

        y = norm(attention(q, k, v, window_size[0]))
        y = y.contiguous().view(B, T, -1)
        y = self.c_proj(y)
        return y


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        hidden = config.n_embd // 2
        self.time_mix = nn.Parameter(torch.zeros(config.n_embd))
        self.c_fc = nn.Linear(config.n_embd, 2 * hidden, bias=False)
        self.c_proj = nn.Linear(hidden, config.n_embd, bias=False)

    def forward(self, x):
        previous = F.pad(x[:, :-1], (0, 0, 1, 0))
        mixed = torch.lerp(x, previous, self.time_mix)
        gate, value = self.c_fc(mixed).chunk(2, dim=-1)
        hidden = F.silu(gate) * value
        return self.c_proj(norm(hidden))


def signed_affine_prefix(a, b):
    """Scan the penultimate time dimension, keeping channels contiguous."""
    length = b.size(-2)
    if length <= 1:
        return b
    paired = 2 * (length // 2)
    even_a, odd_a = a[..., :paired:2, :], a[..., 1:paired:2, :]
    even_b, odd_b = b[..., :paired:2, :], b[..., 1:paired:2, :]
    odd = signed_affine_prefix(odd_a * even_a, odd_b + odd_a * even_b)
    previous = F.pad(odd, (0, 0, 1, 0))[..., :(length + 1) // 2, :]
    result = torch.empty_like(b)
    result[..., ::2, :] = b[..., ::2, :] + a[..., ::2, :] * previous
    result[..., 1::2, :] = odd
    return result

class SignedSingleState(torch.autograd.Function):
    """Use one signed recurrent state per channel with an explicit reverse scan."""

    @staticmethod
    def forward(ctx, values, decay):
        if values.shape != decay.shape or values.dim() < 2:
            raise ValueError("Values and decay need matching time-by-channel dimensions")
        states = signed_affine_prefix(decay, (1 - decay) * values)
        ctx.save_for_backward(values, decay, states)
        return states

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output):
        values, decay, states = ctx.saved_tensors
        if values.size(-2) == 0:
            return torch.zeros_like(values), torch.zeros_like(decay)
        next_decay = F.pad(decay[..., 1:, :], (0, 0, 0, 1))
        adjoint = signed_affine_prefix(next_decay.flip(-2), grad_output.flip(-2)).flip(-2)
        previous = F.pad(states[..., :-1, :], (0, 0, 1, 0))
        grad_values = (1 - decay) * adjoint
        grad_decay = (previous - values) * adjoint
        return grad_values, grad_decay

class CausalInputGatedMemory(nn.Module):
    """Spend a low-rank forget gate on more independently recurrent channels."""

    def __init__(self, config, layer_idx):
        super().__init__()
        width = config.n_embd
        self.parent_hidden = width // 2
        hidden = 5 * width // 64 * 8
        rank = width // 8
        if width % 16 or self.parent_hidden % 8 or hidden <= self.parent_hidden or (rank < 1):
            raise ValueError('Gate/state allocation needs a width of at least64 divisible by16')
        self.layer_idx = layer_idx
        self.c_q = nn.Sequential(nn.Linear(width, rank, bias=False), nn.Linear(rank, hidden, bias=False))
        self.c_v = nn.Linear(width, hidden, bias=False)
        self.c_proj = nn.Linear(hidden, width, bias=False)
        self.forget_bias = nn.Parameter(torch.empty(hidden))

    @torch.no_grad()
    def init_gate_and_values(self, parent_scale):
        width = self.c_v.in_features
        hidden = self.c_v.out_features
        rank = self.c_q[0].out_features
        old_per_band, new_per_band = (self.parent_hidden // 8, hidden // 8)
        parent_gate = self.c_v.weight.new_empty((self.parent_hidden, width))
        torch.nn.init.uniform_(parent_gate, -parent_scale, parent_scale)
        self.c_q[0].weight.copy_(parent_gate[:rank])
        parent_values = self.c_v.weight.new_empty((self.parent_hidden, width))
        torch.nn.init.uniform_(parent_values, -parent_scale, parent_scale)
        values_by_band = self.c_v.weight.view(8, new_per_band, width)
        values_by_band[:, :old_per_band].copy_(parent_values.view(8, old_per_band, width))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(72019 + self.layer_idx)
            gate_scale = (3 / rank) ** 0.5
            torch.nn.init.uniform_(self.c_q[1].weight, -gate_scale, gate_scale)
            torch.nn.init.uniform_(values_by_band[:, old_per_band:], -parent_scale, parent_scale)
        initial_bias = torch.tensor([-12.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0], device=self.forget_bias.device, dtype=self.forget_bias.dtype)
        self.forget_bias.copy_(initial_bias.repeat_interleave(new_per_band))

    def forward(self, x, ve, _cos_sin=None, _window_size=None):
        decay = 0.9999 * torch.sigmoid(self.c_q(x) + self.forget_bias)
        values = self.c_v(x)
        if ve is not None:
            values = values + ve
        states = SignedSingleState.apply(values, decay)
        return self.c_proj(states)


class DynamicTanh(nn.Module):
    """A learned pointwise scale, saturation and affine map for branch inputs."""
    def __init__(self, width):
        super().__init__()
        self.alpha = nn.Parameter(torch.empty(1))
        self.weight = nn.Parameter(torch.empty(width))
        self.bias = nn.Parameter(torch.empty(width))

    @torch.no_grad()
    def reset_parameters(self):
        self.alpha.fill_(1.0)
        self.weight.fill_(1.0)
        self.bias.zero_()

    def forward(self, x):
        return torch.tanh(self.alpha * x) * self.weight + self.bias


class Block(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.attn = (CausalSelfAttention(config) if MIXER_PATTERN[layer_idx % len(MIXER_PATTERN)] == "A"
                     else CausalInputGatedMemory(config, layer_idx))
        self.mlp = MLP(config)
        self.mixer_norm = DynamicTanh(config.n_embd)
        self.mlp_norm = DynamicTanh(config.n_embd)

    def forward(self, x, ve, cos_sin, window_size):
        x = x + self.attn(self.mixer_norm(x), ve, cos_sin, window_size)
        x = x + self.mlp(self.mlp_norm(x))
        return x


class MonotonicLogits(nn.Module):
    """Learn a positive slope for negative tail logits, initially the identity."""
    def __init__(self):
        super().__init__()
        self.log_slope = nn.Parameter(torch.empty(1))

    def forward(self, logits):
        return F.prelu(logits, self.log_slope.exp())


class HierarchicalHead(nn.Module):
    """A normalized two-level vocabulary distribution with selective target loss."""
    def __init__(self, width, vocab_size, group_size=512):
        super().__init__()
        assert vocab_size % group_size == 0
        self.vocab_size = vocab_size
        self.group_size = group_size
        self.groups = vocab_size // group_size
        self.router = nn.Linear(width, self.groups, bias=False)
        self.tails = nn.ModuleList([
            nn.Linear(width, group_size, bias=False) for _ in range(self.groups)
        ])
        self.tail_curve = MonotonicLogits()

    def active_weight_count(self):
        return self.router.weight.numel() + self.tails[0].weight.numel()

    def forward(self, hidden, targets=None, reduction='mean'):
        flat = hidden.reshape(-1, hidden.size(-1))
        router = self.router(flat)
        if targets is None:
            root_logp = F.log_softmax(router, dim=-1)
            logp = torch.cat([
                root_logp[:, group:group + 1] + F.log_softmax(self.tail_curve(tail(flat)), dim=-1)
                for group, tail in enumerate(self.tails)
            ], dim=-1)
            return logp.reshape(*hidden.shape[:-1], self.vocab_size)

        target = targets.reshape(-1)
        if torch.any((target < -1) | (target >= self.vocab_size)):
            raise ValueError('Target outside the vocabulary')
        groups = torch.div(target, self.group_size, rounding_mode='floor')
        losses = F.cross_entropy(router, groups, ignore_index=-1, reduction='none')
        for group, tail in enumerate(self.tails):
            rows = (groups == group).nonzero(as_tuple=True)[0]
            if rows.numel():
                logits = self.tail_curve(tail(flat.index_select(0, rows)))
                local_targets = target.index_select(0, rows) % self.group_size
                local_loss = F.cross_entropy(logits, local_targets, reduction='none')
                losses = losses.index_add(0, rows, local_loss)
        if reduction == 'none':
            return losses
        if reduction == 'sum':
            return losses.sum()
        if reduction == 'mean':
            return losses.sum() / (target != -1).sum()
        raise ValueError('Unsupported reduction')


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.window_sizes = self._compute_window_sizes(config)
        self.transformer = nn.ModuleDict({
            "wte": nn.Embedding(config.vocab_size, config.n_embd),
            "h": nn.ModuleList([Block(config, i) for i in range(config.n_layer)]),
        })
        self.lm_head = HierarchicalHead(config.n_embd, config.vocab_size)
        self.resid_lambdas = nn.Parameter(torch.ones(config.n_layer))
        self.x0_lambdas = nn.Parameter(torch.zeros(config.n_layer))
        # Value embeddings
        head_dim = (config.attention_dim or config.n_embd) // config.n_head
        self.value_embeds = nn.ModuleDict({
            str(i): nn.Embedding(config.vocab_size, self.transformer.h[i].attn.c_v.out_features)
            for i in range(config.n_layer) if has_ve(i, config.n_layer)
        })
        self.bigram_buckets = (262336, 263104, 264128, 264512)
        assert config.n_embd % len(self.bigram_buckets) == 0
        self.bigram_embed = nn.Embedding(sum(self.bigram_buckets), config.n_embd // len(self.bigram_buckets), sparse=True)
        self.register_buffer("memory_ids", torch.empty(config.vocab_size + 1, dtype=torch.long))
        with torch.random.fork_rng(devices=[]):
            self.spelling_embed = nn.EmbeddingBag(4096, config.n_embd, mode="mean", include_last_offset=True)
        self.register_buffer("spelling_indices", torch.empty(0, dtype=torch.long))
        self.register_buffer("spelling_offsets", torch.empty(config.vocab_size + 1, dtype=torch.long))
        # Rotary embeddings
        self.rotary_seq_len = config.sequence_len * 10
        cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len, head_dim)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    @torch.no_grad()
    def init_weights(self):
        # Embedding and unembedding
        torch.nn.init.normal_(self.transformer.wte.weight, mean=0.0, std=1.0)
        self.bigram_embed.weight.zero_()
        self.spelling_embed.weight.zero_()
        self.spelling_offsets.zero_()
        self.memory_ids.copy_(torch.arange(self.config.vocab_size + 1, device=self.memory_ids.device))
        for parameter in itertools.chain(self.lm_head.router.parameters(), self.lm_head.tails.parameters()):
            torch.nn.init.normal_(parameter, mean=0.0, std=0.001)
        self.lm_head.tail_curve.log_slope.zero_()
        # Transformer blocks
        n_embd = self.config.n_embd
        s = 3**0.5 * n_embd**-0.5
        for block in self.transformer.h:
            if isinstance(block.attn, CausalSelfAttention):
                torch.nn.init.uniform_(block.attn.c_q.weight, -s, s)
                torch.nn.init.uniform_(block.attn.c_k.weight, -s, s)
                block.attn.qkv_temporal.zero_()
                block.attn.qkv_temporal[0].fill_(1.0)
                torch.nn.init.uniform_(block.attn.c_v.weight, -s, s)
            else:
                block.attn.init_gate_and_values(s)
            torch.nn.init.zeros_(block.attn.c_proj.weight)
            torch.nn.init.uniform_(block.mlp.c_fc.weight, -s, s)
            torch.nn.init.zeros_(block.mlp.c_proj.weight)
            block.mlp.time_mix.zero_()
            block.mixer_norm.reset_parameters()
            block.mlp_norm.reset_parameters()
        # Per-layer scalars
        self.resid_lambdas.fill_(1.0)
        self.x0_lambdas.fill_(0.1)
        # Value embeddings
        for ve in self.value_embeds.values():
            torch.nn.init.uniform_(ve.weight, -s, s)
        # Rotary embeddings
        head_dim = (self.config.attention_dim or self.config.n_embd) // self.config.n_head
        cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len, head_dim)
        self.cos, self.sin = cos, sin

    def _precompute_rotary_embeddings(self, seq_len, head_dim, base=10000, device=None):
        if device is None:
            device = self.transformer.wte.weight.device
        channel_range = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)
        inv_freq = 1.0 / (base ** (channel_range / head_dim))
        t = torch.arange(seq_len, dtype=torch.float32, device=device)
        freqs = torch.outer(t, inv_freq)
        cos, sin = freqs.cos(), freqs.sin()
        cos, sin = cos[None, :, None, :], sin[None, :, None, :]
        return cos, sin

    def _compute_window_sizes(self, config):
        pattern = config.window_pattern.upper()
        assert all(c in "SL" for c in pattern)
        long_window = config.sequence_len
        short_window = min(long_window, SHORT_WINDOW)
        char_to_window = {"L": (long_window, 0), "S": (short_window, 0)}
        window_sizes = []
        for layer_idx in range(config.n_layer):
            char = pattern[layer_idx % len(pattern)]
            window_sizes.append(char_to_window[char])
        return window_sizes

    def branch_norm_parameters(self):
        return itertools.chain.from_iterable(
            module.parameters() for block in self.transformer.h
            for module in (block.mixer_norm, block.mlp_norm))

    def estimate_flops(self, sequence_len=None):
        """Estimated FLOPs per token (forward + backward)."""
        nparams = sum(p.numel() for p in self.parameters())
        value_embeds_numel = sum(ve.weight.numel() for ve in self.value_embeds.values())
        nparams_exclude = (self.transformer.wte.weight.numel() + self.bigram_embed.weight.numel() + value_embeds_numel +
                          self.spelling_embed.weight.numel() +
                          self.resid_lambdas.numel() + self.x0_lambdas.numel())
        nparams_exclude += sum(block.mlp.time_mix.numel() for block in self.transformer.h)
        nparams_exclude += sum(p.numel() for p in self.branch_norm_parameters())
        nparams_exclude += sum(p.numel() for p in self.lm_head.parameters()) - self.lm_head.active_weight_count()
        h = self.config.n_head
        q = (self.config.attention_dim or self.config.n_embd) // self.config.n_head
        t = self.config.sequence_len if sequence_len is None else sequence_len
        attn_flops = 0
        for block, window_size in zip(self.transformer.h, self.window_sizes):
            if isinstance(block.attn, CausalSelfAttention):
                window = window_size[0]
                effective_seq = t if window < 0 else min(window, t)
                attn_flops += 12 * h * q * effective_seq
        return 6 * (nparams - nparams_exclude) + attn_flops

    def num_scaling_params(self):
        wte = sum(p.numel() for p in self.transformer.wte.parameters())
        value_embeds = sum(p.numel() for p in self.value_embeds.parameters())
        lm_head = sum(p.numel() for p in self.lm_head.parameters())
        time_mixes = sum(block.mlp.time_mix.numel() for block in self.transformer.h)
        branch_norms = sum(p.numel() for p in self.branch_norm_parameters())
        transformer_matrices = sum(p.numel() for p in self.transformer.h.parameters()) - time_mixes - branch_norms
        scalars = self.resid_lambdas.numel() + self.x0_lambdas.numel() + time_mixes + branch_norms
        bigram_embeds = self.bigram_embed.weight.numel()
        spelling_embeds = self.spelling_embed.weight.numel()
        total = wte + bigram_embeds + spelling_embeds + value_embeds + lm_head + transformer_matrices + scalars
        return {
            'wte': wte, 'bigram_embeds': bigram_embeds, 'value_embeds': value_embeds, 'lm_head': lm_head,
            'spelling_embeds': spelling_embeds,
            'transformer_matrices': transformer_matrices, 'scalars': scalars, 'total': total,
        }

    def setup_optimizer(self, unembedding_lr=0.004, embedding_lr=0.2, matrix_lr=0.02,
                        weight_decay=0.0, adam_betas=(0.8, 0.95), scalar_lr=0.5):
        model_dim = self.config.n_embd
        branch_norm_params = list(self.branch_norm_parameters())
        branch_norm_ids = {id(p) for p in branch_norm_params}
        matrix_params = [p for name, p in self.transformer.h.named_parameters()
                         if not name.endswith(("forget_bias", "qkv_temporal", "time_mix"))
                         and id(p) not in branch_norm_ids]
        value_embeds_params = list(self.value_embeds.parameters())
        embedding_params = list(self.transformer.wte.parameters()) + list(self.spelling_embed.parameters())
        bigram_params = list(self.bigram_embed.parameters())
        lm_head_params = list(self.lm_head.parameters())
        resid_params = [self.resid_lambdas] + [block.attn.forget_bias for block in self.transformer.h
                                               if isinstance(block.attn, CausalInputGatedMemory)]
        # Channel filters use the existing small-weight Adam group.
        resid_params += [block.attn.qkv_temporal for block in self.transformer.h
                         if isinstance(block.attn, CausalSelfAttention)]
        resid_params += [block.mlp.time_mix for block in self.transformer.h]
        resid_params += branch_norm_params
        x0_params = [self.x0_lambdas]
        assert len(list(self.parameters())) == (len(matrix_params) + len(embedding_params) + len(bigram_params) +
            len(lm_head_params) + len(value_embeds_params) + len(resid_params) + len(x0_params))
        # Scale LR ∝ 1/√dmodel (tuned at 768 dim)
        dmodel_lr_scale = (model_dim / 768) ** -0.5
        print(f"Scaling AdamW LRs by 1/sqrt({model_dim}/768) = {dmodel_lr_scale:.6f}")
        param_groups = [
            dict(kind='adamw', params=list(self.lm_head.router.parameters()), lr=unembedding_lr * dmodel_lr_scale * ROUTER_LR_SCALE, betas=adam_betas, eps=1e-10, weight_decay=0.0),
            dict(kind='adamw', params=list(self.lm_head.tails.parameters()), lr=unembedding_lr * dmodel_lr_scale, betas=adam_betas, eps=1e-10, weight_decay=0.0),
            dict(kind='adamw', params=list(self.lm_head.tail_curve.parameters()), lr=scalar_lr * 0.01, betas=adam_betas, eps=1e-10, weight_decay=0.0),
            dict(kind='adamw', params=embedding_params, lr=embedding_lr * dmodel_lr_scale, betas=adam_betas, eps=1e-10, weight_decay=0.0),
            dict(kind='sparse_adam', params=bigram_params, lr=embedding_lr * dmodel_lr_scale, betas=adam_betas, eps=1e-10, weight_decay=0.0),
            dict(kind='adamw', params=value_embeds_params, lr=embedding_lr * dmodel_lr_scale, betas=adam_betas, eps=1e-10, weight_decay=0.0),
            dict(kind='adamw', params=resid_params, lr=scalar_lr * 0.01, betas=adam_betas, eps=1e-10, weight_decay=0.0),
            dict(kind='adamw', params=x0_params, lr=scalar_lr, betas=(0.96, 0.95), eps=1e-10, weight_decay=0.0),
        ]
        for shape in sorted({p.shape for p in matrix_params}):
            group_params = [p for p in matrix_params if p.shape == shape]
            param_groups.append(dict(
                kind='muon', params=group_params, lr=matrix_lr,
                momentum=0.95, ns_steps=5, beta2=0.95, weight_decay=weight_decay,
            ))
        optimizer = MuonAdamW(param_groups)
        for group in optimizer.param_groups:
            group["initial_lr"] = group["lr"]
        return optimizer

    def bigram_features(self, idx):
        idx = self.memory_ids[idx]
        previous = F.pad(idx, (1, 0), value=self.config.vocab_size)[:, :-1]
        hashed = previous * 1_000_003 + idx * 1_000_033
        indices, offset = [], 0
        for buckets in self.bigram_buckets:
            indices.append(hashed.remainder(buckets) + offset)
            offset += buckets
        return self.bigram_embed(torch.stack(indices, dim=-1)).flatten(-2)

    def spelling_features(self, idx):
        """Average shared byte-trigram vectors, then retain the original token positions."""
        vocabulary = self.spelling_embed(self.spelling_indices, self.spelling_offsets)
        return F.embedding(idx, vocabulary)

    def forward(self, idx, targets=None, reduction='mean'):
        B, T = idx.size()
        assert T <= self.cos.size(1)
        cos_sin = self.cos[:, :T], self.sin[:, :T]

        x = self.transformer.wte(idx) + self.bigram_features(idx)
        if self.spelling_indices.numel():
            x = x + self.spelling_features(idx)
        x = norm(x)
        x0 = x
        for i, block in enumerate(self.transformer.h):
            x = self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0
            ve = self.value_embeds[str(i)](idx) if str(i) in self.value_embeds else None
            x = block(x, ve, cos_sin, self.window_sizes[i])
        x = norm(x)

        return self.lm_head(x, targets, reduction)

# ---------------------------------------------------------------------------
# Optimizer (MuonAdamW, single GPU only)
# ---------------------------------------------------------------------------

polar_express_coeffs = [
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
]


def muon_step_fused(stacked_grads, stacked_params, momentum_buffer, second_momentum_buffer,
                    momentum_t, lr_t, wd_t, beta2_t, ns_steps, red_dim):
    # Nesterov momentum
    momentum = momentum_t.to(stacked_grads.dtype)
    momentum_buffer.lerp_(stacked_grads, 1 - momentum)
    g = stacked_grads.lerp_(momentum_buffer, momentum)
    # Polar express orthogonalization
    row_norm = g.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    target_norm = g.norm(dim=(-2, -1), keepdim=True) / (g.size(-2) ** 0.5)
    X = g * (target_norm / row_norm)
    X = X / (X.norm(dim=(-2, -1), keepdim=True) * 1.02 + 1e-6)
    if g.size(-2) > g.size(-1):
        for a, b, c in polar_express_coeffs[:ns_steps]:
            A = X.mT @ X
            B = b * A + c * (A @ A)
            X = a * X + X @ B
    else:
        for a, b, c in polar_express_coeffs[:ns_steps]:
            A = X @ X.mT
            B = b * A + c * (A @ A)
            X = a * X + B @ X
    g = X
    # NorMuon variance reduction
    beta2 = beta2_t.to(g.dtype)
    v_mean = g.float().square().mean(dim=red_dim, keepdim=True)
    red_dim_size = g.size(red_dim)
    v_norm_sq = v_mean.sum(dim=(-2, -1), keepdim=True) * red_dim_size
    v_norm = v_norm_sq.sqrt()
    second_momentum_buffer.lerp_(v_mean.to(dtype=second_momentum_buffer.dtype), 1 - beta2)
    step_size = second_momentum_buffer.clamp_min(1e-10).rsqrt()
    scaled_sq_sum = (v_mean * red_dim_size) * step_size.float().square()
    v_norm_new = scaled_sq_sum.sum(dim=(-2, -1), keepdim=True).sqrt()
    final_scale = step_size * (v_norm / v_norm_new.clamp_min(1e-10))
    g = g * final_scale.to(g.dtype)
    # Cautious weight decay + parameter update
    lr = lr_t.to(g.dtype)
    wd = wd_t.to(g.dtype)
    mask = (g * stacked_params) >= 0
    stacked_params.sub_(lr * g + lr * wd * stacked_params * mask)


class MuonAdamW(torch.optim.Optimizer):
    """Combine Muon with dense AdamW and masked Adam for sparse lookup gradients."""

    def __init__(self, param_groups):
        super().__init__(param_groups, defaults={})
        # 0-D CPU tensors to avoid torch.compile recompilation when values change
        self._muon_momentum_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._muon_lr_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._muon_wd_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._muon_beta2_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")

    def _step_adamw(self, group):
        params, grads, exp_avgs, exp_avg_sqs, steps = [], [], [], [], []
        for p in group['params']:
            if p.grad is None:
                continue
            state = self.state[p]
            if not state:
                state['step'] = torch.zeros((), dtype=torch.float32, device=p.device)
                state['exp_avg'] = torch.zeros_like(p)
                state['exp_avg_sq'] = torch.zeros_like(p)
            params.append(p)
            grads.append(p.grad)
            exp_avgs.append(state['exp_avg'])
            exp_avg_sqs.append(state['exp_avg_sq'])
            steps.append(state['step'])
        adamw(params, grads, exp_avgs, exp_avg_sqs, [], steps,
              fused=True, amsgrad=False, beta1=group['betas'][0], beta2=group['betas'][1],
              lr=group['lr'], weight_decay=group['weight_decay'],
              eps=group['eps'], maximize=False)

    def _step_sparse_adam(self, group):
        for parameter in group['params']:
            gradient = parameter.grad
            if gradient is None:
                continue
            if not gradient.is_sparse:
                raise RuntimeError("The sparse Adam group requires sparse gradients")
            state = self.state[parameter]
            if not state:
                state['step'] = 0
                state['exp_avg'] = torch.zeros_like(parameter)
                state['exp_avg_sq'] = torch.zeros_like(parameter)
            state['step'] += 1
            sparse_adam([parameter], [gradient], [state['exp_avg']], [state['exp_avg_sq']],
                        [state['step']], beta1=group['betas'][0], beta2=group['betas'][1],
                        lr=group['lr'], eps=group['eps'], maximize=False)

    def _step_muon(self, group):
        params = group['params']
        if not params:
            return
        p = params[0]
        state = self.state[p]
        num_params = len(params)
        shape, device, dtype = p.shape, p.device, p.dtype
        if "momentum_buffer" not in state:
            state["momentum_buffer"] = torch.zeros(num_params, *shape, dtype=dtype, device=device)
        if "second_momentum_buffer" not in state:
            state_shape = (num_params, shape[-2], 1) if shape[-2] >= shape[-1] else (num_params, 1, shape[-1])
            state["second_momentum_buffer"] = torch.zeros(state_shape, dtype=dtype, device=device)
        red_dim = -1 if shape[-2] >= shape[-1] else -2
        stacked_grads = torch.stack([p.grad for p in params])
        stacked_params = torch.stack(params)
        self._muon_momentum_t.fill_(group["momentum"])
        self._muon_beta2_t.fill_(group["beta2"] if group["beta2"] is not None else 0.0)
        self._muon_lr_t.fill_(group["lr"] * max(1.0, shape[-2] / shape[-1])**0.5)
        self._muon_wd_t.fill_(group["weight_decay"])
        muon_step_fused(stacked_grads, stacked_params,
                        state["momentum_buffer"], state["second_momentum_buffer"],
                        self._muon_momentum_t, self._muon_lr_t, self._muon_wd_t,
                        self._muon_beta2_t, group["ns_steps"], red_dim)
        torch._foreach_copy_(params, list(stacked_params.unbind(0)))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            if group['kind'] == 'adamw':
                self._step_adamw(group)
            elif group['kind'] == 'sparse_adam':
                self._step_sparse_adam(group)
            elif group['kind'] == 'muon':
                self._step_muon(group)

def pcgrad_weights(gram, orders):
    """Express the sum of sequential projections in the original gradient basis."""
    count = len(gram)
    total = [0.0] * count
    for i, order in enumerate(orders):
        weights = [float(k == i) for k in range(count)]
        for j in order:
            norm2 = gram[j][j]
            inner = math.fsum(weights[k] * gram[k][j] for k in range(count))
            if norm2 > 0 and inner < 0:
                weights[j] -= inner / norm2
        for k in range(count):
            total[k] += weights[k]
    return total


class ModuleGradientProjection:
    """Resolve microbatch conflicts separately in each mixer's and MLP's Muon weights."""

    def __init__(self, model, optimizer, microbatches):
        selected = {id(p) for group in optimizer.param_groups if group['kind'] == 'muon'
                    for p in group['params']}
        self.params, self.module_ranges = [], []
        offset = 0
        for layer in range(model.config.n_layer):
            for part in ('attn', 'mlp'):
                prefix = f'transformer.h.{layer}.{part}.'
                params = [p for name, p in model.named_parameters()
                          if name.startswith(prefix) and id(p) in selected]
                if not params:
                    raise RuntimeError('Each core module needs projected weights')
                end = offset + sum(p.numel() for p in params)
                self.module_ranges.append((prefix[:-1], offset, end))
                self.params.extend(params)
                offset = end
        if {id(p) for p in self.params} != selected or len(self.params) != len(selected):
            raise RuntimeError('Projected modules must partition the Muon parameters')
        assert microbatches > 0 and all(p.device.type == 'cpu' and p.dtype == torch.float32
                                       for p in self.params)
        self.microbatches = microbatches
        self.numel = offset
        self.gradients = torch.empty(microbatches, offset)
        self.combined = torch.empty(offset)
        self.rng = random.Random(42)
        self.captured = self.updates = self.conflicting_pairs = self.pairs = 0

    @torch.no_grad()
    def capture(self, micro_step):
        if micro_step != self.captured or not 0 <= micro_step < self.microbatches:
            raise RuntimeError('Capture core gradients in microbatch order')
        values = [p.grad for p in self.params]
        if any(g is None or g.is_sparse for g in values):
            raise RuntimeError('Each projected parameter needs a dense gradient')
        torch.cat([g.reshape(-1) for g in values], out=self.gradients[micro_step])
        for p in self.params:
            p.grad = None
        self.captured += 1

    @torch.no_grad()
    def finish(self):
        if self.captured != self.microbatches:
            raise RuntimeError('Capture all microbatches before projection')
        orders = []
        for i in range(self.microbatches):
            order = [j for j in range(self.microbatches) if j != i]
            self.rng.shuffle(order)
            orders.append(order)
        for _, start, end in self.module_ranges:
            values = self.gradients[:, start:end]
            values64 = values.double()
            gram = (values64 @ values64.T).tolist()
            del values64
            self.conflicting_pairs += sum(gram[i][j] < 0 for i in range(self.microbatches)
                                          for j in range(i))
            self.pairs += self.microbatches * (self.microbatches - 1) // 2
            weights = pcgrad_weights(gram, orders)
            combined = self.combined[start:end]
            if weights == [1.0] * self.microbatches:
                combined.copy_(values[0])
                for row in values[1:]:
                    combined.add_(row)
            else:
                torch.mv(values.T, values.new_tensor(weights), out=combined)
        offset = 0
        for p in self.params:
            end = offset + p.numel()
            p.grad = self.combined[offset:end].view_as(p)
            offset = end
        self.captured = 0
        self.updates += 1


# ---------------------------------------------------------------------------
# What learn.py and score.py call
# ---------------------------------------------------------------------------

def loop_config(vocab_size, width, layers, sequence_len):
    """The loop's configuration at a width and depth: a head for each 256 of the width (at least one), attention 192
    wide, every attention layer seeing SHORT_WINDOW tokens back."""
    heads = max(1, width // HEAD_DIM)
    return GPTConfig(sequence_len=sequence_len, vocab_size=vocab_size, n_layer=layers, n_head=heads,
                     n_kv_head=heads, n_embd=width, window_pattern="S", attention_dim=ATTENTION_DIM)


def vocabulary_pieces(tokenizer):
    """Each token's exact bytes, and the special tokens' ids, of this repository's tokenizer (tokenizer.py)."""
    encoding = tokenizer.encoding
    pieces = [encoding.decode_single_token_bytes(token) for token in range(tokenizer.vocab)]
    return pieces, {encoding.encode_single_token(name) for name in encoding.special_tokens_set}


class LoopGPT(GPT):
    """The loop's model as gpt.GPT is used: forward gives the whole distribution's log-probabilities or the
    targets' losses, with the final normalized hidden states when asked; the token features that the loop makes from
    its tokenizer are made from this repository's (configure), before any weights are loaded, since they are saved
    with them."""

    def configure(self, tokenizer):
        """Make the spelling groups that the token-pair tables read and each token's byte-trigram bag from the
        tokenizer's vocabulary, as the loop does from its own."""
        pieces, special = vocabulary_pieces(tokenizer)
        self.memory_ids.copy_(torch.tensor(memory_token_ids(pieces, special), dtype=torch.long))
        indices, offsets = spelling_bags(pieces, special, self.spelling_embed.num_embeddings)
        self.spelling_indices = torch.tensor(indices, dtype=torch.long)
        self.spelling_offsets.copy_(torch.tensor(offsets, dtype=torch.long))

    def states(self, idx):
        """The final normalized hidden states (B, T, n_embd): GPT.forward up to its output."""
        B, T = idx.size()
        assert T <= self.cos.size(1)
        cos_sin = self.cos[:, :T], self.sin[:, :T]
        x = self.transformer.wte(idx) + self.bigram_features(idx)
        if self.spelling_indices.numel():
            x = x + self.spelling_features(idx)
        x = norm(x)
        x0 = x
        for i, block in enumerate(self.transformer.h):
            x = self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0
            ve = self.value_embeds[str(i)](idx) if str(i) in self.value_embeds else None
            x = block(x, ve, cos_sin, self.window_sizes[i])
        return norm(x)

    def forward(self, idx, targets=None, reduction="mean", hidden=False):
        x = self.states(idx)
        out = self.lm_head(x, targets, reduction)
        return (out, x) if hidden else out

    def dense_parameters(self):
        """The weights other than the token-pair tables, whose gradients are sparse."""
        return [p for name, p in self.named_parameters() if not name.startswith(SPARSE)]

    def gradient_projection(self, optimizer, microbatches):
        """What resolves the conflicts between an update's microbatches (one source each) in each mixer's and MLP's
        Muon weights: capture(i) after the i-th microbatch's backward pass, finish() after the last."""
        return ModuleGradientProjection(self, optimizer, microbatches)
