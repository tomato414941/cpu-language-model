"""The model and optimizer of cpu-language-model-autoresearch's best runs, unchanged in substance: commit ec63ff0 by
default; with GPTConfig's mlp, attention_dim and mixers, the hybrid of commit 7b4429f; and with its narrower layers,
shared decay rates and tables of token pairs, the hybrid of commit dfc078c.

A GPT with RMS norm, rotary embeddings, QK norm, local attention, squared-ReLU MLPs, value embeddings on alternating
layers, per-layer residual and input scalars, and a two-level vocabulary head; trained with Muon (NorMuon, polar
express, cautious weight decay) for the block matrices and AdamW for the rest. The hybrid puts a gated causal
convolution (CausalGatedConv) in place of every other attention layer, narrows the attention and uses SwiGLU MLPs.
The later hybrid halves the widths of the MLPs and convolutions, gives a convolution's channels the same eight decay
rates, adds to the input embedding the features of four hashed tables of token pairs (learning by Adam on the rows a
batch used), and has Muon scale the rows of its momentum to one norm before orthogonalizing.
The autoresearch version is in turn adapted from karpathy/autoresearch, itself taken from nanochat.
"""
import itertools
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim._functional import sparse_adam
from torch.optim.adamw import adamw

import spelling
from count_table import (
    COUNT_OUTPUT_FEATURES,
    DEFAULT_COUNT_OUTPUT_MAX_WEIGHT,
    ORDERS as COUNT_ORDERS,
    count_output_features,
    mix_count_logprobs,
    mix_count_target_logprob_step,
    mix_count_target_nll,
    normalize_count_probs,
    normalize_count_probs_and_features_step,
)
from in_context_cache import (
    CACHE_FEATURES,
    DEFAULT_MAX_ORDER,
    DEFAULT_MAX_WEIGHT,
    DEFAULT_TOP_K,
    MAX_ORDER,
    IncrementalSuffixCache,
    cache_features,
    mix_logprobs,
    mix_target_logprob,
    mix_target_nll,
    mix_vector_logprobs,
    scan_targets,
)
from state_tables import StateTables
from syntax_features import SYNTAX_ROWS, SyntaxVocabulary

try:
    import native as _native
except (OSError, AttributeError):
    _native = None


_is_functorch_tensor = getattr(torch._C._functorch, "is_functorch_wrapped_tensor", lambda _t: False)


def _is_plain_cpu_f32(t):
    return (isinstance(t, torch.Tensor) and t.device.type == "cpu" and t.dtype == torch.float32
            and not _is_functorch_tensor(t)
            and torch.autograd.forward_ad.unpack_dual(t).tangent is None)


def _is_plain_cpu_i64(t):
    return (isinstance(t, torch.Tensor) and t.device.type == "cpu" and t.dtype == torch.int64
            and not _is_functorch_tensor(t))


def _use_native_f32(*tensors):
    return _native is not None and _native.has_ops() and all(_is_plain_cpu_f32(t) for t in tensors)


def _use_native_v2_f32(*tensors):
    return (_native is not None and _native.has_ops() and _native.has_ops_v2()
            and not torch.is_autocast_enabled("cpu")
            and all(_is_plain_cpu_f32(t) for t in tensors))


@dataclass
class GPTConfig:
    sequence_len: int = 2048   # the longest input the model is asked to read
    vocab_size: int = 8192
    n_layer: int = 4
    n_head: int = 1
    n_kv_head: int = 1
    n_embd: int = 128
    window_pattern: str = "S"  # L = long_window earlier tokens, S = short_window earlier tokens
    short_window: int = 160
    long_window: int = 0       # 0: the whole sequence
    train_length: int = 256    # inputs longer than this are attended in chunks of 128 queries
    mlp_ratio: int = 2
    mlp: str = "relu2"         # relu2: squared ReLU, mlp_ratio * n_embd wide; swiglu: SiLU-gated, n_embd wide
    mlp_hidden: int = 0        # width of a SiLU-gated MLP (0: n_embd)
    mlp_blocks: int = 0        # a SiLU-gated MLP's blocks of hidden units, of which each token uses mlp_active, chosen
                               # by hashing the token (HashedMLP; 0: one dense MLP)
    mlp_active: int = 1        # the blocks that a token uses, each (mlp_hidden or n_embd) / mlp_active wide
    attention_dim: int = 0     # width of the attention's queries, keys and values (0: n_embd)
    mixers: str = "A"          # each layer's token mixer, the pattern repeated: A = attention, C = CausalGatedConv,
                               # M = GatedMemory
    conv_hidden: int = 0       # width of a CausalGatedConv (0: three quarters of n_embd)
    shared_decays: bool = False  # a CausalGatedConv's channels have the same eight decay rates, not eight each
    pair_buckets: tuple = ()   # rows of each hashed table of token pairs whose features join the input embedding
    head_group: int = 512
    ngram_orders: tuple = ()   # orders of the hashed n-gram tables added to the input (2: the token before and the token)
    ngram_rows: int = 0        # rows of each n-gram table
    ngram_width: int = 0       # width of each n-gram table (0: n_embd); narrower tables are projected up to n_embd
    match_table: int = 0       # a table of what an earlier repeat was followed by: the repeat's least length (0: none)
    match_bos: int = 0         # the token that starts a document, which a repeat does not cross
    state_heads: int = 0       # tables read by the final hidden state (state_tables.py): how many (0: none)
    state_keys: int = 256      # the keys of each of a state table's two groups: its rows are their pairs
    state_dims: int = 16       # the directions of a group
    state_gather: int = 1 << 15  # the states that training shows before the directions are fitted to them
    memory_sub_keys: int = 0   # a product-key memory of memory_sub_keys squared rows (0: none)
    memory_key_dim: int = 128  # the width of the memory's query, half of it for each set of sub-keys
    memory_topk: int = 8       # the rows that each token reads
    memory_layer: int = 1      # the block after which the memory adds what it read
    index_suggestions: bool = False  # a table of what a corpus index suggests next (model.suggest), added to the input
    count_table: bool = False        # precomputed COUNT n-gram table hints (model.count), gated into the residual stream
    count_output: bool = False       # direct convex output probability mixture with the COUNT table (requires count_table)
    count_output_max_weight: float = DEFAULT_COUNT_OUTPUT_MAX_WEIGHT  # upper bound on total COUNT output mixture weight
    code_syntax: bool = False        # learned input features of the causal syntax state of token bytes
    exit_layer: int = 0        # the blocks that every token reads: after them a router at each position lets the token
                               # on through the others or has it leave (0: every token reads every block)
    exit_share: float = 0.5    # the share of the tokens that the router lets on, its bias set so after each update
                               # (GPT.balance_exits; 1: all of them, without a router)
    deep_loops: int = 1        # the times that the tokens let on read the blocks after exit_layer, with the same weights
    in_context_cache: bool = False   # causal in-context higher-order suffix working memory (in_context_cache.py)
    in_context_order: int = DEFAULT_MAX_ORDER          # longest suffix length tracked per document
    in_context_bos: int = 0                            # document boundary token resetting the suffix cache
    in_context_max_weight: float = DEFAULT_MAX_WEIGHT  # upper bound on the output cache mixture weight
    # what cpu-language-model-autoresearch found after dfc078c (learn.py's FINDINGS), each off unless asked
    attention_local: bool = False  # each query, key and value channel mixed with its two earlier positions' (1b14440)
    attention_norm: bool = False   # the attention's output normalized before its projection (18e5029)
    mlp_norm: bool = False         # a SiLU-gated MLP's hidden products normalized before its projection (5010a03)
    mlp_shift: bool = False        # an MLP's input mixed with the position before's, by a learned share (14a959c)
    branch_tanh: bool = False      # each branch reads tanh(a x) * w + b, learned, instead of x normalized (b89f71a)
    head_slope: bool = False       # the head's in-group logits below zero scaled by a learned slope (bb1dd86)
    spelling_groups: bool = False  # tokens spelled alike (spelling.py) read the pair tables' same rows (55715f6)
    spelling_trigrams: int = 0     # rows of a table of byte trigrams whose mean over a token's spelling joins its
                                   # embedding (93f2b44; 0: none)
    output_spelling: bool = False  # the head's groups hold the tokens in the order of their bytes (d97bc55)
    exclusive_attention: bool = False  # Gated XSA: subtract a learned per-head share of projection along own value
    pair_signs: bool = False           # multiply pair-table embeddings by deterministic +/-1 per-pair sign vectors
    stem: bool = False                 # STEM FFN: replace up-projection on alternating layers with sparse token tables
    doc_mask: bool = False             # isolate self-attention across BOS document boundaries within packed rows
    doc_bos: int = 0                   # document boundary token for doc_mask


class _RMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        out, inv_rms = _native.rms_norm_fwd(x, need_inv_rms=True)
        ctx.save_for_backward(x, inv_rms)
        return out

    @staticmethod
    def backward(ctx, grad_output):
        x, inv_rms = ctx.saved_tensors
        if not torch.is_grad_enabled() and _use_native_v2_f32(grad_output):
            return _native.rms_norm_bwd(x, inv_rms, grad_output)
        c = x.size(-1)
        inv = (x.double().pow(2).mean(dim=-1, keepdim=True) + torch.finfo(x.dtype).eps).rsqrt().to(x.dtype)
        dot = (grad_output * x).sum(dim=-1, keepdim=True)
        return inv * grad_output - (inv.pow(3) / c) * dot * x


def norm(x):
    if _use_native_v2_f32(x) and x.ndim >= 1 and x.size(-1) > 0:
        if not torch.is_grad_enabled() or not x.requires_grad:
            return _native.rms_norm_fwd(x, need_inv_rms=False)
        return _RMSNormFn.apply(x)
    return F.rms_norm(x, (x.size(-1),))


_ATTN_BLOCK = 128
_ATTN_MAX_SAVED_FLOATS = 16_777_216


def _saved_attn_floats(bh, T, window, blk=_ATTN_BLOCK):
    total = 0
    for q0 in range(0, T, blk):
        q1 = min(q0 + blk, T)
        k_min = max(0, q0 - window)
        total += (q1 - q0) * (q1 - k_min)
    return bh * total


def doc_starts(idx, bos):
    """For token grid `idx` of shape (B, T), return int64 (B, T) where min_key[b, t] is the largest j <= t such that
    j == 0 or idx[b, j] == bos."""
    B, T = idx.shape
    if T == 0:
        return torch.empty((B, 0), dtype=torch.int64, device=idx.device)
    is_start = idx == bos
    is_start[:, 0] = True
    pos = torch.arange(T, device=idx.device, dtype=torch.int64)[None, :]
    return torch.where(is_start, pos, 0).cummax(dim=1).values


def _tiled_attention_fwd(q, k, v, window, save_probs, min_key=None):
    B, T, H, D = q.shape
    H_kv = k.size(2)
    g = H // H_kv
    BH = B * H
    scale = D ** -0.5
    q_bh = q.resolve_neg().transpose(1, 2).contiguous().reshape(BH, T, D)
    k_t = k.resolve_neg().transpose(1, 2)
    v_t = v.resolve_neg().transpose(1, 2)
    if g > 1:
        k_t = k_t.repeat_interleave(g, dim=1)
        v_t = v_t.repeat_interleave(g, dim=1)
    k_bh = k_t.contiguous().reshape(BH, T, D)
    v_bh = v_t.contiguous().reshape(BH, T, D)
    out_bh = q_bh.new_empty((BH, T, D))
    min_key_c = (min_key.resolve_neg().contiguous()
                 if (min_key is not None and (min_key.is_neg() or not min_key.is_contiguous())) else min_key)
    p_strips = [] if save_probs else None
    for q0 in range(0, T, _ATTN_BLOCK):
        q1 = min(q0 + _ATTN_BLOCK, T)
        k_min = max(0, q0 - window)
        scores = torch.bmm(q_bh[:, q0:q1], k_bh[:, k_min:q1].transpose(1, 2))
        _native.attn_masked_softmax_inplace(scores, q0, k_min, window, scale, min_key=min_key_c)
        torch.bmm(scores, v_bh[:, k_min:q1], out=out_bh[:, q0:q1])
        if save_probs:
            p_strips.append(scores)
    return out_bh.view(B, H, T, D).transpose(1, 2), p_strips


class _TiledAttentionFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, window, min_key=None):
        out, p_strips = _tiled_attention_fwd(q, k, v, window, save_probs=True, min_key=min_key)
        ctx.window = window
        ctx.has_min_key = min_key is not None
        if min_key is not None:
            ctx.save_for_backward(q, k, v, min_key, *p_strips)
        else:
            ctx.save_for_backward(q, k, v, *p_strips)
        return out

    @staticmethod
    def backward(ctx, grad_output):
        saved = ctx.saved_tensors
        q, k, v = saved[:3]
        if ctx.has_min_key:
            min_key = saved[3]
            p_strips = saved[4:]
        else:
            min_key = None
            p_strips = saved[3:]
        window = ctx.window
        need_q, need_k, need_v = ctx.needs_input_grad[0], ctx.needs_input_grad[1], ctx.needs_input_grad[2]
        if not (need_q or need_k or need_v):
            return None, None, None, None, None
        B, T, H, D = q.shape
        H_kv = k.size(2)
        g = H // H_kv
        BH = B * H
        scale = D ** -0.5

        if (not torch.is_grad_enabled() and _use_native_v2_f32(grad_output)
                and (min_key is None or _is_plain_cpu_i64(min_key))):
            q_bh = q.resolve_neg().transpose(1, 2).contiguous().reshape(BH, T, D)
            k_t = k.resolve_neg().transpose(1, 2)
            v_t = v.resolve_neg().transpose(1, 2)
            if g > 1:
                k_t = k_t.repeat_interleave(g, dim=1)
                v_t = v_t.repeat_interleave(g, dim=1)
            k_bh = k_t.contiguous().reshape(BH, T, D)
            v_bh = v_t.contiguous().reshape(BH, T, D)
            go_bh = grad_output.resolve_neg().transpose(1, 2).contiguous().reshape(BH, T, D)
            min_key_c = (min_key.resolve_neg().contiguous()
                         if (min_key is not None and (min_key.is_neg() or not min_key.is_contiguous())) else min_key)

            dq_bh = q_bh.new_empty((BH, T, D)) if need_q else None
            dk_bh = k_bh.new_zeros((BH, T, D)) if need_k else None
            dv_bh = v_bh.new_zeros((BH, T, D)) if need_v else None

            for idx_b, q0 in enumerate(range(0, T, _ATTN_BLOCK)):
                q1 = min(q0 + _ATTN_BLOCK, T)
                k_min = max(0, q0 - window)
                p_blk = p_strips[idx_b]
                go_blk = go_bh[:, q0:q1]
                if need_v:
                    dv_bh[:, k_min:q1].baddbmm_(p_blk.transpose(1, 2), go_blk)
                if need_q or need_k:
                    dp = torch.bmm(go_blk, v_bh[:, k_min:q1].transpose(1, 2))
                    _native.attn_softmax_bwd_inplace(p_blk, dp, q0, k_min, window, scale, min_key=min_key_c)
                    if need_q:
                        torch.bmm(dp, k_bh[:, k_min:q1], out=dq_bh[:, q0:q1])
                    if need_k:
                        dk_bh[:, k_min:q1].baddbmm_(dp.transpose(1, 2), q_bh[:, q0:q1])

            dq = dq_bh.view(B, H, T, D).transpose(1, 2) if need_q else None
            if need_k:
                dk = (dk_bh.view(B, H_kv, g, T, D).sum(dim=2) if g > 1 else dk_bh.view(B, H, T, D)).transpose(1, 2)
            else:
                dk = None
            if need_v:
                dv = (dv_bh.view(B, H_kv, g, T, D).sum(dim=2) if g > 1 else dv_bh.view(B, H, T, D)).transpose(1, 2)
            else:
                dv = None
            return dq, dk, dv, None, None

        q_bh = q.transpose(1, 2).reshape(BH, T, D)
        k_bh = (k.transpose(1, 2).repeat_interleave(g, dim=1) if g > 1 else k.transpose(1, 2)).reshape(BH, T, D)
        v_bh = (v.transpose(1, 2).repeat_interleave(g, dim=1) if g > 1 else v.transpose(1, 2)).reshape(BH, T, D)
        go_bh = grad_output.transpose(1, 2).reshape(BH, T, D)
        mk = None if min_key is None else min_key.to(q.device)
        dq_parts = []
        dk_bh = k_bh.new_zeros((BH, T, D))
        dv_bh = v_bh.new_zeros((BH, T, D))
        for q0 in range(0, T, _ATTN_BLOCK):
            q1 = min(q0 + _ATTN_BLOCK, T)
            k_min = max(0, q0 - window)
            qi = torch.arange(q0, q1, device=q.device)
            kj = torch.arange(k_min, q1, device=q.device)
            if mk is None:
                mask = ((kj[None, :] <= qi[:, None]) & ((qi[:, None] - kj[None, :]) <= window))[None, :, :]
            else:
                left = torch.maximum(qi[None, :] - window, mk[:, q0:q1])
                mask = ((kj[None, None, :] <= qi[None, :, None]) & (kj[None, None, :] >= left[:, :, None]))
                mask = mask.unsqueeze(1).expand(B, H, q1 - q0, q1 - k_min).reshape(BH, q1 - q0, q1 - k_min)
            s = torch.bmm(q_bh[:, q0:q1], k_bh[:, k_min:q1].transpose(1, 2)) * scale
            s = s.masked_fill(~mask, float("-inf"))
            p = torch.softmax(s, dim=-1)
            go_blk = go_bh[:, q0:q1]
            dp = torch.bmm(go_blk, v_bh[:, k_min:q1].transpose(1, 2)).masked_fill(~mask, 0.0)
            ds = p * (dp - (p * dp).sum(dim=-1, keepdim=True)) * scale
            if need_q:
                dq_parts.append(torch.bmm(ds, k_bh[:, k_min:q1]))
            if need_k:
                dk_bh = dk_bh.clone()
                dk_bh[:, k_min:q1] = dk_bh[:, k_min:q1] + torch.bmm(ds.transpose(1, 2), q_bh[:, q0:q1])
            if need_v:
                dv_bh = dv_bh.clone()
                dv_bh[:, k_min:q1] = dv_bh[:, k_min:q1] + torch.bmm(p.transpose(1, 2), go_blk)
        dq = torch.cat(dq_parts, dim=1).view(B, H, T, D).transpose(1, 2) if need_q else None
        dk = ((dk_bh.view(B, H_kv, g, T, D).sum(dim=2) if g > 1 else dk_bh.view(B, H, T, D)).transpose(1, 2)
              if need_k else None)
        dv = ((dv_bh.view(B, H_kv, g, T, D).sum(dim=2) if g > 1 else dv_bh.view(B, H, T, D)).transpose(1, 2)
              if need_v else None)
        return dq, dk, dv, None, None


def _tiled_attention(q, k, v, window, min_key=None):
    if not torch.is_grad_enabled() or not (q.requires_grad or k.requires_grad or v.requires_grad):
        return _tiled_attention_fwd(q, k, v, window, save_probs=False, min_key=min_key)[0]
    return _TiledAttentionFn.apply(q, k, v, window, min_key)


def attention(q, k, v, window, chunk_above, min_key=None):
    """Causal attention over (B, T, H, D) tensors, each query seeing at most `window` earlier keys (and none before
    `min_key[b, t]` when provided). Uses block-tiled BLAS + native AVX2 softmax on CPU float32 for non-trivial
    sequences and falls back to PyTorch SDPA otherwise."""
    if (_use_native_v2_f32(q, k, v) and q.ndim == 4 and k.ndim == 4 and v.ndim == 4
            and q.size(0) > 0 and q.shape[:2] == k.shape[:2] == v.shape[:2] and q.shape[3] == k.shape[3] == v.shape[3]
            and q.size(3) > 0 and k.size(2) == v.size(2) and k.size(2) > 0
            and q.size(2) >= k.size(2) and q.size(2) % k.size(2) == 0
            and window >= 0 and q.size(1) >= _ATTN_BLOCK
            and (min_key is None or (_is_plain_cpu_i64(min_key) and min_key.shape == q.shape[:2]))):
        need_grad = torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad)
        if not need_grad or _saved_attn_floats(q.size(0) * q.size(2), q.size(1), window) <= _ATTN_MAX_SAVED_FLOATS:
            return _tiled_attention(q, k, v, window, min_key=min_key)
    q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    T = q.size(2)
    gqa = k.size(1) != q.size(1)
    if min_key is None and window >= T:
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=gqa)
    elif T > chunk_above:
        parts = []
        mk = None if min_key is None else min_key.to(q.device)
        for start in range(0, T, 128):
            end = min(start + 128, T)
            left = max(0, start - window)
            queries = torch.arange(start, end, device=q.device)
            keys = torch.arange(left, end, device=q.device)
            if mk is None:
                mask = (keys[None, :] <= queries[:, None]) & (queries[:, None] - keys[None, :] <= window)
            else:
                row_left = torch.maximum(queries[None, :] - window, mk[:, start:end])
                mask = ((keys[None, None, :] <= queries[None, :, None])
                        & (keys[None, None, :] >= row_left[:, :, None])).unsqueeze(1)
            parts.append(F.scaled_dot_product_attention(
                q[:, :, start:end], k[:, :, left:end], v[:, :, left:end], attn_mask=mask, enable_gqa=gqa))
        y = torch.cat(parts, dim=2)
    else:
        i = torch.arange(T, device=q.device)
        if min_key is None:
            mask = (i[None, :] <= i[:, None]) & (i[:, None] - i[None, :] <= window)
        else:
            row_left = torch.maximum(i[None, :] - window, min_key.to(q.device))
            mask = ((i[None, None, :] <= i[None, :, None])
                    & (i[None, None, :] >= row_left[:, :, None])).unsqueeze(1)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=gqa)
    return y.transpose(1, 2)


def _hash32(x):
    """A 32-bit integer mix of each element of an int64 tensor of values under 2**32."""
    x = ((x >> 16) ^ x) * 0x45D9F3B & 0xFFFFFFFF
    x = ((x >> 16) ^ x) * 0x45D9F3B & 0xFFFFFFFF
    return (x >> 16) ^ x


def ngram_rows(idx, order, rows, pad):
    """The table row of the n-gram that ends at each position: the `order` tokens up to and including it, hashed, with
    `pad` standing for the tokens before the start of a row."""
    B, T = idx.shape
    padded = torch.cat([torch.full((B, order - 1), pad, dtype=idx.dtype), idx], 1)
    h = torch.full_like(idx, 0x9E3779B1 * order & 0xFFFFFFFF)
    for k in range(order):
        h = _hash32(h ^ padded[:, k:k + T])
    return h % rows


def pair_rows(idx, buckets, pad):
    """The rows, (B, T, len(buckets)), of the pair that ends at each position (the token before, or `pad` at a row's
    start, and the token) in hashed tables of `buckets` rows that stand one after another in one table."""
    hashed = F.pad(idx, (1, 0), value=pad)[:, :-1] * 1_000_003 + idx * 1_000_033
    starts = [sum(buckets[:index]) for index in range(len(buckets))]
    return torch.stack([hashed.remainder(rows) + start for rows, start in zip(buckets, starts)], dim=-1)


SIGN_ROWS = 8192


def sign_table(width, rows=SIGN_ROWS):
    """Deterministic +/-1 float32 sign table of shape (rows, width), generated purely via _hash32."""
    idx = torch.arange(rows * width, dtype=torch.int64)
    bits = _hash32(idx ^ 0x9E3779B1) & 1
    return (2 * bits - 1).to(torch.float32).view(rows, width)


def pair_sign_rows(idx, pad, rows=SIGN_ROWS):
    """Sign-table row indices (B, T) for each adjacent token pair, hashed independently of pair_rows."""
    prev = F.pad(idx, (1, 0), value=pad)[:, :-1].to(torch.int64)
    curr = idx.to(torch.int64)
    mixed = ((prev * 2_654_435_761) ^ (curr * 2_246_822_519) ^ 0x9E3779B1) & 0xFFFFFFFF
    return (_hash32(mixed) % rows).to(torch.long)


MATCH_LENGTHS = 8  # a match table's rows for each token: one for each range of lengths of the repeat


def match_rows(idx, bos, minlen, vocab):
    """The match table's row at each position, and whether there is one. Where the tokens that end at a position
    repeat an earlier place of the document (native/match.c: the longest repeat, of at least `minlen` tokens), the
    row is that of the token that followed there, among its MATCH_LENGTHS rows the one of the repeat's length: 1, 2,
    up to 4, up to 8, and so on, the last for all above 64."""
    from native import match_predict
    predicted, length = match_predict(idx, bos, minlen)
    longer = length.clamp(min=1, max=1 << (MATCH_LENGTHS - 1)).float().log2().ceil().long()
    found = predicted >= 0
    return torch.where(found, predicted * MATCH_LENGTHS + longer, torch.zeros_like(predicted)), found


SUGGESTION_LENGTHS, SUGGESTION_SHARES = 5, 4  # a suggestion table's rows for each token


def suggestion_rows(predicted, length, share):
    """The suggestion table's row at each position, and whether there is one: among the rows of the token that the
    corpus index suggests (corpus_index.CorpusIndex.suggest), the one of the length of the context it matched (1, 2,
    up to 4, up to 8, more) and of the token's share of what followed there (in quarters)."""
    longer = length.clamp(min=1, max=1 << (SUGGESTION_LENGTHS - 1)).float().log2().ceil().long()
    quarter = (share * SUGGESTION_SHARES).long().clamp(max=SUGGESTION_SHARES - 1)
    found = predicted >= 0
    rows = (predicted * SUGGESTION_LENGTHS + longer) * SUGGESTION_SHARES + quarter
    return torch.where(found, rows, torch.zeros_like(rows)), found


def has_ve(layer_idx, n_layer):
    """Whether a layer has value embeddings (alternating, the last always included)."""
    return layer_idx % 2 == (n_layer - 1) % 2


def has_stem(layer_idx, n_layer):
    """Whether a layer has a STEM FFN table (alternating layers complementary to value embeddings)."""
    return not has_ve(layer_idx, n_layer)


def apply_rotary_emb(x, cos, sin):
    d = x.shape[3] // 2
    x1, x2 = x[..., :d], x[..., d:]
    return torch.cat([x1 * cos + x2 * sin, x1 * (-sin) + x2 * cos], 3)


class _RopeRmsNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, cos, sin):
        out, inv_rms = _native.rope_rms_norm_fwd(x, cos, sin, need_inv_rms=True)
        ctx.save_for_backward(x, cos, sin, inv_rms)
        return out

    @staticmethod
    def backward(ctx, grad_output):
        x, cos, sin, inv_rms = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None, None, None
        if not torch.is_grad_enabled() and _use_native_v2_f32(grad_output):
            return _native.rope_rms_norm_bwd(x, cos, sin, inv_rms, grad_output), None, None
        r = apply_rotary_emb(x, cos, sin)
        D = r.size(-1)
        inv = (r.double().pow(2).mean(dim=-1, keepdim=True) + torch.finfo(r.dtype).eps).rsqrt().to(r.dtype)
        dot = (grad_output * r).sum(dim=-1, keepdim=True)
        dr = inv * grad_output - (inv.pow(3) / D) * dot * r
        d = D // 2
        dr1, dr2 = dr[..., :d], dr[..., d:]
        gx = torch.cat([dr1 * cos - dr2 * sin, dr1 * sin + dr2 * cos], dim=3)
        return gx, None, None


def rope_rms_norm(x, cos, sin):
    """Fused norm(apply_rotary_emb(x, cos, sin)) for (B, T, H, D) tensors."""
    if (_use_native_v2_f32(x, cos, sin) and x.ndim == 4 and x.size(-1) > 0 and x.size(-1) % 2 == 0
            and cos.shape == (1, x.size(1), 1, x.size(-1) // 2)
            and sin.shape == (1, x.size(1), 1, x.size(-1) // 2)
            and not (cos.requires_grad or sin.requires_grad)):
        if not torch.is_grad_enabled() or not x.requires_grad:
            return _native.rope_rms_norm_fwd(x, cos, sin)
        return _RopeRmsNormFn.apply(x, cos, sin)
    return norm(apply_rotary_emb(x, cos, sin))


class _SwigluRmsNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, fc_out):
        out, inv_rms = _native.swiglu_rms_norm_fwd(fc_out, need_inv_rms=True)
        ctx.save_for_backward(fc_out, inv_rms)
        return out

    @staticmethod
    def backward(ctx, grad_output):
        fc_out, inv_rms = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None
        if not torch.is_grad_enabled() and _use_native_v2_f32(grad_output):
            return _native.swiglu_rms_norm_bwd(fc_out, inv_rms, grad_output)
        gate, value = fc_out.chunk(2, dim=-1)
        sig = torch.sigmoid(gate)
        silu = gate * sig
        h = silu * value
        H = h.size(-1)
        inv = (h.double().pow(2).mean(dim=-1, keepdim=True) + torch.finfo(h.dtype).eps).rsqrt().to(h.dtype)
        dot = (grad_output * h).sum(dim=-1, keepdim=True)
        dh = inv * grad_output - (inv.pow(3) / H) * dot * h
        dgate = dh * value * (sig + silu * (1 - sig))
        dval = dh * silu
        return torch.cat((dgate, dval), dim=-1)


def swiglu_rms_norm(fc_out):
    """Fused norm(F.silu(gate) * value) reading concatenated [gate, value] tensor (..., 2*H)."""
    if _use_native_v2_f32(fc_out) and fc_out.ndim >= 1 and fc_out.size(-1) > 0 and fc_out.size(-1) % 2 == 0:
        if not torch.is_grad_enabled() or not fc_out.requires_grad:
            return _native.swiglu_rms_norm_fwd(fc_out)
        return _SwigluRmsNormFn.apply(fc_out)
    gate, value = fc_out.chunk(2, dim=-1)
    return norm(F.silu(gate) * value)


class _ResidualMixFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, x0, a, b):
        out = _native.residual_mix_fwd(x, x0, a, b)
        ctx.save_for_backward(x, x0, a, b)
        return out

    @staticmethod
    def backward(ctx, grad_output):
        x, x0, a, b = ctx.saved_tensors
        if not torch.is_grad_enabled() and _use_native_v2_f32(grad_output):
            return _native.residual_mix_bwd(
                x, x0, grad_output, a, b,
                need_x=ctx.needs_input_grad[0],
                need_x0=ctx.needs_input_grad[1],
                need_a=ctx.needs_input_grad[2],
                need_b=ctx.needs_input_grad[3],
            )
        gx = a * grad_output if ctx.needs_input_grad[0] else None
        gx0 = b * grad_output if ctx.needs_input_grad[1] else None
        ga = (grad_output * x).sum().reshape_as(a) if ctx.needs_input_grad[2] else None
        gb = (grad_output * x0).sum().reshape_as(b) if ctx.needs_input_grad[3] else None
        return gx, gx0, ga, gb


def residual_mix(x, x0, a, b):
    """Fused a * x + b * x0 for identical-shape tensors and 1-element scalar coefficients."""
    if (_use_native_v2_f32(x, x0, a, b) and x.shape == x0.shape
            and a.numel() == 1 and b.numel() == 1 and a.ndim <= x.ndim and b.ndim <= x.ndim):
        if (not torch.is_grad_enabled()
                or not (x.requires_grad or x0.requires_grad or a.requires_grad or b.requires_grad)):
            return _native.residual_mix_fwd(x, x0, a, b)
        return _ResidualMixFn.apply(x, x0, a, b)
    return a * x + b * x0


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.head_dim = (config.attention_dim or config.n_embd) // config.n_head
        self.chunk_above = config.train_length
        self.c_q = nn.Linear(config.n_embd, self.n_head * self.head_dim, bias=False)
        self.c_k = nn.Linear(config.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_v = nn.Linear(config.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_proj = nn.Linear(self.n_head * self.head_dim, config.n_embd, bias=False)
        # each channel's weights for its position and the two before it, at first the position alone
        self.qkv_temporal = (nn.Parameter(torch.empty(3, (self.n_head + 2 * self.n_kv_head) * self.head_dim))
                             if config.attention_local else None)
        self.exclusive_shares = nn.Parameter(torch.zeros(self.n_head)) if config.exclusive_attention else None
        self.output_norm = config.attention_norm

    def _apply_exclusive(self, y, v):
        if self.exclusive_shares is None:
            return y
        own = v.repeat_interleave(self.n_head // self.n_kv_head, dim=2) if self.n_kv_head != self.n_head else v
        own = own.to(y.dtype)
        share = torch.tanh(self.exclusive_shares).to(y.dtype).view(1, 1, self.n_head, 1)
        along = (y * own).sum(-1, keepdim=True) / own.square().sum(-1, keepdim=True).clamp_min(1e-8)
        return y - share * along * own

    def forward(self, x, ve, cos_sin, window, min_key=None):
        B, T, C = x.size()
        q, k, v = self.c_q(x), self.c_k(x), self.c_v(x)
        if self.qkv_temporal is not None:
            filters = self.qkv_temporal.split((q.size(-1), k.size(-1), v.size(-1)), dim=-1)
            q, k, v = (local_mix(part, weights) for part, weights in zip((q, k, v), filters))
        q = q.view(B, T, self.n_head, self.head_dim)
        k = k.view(B, T, self.n_kv_head, self.head_dim)
        v = v.view(B, T, self.n_kv_head, self.head_dim)
        if ve is not None:  # value residual (ResFormer)
            v = v + ve.view(B, T, self.n_kv_head, self.head_dim)
        cos, sin = cos_sin
        q, k = rope_rms_norm(q, cos, sin), rope_rms_norm(k, cos, sin)
        y = attention(q, k, v, window, self.chunk_above, min_key=min_key)
        y = self._apply_exclusive(y, v)
        if self.output_norm:
            y = norm(y)
        return self.c_proj(y.contiguous().view(B, T, -1))

    def step(self, x, ve, cos_sin, window, cache, reset=False):
        """forward's output at a row's next position for its one token, x (1, 1, C), with what the row's earlier
        positions left in `cache` (a dict that this method keeps): their keys and values, the last `window` of them
        before the new position's, as forward's mask lets a query see."""
        q, k, v = self.c_q(x), self.c_k(x), self.c_v(x)
        if self.qkv_temporal is not None:
            wq, wk, wv = self.qkv_temporal.split((q.size(-1), k.size(-1), v.size(-1)), dim=-1)
            p1 = cache.get("qkv1")
            p2 = cache.get("qkv2")
            cache["qkv2"] = p1
            cache["qkv1"] = (q, k, v)
            if p1 is None:
                q, k, v = q * wq[0], k * wk[0], v * wv[0]
            elif p2 is None:
                q = q * wq[0] + p1[0] * wq[1]
                k = k * wk[0] + p1[1] * wk[1]
                v = v * wv[0] + p1[2] * wv[1]
            else:
                q = q * wq[0] + p1[0] * wq[1] + p2[0] * wq[2]
                k = k * wk[0] + p1[1] * wk[1] + p2[1] * wk[2]
                v = v * wv[0] + p1[2] * wv[1] + p2[2] * wv[2]
        q = q.view(1, 1, self.n_head, self.head_dim)
        k = k.view(1, 1, self.n_kv_head, self.head_dim)
        v = v.view(1, 1, self.n_kv_head, self.head_dim)
        if ve is not None:
            v = v + ve.view(1, 1, self.n_kv_head, self.head_dim)
        cos, sin = cos_sin
        q, k = rope_rms_norm(q, cos, sin), rope_rms_norm(k, cos, sin)
        k_h, v_h = k.transpose(1, 2), v.transpose(1, 2)
        cap = window + 1
        max_buf = 2 * cap
        if reset and "k_buf" in cache:
            cache["kv_end"] = 0
        k_buf = cache.get("k_buf")
        if k_buf is None:
            init_len = min(max_buf, 64)
            k_buf = k_h.new_empty((1, self.n_kv_head, init_len, self.head_dim))
            v_buf = v_h.new_empty((1, self.n_kv_head, init_len, self.head_dim))
            k_buf[:, :, 0:1] = k_h
            v_buf[:, :, 0:1] = v_h
            cache["k_buf"], cache["v_buf"], cache["kv_end"] = k_buf, v_buf, 1
            end = 1
        else:
            v_buf, end = cache["v_buf"], cache["kv_end"]
            k_dtype = torch.promote_types(k_buf.dtype, k_h.dtype)
            if k_buf.dtype != k_dtype:
                k_buf = k_buf.to(k_dtype)
                cache["k_buf"] = k_buf
            v_dtype = torch.promote_types(v_buf.dtype, v_h.dtype)
            if v_buf.dtype != v_dtype:
                v_buf = v_buf.to(v_dtype)
                cache["v_buf"] = v_buf
            cur_len = k_buf.size(2)
            if end == cur_len:
                if cur_len < max_buf:
                    new_len = min(max_buf, cur_len * 2)
                    nk = k_buf.new_empty((1, self.n_kv_head, new_len, self.head_dim))
                    nv = v_buf.new_empty((1, self.n_kv_head, new_len, self.head_dim))
                    nk[:, :, :end] = k_buf[:, :, :end]
                    nv[:, :, :end] = v_buf[:, :, :end]
                    k_buf, v_buf = nk, nv
                    cache["k_buf"], cache["v_buf"] = k_buf, v_buf
                else:
                    keep = cap - 1
                    if keep > 0:
                        k_buf[:, :, :keep] = k_buf[:, :, end - keep:end]
                        v_buf[:, :, :keep] = v_buf[:, :, end - keep:end]
                    end = keep
            k_buf[:, :, end:end + 1] = k_h
            v_buf[:, :, end:end + 1] = v_h
            end += 1
            cache["kv_end"] = end
        start = max(0, end - cap)
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k_buf[:, :, start:end], v_buf[:, :, start:end],
                                           enable_gqa=self.n_kv_head != self.n_head).transpose(1, 2)
        y = self._apply_exclusive(y, v)
        if self.output_norm:
            y = norm(y)
        return self.c_proj(y.reshape(1, 1, -1))


class MLP(nn.Module):
    def __init__(self, config, stem=False):
        super().__init__()
        self.gated = config.mlp == "swiglu"
        self.stem = stem
        hidden = (config.mlp_hidden or config.n_embd) if self.gated else config.mlp_ratio * config.n_embd
        self.c_fc = nn.Linear(config.n_embd, hidden if (not self.gated or self.stem) else 2 * hidden, bias=False)
        self.c_proj = nn.Linear(hidden, config.n_embd, bias=False)
        self.hidden_norm = config.mlp_norm and self.gated
        # each channel's share of the position before, at first none
        self.time_mix = nn.Parameter(torch.empty(config.n_embd)) if config.mlp_shift else None

    def forward(self, x, idx=None, previous=None, stem=None):
        if self.time_mix is not None:
            x = mix_previous(x, self.time_mix, previous)
        if self.stem:
            if stem is None:
                raise ValueError("stem MLP requires stem embeddings")
            h = F.silu(self.c_fc(x)) * (1 + stem.to(x.dtype))
            return self.c_proj(norm(h) if self.hidden_norm else h)
        if self.gated:
            fc = self.c_fc(x)
            if self.hidden_norm:
                return self.c_proj(swiglu_rms_norm(fc))
            gate, value = fc.chunk(2, dim=-1)
            return self.c_proj(F.silu(gate) * value)
        return self.c_proj(F.relu(self.c_fc(x), inplace=True).square())


class BlockWeights(nn.Module):
    """The weights of `blocks` linear maps from in_features to out_features: weight (blocks, out_features, in_features),
    under the name that one nn.Linear's weight has."""

    def __init__(self, blocks, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(blocks, out_features, in_features))


class HashedMLP(nn.Module):
    """A SiLU-gated MLP of `mlp_blocks` blocks of hidden units, of which each token uses `mlp_active`: one from each of
    as many equal groups of blocks, chosen by a hash of the token and the layer (as Hash Layers, Roller et al. 2021,
    route tokens to experts). A token computes what a dense MLP of its blocks' units would, with its hidden units
    normalized together, so its computation stays that of an MLP mlp_hidden wide while the weights grow with the
    blocks. The blocks depend on the token alone, never on other positions, and no token is dropped. The tokens of a
    block are multiplied together, so a block's weights are read once for all of them; a block that no token used
    gets a gradient of zero, and its weights and their state stay as they were (MuonAdamW's block_adamw)."""

    def __init__(self, config, layer_idx):
        super().__init__()
        hidden = config.mlp_hidden or config.n_embd
        if config.mlp != "swiglu" or config.mlp_active < 1 or config.mlp_blocks % config.mlp_active \
                or hidden % config.mlp_active:
            raise ValueError(f"a hashed MLP is SiLU-gated, its {config.mlp_blocks} blocks and {hidden} hidden units "
                             f"split into {config.mlp_active} equal groups")
        self.blocks, self.active, self.layer = config.mlp_blocks, config.mlp_active, layer_idx
        self.c_fc = BlockWeights(self.blocks, config.n_embd, 2 * hidden // self.active)
        self.c_proj = BlockWeights(self.blocks, hidden // self.active, config.n_embd)
        self.hidden_norm = config.mlp_norm
        # each channel's share of the position before, at first none
        self.time_mix = nn.Parameter(torch.empty(config.n_embd)) if config.mlp_shift else None

    def route(self, idx):
        """The blocks that each token of idx uses, (*idx.shape, active): the g-th among the g-th group's."""
        idx = idx.to(torch.int64)
        per = self.blocks // self.active
        return torch.stack([g * per + _hash32(idx ^ (0x9E3779B1 * (self.layer * self.active + g + 1) & 0xFFFFFFFF))
                            % per for g in range(self.active)], dim=-1)

    def forward(self, x, idx, previous=None, stem=None):
        if self.time_mix is not None:  # along the rows as they are, before their tokens are grouped by block
            x = mix_previous(x, self.time_mix, previous)
        flat = x.reshape(-1, x.size(-1))
        if not len(flat):
            return x.new_zeros(x.shape)
        blocks = self.route(idx).reshape(-1)            # each token's blocks, one token after another
        tokens = blocks.argsort(stable=True) // self.active   # the token of each (token, block), by block
        counts = torch.bincount(blocks, minlength=self.blocks).tolist()
        active = [(i, count) for i, count in enumerate(counts) if count]
        nonempty = [count for _, count in active]
        fc_weights = self.c_fc.weight.unbind(0)
        hidden = []
        for (i, _), rows in zip(active, flat.index_select(0, tokens).split(nonempty)):
            gate, value = (rows @ fc_weights[i].T).chunk(2, dim=-1)
            hidden.append(F.silu(gate) * value)
        hidden = torch.cat(hidden)
        if self.hidden_norm:  # each token's units together, as norm does a dense MLP's
            acc = torch.promote_types(hidden.dtype, torch.float32)
            squares = hidden.new_zeros(len(flat), dtype=acc).index_add(0, tokens, hidden.to(acc).square().sum(-1))
            scale = torch.rsqrt(squares / (self.active * hidden.size(-1)) + torch.finfo(acc).eps)
            hidden = hidden * scale.index_select(0, tokens).to(hidden.dtype)[:, None]
        proj_weights = self.c_proj.weight.unbind(0)
        out = torch.cat([rows @ proj_weights[i].T for (i, _), rows in zip(active, hidden.split(nonempty))])
        return out.new_zeros(flat.shape).index_add(0, tokens, out).view(x.shape)


class _MixPreviousFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, share):
        out = _native.mix_previous_fwd(x, share)
        ctx.save_for_backward(x, share)
        return out

    @staticmethod
    def backward(ctx, grad_output):
        x, share = ctx.saved_tensors
        if not torch.is_grad_enabled() and _use_native_f32(grad_output):
            return _native.mix_previous_bwd(
                x, share, grad_output,
                need_x=ctx.needs_input_grad[0],
                need_share=ctx.needs_input_grad[1],
            )
        gx = gs = None
        if ctx.needs_input_grad[0]:
            next_go = F.pad(grad_output[:, 1:], (0, 0, 0, 1))
            gx = (1 - share) * grad_output + share * next_go
        if ctx.needs_input_grad[1]:
            previous = F.pad(x[:, :-1], (0, 0, 1, 0))
            gs = ((previous - x) * grad_output).sum(dim=(0, 1))
        return gx, gs


def mix_previous(x, share, previous):
    if (previous is None and _use_native_f32(x, share)
            and x.ndim == 3 and share.ndim == 1 and share.size(0) == x.size(-1)):
        if not torch.is_grad_enabled() or not (x.requires_grad or share.requires_grad):
            return _native.mix_previous_fwd(x, share)
        return _MixPreviousFn.apply(x, share)
    if previous is None:
        previous = F.pad(x[:, :-1], (0, 0, 1, 0))
    return torch.lerp(x, previous, share)


class _LocalMixFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weights):
        out = _native.local_mix_fwd(x, weights)
        ctx.save_for_backward(x, weights)
        return out

    @staticmethod
    def backward(ctx, grad_output):
        x, weights = ctx.saved_tensors
        if not torch.is_grad_enabled() and _use_native_f32(grad_output):
            return _native.local_mix_bwd(
                x, weights, grad_output,
                need_x=ctx.needs_input_grad[0],
                need_weights=ctx.needs_input_grad[1],
            )
        gx = gw = None
        T = x.size(1)
        if ctx.needs_input_grad[0]:
            gx = grad_output * weights[0]
            for lag in (1, 2):
                if T > lag:
                    gx = gx + F.pad(grad_output[:, lag:], (0, 0, 0, lag)) * weights[lag]
        if ctx.needs_input_grad[1]:
            g0 = (x * grad_output).sum(dim=(0, 1))
            g1 = (x[:, :-1] * grad_output[:, 1:]).sum(dim=(0, 1)) if T > 1 else x.new_zeros(x.size(-1))
            g2 = (x[:, :-2] * grad_output[:, 2:]).sum(dim=(0, 1)) if T > 2 else x.new_zeros(x.size(-1))
            gw = torch.stack((g0, g1, g2), dim=0)
        return gx, gw


def local_mix(x, weights):
    """Each channel of x (B, T, C) mixed with its values at the two positions before (zero before the row's start),
    by its weights (3, C): weights[lag] for the position `lag` back."""
    if (_use_native_f32(x, weights) and x.ndim == 3 and weights.ndim == 2
            and weights.shape == (3, x.size(-1))):
        if not torch.is_grad_enabled() or not (x.requires_grad or weights.requires_grad):
            return _native.local_mix_fwd(x, weights)
        return _LocalMixFn.apply(x, weights)
    mixed = x * weights[0]
    for lag in (1, 2):
        mixed = mixed + F.pad(x, (0, 0, lag, 0))[:, :x.size(1)] * weights[lag]
    return mixed


class _DynamicTanhFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha, weight, bias):
        out = _native.dynamic_tanh_fwd(x, alpha, weight, bias)
        ctx.save_for_backward(x, alpha, weight)
        return out

    @staticmethod
    def backward(ctx, grad_output):
        x, alpha, weight = ctx.saved_tensors
        if not torch.is_grad_enabled() and _use_native_f32(grad_output):
            return _native.dynamic_tanh_bwd(
                x, alpha, weight, grad_output,
                need_x=ctx.needs_input_grad[0],
                need_alpha=ctx.needs_input_grad[1],
                need_weight=ctx.needs_input_grad[2],
                need_bias=ctx.needs_input_grad[3],
            )
        t = torch.tanh(alpha * x)
        dims = tuple(range(x.ndim - 1))
        dz = grad_output * weight * (1 - t * t)
        gx = dz * alpha if ctx.needs_input_grad[0] else None
        ga = (dz * x).sum().reshape_as(alpha) if ctx.needs_input_grad[1] else None
        gw = ((grad_output * t).sum(dim=dims) if dims else grad_output * t) if ctx.needs_input_grad[2] else None
        gb = (grad_output.sum(dim=dims) if dims else grad_output) if ctx.needs_input_grad[3] else None
        return gx, ga, gw, gb


class DynamicTanh(nn.Module):
    """What a branch reads in place of its normalized input: tanh(alpha x) * weight + bias, all learned, at first
    tanh of x itself."""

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
        if (_use_native_f32(x, self.alpha, self.weight, self.bias)
                and x.ndim >= 1 and x.size(-1) == self.weight.numel()
                and self.alpha.numel() == 1 and self.bias.numel() == self.weight.numel()):
            if (not torch.is_grad_enabled()
                    or not (x.requires_grad or self.alpha.requires_grad
                            or self.weight.requires_grad or self.bias.requires_grad)):
                return _native.dynamic_tanh_fwd(x, self.alpha, self.weight, self.bias)
            return _DynamicTanhFn.apply(x, self.alpha, self.weight, self.bias)
        return torch.tanh(self.alpha * x) * self.weight + self.bias


def small_block_weight(name):
    """Whether a weight of the blocks (its name within transformer.h) learns by Adam with the per-layer scalars rather
    than by Muon: the convolutions' decay rates, and the findings' channel weights and branch maps."""
    return name.endswith(("decay_logits", "forget_bias", "qkv_temporal", "time_mix", "exclusive_shares")) \
        or ".mixer_norm." in name or ".mlp_norm." in name


# the weights with sparse gradients that learn by RowAdagrad
TABLES = ("ngrams.", "match_rows.", "state_tables.rows.", "suggested.")
# every weight with sparse gradients: those, and the tables of token pairs, memory rows and STEM tables, which learn
# by Adam in the optimizer
SPARSE = (*TABLES, "pairs.", "memory.values.", "stem_embeds.")


class ProductKeyMemory(nn.Module):
    """A large memory read through product keys (Lample et al. 2019; Berges et al. 2024): a token's query, made from
    its hidden state, is split in two halves, each compared with its own `sub_keys` sub-keys; the best `topk` of each
    half pair up into candidates among sub_keys squared rows, of which the best `topk` are read, weighted by the
    softmax of their scores. A token reads `topk` rows whatever the memory's size, so the memory grows the model's
    capacity without growing its compute much. The rows start at zero and their gradients are sparse."""

    def __init__(self, n_embd, sub_keys, key_dim, topk):
        super().__init__()
        if key_dim % 2 or topk > sub_keys:
            raise ValueError("the query's halves must be equal and the rows read no more than the sub-keys")
        self.sub_keys, self.topk, self.half = sub_keys, topk, key_dim // 2
        self.query = nn.Linear(n_embd, key_dim, bias=False)
        self.keys_first = nn.Parameter(torch.empty(sub_keys, self.half))
        self.keys_second = nn.Parameter(torch.empty(sub_keys, self.half))
        self.values = nn.Embedding(sub_keys * sub_keys, n_embd, sparse=True)

    def rows(self, x):
        """The rows that each position reads and their weights: (N, topk) each, for x (..., n_embd)."""
        query = norm(self.query(x.reshape(-1, x.size(-1))))
        first, i1 = (query[:, :self.half] @ self.keys_first.T).topk(self.topk, -1)
        second, i2 = (query[:, self.half:] @ self.keys_second.T).topk(self.topk, -1)
        best, which = (first[:, :, None] + second[:, None, :]).flatten(1).topk(self.topk, -1)
        rows = i1.gather(1, which // self.topk) * self.sub_keys + i2.gather(1, which % self.topk)
        return rows, best.softmax(-1)

    def forward(self, x):
        rows, weights = self.rows(x)
        read = F.embedding_bag(rows, self.values.weight, per_sample_weights=weights, mode="sum", sparse=True)
        return read.view(x.shape)


def current_names(weights):
    """A model's saved weights ({name: tensor}) under the names its parameters have now: what was saved before a
    parameter was renamed still loads."""
    return {name.replace(".memory_weights", ".average_weights"): value for name, value in weights.items()}


def affine_prefix(a, b):
    """s[t] = a[t] * s[t-1] + b[t] along the second-to-last dimension (time), s[-1] = 0, for all t at once: the
    scan of pairs of positions, recursively over the odd ones."""
    length = b.size(-2)
    if length <= 1:
        return b
    paired = 2 * (length // 2)
    even_a, odd_a = a[..., :paired:2, :], a[..., 1:paired:2, :]
    even_b, odd_b = b[..., :paired:2, :], b[..., 1:paired:2, :]
    odd = affine_prefix(odd_a * even_a, odd_b + odd_a * even_b)
    previous = F.pad(odd, (0, 0, 1, 0))[..., :(length + 1) // 2, :]
    result = torch.empty_like(b)
    result[..., ::2, :] = b[..., ::2, :] + a[..., ::2, :] * previous
    result[..., 1::2, :] = odd
    return result


class GatedState(torch.autograd.Function):
    """Each channel's state s[t] = decay[t] * s[t-1] + (1 - decay[t]) * values[t], with the backward pass as the
    same scan run backwards, so that no step's intermediate is kept (cpu-language-model-autoresearch, ede4d6d)."""

    @staticmethod
    def forward(ctx, values, decay):
        use_native = (_use_native_f32(values, decay)
                      and values.ndim >= 2 and values.shape == decay.shape)
        ctx.use_native = use_native
        if use_native:
            states = _native.gated_state_fwd(values, decay)
        else:
            states = affine_prefix(decay, (1 - decay) * values)
        ctx.save_for_backward(values, decay, states)
        return states

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output):
        values, decay, states = ctx.saved_tensors
        if ctx.use_native and _use_native_f32(grad_output):
            return _native.gated_state_bwd(
                values, decay, states, grad_output,
                need_values=ctx.needs_input_grad[0],
                need_decay=ctx.needs_input_grad[1],
            )
        next_decay = F.pad(decay[..., 1:, :], (0, 0, 0, 1))
        adjoint = affine_prefix(next_decay.flip(-2), grad_output.flip(-2)).flip(-2)
        previous = F.pad(states[..., :-1, :], (0, 0, 1, 0))
        return (1 - decay) * adjoint, (previous - values) * adjoint


class GatedMemory(nn.Module):
    """A token mixer of recurrent states that the input opens and closes (cpu-language-model-autoresearch's
    CausalInputGatedMemory at d99c2e4): each of its channels keeps one state, which at each position moves toward
    the position's value by a share that the position's input sets through a low-rank gate; its eight bands of
    channels start forgetting at once, or keeping the past for about 3 to 400 tokens."""

    def __init__(self, config, layer_idx):
        super().__init__()
        width = config.n_embd
        hidden = 5 * width // 64 * 8  # a multiple of the eight bands
        rank = max(1, width // 8)
        if hidden < 8:
            raise ValueError(f"a width of {width} leaves the gated memory no channel in a band")
        self.c_q = nn.Sequential(nn.Linear(width, rank, bias=False), nn.Linear(rank, hidden, bias=False))
        self.c_v = nn.Linear(width, hidden, bias=False)
        self.c_proj = nn.Linear(hidden, width, bias=False)
        self.forget_bias = nn.Parameter(torch.empty(hidden))

    @torch.no_grad()
    def init_weights(self, scale):
        torch.nn.init.uniform_(self.c_q[0].weight, -scale, scale)
        bound = (3 / self.c_q[0].out_features) ** 0.5
        torch.nn.init.uniform_(self.c_q[1].weight, -bound, bound)
        torch.nn.init.uniform_(self.c_v.weight, -scale, scale)
        bands = torch.tensor([-12.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        self.forget_bias.copy_(bands.repeat_interleave(self.forget_bias.numel() // 8))

    def gates(self, x, ve):
        decay = 0.9999 * torch.sigmoid(self.c_q(x) + self.forget_bias)
        values = self.c_v(x)
        return (values + ve if ve is not None else values), decay

    def forward(self, x, ve, cos_sin=None, window=None):
        values, decay = self.gates(x, ve)
        return self.c_proj(GatedState.apply(values, decay))

    def step(self, x, ve, cache):
        """forward at a row's next position, x (1, 1, C), from the states that the earlier positions left."""
        values, decay = self.gates(x, ve)
        state = (1 - decay) * values + (decay * cache["state"] if "state" in cache else 0)
        cache["state"] = state
        return self.c_proj(state)


class CausalGatedConv(nn.Module):
    """A token mixer without attention: each channel of the values is mixed with its last eight values, spaced by a
    dilation that grows with depth, and with eight exponentially decaying averages of all its earlier values, as one
    causal kernel applied by FFT; a sigmoid gate of the input scales the result. The averages' decay rates are each
    channel's own, or with shared_decays the same eight for every channel."""

    def __init__(self, config, layer_idx):
        super().__init__()
        self.dilation = min(8 ** layer_idx, 32)
        hidden = config.conv_hidden or 3 * config.n_embd // 4
        self.c_q = nn.Linear(config.n_embd, hidden, bias=False)
        self.c_v = nn.Linear(config.n_embd, hidden, bias=False)
        self.c_proj = nn.Linear(hidden, config.n_embd, bias=False)
        self.temporal = nn.Parameter(torch.empty(8, hidden))  # the weights of the lags 7, 6, ..., 0 dilations back
        self.average_weights = nn.Parameter(torch.empty(8, hidden))
        self.decay_logits = nn.Parameter(torch.empty(8, 1 if config.shared_decays else hidden))

    def forward(self, x, ve, cos_sin=None, window=None):
        gate = torch.sigmoid(self.c_q(x))
        values = self.c_v(x)
        if ve is not None:
            values = values + ve
        values = values.transpose(1, 2).contiguous()
        T = values.size(-1)
        decay = 0.9999 * self.decay_logits.sigmoid()
        positions = torch.arange(T, device=x.device, dtype=x.dtype)
        if decay.size(1) == 1:  # the same eight averages for every channel, each channel weighing them its own way
            kernel = self.average_weights.T @ ((1 - decay) * decay.pow(positions))
        else:
            kernel = ((1 - decay).unsqueeze(-1) * decay.unsqueeze(-1).pow(positions)
                      * self.average_weights.unsqueeze(-1)).sum(0)
        lags = torch.arange(self.temporal.size(0) - 1, -1, -1, device=x.device) * self.dilation
        active = lags < T
        kernel = kernel.index_add(-1, lags[active], self.temporal[active].T)
        n = 1 << (2 * T - 1).bit_length()  # long enough that the convolution does not wrap around
        mixed = torch.fft.irfft(torch.fft.rfft(values, n=n) * torch.fft.rfft(kernel, n=n), n=n)[..., :T]
        return self.c_proj(gate * mixed.transpose(1, 2))

    def step(self, x, ve, cache):
        """forward's output at a row's next position for its one token, x (1, 1, C), with what the row's earlier
        positions left in `cache` (a dict that this method keeps): each channel's eight decaying sums of its values,
        which the kernel's averages weigh, and its values as far back as the longest lag."""
        gate = torch.sigmoid(self.c_q(x))
        value = self.c_v(x)
        if ve is not None:
            value = value + ve
        value = value.view(-1)
        decay = 0.9999 * self.decay_logits.sigmoid()
        sums = decay * cache["sums"] + value if "sums" in cache else value.expand_as(self.average_weights)
        lags = self.temporal.size(0)
        history = torch.cat([cache["history"], value[None]]) if "history" in cache else value[None]
        cache["sums"], cache["history"] = sums, history[-((lags - 1) * self.dilation + 1):]
        mixed = ((1 - decay) * self.average_weights * sums).sum(0)
        for lag in range(lags):  # temporal[lag] weighs the value (lags - 1 - lag) dilations back
            back = (lags - 1 - lag) * self.dilation
            if back < len(history):
                mixed = mixed + self.temporal[lag] * history[-1 - back]
        return self.c_proj(gate * mixed.view(1, 1, -1))


class Block(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        mixer = config.mixers[layer_idx % len(config.mixers)].upper()
        self.attn = {"A": CausalSelfAttention, "C": CausalGatedConv, "M": GatedMemory}[mixer](
            *((config,) if mixer == "A" else (config, layer_idx)))
        use_stem = config.stem and has_stem(layer_idx, config.n_layer)
        self.mlp = HashedMLP(config, layer_idx) if config.mlp_blocks else MLP(config, stem=use_stem)
        self.mixer_norm = DynamicTanh(config.n_embd) if config.branch_tanh else None
        self.mlp_norm = DynamicTanh(config.n_embd) if config.branch_tanh else None

    def forward(self, x, ve, cos_sin, window, idx, stem=None, min_key=None):
        """The block's output for x (B, T, C) at the positions of the tokens idx (B, T)."""
        read = self.mixer_norm(x) if self.mixer_norm else norm(x)
        if isinstance(self.attn, CausalSelfAttention):
            x = x + self.attn(read, ve, cos_sin, window, min_key=min_key)
        else:
            x = x + self.attn(read, ve, cos_sin, window)
        return x + self.mlp(self.mlp_norm(x) if self.mlp_norm else norm(x), idx, stem=stem)

    def step(self, x, ve, cos_sin, window, cache, idx, stem=None, reset_doc=False):
        """forward at a row's next position, x (1, 1, C), with what the earlier positions left in `cache`."""
        read = self.mixer_norm(x) if self.mixer_norm else norm(x)
        if isinstance(self.attn, CausalSelfAttention):
            x = x + self.attn.step(read, ve, cos_sin, window, cache, reset=reset_doc)
        else:
            x = x + self.attn.step(read, ve, cache)
        read = self.mlp_norm(x) if self.mlp_norm else norm(x)
        previous = cache.get("mlp_input")
        if self.mlp.time_mix is not None:
            cache["mlp_input"] = read
        return x + self.mlp(read, idx, previous, stem=stem)


class _ScalarPReLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, slope):
        out = _native.scalar_prelu_fwd(x, slope)
        ctx.save_for_backward(x, slope)
        return out

    @staticmethod
    def backward(ctx, grad_output):
        x, slope = ctx.saved_tensors
        if not torch.is_grad_enabled() and _use_native_f32(grad_output):
            return _native.scalar_prelu_bwd(
                x, slope, grad_output,
                need_x=ctx.needs_input_grad[0],
                need_slope=ctx.needs_input_grad[1],
            )
        pos = x > 0
        gx = torch.where(pos, grad_output, grad_output * slope) if ctx.needs_input_grad[0] else None
        gs = (torch.where(pos, grad_output.new_zeros(()), x * grad_output).sum().reshape_as(slope)
              if ctx.needs_input_grad[1] else None)
        return gx, gs


def _scalar_prelu(x, slope):
    if _use_native_f32(x, slope) and slope.numel() == 1:
        if not torch.is_grad_enabled() or not (x.requires_grad or slope.requires_grad):
            return _native.scalar_prelu_fwd(x, slope)
        return _ScalarPReLUFn.apply(x, slope)
    return F.prelu(x, slope)


class HierarchicalHead(nn.Module):
    """A normalized two-level vocabulary distribution: a router over groups of tokens, then a softmax within the
    group; training computes each target's group only."""

    def __init__(self, width, vocab_size, group_size, slope=False, places=False):
        super().__init__()
        assert vocab_size % group_size == 0
        self.vocab_size = vocab_size
        self.group_size = group_size
        # with places, each token's place among the groups (GPT.configure), at first its id
        if places:
            self.register_buffer("places", torch.arange(vocab_size))
        else:
            self.places = None
        self.router = nn.Linear(width, vocab_size // group_size, bias=False)
        self.tails = nn.ModuleList([nn.Linear(width, group_size, bias=False)
                                    for _ in range(vocab_size // group_size)])
        # the log of the slope of the in-group logits below zero, one for all groups, at first a slope of one
        self.log_slope = nn.Parameter(torch.zeros(1)) if slope else None

    def tail_logits(self, tail, flat):
        logits = tail(flat)
        return logits if self.log_slope is None else _scalar_prelu(logits, self.log_slope.exp())

    def active_weight_count(self):
        return self.router.weight.numel() + self.tails[0].weight.numel()

    def target_logprob(self, hidden, target):
        """Log-probability of a single `target` token id at one position, evaluating only the router and one tail."""
        if isinstance(target, bool) or not isinstance(target, int) or target < 0 or target >= self.vocab_size:
            raise ValueError("target outside the vocabulary")
        flat = hidden.reshape(-1, hidden.size(-1))
        if flat.size(0) != 1:
            raise ValueError(f"target_logprob expects a single position, got {flat.size(0)}")
        slot = int(self.places[target].item()) if self.places is not None else target
        group, local = divmod(slot, self.group_size)
        router = self.router(flat)
        acc = torch.promote_types(router.dtype, torch.float32)
        root_lp = F.log_softmax(router.to(acc), dim=-1)[0, group]
        tail = self.tail_logits(self.tails[group], flat)
        local_lp = F.log_softmax(tail.to(acc), dim=-1)[0, local]
        return root_lp + local_lp

    def forward(self, hidden, targets=None, reduction="mean"):
        flat = hidden.reshape(-1, hidden.size(-1))
        router = self.router(flat)
        if targets is None:  # log-probabilities over the whole vocabulary
            if (flat.size(0) == 1 and not torch.is_grad_enabled()
                    and _use_native_v2_f32(flat, router, *(t.weight for t in self.tails))
                    and (self.log_slope is None or _use_native_v2_f32(self.log_slope))
                    and not any(t._forward_hooks or t._forward_pre_hooks for t in self.tails)):
                slope = None if self.log_slope is None else self.log_slope.exp()
                logp = _native.hierarchical_full_logprobs(
                    flat, router, [t.weight for t in self.tails], slope=slope,
                )
            else:
                acc = torch.promote_types(router.dtype, torch.float32)
                root = F.log_softmax(router.to(acc), dim=-1)
                tails = torch.stack([tail(flat) for tail in self.tails], dim=1)
                if self.log_slope is not None:
                    tails = _scalar_prelu(tails, self.log_slope.exp())
                logp = (root.unsqueeze(-1) + F.log_softmax(tails.to(acc), dim=-1)).reshape(
                    flat.size(0), self.vocab_size
                )
            if self.places is not None:
                logp = logp.index_select(-1, self.places)
            return logp.reshape(*hidden.shape[:-1], self.vocab_size)
        target = targets.reshape(-1)
        if target.numel() and (int(target.min()) < -1 or int(target.max()) >= self.vocab_size):
            raise ValueError("target outside the vocabulary")
        if self.places is not None:
            target = self.places[target.clamp_min(0)].masked_fill(target == -1, -1)
        groups = torch.div(target, self.group_size, rounding_mode="floor")
        valid_mask = target != -1
        valid_count = valid_mask.sum()
        n_valid = int(valid_count.item())
        losses = F.cross_entropy(router, groups, ignore_index=-1, reduction="none")
        if n_valid == 0:
            if reduction == "none":
                return losses
            total = losses.sum()
            return total if reduction == "sum" else total / valid_count
        if n_valid == target.numel():
            valid_groups = groups
            perm = torch.argsort(valid_groups, stable=True)
        else:
            valid_idx = valid_mask.nonzero(as_tuple=True)[0]
            valid_groups = groups.index_select(0, valid_idx)
            perm = valid_idx.index_select(0, torch.argsort(valid_groups, stable=True))
        grouped_local = target.index_select(0, perm) % self.group_size
        counts = torch.bincount(valid_groups, minlength=len(self.tails)).tolist()
        active = [(group, count) for group, count in enumerate(counts) if count]
        nonempty = [count for _, count in active]
        grouped_flat = flat.index_select(0, perm)
        tail_logits = torch.cat(
            [self.tails[group](rows) for (group, _), rows in zip(active, grouped_flat.split(nonempty))],
            dim=0,
        )
        if self.log_slope is not None:
            tail_logits = _scalar_prelu(tail_logits, self.log_slope.exp())
        local = F.cross_entropy(tail_logits, grouped_local, reduction="none")
        if reduction == "none":
            return losses.index_add(0, perm, local)
        total = (losses.index_select(0, perm) + local).sum()
        return total if reduction == "sum" else total / valid_count


class _CombineGrads(torch.autograd.Function):
    """Return `value` identically while forwarding upstream gradients to `value` and each decoupled `term`."""

    @staticmethod
    def forward(value, *terms):
        return value.clone()

    @staticmethod
    def setup_context(ctx, inputs, output):
        pass

    @staticmethod
    def backward(ctx, grad_output):
        return tuple(grad_output if need else None for need in ctx.needs_input_grad)

    @staticmethod
    def jvp(ctx, *grad_inputs):
        tangents = [g for g in grad_inputs if g is not None]
        if not tangents:
            return None
        total = tangents[0]
        for g in tangents[1:]:
            total = total + g
        return total


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        if config.n_head < 1 or config.n_kv_head < 1 or config.n_head % config.n_kv_head:
            raise ValueError(
                f"n_head ({config.n_head}) and n_kv_head ({config.n_kv_head}) must be >= 1 "
                "with n_head divisible by n_kv_head"
            )
        attn_dim = config.attention_dim or config.n_embd
        if attn_dim < 2 or attn_dim % config.n_head or (attn_dim // config.n_head) % 2:
            raise ValueError(
                f"attention dimension ({attn_dim}) must be divisible by n_head ({config.n_head}) "
                "with an even head_dim >= 2"
            )
        if config.stem:
            if config.mlp != "swiglu" or config.mlp_blocks:
                raise ValueError("stem requires dense swiglu MLPs (mlp='swiglu' and mlp_blocks=0)")
            if config.n_layer < 2:
                raise ValueError("stem requires at least 2 layers")
        if config.doc_mask and (isinstance(config.doc_bos, bool) or not isinstance(config.doc_bos, int)
                                or not (0 <= config.doc_bos < config.vocab_size)):
            raise ValueError(f"doc_bos must be an int in 0..{config.vocab_size - 1}, got {config.doc_bos!r}")
        long_window = min(config.sequence_len, config.long_window or config.sequence_len)
        short_window = min(config.sequence_len, config.short_window)
        pattern = config.window_pattern.upper()
        self.windows = [long_window if pattern[i % len(pattern)] == "L" else short_window
                        for i in range(config.n_layer)]
        self.attention_window = None
        self.transformer = nn.ModuleDict({
            "wte": nn.Embedding(config.vocab_size, config.n_embd),
            "h": nn.ModuleList([Block(config, i) for i in range(config.n_layer)]),
        })
        self.lm_head = HierarchicalHead(config.n_embd, config.vocab_size, config.head_group, config.head_slope,
                                        config.output_spelling)
        # Hashed tables of token pairs (the token before and the token), one after another in one table: each gives
        # its share of the features that are added to the token's embedding before it is normalized. They start at
        # zero and their gradients are sparse.
        if config.pair_buckets and config.n_embd % len(config.pair_buckets):
            raise ValueError(f"{len(config.pair_buckets)} tables of token pairs do not divide {config.n_embd}")
        self.pairs = (nn.Embedding(sum(config.pair_buckets), config.n_embd // len(config.pair_buckets), sparse=True)
                      if config.pair_buckets else None)
        if config.pair_signs and not config.pair_buckets:
            raise ValueError("pair_signs=True requires pair_buckets")
        if config.pair_signs:
            self.register_buffer("pair_sign_table", sign_table(config.n_embd), persistent=False)
        else:
            self.pair_sign_table = None
        # The token that each token is spelled as, for the pair tables (each its own until configure sets them), and
        # a table of byte trigrams whose mean over each token's spelling is added to its embedding: both made from
        # the tokenizer's vocabulary (configure), and saved with the weights.
        if config.spelling_groups:
            self.register_buffer("pair_ids", torch.arange(config.vocab_size))
        if config.spelling_trigrams:
            with torch.random.fork_rng(devices=[]):  # the other weights start as they would without it
                self.spelling = nn.EmbeddingBag(config.spelling_trigrams, config.n_embd, mode="mean",
                                                include_last_offset=True)
            self.register_buffer("spelling_rows", torch.zeros(0, dtype=torch.long))
            self.register_buffer("spelling_offsets", torch.zeros(config.vocab_size + 1, dtype=torch.long))
        else:
            self.spelling = None
        # Hashed n-gram tables, added to the normalized input embedding. Their gradients are sparse, so that an update
        # reads and writes only the rows a batch used, and they start at zero, so that adding them to a trained model
        # leaves its predictions unchanged. Tables narrower than the model reach it through a learned projection.
        table_width = config.ngram_width or config.n_embd
        self.ngrams = nn.ModuleList([nn.Embedding(config.ngram_rows, table_width, sparse=True)
                                     for _ in config.ngram_orders] if config.ngram_rows else [])
        # A table of what an earlier repeat of the tokens just read was followed by (the match model's token), added
        # to the input beside the n-gram tables' rows: the model is shown what the document itself suggests next.
        self.match_rows = (nn.Embedding(config.vocab_size * MATCH_LENGTHS, table_width, sparse=True)
                           if config.match_table else None)
        # A table of what a corpus index suggests next (the token that most often followed the longest context it
        # holds), by the context's length and the token's share: the model is shown what a far larger text than it
        # learns from suggests, and learns when to follow it. What suggests is set from outside (model.suggest, a
        # function of the tokens), as a corpus index is no part of the weights.
        self.suggested = (nn.Embedding(config.vocab_size * SUGGESTION_LENGTHS * SUGGESTION_SHARES, table_width,
                                       sparse=True) if config.index_suggestions else None)
        self.suggest = None
        # Precomputed COUNT n-gram table (count_table.py): external lookup (model.count, not in state_dict) whose
        # candidate embeddings are weighted-summed, normalized, and gated into the residual stream at three depths.
        self.count_embed = nn.Embedding(config.vocab_size, config.n_embd) if config.count_table else None
        self.count_gates = nn.Parameter(torch.tensor([0.1, 0.1, 0.1])) if config.count_table else None
        self.count = None
        if config.count_output:
            if not config.count_table:
                raise ValueError("count_output=True requires count_table=True")
            if (isinstance(config.count_output_max_weight, bool)
                    or not isinstance(config.count_output_max_weight, (int, float))
                    or not math.isfinite(config.count_output_max_weight)
                    or not (0.0 <= config.count_output_max_weight < 1.0)):
                raise ValueError(
                    f"count_output_max_weight must be finite and in [0.0, 1.0), got {config.count_output_max_weight!r}"
                )
            with torch.random.fork_rng(devices=[]):  # keep RNG alignment with baseline models
                self.count_out_gate = nn.Linear(config.n_embd + COUNT_OUTPUT_FEATURES, COUNT_ORDERS + 1)
        else:
            self.count_out_gate = None
        self.syntax_vocab = None
        self.syntax_embed = None
        if config.code_syntax:
            with torch.random.fork_rng(devices=[]):
                self.syntax_embed = nn.Embedding(SYNTAX_ROWS, config.n_embd)
        if config.in_context_cache:
            if (isinstance(config.in_context_order, bool)
                    or not isinstance(config.in_context_order, int)
                    or not (1 <= config.in_context_order <= MAX_ORDER)):
                raise ValueError(f"in_context_order must be an int in 1..{MAX_ORDER}, got {config.in_context_order!r}")
            if (isinstance(config.in_context_max_weight, bool)
                    or not isinstance(config.in_context_max_weight, (int, float))
                    or not math.isfinite(config.in_context_max_weight)
                    or not (0.0 <= config.in_context_max_weight < 1.0)):
                raise ValueError(
                    f"in_context_max_weight must be finite and in [0.0, 1.0), got {config.in_context_max_weight!r}"
                )
            with torch.random.fork_rng(devices=[]):  # keep RNG alignment with baseline models
                self.in_context_resid_gates = nn.Parameter(torch.zeros(3))
                self.in_context_gate = nn.Linear(config.n_embd + CACHE_FEATURES, 1)
        else:
            self.in_context_resid_gates = None
            self.in_context_gate = None
        tabled = len(self.ngrams) or config.match_table or config.index_suggestions
        self.ngram_proj = nn.Linear(table_width, config.n_embd, bias=False) \
            if tabled and table_width != config.n_embd else None
        self.state_tables = (StateTables(config.n_embd, config.state_heads, config.state_keys, config.state_dims,
                                         gather=config.state_gather) if config.state_heads else None)
        self.memory = (ProductKeyMemory(config.n_embd, config.memory_sub_keys, config.memory_key_dim,
                                        config.memory_topk) if config.memory_sub_keys else None)
        # Depth by token: after the first exit_layer blocks, a router reads each position's state alone and lets the
        # token on through the other blocks (deep_loops times, with the same weights) or has it leave with what it has.
        # Its bias does not learn by gradient: balance_exits sets it so that exit_share of the tokens go on, and as a
        # weight it is averaged with the router's. The tokens that go on read the deep blocks as a row of their own,
        # so the others cost those blocks nothing.
        if not 0 < config.exit_share <= 1 or config.deep_loops < 1:
            raise ValueError("a share in (0, 1] of the tokens goes on, through the blocks at least once")
        if config.deep_loops != 1 and not config.exit_layer:
            raise ValueError("the blocks that loop are those after exit_layer")
        if config.exit_layer:
            if not 0 < config.exit_layer < config.n_layer:
                raise ValueError(f"tokens leave after 1 to {config.n_layer - 1} blocks")
            if config.memory_sub_keys and config.memory_layer >= config.exit_layer:
                raise ValueError("the memory reads every token, so it comes before the blocks that tokens may skip")
        with torch.random.fork_rng(devices=[]):  # the other weights start as they would without it
            self.exit_router = (nn.Linear(config.n_embd, 1, bias=False)
                                if config.exit_layer and config.exit_share < 1 else None)
        self.exit_bias = nn.Parameter(torch.zeros(()), requires_grad=False) if self.exit_router is not None else None
        self.exit_tally = []  # the router's logits, without its bias, of each batch that training read since balance_exits
        self.resid_lambdas = nn.Parameter(torch.ones(config.n_layer))
        self.x0_lambdas = nn.Parameter(torch.zeros(config.n_layer))
        self.head_dim = (config.attention_dim or config.n_embd) // config.n_head
        self.value_embeds = nn.ModuleDict({str(i): nn.Embedding(config.vocab_size,
                                                                self.transformer.h[i].attn.c_v.out_features)
                                           for i in range(config.n_layer) if has_ve(i, config.n_layer)})
        stem_hidden = config.mlp_hidden or config.n_embd
        self.stem_embeds = nn.ModuleDict({
            str(i): nn.Embedding(config.vocab_size, stem_hidden, sparse=True)
            for i in range(config.n_layer) if config.stem and has_stem(i, config.n_layer)
        })
        self.rotary_seq_len = config.sequence_len * 10
        cos, sin = self._rotary(self.rotary_seq_len, self.head_dim)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    @torch.no_grad()
    def init_weights(self):
        torch.nn.init.normal_(self.transformer.wte.weight, mean=0.0, std=1.0)
        for parameter in itertools.chain(self.lm_head.router.parameters(), self.lm_head.tails.parameters()):
            torch.nn.init.normal_(parameter, mean=0.0, std=0.001)
        if self.lm_head.log_slope is not None:
            self.lm_head.log_slope.zero_()
        s = 3 ** 0.5 * self.config.n_embd ** -0.5
        for block in self.transformer.h:
            mixer = block.attn
            if isinstance(mixer, GatedMemory):
                mixer.init_weights(s)
                weights = [block.mlp.c_fc.weight]
            else:  # in the order that the models made before the gated memory drew them
                weights = [mixer.c_q.weight, mixer.c_v.weight, block.mlp.c_fc.weight]
            if isinstance(mixer, CausalSelfAttention):
                weights.insert(1, mixer.c_k.weight)
            elif isinstance(mixer, CausalGatedConv):
                # the current value alone at first, with averages over none to about 400 tokens
                mixer.temporal.zero_()
                mixer.temporal[-1].fill_(1.0)
                mixer.average_weights.zero_()
                mixer.decay_logits.copy_(torch.tensor([-12.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0])[:, None])
            for weight in weights:
                torch.nn.init.uniform_(weight, -s, s)
            torch.nn.init.zeros_(mixer.c_proj.weight)
            torch.nn.init.zeros_(block.mlp.c_proj.weight)
            if getattr(mixer, "qkv_temporal", None) is not None:
                mixer.qkv_temporal.zero_()
                mixer.qkv_temporal[0].fill_(1.0)
            if getattr(mixer, "exclusive_shares", None) is not None:
                mixer.exclusive_shares.zero_()
            if block.mlp.time_mix is not None:
                block.mlp.time_mix.zero_()
            for branch in (block.mixer_norm, block.mlp_norm):
                if branch is not None:
                    branch.reset_parameters()
        for table in self.ngrams:
            torch.nn.init.zeros_(table.weight)
        if self.pairs is not None:
            torch.nn.init.zeros_(self.pairs.weight)
        if self.spelling is not None:  # at zero: what the spellings add starts at nothing
            torch.nn.init.zeros_(self.spelling.weight)
        if self.match_rows is not None:
            torch.nn.init.zeros_(self.match_rows.weight)
        if self.suggested is not None:  # at zero: a model that gains the suggestions predicts as it did
            torch.nn.init.zeros_(self.suggested.weight)
        if self.count_embed is not None:
            torch.nn.init.normal_(self.count_embed.weight, mean=0.0, std=0.02)
            self.count_gates.fill_(0.1)
        if self.count_out_gate is not None:
            torch.nn.init.zeros_(self.count_out_gate.weight)
            self.count_out_gate.bias.zero_()
            self.count_out_gate.bias[0] = 4.0
        if self.syntax_embed is not None:
            self.syntax_embed.weight.zero_()
        if self.in_context_resid_gates is not None:
            self.in_context_resid_gates.zero_()
            torch.nn.init.zeros_(self.in_context_gate.weight)
            torch.nn.init.constant_(self.in_context_gate.bias, -4.0)
        if self.state_tables is not None:
            torch.nn.init.zeros_(self.state_tables.rows.weight)
        if self.memory is not None:  # its rows at zero: a model that gains a memory predicts as it did
            for weight in (self.memory.query.weight, self.memory.keys_first, self.memory.keys_second):
                torch.nn.init.uniform_(weight, -s, s)
            torch.nn.init.zeros_(self.memory.values.weight)
        if self.ngram_proj is not None:  # not zero, so that the tables, starting at zero, get gradients through it
            bound = 3 ** 0.5 * self.ngram_proj.in_features ** -0.5
            torch.nn.init.uniform_(self.ngram_proj.weight, -bound, bound)
        self.resid_lambdas.fill_(1.0)
        self.x0_lambdas.fill_(0.1)
        for ve in self.value_embeds.values():
            torch.nn.init.uniform_(ve.weight, -s, s)
        for table in self.stem_embeds.values():
            torch.nn.init.zeros_(table.weight)
        if self.exit_router is not None:  # logits about one wide, and the bias where exit_share of them are above zero
            torch.nn.init.uniform_(self.exit_router.weight, -s, s)
            self.exit_bias.fill_(float(torch.special.ndtri(torch.tensor(self.config.exit_share, dtype=torch.float64))))
        self.cos, self.sin = self._rotary(self.rotary_seq_len, self.head_dim)

    def _rotary(self, seq_len, head_dim, base=10000):
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        freqs = torch.outer(torch.arange(seq_len, dtype=torch.float32), inv_freq)
        return freqs.cos()[None, :, None, :], freqs.sin()[None, :, None, :]

    def estimate_flops(self, sequence_len):
        """Estimated FLOPs per token (forward and backward), counting the head's two active parts."""
        excluded = (self.transformer.wte.weight.numel() + sum(ve.weight.numel() for ve in self.value_embeds.values())
                    + sum(table.weight.numel() for table in self.stem_embeds.values())
                    + sum(table.weight.numel() for table in self.ngrams)
                    + (self.pairs.weight.numel() if self.pairs is not None else 0)
                    + (self.spelling.weight.numel() if self.spelling is not None else 0)
                    + (self.match_rows.weight.numel() if self.match_rows is not None else 0)
                    + (self.suggested.weight.numel() if self.suggested is not None else 0)
                    + (self.count_embed.weight.numel() if self.count_embed is not None else 0)
                    + (self.count_gates.numel() if self.count_gates is not None else 0)
                    + (sum(p.numel() for p in self.count_out_gate.parameters())
                       if self.count_out_gate is not None else 0)
                    + (self.syntax_embed.weight.numel() if self.syntax_embed is not None else 0)
                    + (self.in_context_resid_gates.numel() if self.in_context_resid_gates is not None else 0)
                    + (sum(p.numel() for p in self.in_context_gate.parameters())
                       if self.in_context_gate is not None else 0)
                    + (self.state_tables.rows.weight.numel() if self.state_tables is not None else 0)
                    + (self.memory.values.weight.numel() if self.memory is not None else 0)
                    + self.resid_lambdas.numel() + self.x0_lambdas.numel()
                    + sum(p.numel() for p in self.lm_head.parameters()) - self.lm_head.active_weight_count()
                    # the blocks of hashed MLPs that a token does not use
                    + sum((block.mlp.c_fc.weight.numel() + block.mlp.c_proj.weight.numel())
                          * (block.mlp.blocks - block.mlp.active) // block.mlp.blocks
                          for block in self.transformer.h if isinstance(block.mlp, HashedMLP)))
        attn = [12 * self.config.n_head * self.head_dim * min(window, sequence_len)
                if isinstance(block.attn, CausalSelfAttention) else 0
                for block, window in zip(self.transformer.h, self.windows)]
        flops = 6 * (sum(p.numel() for p in self.parameters()) - excluded) + sum(attn)
        if self.config.exit_layer:  # the blocks after exit_layer, for the share of the tokens that go on, each time
            times = self.config.exit_share * self.config.deep_loops
            for block, attention in zip(self.transformer.h[self.config.exit_layer:], attn[self.config.exit_layer:]):
                active = sum(p.numel() for p in block.parameters())
                if isinstance(block.mlp, HashedMLP):
                    active -= ((block.mlp.c_fc.weight.numel() + block.mlp.c_proj.weight.numel())
                               * (block.mlp.blocks - block.mlp.active) // block.mlp.blocks)
                flops += (times - 1) * (6 * active + attention)
        return flops

    def dense_parameters(self):
        """Every parameter but the tables, whose gradients are sparse."""
        return [p for name, p in self.named_parameters() if not name.startswith(SPARSE)]

    def setup_optimizer(self, unembedding_lr, embedding_lr, matrix_lr, weight_decay, adam_betas, scalar_lr,
                        router_lr_scale=1.0, equilibrate=False, muon_beta2=0.80):
        scale = (self.config.n_embd / 768) ** -0.5  # AdamW learning rates scale with 1/sqrt(width), tuned at 768
        adam = dict(kind="adamw", betas=adam_betas, eps=1e-10, weight_decay=0.0)
        if router_lr_scale == 1.0:  # one group for the head, as in the checkpoints made before the router's own rate
            head = [dict(adam, params=[*self.lm_head.router.parameters(), *self.lm_head.tails.parameters()],
                         lr=unembedding_lr * scale)]
        else:
            head = [dict(adam, params=list(self.lm_head.router.parameters()),
                         lr=unembedding_lr * scale * router_lr_scale),
                    dict(adam, params=list(self.lm_head.tails.parameters()), lr=unembedding_lr * scale)]
        # the small weights in the blocks that learn by Adam with the per-layer scalars, not by Muon
        decays = [p for name, p in self.transformer.h.named_parameters() if small_block_weight(name)]
        if self.lm_head.log_slope is not None:
            decays.append(self.lm_head.log_slope)
        if self.exit_router is not None:
            decays += [self.exit_router.weight, self.exit_bias]   # the bias has no gradient: balance_exits sets it
        if self.count_out_gate is not None:
            decays.extend(self.count_out_gate.parameters())
        if self.in_context_gate is not None:
            decays.extend(self.in_context_gate.parameters())
        groups = head + [
            dict(adam, params=list(self.transformer.wte.parameters())
                 + (list(self.spelling.parameters()) if self.spelling is not None else [])
                 + (list(self.count_embed.parameters()) if self.count_embed is not None else [])
                 + (list(self.syntax_embed.parameters()) if self.syntax_embed is not None else []),
                 lr=embedding_lr * scale),
            *([dict(adam, kind="sparse_adam", params=[self.pairs.weight], lr=embedding_lr * scale)]
              if self.pairs is not None else []),
            *([dict(adam, kind="sparse_adam", params=[self.memory.values.weight], lr=embedding_lr * scale)]
              if self.memory is not None else []),
            *([dict(adam, kind="sparse_adam", params=[table.weight for table in self.stem_embeds.values()],
                    lr=embedding_lr * scale)] if self.stem_embeds else []),
            dict(adam, params=list(self.value_embeds.parameters()), lr=embedding_lr * scale),
            dict(adam, params=[self.resid_lambdas] + decays, lr=scalar_lr * 0.01),
            dict(adam, params=[self.x0_lambdas]
                 + ([self.count_gates] if self.count_gates is not None else [])
                 + ([self.in_context_resid_gates] if self.in_context_resid_gates is not None else []),
                 lr=scalar_lr, betas=(0.96, 0.95)),
        ]
        # The hashed MLPs' blocks learn by Adam on the blocks a batch used, each element by about the step that Muon
        # gives an element of a matrix as wide as the model, and decaying by as much a step as Muon's weights do:
        # Muon's work grows with every weight it orthogonalizes, so on blocks many times an MLP's weights it would
        # cost an update more than the blocks' computation does.
        blocks = [p for p in self.transformer.h.parameters() if p.dim() > 2]
        if blocks:
            ratio = self.config.n_embd ** 0.5   # Muon's rate over the blocks'
            groups.append(dict(adam, kind="block_adamw", params=blocks, lr=matrix_lr / ratio,
                               weight_decay=weight_decay * ratio, weight_decay_scale=ratio))
        matrices = [p for name, p in self.transformer.h.named_parameters()
                    if not small_block_weight(name) and p.dim() == 2]
        if self.ngram_proj is not None:
            matrices.append(self.ngram_proj.weight)
        if self.memory is not None:
            matrices += [self.memory.query.weight, self.memory.keys_first, self.memory.keys_second]
        for shape in sorted({p.shape for p in matrices}):
            groups.append(dict(kind="muon", params=[p for p in matrices if p.shape == shape], lr=matrix_lr,
                               momentum=0.95, ns_steps=5, beta2=muon_beta2, weight_decay=weight_decay,
                               equilibrate=equilibrate))
        assert sum(len(group["params"]) for group in groups) == \
            len(self.dense_parameters()) + (self.pairs is not None) + (self.memory is not None) + len(self.stem_embeds)
        optimizer = MuonAdamW(groups)
        for group in optimizer.param_groups:
            group["initial_lr"] = group["lr"]
        return optimizer

    def configure(self, tokenizer):
        """Make what the model knows of its tokens' spellings from the tokenizer's vocabulary (spelling.py): which
        tokens the pair tables read as one, each token's byte trigrams, and each token's place in the head's groups.
        Done before weights are loaded, which bring the spelling buffers with them."""
        self.configure_syntax(tokenizer)
        if not (self.config.spelling_groups or self.config.spelling_trigrams or self.config.output_spelling):
            return
        pieces, special = spelling.vocabulary(tokenizer)
        if self.config.spelling_groups:
            self.pair_ids.copy_(torch.tensor(spelling.spelling_groups(pieces, special)))
        if self.spelling is not None:
            rows, offsets = spelling.spelling_bags(pieces, special, self.config.spelling_trigrams)
            self.spelling_rows = torch.tensor(rows, dtype=torch.long)
            self.spelling_offsets.copy_(torch.tensor(offsets))
        if self.config.output_spelling:
            self.lm_head.places.copy_(torch.tensor(spelling.output_places(pieces, special)))

    def configure_syntax(self, tokenizer):
        """Prepare the exact vocabulary bytes used by the syntax automaton."""
        if self.syntax_embed is not None:
            if tokenizer.vocab != self.config.vocab_size:
                raise ValueError("the tokenizer vocabulary size does not match the model")
            self.syntax_vocab = SyntaxVocabulary(tokenizer)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # the trigrams of a vocabulary are as many as it has: the buffer takes the saved size
        if self.spelling is not None and prefix + "spelling_rows" in state_dict:
            self.spelling_rows = torch.empty_like(state_dict[prefix + "spelling_rows"])
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def _spelling_embed(self, idx):
        if idx.device.type == "meta" or self.spelling.weight.device.type == "meta" or self.spelling_rows.numel() == 0:
            return F.embedding(idx, self.spelling(self.spelling_rows, self.spelling_offsets))
        if idx.numel() == 0:
            if torch.is_grad_enabled() and self.spelling.weight.requires_grad:
                return F.embedding(
                    idx, self.spelling(self.spelling_rows[:0], self.spelling_offsets.new_zeros((self.config.vocab_size + 1,)))
                )
            return self.spelling.weight.new_zeros((*idx.shape, self.spelling.weight.size(1)))
        if idx.numel() == 1:
            tok = int(idx.item())
            start = int(self.spelling_offsets[tok].item())
            end = int(self.spelling_offsets[tok + 1].item())
            if end <= start:
                if torch.is_grad_enabled() and self.spelling.weight.requires_grad:
                    return self.spelling(
                        self.spelling_rows[:0], self.spelling_offsets.new_zeros((2,))
                    ).view(*idx.shape, -1)
                return self.spelling.weight.new_zeros((*idx.shape, self.spelling.weight.size(1)))
            return self.spelling(
                self.spelling_rows[start:end], self.spelling_offsets.new_tensor([0, end - start])
            ).view(*idx.shape, -1)
        uniq, inv = idx.unique(return_inverse=True)
        if uniq.numel() >= self.config.vocab_size // 2:
            return F.embedding(idx, self.spelling(self.spelling_rows, self.spelling_offsets))
        starts = self.spelling_offsets.index_select(0, uniq)
        ends = self.spelling_offsets.index_select(0, uniq + 1)
        lens = ends - starts
        total = int(lens.sum().item())
        if total == 0:
            return F.embedding(inv, self.spelling(self.spelling_rows[:0], lens.new_zeros((uniq.numel() + 1,))))
        offs = lens.new_zeros((uniq.numel() + 1,))
        torch.cumsum(lens, 0, out=offs[1:])
        base = torch.repeat_interleave(starts, lens)
        within = torch.arange(total, device=idx.device, dtype=lens.dtype) - torch.repeat_interleave(offs[:-1], lens)
        rows = self.spelling_rows.index_select(0, base + within)
        return F.embedding(inv, self.spelling(rows, offs))

    def embed(self, idx, pairs_of, syntax_rows=None):
        """The normalized input of the blocks at idx's positions: the token's embedding, its pair's features in the
        pair tables (of `pairs_of`, whose last positions are idx's: the token before each and the token) and the mean
        of its spelling's byte trigrams. With syntax features, add the sum of the field embeddings for the bytes
        read through each token."""
        x = self.transformer.wte(idx)
        if self.pairs is not None:
            read = self.pair_ids[pairs_of] if self.config.spelling_groups else pairs_of
            rows = pair_rows(read, self.config.pair_buckets, self.config.vocab_size)[:, -idx.size(1):]
            pair_features = self.pairs(rows).flatten(-2)
            if self.pair_sign_table is not None:
                sign_idx = pair_sign_rows(read, self.config.vocab_size)[:, -idx.size(1):]
                pair_features = pair_features * self.pair_sign_table[sign_idx].to(pair_features.dtype)
            x = x + pair_features
        if self.spelling is not None:
            x = x + self._spelling_embed(idx)
        if self.syntax_embed is not None:
            if syntax_rows is None:
                if self.syntax_vocab is None:
                    raise RuntimeError("syntax features require model.configure(tokenizer)")
                syntax_rows = self.syntax_vocab.rows(idx)
            feature = F.embedding_bag(syntax_rows.flatten(0, 1), self.syntax_embed.weight, mode="sum")
            x = x + feature.reshape_as(x)
        return norm(x)

    def _count_hint_from_candidates(self, toks, wts):
        B, T, m = toks.shape
        offsets = torch.arange(0, B * T * m, m, device=toks.device)
        rows = F.embedding_bag(toks.reshape(-1), self.count_embed.weight, offsets, mode="sum",
                               per_sample_weights=wts.reshape(-1).to(self.count_embed.weight.dtype))
        return norm(rows).view(B, T, -1)

    def count_hint(self, idx, last=False):
        if self.count is None:
            raise RuntimeError("a model with count_table=True requires a CountTable attached at model.count")
        with torch.no_grad():
            toks, wts = self.count.candidates(idx, last=last)
        return self._count_hint_from_candidates(toks, wts)

    def _count_hint_and_payload(self, idx, last=False):
        if self.count is None:
            raise RuntimeError("a model with count_table=True requires a CountTable attached at model.count")
        with torch.no_grad():
            toks, probs = self.count.candidates(idx, raw=True, last=last)
            if last and toks.size(0) == 1 and probs.device.type == "cpu":
                p_norm, S, count_feats = normalize_count_probs_and_features_step(probs)
            else:
                p_norm, S = normalize_count_probs(probs)
                count_feats = count_output_features(p_norm, S)
            hint_toks = toks.reshape(toks.shape[0], toks.shape[1], -1)
            hint_wts = (probs / COUNT_ORDERS).reshape(probs.shape[0], probs.shape[1], -1)
        hint = self._count_hint_from_candidates(hint_toks, hint_wts)
        return hint, (toks, p_norm, S, count_feats)

    def _count_output_alpha(self, x_head, count_feats):
        gate_in = torch.cat([x_head, count_feats.to(x_head.dtype)], dim=-1)
        gate_probs = F.softmax(self.count_out_gate(gate_in).to(torch.float64), dim=-1)
        return self.config.count_output_max_weight * gate_probs[..., 1:]

    def _in_context_lambda(self, x_head, order, ic_feats, mix_dtype):
        lam = ((order > 0).to(x_head.dtype) * self.config.in_context_max_weight
               * torch.sigmoid(self.in_context_gate(torch.cat([x_head, ic_feats.to(x_head.dtype)], dim=-1))[..., 0]))
        return lam.to(mix_dtype)

    def _in_context_hint(self, cand_toks, cand_probs, matched):
        """Weighted sum of token embeddings for top-k in-context suffix continuations, zeroed where unmatched."""
        B, T, m = cand_toks.shape
        offsets = torch.arange(0, B * T * m, m, device=cand_toks.device)
        rows = F.embedding_bag(
            cand_toks.reshape(-1),
            self.transformer.wte.weight,
            offsets,
            mode="sum",
            per_sample_weights=cand_probs.reshape(-1).to(self.transformer.wte.weight.dtype),
        )
        return (norm(rows) * matched.reshape(-1, 1).to(rows.dtype)).view(B, T, -1)

    def _effective_window(self, layer_idx):
        window = self.windows[layer_idx]
        if self.training and self.attention_window is not None:
            return min(window, self.attention_window)
        return window

    def _states(self, idx, targets=None):
        """Final normalized hidden states, (B, T, n_embd), and optional in-context cache scan payload."""
        B, T = idx.size()
        cos_sin = self.cos[:, :T], self.sin[:, :T]
        x = self.embed(idx, idx)
        added = [table(ngram_rows(idx, order, self.config.ngram_rows, self.config.vocab_size))
                 for order, table in zip(self.config.ngram_orders, self.ngrams)]
        if self.match_rows is not None:
            rows, found = match_rows(idx, self.config.match_bos, self.config.match_table, self.config.vocab_size)
            added.append(self.match_rows(rows) * found[..., None])
        if self.suggested is not None:
            if self.suggest is None:
                raise RuntimeError("a model that reads a corpus index's suggestions needs one (model.suggest)")
            rows, found = suggestion_rows(*self.suggest(idx))
            added.append(self.suggested(rows) * found[..., None])
        if self.ngram_proj is not None:
            added = [self.ngram_proj(sum(added))]
        for rows in added:
            x = x + rows
        hint = None
        count_payload = None
        if self.count_embed is not None:
            if self.count_out_gate is not None:
                hint, count_payload = self._count_hint_and_payload(idx)
            else:
                hint = self.count_hint(idx)
        if hint is not None:
            x = x + self.count_gates[0] * hint
        ic_hint = None
        ic_payload = None
        if self.in_context_resid_gates is not None:
            with torch.no_grad():
                order, total, top, _, target_prob, cand_toks, cand_probs = scan_targets(
                    idx, self.config.in_context_bos, self.config.in_context_order, y=targets, top_k=DEFAULT_TOP_K
                )
                ic_feats = cache_features(order, total, top, self.config.in_context_order)
            ic_hint = self._in_context_hint(cand_toks, cand_probs, order > 0)
            ic_payload = (order, ic_feats, target_prob)
            x = x + self.in_context_resid_gates[0] * ic_hint
        x0 = x
        mid = self.config.n_layer // 2
        min_key = doc_starts(idx, self.config.doc_bos) if self.config.doc_mask else None
        for i, block in enumerate(self.transformer.h[:self.config.exit_layer or self.config.n_layer]):
            x = residual_mix(x, x0, self.resid_lambdas[i], self.x0_lambdas[i])
            if hint is not None and i == mid:
                x = x + self.count_gates[1] * hint
            if ic_hint is not None and i == mid:
                x = x + self.in_context_resid_gates[1] * ic_hint
            ve = self.value_embeds[str(i)](idx) if str(i) in self.value_embeds else None
            stem = self.stem_embeds[str(i)](idx) if str(i) in self.stem_embeds else None
            x = block(x, ve, cos_sin, self._effective_window(i), idx, stem=stem, min_key=min_key)
            if self.memory is not None and i == self.config.memory_layer:
                x = x + self.memory(norm(x))
        if self.config.exit_layer:
            x = self.deep(x, x0, idx, hint, ic_hint)
        if hint is not None:
            x = x + self.count_gates[2] * hint
        if ic_hint is not None:
            x = x + self.in_context_resid_gates[2] * ic_hint
        x = norm(x)
        x = x if self.state_tables is None else x + self.state_tables(x)
        return x, count_payload, ic_payload

    def states(self, idx):
        """The final normalized hidden states, (B, T, n_embd), from which the head predicts: with state tables, what
        they add is in them."""
        return self._states(idx)[0]

    def exit_scores(self, x):
        """The router's logit at each position of x (B, T, C), from that position's state alone and without its bias:
        above minus the bias, the token goes on through the blocks after exit_layer."""
        return self.exit_router(norm(x)).squeeze(-1)

    def deep(self, x, x0, idx, hint, ic_hint=None):
        """x (B, T, C) after the blocks after exit_layer: each row's tokens that go on, in their order, read those
        blocks deep_loops times as a row of their own, at positions 0, 1, ... of it, and the others keep x."""
        B, T, _ = x.shape
        if self.exit_router is not None:
            scores = self.exit_scores(x)
            if self.training:
                self.exit_tally.append(scores.detach().flatten())
            logits = scores + self.exit_bias
            on = logits > 0
        else:
            logits, on = None, torch.ones(B, T, dtype=torch.bool)
        counts = on.sum(1)
        # at least one position, so that the deep blocks still get gradients if no token went on
        width = max(int(counts.max()), 1)
        # each row's positions that go on, first and in order; after them, padding that holds zeros
        order = torch.argsort((~on).to(torch.uint8), dim=1, stable=True)[:, :width]
        rows = torch.arange(B)[:, None].expand(B, width)
        real = torch.arange(width)[None, :] < counts[:, None]
        pad = ~real[..., None]
        start, h0 = x[rows, order].masked_fill(pad, 0.0), x0[rows, order].masked_fill(pad, 0.0)
        deep_idx = idx[rows, order].masked_fill(~real, 0)
        deep_hint = hint[rows, order].masked_fill(pad, 0.0) if hint is not None else None
        deep_ic_hint = ic_hint[rows, order].masked_fill(pad, 0.0) if ic_hint is not None else None
        if self.config.doc_mask:
            doc_id = (idx == self.config.doc_bos).cumsum(dim=1)
            deep_doc = doc_id[rows, order]
            is_start = torch.zeros((B, width), dtype=torch.bool, device=idx.device)
            is_start[:, 0] = True
            if width > 1:
                is_start[:, 1:] = (deep_doc[:, 1:] != deep_doc[:, :-1]) | (~real[:, 1:])
            pos = torch.arange(width, device=idx.device, dtype=torch.int64)[None, :]
            deep_min_key = torch.where(is_start, pos, 0).cummax(dim=1).values
        else:
            deep_min_key = None
        cos_sin = self.cos[:, :width], self.sin[:, :width]
        h, mid = start, self.config.n_layer // 2
        for loop in range(self.config.deep_loops):
            for i in range(self.config.exit_layer, self.config.n_layer):
                h = residual_mix(h, h0, self.resid_lambdas[i], self.x0_lambdas[i])
                if deep_hint is not None and i == mid and loop == 0:
                    h = h + self.count_gates[1] * deep_hint
                if deep_ic_hint is not None and i == mid and loop == 0:
                    h = h + self.in_context_resid_gates[1] * deep_ic_hint
                ve = self.value_embeds[str(i)](deep_idx).masked_fill(pad, 0.0) if str(i) in self.value_embeds else None
                stem = (self.stem_embeds[str(i)](deep_idx).masked_fill(pad, 0.0)
                        if str(i) in self.stem_embeds else None)
                h = self.transformer.h[i](h, ve, cos_sin, self._effective_window(i), deep_idx, stem=stem,
                                          min_key=deep_min_key)
        out = h
        if logits is not None:  # h as it is, but the router learns how going on moved the loss
            gate = torch.sigmoid(logits[rows, order])[..., None]
            out = h + (gate - gate.detach()) * (h - start)
        out = x.index_put((rows[real], order[real]), out[real])
        return out if counts.any() else out + 0.0 * h.sum()

    @torch.no_grad()
    def balance_exits(self, update=True):
        """After an update: give the share of the tokens that training read since the last call that went on (None if
        it read none or there is no router), and with `update`, set the router's bias where it would have let on
        exit_share of them, as their scores were then. Of the two biases at the scores' quantile, one letting on the
        tokens that score it and one not, it takes the one whose share is nearer."""
        tally, self.exit_tally = self.exit_tally, []
        if self.exit_router is None or not tally:
            return None
        scores = torch.cat(tally)
        share = float((scores + self.exit_bias > 0).float().mean())
        if update:
            below = -torch.quantile(scores, 1 - self.config.exit_share)
            biases = [below, torch.nextafter(below, torch.tensor(float("inf")))]
            self.exit_bias.copy_(min(biases, key=lambda bias: abs(float((scores + bias > 0).float().mean())
                                                                    - self.config.exit_share)))
        return share

    def forward(self, idx, targets=None, reduction="mean", hidden=False):
        """Log-probabilities of every next token (no targets) or the loss of the targets; with hidden, also the final
        normalized hidden states, which the gate of parts.py reads."""
        if self.count_out_gate is None and self.in_context_gate is None:
            x = self.states(idx)
            out = self.lm_head(x, targets, reduction)
            return (out, x) if hidden else out
        x, count_payload, ic_payload = self._states(idx, targets=targets)
        with torch.autocast(x.device.type, enabled=False):
            head_dtype = self.lm_head.router.weight.dtype
            x_head = x.to(head_dtype)
            mix_dtype = torch.float64 if head_dtype == torch.float64 else torch.float32
            if targets is None:
                out = self.lm_head(x_head, None, reduction).to(mix_dtype)
                if self.count_out_gate is not None:
                    toks, p_norm, S, count_feats = count_payload
                    alpha = self._count_output_alpha(x_head, count_feats)
                    out = mix_count_logprobs(out, alpha, toks, p_norm, S)
                if self.in_context_gate is not None:
                    order, ic_feats, _ = ic_payload
                    lam_mix = self._in_context_lambda(x_head, order, ic_feats, mix_dtype)
                    out = mix_logprobs(idx, lam_mix, out, self.config.in_context_bos,
                                       self.config.in_context_order)
            else:
                if reduction not in ("none", "sum", "mean"):
                    raise ValueError(f"unsupported reduction: {reduction!r}")
                target_grid = targets.view(idx.shape)
                nll = self.lm_head(x_head, target_grid, reduction="none").to(mix_dtype).view(idx.shape)
                valid = target_grid != -1
                # Decouple output-mixture gates from upstream NLLs and x_head when gradients are enabled so the neural
                # backbone learns from pure neural NLL without mixture gradient starvation while keeping exact NLLs.
                grad = torch.is_grad_enabled()
                gate_x = x_head.detach() if grad else x_head
                grad_terms = [nll] if grad else ()
                if self.count_out_gate is not None:
                    toks, p_norm, S, count_feats = count_payload
                    alpha = self._count_output_alpha(gate_x, count_feats)
                    nll = mix_count_target_nll(nll.detach() if grad else nll, alpha, toks, p_norm, S,
                                               target_grid, valid=valid)
                    if grad and self.in_context_gate is not None:
                        grad_terms.append(nll)
                if self.in_context_gate is not None:
                    order, ic_feats, target_prob = ic_payload
                    lam_mix = self._in_context_lambda(gate_x, order, ic_feats, mix_dtype)
                    nll = mix_target_nll(nll.detach() if grad else nll, lam_mix, target_prob, valid=valid)
                if grad_terms:
                    nll = _CombineGrads.apply(nll, *grad_terms)
                losses = nll.reshape(-1)
                if reduction == "none":
                    out = losses
                elif reduction == "sum":
                    out = losses.sum()
                else:
                    out = losses.sum() / valid.sum()
        return (out, x) if hidden else out

    @torch.no_grad()
    def next_token_logprobs(self, prefix_ids):
        """Log-probabilities (vocab_size,) for the token following a non-empty 1D prefix."""
        if isinstance(prefix_ids, torch.Tensor):
            if prefix_ids.ndim != 1:
                raise ValueError(f"prefix_ids tensor must be 1D, got shape {tuple(prefix_ids.shape)}")
            ids = prefix_ids.tolist()
        else:
            ids = list(prefix_ids)
        if not ids:
            raise ValueError("prefix_ids must be non-empty")
        window = ids[-self.config.sequence_len:]
        return self(torch.tensor([window], dtype=torch.long))[0, -1].float()

    def steps(self):
        """Whether cached generation supports the configured modules."""
        return not (len(self.ngrams) or self.match_rows is not None or self.suggested is not None
                    or self.state_tables is not None or self.memory is not None)

    def _step_target_logprob_mixed(self, x, target, count_payload, ic_match):
        head_dtype = self.lm_head.router.weight.dtype
        x_head = x if x.dtype == head_dtype else x.to(head_dtype)
        mix_dtype = torch.float64 if head_dtype == torch.float64 else torch.float32
        target_lp = self.lm_head.target_logprob(x_head, target)
        lp_val = float(target_lp.item())
        if self.count_out_gate is not None:
            toks, p_norm, S, count_feats = count_payload
            alpha = self._count_output_alpha(x_head, count_feats)
            if x_head.device.type == "cpu":
                lp_val = mix_count_target_logprob_step(lp_val, alpha, toks, p_norm, S, target)
            else:
                nll = mix_count_target_nll(
                    (-target_lp.to(mix_dtype)).view(1, 1),
                    alpha,
                    toks,
                    p_norm,
                    S,
                    torch.tensor([[target]], dtype=torch.long, device=x.device),
                )
                lp_val = float((-nll[0, 0]).item())
        if self.in_context_gate is not None:
            if ic_match is not None and ic_match.order > 0:
                h_gate = x_head[0, 0]
                feats = ic_match.features(self.config.in_context_order).to(h_gate.dtype)
                lam = float(self.config.in_context_max_weight
                            * torch.sigmoid(self.in_context_gate(torch.cat([h_gate, feats], dim=-1)))[0].item())
                lp_val = mix_target_logprob(lp_val, lam, ic_match.counts, ic_match.total, target)
        return lp_val

    @torch.no_grad()
    def step(self, token, cache, logits=True, target=None):
        """The log-probabilities of the token after `token` (vocab_size,) and the final normalized hidden state
        (n_embd,), with `token` read at a row's next position: as forward gives them at the last position of the row
        read whole, but from what the row's earlier positions left in `cache` (a dict, empty at the row's start, that
        this method keeps), so that a token costs one position's computation. Only a model that steps reads so.
        When `logits=False` and `target` is None, updates all caches and returns `(None, h)` without evaluating the
        vocabulary head. When `logits=False` and `target` is a token id, evaluates only `target`'s head group (and any
        built-in output mixtures for `target`) and returns `(float_logp, h)`."""
        if not self.steps():
            raise NotImplementedError("a model with these tables or a memory reads a row whole")
        if target is not None:
            if logits:
                raise ValueError("target requires logits=False")
            if isinstance(target, bool) or not isinstance(target, int) or target < 0 or target >= self.config.vocab_size:
                raise ValueError("target outside the vocabulary")
        position = cache.get("position", 0)
        idx = torch.tensor([[token]])
        # the pair of the token before (none at the row's start) and the token
        pair = idx if position == 0 else torch.tensor([[cache["previous"], token]])
        syntax_rows = None
        if self.syntax_embed is not None:
            if self.syntax_vocab is None:
                raise RuntimeError("syntax features require model.configure(tokenizer)")
            syntax_rows, cache["syntax"] = self.syntax_vocab.step(idx, cache.get("syntax"))
        x = self.embed(idx, pair, syntax_rows)
        hint = None
        count_payload = None
        if self.count_embed is not None:
            if self.count is None:
                raise RuntimeError("a model with count_table=True requires a CountTable attached at model.count")
            history = (*cache.get("count_tokens", ()), token)[-self.count.history_length:]
            cache["count_tokens"] = history
            if self.count_out_gate is not None and (logits or target is not None):
                hint, count_payload = self._count_hint_and_payload(torch.tensor([history]), last=True)
            else:
                hint = self.count_hint(torch.tensor([history]), last=True)
            x = x + self.count_gates[0] * hint
        ic_match = None
        ic_hint = None
        if self.in_context_resid_gates is not None:
            ic = cache.get("in_context")
            if ic is None:
                ic = IncrementalSuffixCache(self.config.in_context_order, self.config.in_context_bos)
                cache["in_context"] = ic
            ic_match = ic.advance(token)
            if ic_match.order > 0:
                toks, probs = ic_match.top_k(DEFAULT_TOP_K)
                cand_toks = torch.tensor(toks, dtype=torch.long, device=x.device)
                cand_probs = torch.tensor(probs, dtype=torch.float32, device=x.device).to(self.transformer.wte.weight.dtype)
                offsets = torch.zeros(1, dtype=torch.long, device=x.device)
                rows = F.embedding_bag(cand_toks, self.transformer.wte.weight, offsets, mode="sum",
                                       per_sample_weights=cand_probs)
                ic_hint = norm(rows).view(1, 1, -1)
                x = x + self.in_context_resid_gates[0] * ic_hint
        x0 = x
        cos_sin = self.cos[:, position:position + 1], self.sin[:, position:position + 1]
        layers = cache.get("layers")
        if layers is None:
            layers = [{} for _ in self.transformer.h]
            cache["layers"] = layers
        mid = self.config.n_layer // 2
        shallow = self.config.exit_layer or self.config.n_layer
        doc_id = cache.get("doc_id", 0)
        reset_doc = self.config.doc_mask and token == self.config.doc_bos
        if reset_doc:
            doc_id += 1
            cache["doc_id"] = doc_id
        for i, block in enumerate(self.transformer.h[:shallow]):
            x = residual_mix(x, x0, self.resid_lambdas[i], self.x0_lambdas[i])
            if hint is not None and i == mid:
                x = x + self.count_gates[1] * hint
            if ic_hint is not None and i == mid:
                x = x + self.in_context_resid_gates[1] * ic_hint
            ve = self.value_embeds[str(i)](idx) if str(i) in self.value_embeds else None
            stem = self.stem_embeds[str(i)](idx) if str(i) in self.stem_embeds else None
            x = block.step(x, ve, cos_sin, self._effective_window(i), layers[i], idx, stem=stem, reset_doc=reset_doc)
        if self.config.exit_layer and (self.exit_router is None or (self.exit_scores(x) + self.exit_bias)[0, 0] > 0):
            # the next position of the row of the tokens that went on, one set of caches for each time through
            at = cache.get("deep_position", 0)
            deep_cos_sin = self.cos[:, at:at + 1], self.sin[:, at:at + 1]
            loops = cache.get("deep")
            if loops is None:
                loops = [[{} for _ in range(shallow, self.config.n_layer)] for _ in range(self.config.deep_loops)]
                cache["deep"] = loops
            deep_reset = self.config.doc_mask and ("deep_doc_id" in cache and cache["deep_doc_id"] != doc_id)
            if self.config.doc_mask:
                cache["deep_doc_id"] = doc_id
            h = x
            for caches in loops:
                for i in range(shallow, self.config.n_layer):
                    h = residual_mix(h, x0, self.resid_lambdas[i], self.x0_lambdas[i])
                    if hint is not None and i == mid and caches is loops[0]:
                        h = h + self.count_gates[1] * hint
                    if ic_hint is not None and i == mid and caches is loops[0]:
                        h = h + self.in_context_resid_gates[1] * ic_hint
                    ve = self.value_embeds[str(i)](idx) if str(i) in self.value_embeds else None
                    stem = self.stem_embeds[str(i)](idx) if str(i) in self.stem_embeds else None
                    h = self.transformer.h[i].step(h, ve, deep_cos_sin, self._effective_window(i), caches[i - shallow],
                                                   idx, stem=stem, reset_doc=deep_reset)
            x = h
            cache["deep_position"] = at + 1
        if hint is not None:
            x = x + self.count_gates[2] * hint
        if ic_hint is not None:
            x = x + self.in_context_resid_gates[2] * ic_hint
        x = norm(x)
        cache["position"], cache["previous"] = position + 1, token
        h = x[0, 0]
        if not logits:
            if target is None:
                return None, h
            if self.count_out_gate is None and self.in_context_gate is None:
                return float(self.lm_head.target_logprob(x, target).item()), h
            if torch.is_autocast_enabled(x.device.type):
                with torch.autocast(x.device.type, enabled=False):
                    return self._step_target_logprob_mixed(x, target, count_payload, ic_match), h
            return self._step_target_logprob_mixed(x, target, count_payload, ic_match), h
        if self.count_out_gate is None and self.in_context_gate is None:
            return self.lm_head(x)[0, 0], h
        with torch.autocast(x.device.type, enabled=False):
            head_dtype = self.lm_head.router.weight.dtype
            x_head = x.to(head_dtype)
            mix_dtype = torch.float64 if head_dtype == torch.float64 else torch.float32
            logp = self.lm_head(x_head)[0, 0].to(mix_dtype)
            if self.count_out_gate is not None:
                toks, p_norm, S, count_feats = count_payload
                alpha = self._count_output_alpha(x_head, count_feats)[0, 0]
                logp = mix_count_logprobs(logp, alpha, toks[0, 0], p_norm[0, 0], S[0, 0])
            if self.in_context_gate is not None:
                logp = logp.float()
                if ic_match is not None and ic_match.order > 0:
                    h_gate = x_head[0, 0]
                    feats = ic_match.features(self.config.in_context_order).to(h_gate.dtype)
                    lam = float(self.config.in_context_max_weight
                                * torch.sigmoid(self.in_context_gate(torch.cat([h_gate, feats], dim=-1)))[0].item())
                    logp = mix_vector_logprobs(logp, lam, ic_match.counts, ic_match.total)
        return logp, h


polar_express_coeffs = [
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
]


def muon_step_fused(stacked_grads, stacked_params, momentum_buffer, second_momentum_buffer,
                    momentum, lr, wd, beta2, ns_steps, red_dim, equilibrate=False):
    momentum_buffer.lerp_(stacked_grads, 1 - momentum)  # Nesterov momentum
    g = stacked_grads.lerp_(momentum_buffer, momentum)
    X = g
    if equilibrate:  # every row scaled to the norm that the rows have on average
        X = g * (g.norm(dim=(-2, -1), keepdim=True) / g.size(-2) ** 0.5 / g.norm(dim=-1, keepdim=True).clamp_min(1e-6))
    X = X / (X.norm(dim=(-2, -1), keepdim=True) * 1.02 + 1e-6)  # polar express orthogonalization
    if g.size(-2) > g.size(-1):
        for a, b, c in polar_express_coeffs[:ns_steps]:
            A = X.mT @ X
            X = a * X + X @ (b * A + c * (A @ A))
    else:
        for a, b, c in polar_express_coeffs[:ns_steps]:
            A = X @ X.mT
            X = a * X + (b * A + c * (A @ A)) @ X
    g = X
    v_mean = g.float().square().mean(dim=red_dim, keepdim=True)  # NorMuon variance reduction
    red_dim_size = g.size(red_dim)
    v_norm = (v_mean.sum(dim=(-2, -1), keepdim=True) * red_dim_size).sqrt()
    second_momentum_buffer.lerp_(v_mean.to(dtype=second_momentum_buffer.dtype), 1 - beta2)
    step_size = second_momentum_buffer.clamp_min(1e-10).rsqrt()
    v_norm_new = ((v_mean * red_dim_size) * step_size.float().square()).sum(dim=(-2, -1), keepdim=True).sqrt()
    g = g * (step_size * (v_norm / v_norm_new.clamp_min(1e-10))).to(g.dtype)
    mask = (g * stacked_params) >= 0  # cautious weight decay
    stacked_params.sub_(lr * g + lr * wd * stacked_params * mask)


class MuonAdamW(torch.optim.Optimizer):
    """Muon for the block matrices, Adam on the rows a batch used for the tables of token pairs and on the blocks a
    batch used for hashed MLPs, and AdamW (the fused CPU kernel) for everything else."""

    def __init__(self, param_groups):
        super().__init__(param_groups, defaults={})

    def _step_adamw(self, group):
        params, grads, exp_avgs, exp_avg_sqs, steps = [], [], [], [], []
        for p in group["params"]:
            if p.grad is None:
                continue
            state = self.state[p]
            if not state:
                state["step"] = torch.zeros((), dtype=torch.float32)
                state["exp_avg"] = torch.zeros_like(p)
                state["exp_avg_sq"] = torch.zeros_like(p)
            params.append(p)
            grads.append(p.grad)
            exp_avgs.append(state["exp_avg"])
            exp_avg_sqs.append(state["exp_avg_sq"])
            steps.append(state["step"])
        adamw(params, grads, exp_avgs, exp_avg_sqs, [], steps, fused=True, amsgrad=False,
              beta1=group["betas"][0], beta2=group["betas"][1], lr=group["lr"],
              weight_decay=group["weight_decay"], eps=group["eps"], maximize=False)

    def _step_sparse_adam(self, group):
        for p in group["params"]:
            if p.grad is None:
                continue
            state = self.state[p]
            if not state:
                state["step"] = 0
                state["exp_avg"] = torch.zeros_like(p)
                state["exp_avg_sq"] = torch.zeros_like(p)
            state["step"] += 1
            sparse_adam([p], [p.grad], [state["exp_avg"]], [state["exp_avg_sq"]], [state["step"]],
                        beta1=group["betas"][0], beta2=group["betas"][1], lr=group["lr"], eps=group["eps"],
                        maximize=False)

    def _step_block_adamw(self, group):
        """AdamW on the blocks (weight[i]) that the batch used, those with a gradient; the others keep their weights
        and state (including their own step counts) as they are."""
        for p in group["params"]:
            if p.grad is None:
                continue
            indices = p.grad.flatten(1).ne(0).any(1).nonzero(as_tuple=False).flatten().tolist()
            if not indices:
                continue
            state = self.state[p]
            if not state:
                state["step"] = torch.zeros(p.size(0), dtype=torch.float32)
                state["exp_avg"] = torch.zeros_like(p)
                state["exp_avg_sq"] = torch.zeros_like(p)
            adamw([p[i] for i in indices], [p.grad[i] for i in indices],
                  [state["exp_avg"][i] for i in indices], [state["exp_avg_sq"][i] for i in indices],
                  [], [state["step"][i] for i in indices], fused=True, amsgrad=False,
                  beta1=group["betas"][0], beta2=group["betas"][1], lr=group["lr"],
                  weight_decay=group["weight_decay"], eps=group["eps"], maximize=False)

    def _step_muon(self, group):
        params = group["params"]
        p = params[0]
        state = self.state[p]
        shape = p.shape
        if "momentum_buffer" not in state:
            state["momentum_buffer"] = torch.zeros(len(params), *shape, dtype=p.dtype)
        if "second_momentum_buffer" not in state:
            state_shape = (len(params), shape[-2], 1) if shape[-2] >= shape[-1] else (len(params), 1, shape[-1])
            state["second_momentum_buffer"] = torch.zeros(state_shape, dtype=p.dtype)
        red_dim = -1 if shape[-2] >= shape[-1] else -2
        stacked_grads = torch.stack([q.grad for q in params])
        stacked_params = torch.stack(params)
        muon_step_fused(stacked_grads, stacked_params, state["momentum_buffer"], state["second_momentum_buffer"],
                        group["momentum"], group["lr"] * max(1.0, shape[-2] / shape[-1]) ** 0.5,
                        group["weight_decay"], group["beta2"], group["ns_steps"], red_dim,
                        group.get("equilibrate", False))  # a checkpoint from before this choice has none
        torch._foreach_copy_(params, list(stacked_params.unbind(0)))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            if group["kind"] == "adamw":
                self._step_adamw(group)
            elif group["kind"] == "sparse_adam":
                self._step_sparse_adam(group)
            elif group["kind"] == "block_adamw":
                self._step_block_adamw(group)
            else:
                self._step_muon(group)
