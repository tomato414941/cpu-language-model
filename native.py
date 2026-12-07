"""Native kernels (native/*.c), built by native/build.sh for x86-64 CPUs with AVX2 (x86-64-v3), and called through
ctypes with the tensors' data pointers, so that they depend on neither Python's nor PyTorch's headers."""
import ctypes
from functools import cache
import os

import torch

_native = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "native", "libcpulm.so"))
_native.match_predict.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int,
                                   ctypes.c_void_p, ctypes.c_void_p]
_native.match_predict.restype = None


def match_predict(x, bos, minlen):
    """For every position of the rows of x, the token that followed the earlier occurrence of the match that ends
    there (-1 if none) and the match's length in tokens (0 if none); see native/match.c."""
    x = x.detach().contiguous().to(torch.int64)
    B, T = x.shape
    predicted = torch.empty((B, T), dtype=torch.int64)
    length = torch.empty((B, T), dtype=torch.int32)
    _native.match_predict(x.data_ptr(), B, T, bos, minlen, predicted.data_ptr(), length.data_ptr())
    return predicted, length

BUCKET_BYTES = 32  # native/ngram.c's Bucket
_pointer, _int, _int64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64
_native.ngram_update.argtypes = [_pointer, _int64, _int, _pointer, _pointer, _pointer, _int, _int, _int64]
_native.ngram_targets.argtypes = [_pointer, _int64, _int, _pointer, _int, _pointer, _pointer, _int, _int, _int64,
                                   _pointer, _pointer]
_native.ngram_distributions.argtypes = [_pointer, _int64, _int, _pointer, _int, _pointer, _int, _int, _int64,
                                         _pointer, _pointer]


def _tokens(x):
    x = x.detach()
    if x.is_neg():
        x = x.resolve_neg()
    return x.contiguous().to(torch.int64)


def ngram_update(tables, buckets, orders, unigram, x, y, bos):
    """Count every target after the contexts that end before it (targets below zero are skipped)."""
    x, y = _tokens(x), _tokens(y)
    _native.ngram_update(tables.data_ptr(), buckets, orders, unigram.data_ptr(), x.data_ptr(), y.data_ptr(),
                          x.shape[0], x.shape[1], bos)


def ngram_targets(tables, buckets, orders, unigram, vocab, x, y, bos):
    """The targets' interpolated log-probabilities (B, T) and the orders' features (B, T, orders)."""
    x, y = _tokens(x), _tokens(y)
    logp = torch.empty(x.shape, dtype=torch.float32)
    features = torch.empty(*x.shape, orders, dtype=torch.float32)
    _native.ngram_targets(tables.data_ptr(), buckets, orders, unigram.data_ptr(), vocab, x.data_ptr(),
                           y.data_ptr(), x.shape[0], x.shape[1], bos, logp.data_ptr(), features.data_ptr())
    return logp, features


def ngram_distributions(tables, buckets, orders, unigram, vocab, x, bos):
    """The interpolated log-probabilities of every token (B, T, vocab) and the orders' features (B, T, orders)."""
    x = _tokens(x)
    out = torch.empty(*x.shape, vocab, dtype=torch.float32)
    features = torch.empty(*x.shape, orders, dtype=torch.float32)
    _native.ngram_distributions(tables.data_ptr(), buckets, orders, unigram.data_ptr(), vocab, x.data_ptr(),
                                 x.shape[0], x.shape[1], bos, out.data_ptr(), features.data_ptr())
    return out, features

_native.corpus_index_sort.argtypes = [_pointer, _pointer, ctypes.c_int32]
_native.corpus_index_sort.restype = ctypes.c_int32
_native.corpus_index_shares.argtypes = [_pointer, _pointer, _int64, _pointer, _int, _pointer, _pointer, _int, _int,
                                        _int64, _int, _int, _int, _pointer, _pointer, _pointer, _pointer, _pointer]
_native.corpus_index_distributions.argtypes = [_pointer, _pointer, _int64, _pointer, _int, _pointer, _int, _int,
                                               _int64, _int, _int, _int, _pointer, _pointer, _pointer, _pointer]
_native.corpus_index_suggest.argtypes = [_pointer, _pointer, _int64, _pointer, _int, _pointer, _int, _int, _int64,
                                         _int, _int, _pointer, _pointer, _pointer]
_native.corpus_index_exact_shares.argtypes = [_pointer, _pointer, _int64, _int64, _pointer, _int, _pointer, _pointer,
                                              _int, _int, _int64, _int, _int, _pointer, _pointer, _pointer, _pointer,
                                              _pointer]


def corpus_index_sort(text, suffixes):
    """Fill `suffixes` (int32) with the suffix array of `text` (uint16), both numpy arrays (native/corpus_index.c)."""
    error = _native.corpus_index_sort(text.ctypes.data, suffixes.ctypes.data, len(text))
    if error:
        raise RuntimeError(f"libsais failed with {error}")


def corpus_index_shares(text, suffixes, first, vocab, x, y, bos, orders, samples, lowest, discounts):
    """What the corpus's counts give each target themselves and what they leave to the prediction's start, as
    logarithms under each setting (both (B, T, settings), float64), and the features (B, T, 2): a target's probability
    is counted + passed * p0, with p0 its probability under whatever the prediction starts from. `text`, `suffixes` and
    `first` are numpy arrays; a setting is its lowest order and its discounts by order (orders + 1 of them, the first
    unused)."""
    x, y = _tokens(x), _tokens(y)
    lowest = torch.as_tensor(lowest, dtype=torch.int32).contiguous()
    discounts = torch.as_tensor(discounts, dtype=torch.float32).contiguous().view(len(lowest), orders + 1)
    counted = torch.empty(*x.shape, len(lowest), dtype=torch.float64)
    passed = torch.empty(*x.shape, len(lowest), dtype=torch.float64)
    features = torch.empty(*x.shape, 2, dtype=torch.float32)
    _native.corpus_index_shares(text.ctypes.data, suffixes.ctypes.data, len(text), first.ctypes.data, vocab,
                            x.data_ptr(), y.data_ptr(), x.shape[0], x.shape[1], bos, orders, samples, len(lowest),
                            lowest.data_ptr(), discounts.data_ptr(), counted.data_ptr(), passed.data_ptr(),
                            features.data_ptr())
    return counted, passed, features


def corpus_index_suggest(text, suffixes, first, vocab, x, bos, orders, samples):
    """What the corpus suggests at each position of x (B, T): the token that most often followed the longest context
    that it holds (-1 if none), that context's length (0 if none) and the token's share of the occurrences counted."""
    x = _tokens(x)
    predicted = torch.empty(x.shape, dtype=torch.int64)
    length = torch.empty(x.shape, dtype=torch.int32)
    share = torch.empty(x.shape, dtype=torch.float32)
    _native.corpus_index_suggest(text.ctypes.data, suffixes.ctypes.data, len(text), first.ctypes.data, vocab,
                                 x.data_ptr(), x.shape[0], x.shape[1], bos, orders, samples, predicted.data_ptr(),
                                 length.data_ptr(), share.data_ptr())
    return predicted, length, share


def corpus_index_exact_shares(text, suffixes, last, first, vocab, x, y, bos, orders, lowest, priors):
    """corpus_index_shares counted exactly, with no samples: each setting interpolates its orders with priors (orders
    + 1 of them, the first unused) where the other has discounts. `last` is the rank of the suffix that starts at the
    reversed text's first position, the corpus's last token, which nothing followed."""
    x, y = _tokens(x), _tokens(y)
    lowest = torch.as_tensor(lowest, dtype=torch.int32).contiguous()
    priors = torch.as_tensor(priors, dtype=torch.float32).contiguous().view(len(lowest), orders + 1)
    counted = torch.empty(*x.shape, len(lowest), dtype=torch.float64)
    passed = torch.empty(*x.shape, len(lowest), dtype=torch.float64)
    features = torch.empty(*x.shape, 2, dtype=torch.float32)
    _native.corpus_index_exact_shares(text.ctypes.data, suffixes.ctypes.data, len(text), last, first.ctypes.data,
                                      vocab, x.data_ptr(), y.data_ptr(), x.shape[0], x.shape[1], bos, orders,
                                      len(lowest), lowest.data_ptr(), priors.data_ptr(), counted.data_ptr(),
                                      passed.data_ptr(), features.data_ptr())
    return counted, passed, features


def corpus_index_distributions(text, suffixes, first, vocab, x, bos, orders, samples, lowest, discounts, base=None):
    """Every token's log-probability (B, T, vocab) and the features (B, T, 2), from `base` (B, T, vocab) if given."""
    x = _tokens(x)
    discounts = torch.as_tensor(discounts, dtype=torch.float32).contiguous().view(orders + 1)
    base = None if base is None else base.detach().contiguous().to(torch.float32)
    out = torch.empty(*x.shape, vocab, dtype=torch.float32)
    features = torch.empty(*x.shape, 2, dtype=torch.float32)
    _native.corpus_index_distributions(text.ctypes.data, suffixes.ctypes.data, len(text), first.ctypes.data, vocab,
                                   x.data_ptr(), x.shape[0], x.shape[1], bos, orders, samples, lowest,
                                   discounts.data_ptr(), None if base is None else base.data_ptr(), out.data_ptr(),
                                   features.data_ptr())
    return out, features


_COUNT_LOOKUP_ARGTYPES = [
    _pointer, _int, _int, _int64, _int, _int,
    _pointer, _pointer, _pointer, _pointer,
    _pointer, _pointer, _pointer,
    _pointer, _pointer,
]
_native.count_lookup.argtypes = _COUNT_LOOKUP_ARGTYPES
_native.count_lookup.restype = None


@cache
def _count_lookup_raw_kernel():
    try:
        fn = _native.count_lookup_raw
    except (AttributeError, OSError) as error:
        raise RuntimeError(
            "COUNT output mixture requires rebuilding the native kernels with native/build.sh"
        ) from error
    fn.argtypes = _COUNT_LOOKUP_ARGTYPES
    fn.restype = None
    return fn


@cache
def _count_lookup_last_kernels():
    try:
        scaled = _native.count_lookup_last
        raw = _native.count_lookup_raw_last
    except (AttributeError, OSError):
        return None
    scaled.argtypes = _COUNT_LOOKUP_ARGTYPES
    scaled.restype = None
    raw.argtypes = _COUNT_LOOKUP_ARGTYPES
    raw.restype = None
    return scaled, raw


def _data_ptr(array):
    return array.data_ptr() if isinstance(array, torch.Tensor) else array.ctypes.data


def _run_count_lookup(kernel, idx, bos, k, keys, tokens, scores, tokens0, scores0, levels, out_shape, out_t=None):
    idx = _tokens(idx)
    B, T = idx.shape
    if B > _INT32_MAX or T > _INT32_MAX:
        raise OverflowError("COUNT lookup dimensions exceed 32-bit C int bounds")
    t_out = T if out_t is None else out_t
    num_orders = len(keys)
    out_tokens = idx.new_empty((B, t_out, *out_shape), dtype=torch.int64)
    out_weights = idx.new_empty((B, t_out, *out_shape), dtype=torch.float32)
    key_ptrs = (ctypes.c_void_p * num_orders)(*(_data_ptr(arr) for arr in keys))
    lengths = (ctypes.c_int64 * num_orders)(*(len(arr) for arr in keys))
    tok_ptrs = (ctypes.c_void_p * num_orders)(*(_data_ptr(arr) for arr in tokens))
    score_ptrs = (ctypes.c_void_p * num_orders)(*(_data_ptr(arr) for arr in scores))
    kernel(
        idx.data_ptr(), B, T, bos, k, num_orders,
        key_ptrs, lengths, tok_ptrs, score_ptrs,
        _data_ptr(tokens0), _data_ptr(scores0), _data_ptr(levels),
        out_tokens.data_ptr(), out_weights.data_ptr(),
    )
    return out_tokens, out_weights


def count_lookup(idx, bos, k, keys, tokens, scores, tokens0, scores0, levels, last=False):
    """Look up COUNT n-gram candidates for every position of idx (B, T) across order 0 and orders 1..len(keys)
    (native/count_lookup.c). Returns (tokens: int64[B, T, (len(keys)+1)*k], weights: float32[B, T, (len(keys)+1)*k]),
    or time length 1 when `last=True`."""
    if last and idx.shape[1] > 0:
        kernels = _count_lookup_last_kernels()
        if kernels is not None:
            return _run_count_lookup(
                kernels[0], idx, bos, k, keys, tokens, scores, tokens0, scores0, levels,
                ((len(keys) + 1) * k,), out_t=1,
            )
    toks, wts = _run_count_lookup(
        _native.count_lookup, idx, bos, k, keys, tokens, scores, tokens0, scores0, levels,
        ((len(keys) + 1) * k,),
    )
    return (toks[:, -1:], wts[:, -1:]) if last else (toks, wts)


def count_lookup_raw(idx, bos, k, keys, tokens, scores, tokens0, scores0, levels, last=False):
    """Look up COUNT n-gram candidates returning unscaled per-order conditional probabilities
    (tokens: int64[B, T, len(keys)+1, k], probs: float32[B, T, len(keys)+1, k]), or time length 1 when `last=True`."""
    if last and idx.shape[1] > 0:
        kernels = _count_lookup_last_kernels()
        if kernels is not None:
            return _run_count_lookup(
                kernels[1], idx, bos, k, keys, tokens, scores, tokens0, scores0, levels,
                (len(keys) + 1, k), out_t=1,
            )
    toks, probs = _run_count_lookup(
        _count_lookup_raw_kernel(), idx, bos, k, keys, tokens, scores, tokens0, scores0, levels,
        (len(keys) + 1, k),
    )
    return (toks[:, -1:], probs[:, -1:]) if last else (toks, probs)


_CTX_MAX_ORDER = 64
_INT32_MAX = (1 << 31) - 1
_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1


@cache
def _context_cache_kernels():
    try:
        scan = _native.context_cache_scan_targets_v2
        mix = _native.context_cache_mix_logprobs_v2
    except (AttributeError, OSError) as error:
        raise RuntimeError(
            "in-context cache requires rebuilding the native kernels with native/build.sh"
        ) from error
    scan.argtypes = [
        _pointer, _pointer, _pointer, _int, _int, _int64, _int, _int,
        _pointer, _pointer, _pointer, _pointer,
        _pointer, _pointer, _pointer,
    ]
    scan.restype = _int
    mix.argtypes = [
        _pointer, _pointer, _pointer, _pointer, _int, _int, _int, _int64, _int, _pointer,
    ]
    mix.restype = _int
    return scan, mix


def _validate_context_cache_args(B, T, bos, max_order, top_k=0, vocab=None):
    if isinstance(max_order, bool) or not isinstance(max_order, int) or not (1 <= max_order <= _CTX_MAX_ORDER):
        raise ValueError(f"max_order must be an int in 1..{_CTX_MAX_ORDER}, got {max_order!r}")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 0:
        raise ValueError(f"top_k must be a non-negative int, got {top_k!r}")
    if isinstance(bos, bool) or not isinstance(bos, int):
        raise ValueError(f"bos must be an int, got {bos!r}")
    if not (_INT64_MIN <= bos <= _INT64_MAX):
        raise OverflowError(f"bos out of int64 range: {bos}")
    if B > _INT32_MAX or T > _INT32_MAX or top_k > _INT32_MAX:
        raise OverflowError("context cache dimensions exceed 32-bit C int bounds")
    if vocab is not None:
        if vocab > _INT32_MAX:
            raise OverflowError(f"vocab exceeds 32-bit C int bounds: {vocab}")
        if B > 0 and T > 0 and vocab <= 0:
            raise ValueError(f"vocab must be positive, got {vocab}")
    if T > 1:
        eff_order = min(max_order, T - 1)
        if (T - 1) * eff_order > _INT32_MAX:
            raise OverflowError(f"context cache table size overflow for T={T}, max_order={max_order}")


def _prepare_learn_mask(learn_mask, shape):
    if learn_mask is None:
        return None, None
    mask = torch.as_tensor(learn_mask)
    if mask.device.type != "cpu":
        raise ValueError("learn_mask must be a CPU tensor")
    if mask.shape != shape:
        raise ValueError(f"learn_mask must have shape {shape}, got {tuple(mask.shape)}")
    mask_u8 = mask.detach().to(torch.bool).to(torch.uint8).contiguous()
    return mask_u8, mask_u8.data_ptr()


def _check_context_cache_status(status):
    if status == 0:
        return
    if status == 1:
        raise ValueError("invalid arguments to native context cache kernel")
    if status == 2:
        raise OverflowError("native context cache size overflow")
    if status == 3:
        raise MemoryError("native context cache failed to allocate scratch memory")
    if status == 4:
        raise ValueError("token id out of range for vocabulary size")
    raise RuntimeError(f"native context cache failed with status {status}")


def context_cache_scan_targets(idx, bos, max_order=16, y=None, top_k=0, learn_mask=None):
    """Scan causal in-context suffix matches for every position of idx (B, T) (native/context_cache.c).
    Returns (order, total, top, types, target_prob, cand_toks, cand_probs); target_prob is None when y is None, and
    cand_toks/cand_probs are None when top_k <= 0. When `learn_mask` (B, T) is given, transitions ending at position t
    are inserted only where learn_mask[b, t] is truthy, while every non-BOS position still queries the table."""
    if idx.device.type != "cpu":
        raise ValueError("idx must be a CPU tensor")
    idx = _tokens(idx)
    if idx.ndim != 2:
        raise ValueError(f"idx must be 2D (B, T), got shape {tuple(idx.shape)}")
    B, T = idx.shape
    _validate_context_cache_args(B, T, bos, max_order, top_k=top_k)
    mask_u8, mask_ptr = _prepare_learn_mask(learn_mask, (B, T))
    order = torch.empty((B, T), dtype=torch.int32)
    total = torch.empty((B, T), dtype=torch.int32)
    top = torch.empty((B, T), dtype=torch.int32)
    types = torch.empty((B, T), dtype=torch.int32)
    if y is not None:
        if y.device.type != "cpu":
            raise ValueError("y must be a CPU tensor")
        y = _tokens(y)
        if y.numel() != B * T:
            raise ValueError(f"y must have {B * T} elements, got shape {tuple(y.shape)}")
        y = y.reshape(B, T)
        target_prob = torch.empty((B, T), dtype=torch.float32)
        y_ptr, tp_ptr = y.data_ptr(), target_prob.data_ptr()
    else:
        target_prob = None
        y_ptr, tp_ptr = None, None
    if top_k > 0:
        cand_toks = torch.empty((B, T, top_k), dtype=torch.int64)
        cand_probs = torch.empty((B, T, top_k), dtype=torch.float32)
        ct_ptr, cp_ptr = cand_toks.data_ptr(), cand_probs.data_ptr()
    else:
        cand_toks, cand_probs = None, None
        ct_ptr, cp_ptr = None, None
    scan, _ = _context_cache_kernels()
    status = scan(
        idx.data_ptr(), y_ptr, mask_ptr, B, T, bos, max_order, top_k,
        order.data_ptr(), total.data_ptr(), top.data_ptr(), types.data_ptr(),
        tp_ptr, ct_ptr, cp_ptr,
    )
    del mask_u8
    _check_context_cache_status(status)
    return order, total, top, types, target_prob, cand_toks, cand_probs


def context_cache_mix_logprobs(idx, lam, base_logp, bos, max_order=16, learn_mask=None):
    """Mix base log-probabilities (B, T, V) with causal in-context suffix continuations weighted by lam (B, T)
    (native/context_cache.c). Returns a fresh float32 tensor of shape (B, T, V)."""
    if idx.device.type != "cpu" or lam.device.type != "cpu" or base_logp.device.type != "cpu":
        raise ValueError("context_cache_mix_logprobs requires CPU tensors")
    idx = _tokens(idx)
    if idx.ndim != 2:
        raise ValueError(f"idx must be 2D (B, T), got shape {tuple(idx.shape)}")
    B, T = idx.shape
    lam = lam.detach().contiguous().to(torch.float32)
    if lam.shape != (B, T):
        raise ValueError(f"lam must have shape {(B, T)}, got {tuple(lam.shape)}")
    base_logp = base_logp.detach().contiguous().to(torch.float32)
    if base_logp.ndim != 3 or base_logp.shape[:2] != (B, T):
        raise ValueError(f"base_logp must have shape ({B}, {T}, V), got {tuple(base_logp.shape)}")
    vocab = base_logp.shape[2]
    _validate_context_cache_args(B, T, bos, max_order, vocab=vocab)
    mask_u8, mask_ptr = _prepare_learn_mask(learn_mask, (B, T))
    out = torch.empty_like(base_logp)
    _, mix = _context_cache_kernels()
    status = mix(
        idx.data_ptr(), mask_ptr, lam.data_ptr(), base_logp.data_ptr(),
        B, T, vocab, bos, max_order, out.data_ptr(),
    )
    del mask_u8
    _check_context_cache_status(status)
    return out


_float = ctypes.c_float


@cache
def _ops_kernels():
    try:
        gs_fwd = _native.gated_state_fwd_f32
        gs_bwd = _native.gated_state_bwd_f32
        dt_fwd = _native.dynamic_tanh_fwd_f32
        dt_bwd = _native.dynamic_tanh_bwd_f32
        lm_fwd = _native.local_mix_fwd_f32
        lm_bwd = _native.local_mix_bwd_f32
        mp_fwd = _native.mix_previous_fwd_f32
        mp_bwd = _native.mix_previous_bwd_f32
        sp_fwd = _native.scalar_prelu_fwd_f32
        sp_bwd = _native.scalar_prelu_bwd_f32
    except (AttributeError, OSError):
        return None
    gs_fwd.argtypes = [_pointer, _pointer, _pointer, _int64, _int64, _int64, _int]
    gs_fwd.restype = None
    gs_bwd.argtypes = [_pointer, _pointer, _pointer, _pointer, _pointer, _pointer, _int64, _int64, _int64, _int]
    gs_bwd.restype = _int
    dt_fwd.argtypes = [_pointer, _float, _pointer, _pointer, _pointer, _int64, _int64, _int]
    dt_fwd.restype = None
    dt_bwd.argtypes = [_pointer, _float, _pointer, _pointer, _pointer, _pointer, _pointer, _pointer,
                       _int64, _int64, _int]
    dt_bwd.restype = _int
    lm_fwd.argtypes = [_pointer, _pointer, _pointer, _pointer, _pointer, _int64, _int64, _int64, _int]
    lm_fwd.restype = None
    lm_bwd.argtypes = [_pointer, _pointer, _pointer, _pointer, _pointer, _pointer, _pointer, _int64, _int64, _int64, _int]
    lm_bwd.restype = _int
    mp_fwd.argtypes = [_pointer, _pointer, _pointer, _int64, _int64, _int64, _int]
    mp_fwd.restype = None
    mp_bwd.argtypes = [_pointer, _pointer, _pointer, _pointer, _pointer, _int64, _int64, _int64, _int]
    mp_bwd.restype = _int
    sp_fwd.argtypes = [_pointer, _float, _pointer, _int64, _int]
    sp_fwd.restype = None
    sp_bwd.argtypes = [_pointer, _pointer, _float, _pointer, _pointer, _int64, _int]
    sp_bwd.restype = None
    return gs_fwd, gs_bwd, dt_fwd, dt_bwd, lm_fwd, lm_bwd, mp_fwd, mp_bwd, sp_fwd, sp_bwd


def has_ops():
    """Whether native/ops.c kernels are compiled into libcpulm.so."""
    return _ops_kernels() is not None


def _check_ops_status(status):
    if status != 0:
        raise MemoryError(f"native ops kernel failed with status {status}")


def _f32_contig(tensor):
    if tensor.is_neg():
        tensor = tensor.resolve_neg()
    return tensor if tensor.is_contiguous() else tensor.contiguous()


def _local_mix_weight_ptrs(weights):
    if weights.is_neg():
        weights = weights.resolve_neg()
    if weights.stride(1) != 1:
        weights = weights.contiguous()
    base = weights.data_ptr()
    step = weights.stride(0) * 4
    return weights, base, base + step, base + 2 * step


def gated_state_fwd(values, decay, num_threads=None):
    """Forward recurrence s[t] = decay[t] * s[t - 1] + (1 - decay[t]) * values[t] for CPU float32 (..., T, C)."""
    values = _f32_contig(values)
    decay = _f32_contig(decay)
    T, C = values.shape[-2], values.shape[-1]
    B = values.numel() // (T * C) if (T and C) else 0
    states = torch.empty_like(values)
    if B and T and C:
        nt = torch.get_num_threads() if num_threads is None else num_threads
        _ops_kernels()[0](values.data_ptr(), decay.data_ptr(), states.data_ptr(), B, T, C, nt)
    return states


def gated_state_bwd(values, decay, states, grad_out, need_values=True, need_decay=True, num_threads=None):
    """Backward recurrence for GatedState on CPU float32 tensors."""
    if not (need_values or need_decay):
        return None, None
    values = _f32_contig(values)
    decay = _f32_contig(decay)
    states = _f32_contig(states)
    grad_out = _f32_contig(grad_out)
    T, C = values.shape[-2], values.shape[-1]
    B = values.numel() // (T * C) if (T and C) else 0
    grad_values = torch.empty_like(values) if need_values else None
    grad_decay = torch.empty_like(decay) if need_decay else None
    if B and T and C:
        nt = torch.get_num_threads() if num_threads is None else num_threads
        status = _ops_kernels()[1](
            values.data_ptr(), decay.data_ptr(), states.data_ptr(), grad_out.data_ptr(),
            None if grad_values is None else grad_values.data_ptr(),
            None if grad_decay is None else grad_decay.data_ptr(),
            B, T, C, nt,
        )
        _check_ops_status(status)
    return grad_values, grad_decay


def dynamic_tanh_fwd(x, alpha, weight, bias, num_threads=None):
    """Fused tanh(alpha * x) * weight + bias for CPU float32 x (..., C)."""
    x = _f32_contig(x)
    weight = _f32_contig(weight)
    bias = _f32_contig(bias)
    C = weight.numel()
    N = x.numel() // C if C else 0
    out = torch.empty_like(x)
    if N and C:
        nt = torch.get_num_threads() if num_threads is None else num_threads
        _ops_kernels()[2](
            x.data_ptr(), float(alpha.item()), weight.data_ptr(), bias.data_ptr(),
            out.data_ptr(), N, C, nt,
        )
    return out


def dynamic_tanh_bwd(x, alpha, weight, grad_out,
                     need_x=True, need_alpha=True, need_weight=True, need_bias=True, num_threads=None):
    """Fused backward pass for DynamicTanh on CPU float32 tensors."""
    if not (need_x or need_alpha or need_weight or need_bias):
        return None, None, None, None
    x = _f32_contig(x)
    weight = _f32_contig(weight)
    grad_out = _f32_contig(grad_out)
    C = weight.numel()
    N = x.numel() // C if C else 0
    grad_x = torch.empty_like(x) if need_x else None
    grad_alpha = torch.empty_like(alpha) if need_alpha else None
    grad_weight = torch.empty_like(weight) if need_weight else None
    grad_bias = torch.empty_like(weight) if need_bias else None
    nt = torch.get_num_threads() if num_threads is None else num_threads
    status = _ops_kernels()[3](
        x.data_ptr(), float(alpha.item()),
        weight.data_ptr(), grad_out.data_ptr(),
        None if grad_x is None else grad_x.data_ptr(),
        None if grad_alpha is None else grad_alpha.data_ptr(),
        None if grad_weight is None else grad_weight.data_ptr(),
        None if grad_bias is None else grad_bias.data_ptr(),
        N, C, nt,
    )
    _check_ops_status(status)
    return grad_x, grad_alpha, grad_weight, grad_bias


def local_mix_fwd(x, weights, num_threads=None):
    """Fused 3-tap causal channel mix for CPU float32 x (B, T, C) and weights (3, C)."""
    x = _f32_contig(x)
    B, T, C = x.shape
    out = torch.empty_like(x)
    if B and T and C:
        weights_ref, w0, w1, w2 = _local_mix_weight_ptrs(weights)
        nt = torch.get_num_threads() if num_threads is None else num_threads
        _ops_kernels()[4](x.data_ptr(), w0, w1, w2, out.data_ptr(), B, T, C, nt)
        del weights_ref
    return out


def local_mix_bwd(x, weights, grad_out, need_x=True, need_weights=True, num_threads=None):
    """Fused backward pass for local_mix on CPU float32 tensors."""
    if not (need_x or need_weights):
        return None, None
    x = _f32_contig(x)
    grad_out = _f32_contig(grad_out)
    B, T, C = x.shape
    grad_x = torch.empty_like(x) if need_x else None
    grad_weights = weights.new_empty((3, C)) if need_weights else None
    if C:
        weights_ref, w0, w1, w2 = _local_mix_weight_ptrs(weights)
        nt = torch.get_num_threads() if num_threads is None else num_threads
        status = _ops_kernels()[5](
            x.data_ptr(), w0, w1, w2, grad_out.data_ptr(),
            None if grad_x is None else grad_x.data_ptr(),
            None if grad_weights is None else grad_weights.data_ptr(),
            B, T, C, nt,
        )
        del weights_ref
        _check_ops_status(status)
    return grad_x, grad_weights


def mix_previous_fwd(x, share, num_threads=None):
    """Fused lerp(x, pad(x[:, :-1], (0, 0, 1, 0)), share) for CPU float32 x (B, T, C) and share (C,)."""
    x = _f32_contig(x)
    share = _f32_contig(share)
    B, T, C = x.shape
    out = torch.empty_like(x)
    if B and T and C:
        nt = torch.get_num_threads() if num_threads is None else num_threads
        _ops_kernels()[6](x.data_ptr(), share.data_ptr(), out.data_ptr(), B, T, C, nt)
    return out


def mix_previous_bwd(x, share, grad_out, need_x=True, need_share=True, num_threads=None):
    """Fused backward pass for mix_previous on CPU float32 tensors."""
    if not (need_x or need_share):
        return None, None
    x = _f32_contig(x)
    share = _f32_contig(share)
    grad_out = _f32_contig(grad_out)
    B, T, C = x.shape
    grad_x = torch.empty_like(x) if need_x else None
    grad_share = torch.empty_like(share) if need_share else None
    if C:
        nt = torch.get_num_threads() if num_threads is None else num_threads
        status = _ops_kernels()[7](
            x.data_ptr(), share.data_ptr(), grad_out.data_ptr(),
            None if grad_x is None else grad_x.data_ptr(),
            None if grad_share is None else grad_share.data_ptr(),
            B, T, C, nt,
        )
        _check_ops_status(status)
    return grad_x, grad_share


def scalar_prelu_fwd(x, slope, num_threads=None):
    """Fused scalar-slope PReLU for CPU float32 tensors."""
    x = _f32_contig(x)
    N = x.numel()
    out = torch.empty_like(x)
    if N:
        nt = torch.get_num_threads() if num_threads is None else num_threads
        _ops_kernels()[8](x.data_ptr(), float(slope.item()), out.data_ptr(), N, nt)
    return out


def scalar_prelu_bwd(x, slope, grad_out, need_x=True, need_slope=True, num_threads=None):
    """Fused backward pass for scalar-slope PReLU on CPU float32 tensors."""
    if not (need_x or need_slope):
        return None, None
    x = _f32_contig(x)
    grad_out = _f32_contig(grad_out)
    N = x.numel()
    grad_x = torch.empty_like(x) if need_x else None
    grad_slope = torch.empty_like(slope) if need_slope else None
    nt = torch.get_num_threads() if num_threads is None else num_threads
    _ops_kernels()[9](
        x.data_ptr(), grad_out.data_ptr(), float(slope.item()),
        None if grad_x is None else grad_x.data_ptr(),
        None if grad_slope is None else grad_slope.data_ptr(),
        N, nt,
    )
    return grad_x, grad_slope


@cache
def _ops_v2_kernels():
    try:
        sm_fwd = _native.attn_masked_softmax_inplace_f32
        sm_bwd = _native.attn_softmax_bwd_inplace_f32
        rm_fwd = _native.residual_mix_fwd_f32
        rm_bwd = _native.residual_mix_bwd_f32
        rn_fwd = _native.rms_norm_fwd_f32
        rn_bwd = _native.rms_norm_bwd_f32
        rr_fwd = _native.rope_rms_norm_fwd_f32
        rr_bwd = _native.rope_rms_norm_bwd_f32
        sw_fwd = _native.swiglu_rms_norm_fwd_f32
        sw_bwd = _native.swiglu_rms_norm_bwd_f32
        hf_fwd = _native.hierarchical_full_logprobs_f32
    except (AttributeError, OSError):
        return None
    sm_fwd.argtypes = [_pointer, _int64, _int64, _int64, _int64, _int64, _int64, _float, _int]
    sm_fwd.restype = None
    sm_bwd.argtypes = [_pointer, _pointer, _int64, _int64, _int64, _int64, _int64, _int64, _float, _int]
    sm_bwd.restype = None
    rm_fwd.argtypes = [_pointer, _pointer, _float, _float, _pointer, _int64, _int]
    rm_fwd.restype = None
    rm_bwd.argtypes = [_pointer, _pointer, _pointer, _float, _float, _pointer, _pointer, _pointer, _pointer, _int64, _int]
    rm_bwd.restype = None
    rn_fwd.argtypes = [_pointer, _pointer, _pointer, _int64, _int64, _float, _int]
    rn_fwd.restype = None
    rn_bwd.argtypes = [_pointer, _pointer, _pointer, _pointer, _int64, _int64, _int]
    rn_bwd.restype = None
    rr_fwd.argtypes = [_pointer, _pointer, _pointer, _pointer, _pointer, _int64, _int64, _int64, _int64, _float, _int]
    rr_fwd.restype = _int
    rr_bwd.argtypes = [_pointer, _pointer, _pointer, _pointer, _pointer, _pointer, _int64, _int64, _int64, _int64, _int]
    rr_bwd.restype = _int
    sw_fwd.argtypes = [_pointer, _pointer, _pointer, _int64, _int64, _float, _int]
    sw_fwd.restype = _int
    sw_bwd.argtypes = [_pointer, _pointer, _pointer, _pointer, _int64, _int64, _int]
    sw_bwd.restype = _int
    hf_fwd.argtypes = [_pointer, _pointer, _pointer, _int64, _int64, _int64, _float, _int, _pointer, _int]
    hf_fwd.restype = _int
    return sm_fwd, sm_bwd, rm_fwd, rm_bwd, rn_fwd, rn_bwd, rr_fwd, rr_bwd, sw_fwd, sw_bwd, hf_fwd


def has_ops_v2():
    """Whether attention softmax, norm, residual_mix, and full-vocab head kernels are compiled into libcpulm.so."""
    return _ops_v2_kernels() is not None


_F32_EPS = float(torch.finfo(torch.float32).eps)


def _check_cpu_f32_inplace(tensor, name):
    if tensor.device.type != "cpu" or tensor.dtype != torch.float32 or not tensor.is_contiguous() or tensor.is_neg():
        raise ValueError(f"{name} must be a contiguous positive-stride CPU float32 tensor")


def attn_masked_softmax_inplace(scores, q0, k_min, window, scale, num_threads=None):
    """In-place causal/banded softmax on contiguous CPU float32 `scores` of shape (BH, bq, L)."""
    _check_cpu_f32_inplace(scores, "scores")
    BH, bq, L = scores.shape
    if BH and bq and L:
        nt = torch.get_num_threads() if num_threads is None else num_threads
        _ops_v2_kernels()[0](scores.data_ptr(), BH, bq, L, q0, k_min, window, float(scale), nt)
    return scores


def attn_softmax_bwd_inplace(probs, d_buf, q0, k_min, window, scale, num_threads=None):
    """In-place softmax backward: d_buf <- probs * (d_buf - rowsum(probs * d_buf)) * scale on (BH, bq, L)."""
    _check_cpu_f32_inplace(probs, "probs")
    _check_cpu_f32_inplace(d_buf, "d_buf")
    BH, bq, L = probs.shape
    if BH and bq and L:
        nt = torch.get_num_threads() if num_threads is None else num_threads
        _ops_v2_kernels()[1](probs.data_ptr(), d_buf.data_ptr(), BH, bq, L, q0, k_min, window, float(scale), nt)
    return d_buf


def residual_mix_fwd(x, x0, a, b, num_threads=None):
    """Fused a * x + b * x0 for CPU float32 tensors of identical shape and scalar a, b."""
    x = _f32_contig(x)
    x0 = _f32_contig(x0)
    out = torch.empty_like(x)
    N = x.numel()
    if N:
        nt = torch.get_num_threads() if num_threads is None else num_threads
        _ops_v2_kernels()[2](x.data_ptr(), x0.data_ptr(), float(a.item()), float(b.item()), out.data_ptr(), N, nt)
    return out


def residual_mix_bwd(x, x0, grad_out, a, b, need_x=True, need_x0=True, need_a=True, need_b=True, num_threads=None):
    """Fused backward pass for residual_mix on CPU float32 tensors."""
    if not (need_x or need_x0 or need_a or need_b):
        return None, None, None, None
    x = _f32_contig(x)
    x0 = _f32_contig(x0)
    grad_out = _f32_contig(grad_out)
    N = x.numel()
    gx = torch.empty_like(x) if need_x else None
    gx0 = torch.empty_like(x0) if need_x0 else None
    ga = torch.empty_like(a) if need_a else None
    gb = torch.empty_like(b) if need_b else None
    nt = torch.get_num_threads() if num_threads is None else num_threads
    _ops_v2_kernels()[3](
        x.data_ptr(), x0.data_ptr(), grad_out.data_ptr(),
        float(a.item()), float(b.item()),
        None if gx is None else gx.data_ptr(),
        None if gx0 is None else gx0.data_ptr(),
        None if ga is None else ga.data_ptr(),
        None if gb is None else gb.data_ptr(),
        N, nt,
    )
    return gx, gx0, ga, gb


def rms_norm_fwd(x, eps=_F32_EPS, need_inv_rms=False, num_threads=None):
    """Fused RMSNorm along the last dimension of CPU float32 tensor x (..., C)."""
    x = _f32_contig(x)
    C = x.shape[-1]
    N = x.numel() // C if C else 0
    out = torch.empty_like(x)
    inv_rms = x.new_empty((N,)) if need_inv_rms else None
    if N and C:
        nt = torch.get_num_threads() if num_threads is None else num_threads
        _ops_v2_kernels()[4](
            x.data_ptr(), out.data_ptr(),
            None if inv_rms is None else inv_rms.data_ptr(),
            N, C, float(eps), nt,
        )
    return (out, inv_rms) if need_inv_rms else out


def rms_norm_bwd(x, inv_rms, grad_out, num_threads=None):
    """Fused backward pass for RMSNorm on CPU float32 tensors."""
    x = _f32_contig(x)
    inv_rms = _f32_contig(inv_rms)
    grad_out = _f32_contig(grad_out)
    C = x.shape[-1]
    N = x.numel() // C if C else 0
    gx = torch.empty_like(x)
    if N and C:
        nt = torch.get_num_threads() if num_threads is None else num_threads
        _ops_v2_kernels()[5](x.data_ptr(), inv_rms.data_ptr(), grad_out.data_ptr(), gx.data_ptr(), N, C, nt)
    return gx


def rope_rms_norm_fwd(x, cos, sin, eps=_F32_EPS, need_inv_rms=False, num_threads=None):
    """Fused RoPE + RMSNorm for CPU float32 x (B, T, H, 2*d) and cos, sin (1, T, 1, d)."""
    x = _f32_contig(x)
    cos = _f32_contig(cos)
    sin = _f32_contig(sin)
    B, T, H, D = x.shape
    d = D // 2
    N = B * T * H
    out = torch.empty_like(x)
    inv_rms = x.new_empty((N,)) if need_inv_rms else None
    if N and d:
        nt = torch.get_num_threads() if num_threads is None else num_threads
        status = _ops_v2_kernels()[6](
            x.data_ptr(), cos.data_ptr(), sin.data_ptr(), out.data_ptr(),
            None if inv_rms is None else inv_rms.data_ptr(),
            B, T, H, d, float(eps), nt,
        )
        _check_ops_status(status)
    return (out, inv_rms) if need_inv_rms else out


def rope_rms_norm_bwd(x, cos, sin, inv_rms, grad_out, num_threads=None):
    """Fused backward pass for RoPE + RMSNorm on CPU float32 tensors."""
    x = _f32_contig(x)
    cos = _f32_contig(cos)
    sin = _f32_contig(sin)
    inv_rms = _f32_contig(inv_rms)
    grad_out = _f32_contig(grad_out)
    B, T, H, D = x.shape
    d = D // 2
    gx = torch.empty_like(x)
    if B and T and H and d:
        nt = torch.get_num_threads() if num_threads is None else num_threads
        status = _ops_v2_kernels()[7](
            x.data_ptr(), cos.data_ptr(), sin.data_ptr(), inv_rms.data_ptr(),
            grad_out.data_ptr(), gx.data_ptr(), B, T, H, d, nt,
        )
        _check_ops_status(status)
    return gx


def swiglu_rms_norm_fwd(fc_out, eps=_F32_EPS, need_inv_rms=False, num_threads=None):
    """Fused norm(silu(gate) * value) reading CPU float32 fc_out (..., 2*H) -> (..., H)."""
    fc_out = _f32_contig(fc_out)
    H = fc_out.shape[-1] // 2
    N = fc_out.numel() // (2 * H) if H else 0
    out = fc_out.new_empty((*fc_out.shape[:-1], H))
    inv_rms = fc_out.new_empty((N,)) if need_inv_rms else None
    if N and H:
        nt = torch.get_num_threads() if num_threads is None else num_threads
        status = _ops_v2_kernels()[8](
            fc_out.data_ptr(), out.data_ptr(),
            None if inv_rms is None else inv_rms.data_ptr(),
            N, H, float(eps), nt,
        )
        _check_ops_status(status)
    return (out, inv_rms) if need_inv_rms else out


def swiglu_rms_norm_bwd(fc_out, inv_rms, grad_out, num_threads=None):
    """Fused backward pass for SwiGLU + RMSNorm on CPU float32 tensors."""
    fc_out = _f32_contig(fc_out)
    inv_rms = _f32_contig(inv_rms)
    grad_out = _f32_contig(grad_out)
    H = fc_out.shape[-1] // 2
    N = fc_out.numel() // (2 * H) if H else 0
    grad_fc = torch.empty_like(fc_out)
    if N and H:
        nt = torch.get_num_threads() if num_threads is None else num_threads
        status = _ops_v2_kernels()[9](
            fc_out.data_ptr(), inv_rms.data_ptr(), grad_out.data_ptr(), grad_fc.data_ptr(),
            N, H, nt,
        )
        _check_ops_status(status)
    return grad_fc


def hierarchical_full_logprobs(x, router_logits, tail_weights, slope=None, num_threads=None):
    """Single-token full-vocab log-probabilities (1, G*M) for HierarchicalHead on CPU float32."""
    x = _f32_contig(x)
    router_logits = _f32_contig(router_logits)
    tails = [_f32_contig(w) for w in tail_weights]
    if x.device.type != "cpu" or x.dtype != torch.float32 or router_logits.device.type != "cpu" or router_logits.dtype != torch.float32:
        raise ValueError("hierarchical_full_logprobs requires CPU float32 tensors")
    G = len(tails)
    M, C = tails[0].shape
    out = x.new_empty((1, G * M))
    ptrs = (ctypes.c_void_p * G)(*(w.data_ptr() for w in tails))
    nt = torch.get_num_threads() if num_threads is None else num_threads
    has_slope = 1 if slope is not None else 0
    slope_val = float(slope.item()) if slope is not None else 1.0
    status = _ops_v2_kernels()[10](
        x.data_ptr(), router_logits.data_ptr(), ptrs, G, M, C, slope_val, has_slope, out.data_ptr(), nt,
    )
    del tails
    _check_ops_status(status)
    return out
