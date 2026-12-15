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


_COUNT_LOOKUP_COMPACT_ARGTYPES = [
    _pointer, _int, _int, _int64, _int, _int,
    _pointer, _pointer, _pointer, _pointer, _pointer, _pointer, _pointer,
    _pointer, _pointer, _pointer, _pointer,
    _pointer, _pointer,
]


@cache
def _count_encode_chunk_kernel():
    try:
        fn = _native.count_encode_chunk
    except (AttributeError, OSError) as error:
        raise RuntimeError(
            "compact COUNT encoding requires rebuilding the native kernels with native/build.sh"
        ) from error
    fn.argtypes = [
        _pointer, _pointer, _int64, _int, _int, _pointer,
        _pointer, _pointer, ctypes.c_uint64, _pointer,
    ]
    fn.restype = _int
    return fn


@cache
def _count_lookup_compact_kernels():
    try:
        scaled = _native.count_lookup_compact
        raw = _native.count_lookup_compact_raw
        scaled_last = _native.count_lookup_compact_last
        raw_last = _native.count_lookup_compact_raw_last
    except (AttributeError, OSError) as error:
        raise RuntimeError(
            "compact COUNT lookup requires rebuilding the native kernels with native/build.sh"
        ) from error
    for fn in (scaled, raw, scaled_last, raw_last):
        fn.argtypes = _COUNT_LOOKUP_COMPACT_ARGTYPES
        fn.restype = None
    return scaled, raw, scaled_last, raw_last


_COUNT_ENCODE_OK = 0
_COUNT_ENCODE_ERR_ARGS = 1
_COUNT_ENCODE_ERR_EMPTY_GAP = 2
_COUNT_ENCODE_ERR_EMPTY_TOK = 3
_COUNT_ENCODE_ERR_TOKEN_OOB = 4
_COUNT_ENCODE_ERR_ROW_LEN = 5
_COUNT_ENCODE_ERR_CAPACITY = 6

_COMPACT_BLOCK_ROWS = 56
_COMPACT_BLOCK_BYTES = 64
_COMPACT_HOT_TOKENS = 63
_COMPACT_MAX_K = 63
_COMPACT_MIN_BUCKET_BITS = 16
_COMPACT_MAX_BUCKET_BITS = 22


@cache
def _compact_dtypes():
    import numpy as np

    return {
        "u8": (np.ndarray, np.dtype(np.uint8), torch.uint8, 1),
        "u16": (np.ndarray, np.dtype(np.uint16), torch.uint16, 2),
        "u32": (np.ndarray, np.dtype(np.uint32), torch.uint32, 4),
        "f32": (np.ndarray, np.dtype(np.float32), torch.float32, 4),
    }


def _validate_c_buffer(arr, name, spec, *, ndim=None, shape=None):
    ndarray_cls, dt, expected_torch, itemsize = spec
    if isinstance(arr, ndarray_cls):
        if arr.dtype != dt:
            raise ValueError(f"{name} must have dtype {dt}, got {arr.dtype}")
        if not arr.flags.c_contiguous:
            raise ValueError(f"{name} must be C-contiguous")
        arr_shape = arr.shape
        ptr = arr.ctypes.data
    elif isinstance(arr, torch.Tensor):
        if arr.device.type != "cpu":
            raise ValueError(f"{name} must be on CPU")
        if not arr.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
        if arr.dtype != expected_torch:
            raise ValueError(f"{name} must have dtype {expected_torch}, got {arr.dtype}")
        arr_shape = tuple(arr.shape)
        ptr = arr.data_ptr()
    else:
        raise TypeError(f"{name} must be a numpy ndarray or CPU torch Tensor, got {type(arr).__name__}")
    if ndim is not None and len(arr_shape) != ndim:
        raise ValueError(f"{name} must be {ndim}D, got shape {arr_shape}")
    if shape is not None and arr_shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {arr_shape}")
    if itemsize > 1 and 0 not in arr_shape and (ptr % itemsize) != 0:
        raise ValueError(f"{name} buffer is not {itemsize}-byte aligned")
    return ptr, arr_shape


def count_encode_chunk(tokens, scores, vocab, hot_rank, row_lens=None, out_buf=None):
    """Encode M rows of (uint16[M, k], uint8[M, k]) into compact-v2 row lengths and entry bytes.

    Optional preallocated contiguous uint8 buffers `row_lens` (>= M) and `out_buf` avoid per-chunk allocation.
    Returns `(row_lens[:M], out_buf[:written])` views.
    """
    import numpy as np

    if isinstance(vocab, bool) or not isinstance(vocab, int) or vocab <= 0 or vocab > 65536:
        raise ValueError(f"vocab must be an int in 1..65536, got {vocab!r}")
    if tokens.ndim != 2 or tokens.dtype != np.uint16:
        raise ValueError(f"tokens must be 2D uint16, got shape {tokens.shape} dtype {tokens.dtype}")
    if scores.shape != tokens.shape or scores.dtype != np.uint8:
        raise ValueError(f"scores must be uint8 with shape {tokens.shape}, got shape {scores.shape} dtype {scores.dtype}")
    if hot_rank.ndim != 1 or hot_rank.dtype != np.int8 or len(hot_rank) != vocab:
        raise ValueError(f"hot_rank must be 1D int8 of length {vocab}, got shape {hot_rank.shape} dtype {hot_rank.dtype}")

    tokens = np.require(tokens, dtype=np.uint16, requirements=["C", "A"])
    scores = np.ascontiguousarray(scores)
    hot_rank = np.ascontiguousarray(hot_rank)
    m, k = tokens.shape
    if row_lens is None:
        row_lens = np.empty(m, dtype=np.uint8)
    elif (
        row_lens.ndim != 1
        or row_lens.dtype != np.uint8
        or not row_lens.flags.c_contiguous
        or not row_lens.flags.writeable
        or len(row_lens) < m
    ):
        raise ValueError(f"row_lens must be writeable contiguous 1D uint8 of length >= {m}")
    if out_buf is None:
        out_buf = np.empty(m * min(255, 4 * k), dtype=np.uint8)
    elif (
        out_buf.ndim != 1
        or out_buf.dtype != np.uint8
        or not out_buf.flags.c_contiguous
        or not out_buf.flags.writeable
    ):
        raise ValueError("out_buf must be writeable contiguous 1D uint8")

    written = ctypes.c_uint64(0)
    status = _count_encode_chunk_kernel()(
        tokens.ctypes.data, scores.ctypes.data, m, k, vocab, hot_rank.ctypes.data,
        row_lens.ctypes.data, out_buf.ctypes.data, len(out_buf), ctypes.byref(written),
    )
    if status != _COUNT_ENCODE_OK:
        messages = {
            _COUNT_ENCODE_ERR_ARGS: "invalid arguments to count_encode_chunk",
            _COUNT_ENCODE_ERR_EMPTY_GAP: "non-contiguous EMPTY gap in COUNT row",
            _COUNT_ENCODE_ERR_EMPTY_TOK: "non-zero token in EMPTY COUNT slot",
            _COUNT_ENCODE_ERR_TOKEN_OOB: f"COUNT token id >= vocab ({vocab})",
            _COUNT_ENCODE_ERR_ROW_LEN: "encoded COUNT row exceeds 255 bytes",
            _COUNT_ENCODE_ERR_CAPACITY: "compact encode output buffer capacity exceeded",
        }
        if status in messages:
            raise ValueError(messages[status])
        raise RuntimeError(f"count_encode_chunk failed with status {status}")
    return row_lens[:m], out_buf[: written.value]


def _run_count_lookup_compact(
    kernel, idx, bos, k,
    buckets, bucket_bits, keys, blocks, entries, hot_tokens,
    tokens0, scores0, levels, out_shape, out_t=None,
):
    idx = _tokens(idx)
    B, T = idx.shape
    if B > _INT32_MAX or T > _INT32_MAX:
        raise OverflowError("COUNT lookup dimensions exceed 32-bit C int bounds")
    if isinstance(k, bool) or not isinstance(k, int) or k < 1 or k > _COMPACT_MAX_K:
        raise ValueError(f"compact-v2 requires 1 <= k <= {_COMPACT_MAX_K}, got {k!r}")
    num_orders = len(keys)
    if not (len(buckets) == len(bucket_bits) == len(blocks) == len(entries) == num_orders):
        raise ValueError("compact COUNT order lists must have equal length")

    dtypes = _compact_dtypes()
    u8, u16, u32, f32 = dtypes["u8"], dtypes["u16"], dtypes["u32"], dtypes["f32"]

    hot_ptr, _ = _validate_c_buffer(hot_tokens, "hot_tokens", u16, shape=(_COMPACT_HOT_TOKENS,))
    tok0_ptr, _ = _validate_c_buffer(tokens0, "tokens0", u16, shape=(k,))
    sc0_ptr, _ = _validate_c_buffer(scores0, "scores0", u8, shape=(k,))
    lvl_ptr, _ = _validate_c_buffer(levels, "levels", f32, shape=(256,))

    bkt_ptrs_list = []
    bbits_list = []
    key_ptrs_list = []
    lengths_list = []
    blk_ptrs_list = []
    ent_ptrs_list = []
    ent_lens_list = []
    for i in range(num_orders):
        key_ptr, (rows,) = _validate_c_buffer(keys[i], f"keys[{i}]", u32, ndim=1)
        if rows >= (1 << 32):
            raise ValueError(f"keys[{i}] length {rows} exceeds uint32 range")
        bbits = bucket_bits[i]
        if isinstance(bbits, bool) or not isinstance(bbits, int):
            raise ValueError(f"bucket_bits[{i}] must be an int, got {bbits!r}")
        if rows == 0:
            if bbits != 0:
                raise ValueError(f"empty order {i} must have bucket_bits == 0, got {bbits}")
            bkt_ptr, _ = _validate_c_buffer(buckets[i], f"buckets[{i}]", u32, ndim=1)
            blk_ptr, _ = _validate_c_buffer(blocks[i], f"blocks[{i}]", u8, shape=(0, _COMPACT_BLOCK_BYTES))
        else:
            if not (_COMPACT_MIN_BUCKET_BITS <= bbits <= _COMPACT_MAX_BUCKET_BITS):
                raise ValueError(
                    f"bucket_bits[{i}]={bbits} out of range {_COMPACT_MIN_BUCKET_BITS}..{_COMPACT_MAX_BUCKET_BITS}"
                )
            bkt_ptr, _ = _validate_c_buffer(buckets[i], f"buckets[{i}]", u32, shape=((1 << bbits) + 1,))
            expected_blocks = (rows + _COMPACT_BLOCK_ROWS - 1) // _COMPACT_BLOCK_ROWS
            blk_ptr, _ = _validate_c_buffer(
                blocks[i], f"blocks[{i}]", u8, shape=(expected_blocks, _COMPACT_BLOCK_BYTES),
            )
        ent_ptr, (ent_len,) = _validate_c_buffer(entries[i], f"entries[{i}]", u8, ndim=1)
        bkt_ptrs_list.append(bkt_ptr)
        bbits_list.append(bbits)
        key_ptrs_list.append(key_ptr)
        lengths_list.append(rows)
        blk_ptrs_list.append(blk_ptr)
        ent_ptrs_list.append(ent_ptr)
        ent_lens_list.append(ent_len)

    t_out = T if out_t is None else out_t
    out_tokens = idx.new_empty((B, t_out, *out_shape), dtype=torch.int64)
    out_weights = idx.new_empty((B, t_out, *out_shape), dtype=torch.float32)
    bkt_ptrs = (ctypes.c_void_p * num_orders)(*bkt_ptrs_list)
    bbits_arr = (ctypes.c_int * num_orders)(*bbits_list)
    key_ptrs = (ctypes.c_void_p * num_orders)(*key_ptrs_list)
    lengths = (ctypes.c_int64 * num_orders)(*lengths_list)
    blk_ptrs = (ctypes.c_void_p * num_orders)(*blk_ptrs_list)
    ent_ptrs = (ctypes.c_void_p * num_orders)(*ent_ptrs_list)
    ent_lens = (ctypes.c_uint64 * num_orders)(*ent_lens_list)
    kernel(
        idx.data_ptr(), B, T, bos, k, num_orders,
        bkt_ptrs, bbits_arr, key_ptrs, lengths, blk_ptrs, ent_ptrs, ent_lens,
        hot_ptr, tok0_ptr, sc0_ptr, lvl_ptr,
        out_tokens.data_ptr(), out_weights.data_ptr(),
    )
    return out_tokens, out_weights


def count_lookup_compact(
    idx, bos, k, buckets, bucket_bits, keys, blocks, entries, hot_tokens, tokens0, scores0, levels, last=False
):
    """Look up compact-v2 COUNT n-gram candidates for every position of idx (B, T) across order 0 and orders
    1..len(keys) (native/count_lookup.c). Returns (tokens: int64[B, T, (len(keys)+1)*k],
    weights: float32[B, T, (len(keys)+1)*k]), or time length 1 when `last=True`."""
    scaled, _, scaled_last, _ = _count_lookup_compact_kernels()
    if last and idx.shape[1] > 0:
        return _run_count_lookup_compact(
            scaled_last, idx, bos, k, buckets, bucket_bits, keys, blocks, entries, hot_tokens,
            tokens0, scores0, levels, ((len(keys) + 1) * k,), out_t=1,
        )
    toks, wts = _run_count_lookup_compact(
        scaled, idx, bos, k, buckets, bucket_bits, keys, blocks, entries, hot_tokens,
        tokens0, scores0, levels, ((len(keys) + 1) * k,),
    )
    return (toks[:, -1:], wts[:, -1:]) if last else (toks, wts)


def count_lookup_compact_raw(
    idx, bos, k, buckets, bucket_bits, keys, blocks, entries, hot_tokens, tokens0, scores0, levels, last=False
):
    """Look up compact-v2 COUNT n-gram candidates returning unscaled per-order conditional probabilities
    (tokens: int64[B, T, len(keys)+1, k], probs: float32[B, T, len(keys)+1, k]), or time length 1 when `last=True`."""
    _, raw, _, raw_last = _count_lookup_compact_kernels()
    if last and idx.shape[1] > 0:
        return _run_count_lookup_compact(
            raw_last, idx, bos, k, buckets, bucket_bits, keys, blocks, entries, hot_tokens,
            tokens0, scores0, levels, (len(keys) + 1, k), out_t=1,
        )
    toks, probs = _run_count_lookup_compact(
        raw, idx, bos, k, buckets, bucket_bits, keys, blocks, entries, hot_tokens,
        tokens0, scores0, levels, (len(keys) + 1, k),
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
        online_lam = _native.context_cache_online_lambda_v1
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
    online_lam.argtypes = [
        _pointer, _pointer, _pointer, _pointer, _pointer,
        _int, _int, _int64, _double, _double, _double, _double, _pointer,
    ]
    online_lam.restype = _int
    return scan, mix, online_lam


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
    scan, _, _ = _context_cache_kernels()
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
    _, mix, _ = _context_cache_kernels()
    status = mix(
        idx.data_ptr(), mask_ptr, lam.data_ptr(), base_logp.data_ptr(),
        B, T, vocab, bos, max_order, out.data_ptr(),
    )
    del mask_u8
    _check_context_cache_status(status)
    return out


def context_cache_online_lambda(
    idx,
    following,
    base_following_lp,
    lam_prior,
    following_prob,
    bos,
    max_weight,
    rate,
    init_bias,
    logit_bound,
):
    """Compute causal per-document online log-odds hedged mixture weights (B, T) (native/context_cache.c)."""
    if idx.device.type != "cpu" or lam_prior.device.type != "cpu":
        raise ValueError("context_cache_online_lambda requires CPU tensors")
    idx = _tokens(idx)
    if idx.ndim != 2:
        raise ValueError(f"idx must be 2D (B, T), got shape {tuple(idx.shape)}")
    B, T = idx.shape
    if isinstance(bos, bool) or not isinstance(bos, int):
        raise ValueError(f"bos must be an int, got {bos!r}")
    if not (_INT64_MIN <= bos <= _INT64_MAX):
        raise OverflowError(f"bos out of int64 range: {bos}")
    if B > _INT32_MAX or T > _INT32_MAX:
        raise OverflowError("context cache dimensions exceed 32-bit C int bounds")
    lam_prior = lam_prior.detach().contiguous().to(torch.float32)
    if lam_prior.shape != (B, T):
        raise ValueError(f"lam_prior must have shape {(B, T)}, got {tuple(lam_prior.shape)}")
    rate_f = float(rate)
    if rate_f > 0.0:
        if following is None or base_following_lp is None or following_prob is None:
            raise ValueError("following, base_following_lp, and following_prob are required when rate > 0")
        if (
            following.device.type != "cpu"
            or base_following_lp.device.type != "cpu"
            or following_prob.device.type != "cpu"
        ):
            raise ValueError("context_cache_online_lambda requires CPU tensors")
        following = _tokens(following)
        if following.shape != (B, T):
            raise ValueError(f"following must have shape {(B, T)}, got {tuple(following.shape)}")
        base_following_lp = base_following_lp.detach().contiguous().to(torch.float32)
        if base_following_lp.shape != (B, T):
            raise ValueError(f"base_following_lp must have shape {(B, T)}, got {tuple(base_following_lp.shape)}")
        following_prob = following_prob.detach().contiguous().to(torch.float32)
        if following_prob.shape != (B, T):
            raise ValueError(f"following_prob must have shape {(B, T)}, got {tuple(following_prob.shape)}")
        follow_ptr = following.data_ptr()
        base_ptr = base_following_lp.data_ptr()
        prob_ptr = following_prob.data_ptr()
    else:
        follow_ptr = None
        base_ptr = None
        prob_ptr = None
    out = torch.empty((B, T), dtype=torch.float32)
    _, _, online_lam = _context_cache_kernels()
    status = online_lam(
        idx.data_ptr(),
        follow_ptr,
        base_ptr,
        lam_prior.data_ptr(),
        prob_ptr,
        B,
        T,
        bos,
        float(max_weight),
        rate_f,
        float(init_bias),
        float(logit_bound),
        out.data_ptr(),
    )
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
        sm_fwd = _native.attn_masked_softmax_doc_inplace_f32
        sm_bwd = _native.attn_softmax_bwd_doc_inplace_f32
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
    sm_fwd.argtypes = [_pointer, _pointer, _int64, _int64, _int64, _int64, _int64, _int64, _int64, _int64, _float, _int]
    sm_fwd.restype = None
    sm_bwd.argtypes = [
        _pointer, _pointer, _pointer, _int64, _int64, _int64, _int64, _int64, _int64, _int64, _int64, _float, _int
    ]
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


def _prepare_min_key(min_key, BH, q0, bq):
    if min_key is None:
        return None, 0, BH, 1, q0 + bq
    if not isinstance(min_key, torch.Tensor) or min_key.device.type != "cpu" or min_key.dtype != torch.int64:
        raise ValueError("min_key must be a CPU int64 tensor")
    if min_key.ndim != 2:
        raise ValueError(f"min_key must be 2D (B, T), got shape {tuple(min_key.shape)}")
    B, T = min_key.shape
    if B <= 0 or BH % B != 0:
        raise ValueError(f"min_key batch size {B} must be > 0 and divide BH={BH}")
    if q0 < 0 or q0 + bq > T:
        raise ValueError(f"query slice [{q0}, {q0 + bq}) out of range for min_key length {T}")
    if min_key.is_neg() or not min_key.is_contiguous():
        min_key = min_key.resolve_neg().contiguous()
    return min_key, min_key.data_ptr(), B, BH // B, T


def attn_masked_softmax_inplace(scores, q0, k_min, window, scale, min_key=None, num_threads=None):
    """In-place causal/banded/doc-isolated softmax on contiguous CPU float32 `scores` of shape (BH, bq, L)."""
    _check_cpu_f32_inplace(scores, "scores")
    if scores.ndim != 3:
        raise ValueError(f"scores must be 3D (BH, bq, L), got shape {tuple(scores.shape)}")
    BH, bq, L = scores.shape
    mk_ref, mk_ptr, B, H, T = _prepare_min_key(min_key, BH, q0, bq)
    if BH and bq and L:
        nt = torch.get_num_threads() if num_threads is None else num_threads
        _ops_v2_kernels()[0](scores.data_ptr(), mk_ptr, B, H, T, bq, L, q0, k_min, window, float(scale), nt)
    del mk_ref
    return scores


def attn_softmax_bwd_inplace(probs, d_buf, q0, k_min, window, scale, min_key=None, num_threads=None):
    """In-place softmax backward: d_buf <- probs * (d_buf - rowsum(probs * d_buf)) * scale on (BH, bq, L)."""
    _check_cpu_f32_inplace(probs, "probs")
    _check_cpu_f32_inplace(d_buf, "d_buf")
    if probs.ndim != 3 or probs.shape != d_buf.shape:
        raise ValueError(
            f"probs and d_buf must have identical 3D shape (BH, bq, L), got {tuple(probs.shape)} and {tuple(d_buf.shape)}"
        )
    BH, bq, L = probs.shape
    mk_ref, mk_ptr, B, H, T = _prepare_min_key(min_key, BH, q0, bq)
    if BH and bq and L:
        nt = torch.get_num_threads() if num_threads is None else num_threads
        _ops_v2_kernels()[1](probs.data_ptr(), d_buf.data_ptr(), mk_ptr, B, H, T, bq, L, q0, k_min, window, float(scale), nt)
    del mk_ref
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


_ALPHA_ORDERS = 5
_ALPHA_CHANNELS = 7
_ALPHA_TABLE_K = 8
_ALPHA_MTF_CAP = 16
_ALPHA_MAX_VOCAB = 65535 - (2 * _ALPHA_MTF_CAP + 2)

_size_t = ctypes.c_size_t
_int32 = ctypes.c_int32
_uint32 = ctypes.c_uint32
_double = ctypes.c_double

_ALPHA_VOCAB_ARGTYPES = [
    _pointer, _pointer, _pointer, _pointer,
    _pointer, _pointer, _pointer, _pointer,
    _int32, _int32,
]
_ALPHA_TABLE_ARGTYPES = [_pointer, _pointer, _pointer, _size_t] * _ALPHA_ORDERS


@cache
def _alpha_memory_kernels():
    try:
        canonicalize = _native.alpha_canonicalize_i64
        extract = _native.alpha_extract_ngram_pairs
        pack = _native.alpha_pack_top8_rows
        scan = _native.alpha_scan_targets
        mix_lp = _native.alpha_mix_logprobs
        mix_nll = _native.alpha_mix_target_nll
        stream_sizeof = _native.alpha_stream_sizeof
        stream_init = _native.alpha_stream_init
        stream_step = _native.alpha_stream_step_mix
        stream_step_target = _native.alpha_stream_step_target
    except (AttributeError, OSError) as error:
        raise RuntimeError(
            "alpha memory requires rebuilding the native kernels with native/build.sh"
        ) from error

    canonicalize.argtypes = [_pointer, _size_t, *_ALPHA_VOCAB_ARGTYPES, _pointer, _size_t, _pointer]
    canonicalize.restype = _int

    extract.argtypes = [_pointer, _size_t, _int32, _int, _pointer]
    extract.restype = _size_t

    pack.argtypes = [_pointer, _pointer, _size_t, _uint32, _pointer, _pointer, _pointer, _pointer, _pointer]
    pack.restype = _size_t

    scan.argtypes = [_pointer, _pointer, _int, _int, *_ALPHA_VOCAB_ARGTYPES, *_ALPHA_TABLE_ARGTYPES, _pointer, _pointer]
    scan.restype = _int

    mix_lp.argtypes = [
        _pointer, _pointer, _pointer, _int, _int,
        *_ALPHA_VOCAB_ARGTYPES, *_ALPHA_TABLE_ARGTYPES,
        _pointer, _double, _double, _double, _pointer,
    ]
    mix_lp.restype = _int

    mix_nll.argtypes = [
        _pointer, _pointer, _pointer, _pointer, _int, _int,
        *_ALPHA_VOCAB_ARGTYPES, *_ALPHA_TABLE_ARGTYPES,
        _pointer, _double, _double, _double, _pointer,
    ]
    mix_nll.restype = _int

    stream_sizeof.argtypes = []
    stream_sizeof.restype = _size_t

    stream_init.argtypes = [_pointer, _size_t, _double, _double, _double]
    stream_init.restype = _int

    stream_step.argtypes = [
        _pointer, _size_t, _int64, _int64, _pointer,
        *_ALPHA_VOCAB_ARGTYPES, *_ALPHA_TABLE_ARGTYPES,
        _pointer, _pointer,
    ]
    stream_step.restype = _int

    stream_step_target.argtypes = [
        _pointer, _size_t, _int64, _int64, _double,
        *_ALPHA_VOCAB_ARGTYPES, *_ALPHA_TABLE_ARGTYPES,
        _pointer,
    ]
    stream_step_target.restype = _int

    return (
        canonicalize, extract, pack, scan, mix_lp, mix_nll,
        stream_sizeof, stream_init, stream_step, stream_step_target,
    )


def has_alpha_memory():
    """Whether native/alpha_memory.c kernels are compiled into libcpulm.so."""
    try:
        _alpha_memory_kernels()
    except RuntimeError:
        return False
    return True


def _check_alpha_status(status):
    if status == 0:
        return
    if status == 1:
        raise ValueError("invalid arguments to native alpha memory kernel")
    if status == 2:
        raise OverflowError("native alpha memory size overflow")
    if status == 3:
        raise MemoryError("native alpha memory failed to allocate scratch memory")
    if status == 4:
        raise ValueError("token id out of range for vocabulary size")
    raise RuntimeError(f"native alpha memory failed with status {status}")


def _alpha_validate_int(value, name, lo=None, hi=None):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int, got {value!r}")
    if lo is not None and value < lo:
        raise ValueError(f"{name} must be >= {lo}, got {value}")
    if hi is not None and value > hi:
        raise ValueError(f"{name} must be <= {hi}, got {value}")
    return value


def _alpha_require_np(arr, name, dtype, ndim=None, shape=None):
    import numpy as np

    if not isinstance(arr, np.ndarray):
        raise TypeError(f"{name} must be a numpy ndarray, got {type(arr).__name__}")
    dt = np.dtype(dtype)
    if arr.dtype != dt:
        raise ValueError(f"{name} must have dtype {dt}, got {arr.dtype}")
    if not arr.flags.c_contiguous:
        raise ValueError(f"{name} must be C-contiguous")
    if ndim is not None and arr.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}D, got shape {arr.shape}")
    if shape is not None and arr.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {arr.shape}")
    ptr = arr.ctypes.data if arr.size > 0 else 0
    if dt.itemsize > 1 and arr.size > 0 and (ptr % dt.itemsize) != 0:
        raise ValueError(f"{name} buffer is not {dt.itemsize}-byte aligned")
    return ptr, arr


def _alpha_vocab_c_args(vocab_arrays):
    import numpy as np

    get = vocab_arrays.__getitem__ if isinstance(vocab_arrays, dict) else lambda k: getattr(vocab_arrays, k)
    vocab = _alpha_validate_int(get("vocab"), "vocab", lo=1, hi=_ALPHA_MAX_VOCAB)
    bos = _alpha_validate_int(get("bos"), "bos", lo=0, hi=vocab - 1)

    p_pieces, pieces = _alpha_require_np(get("pieces"), "pieces", np.uint8, ndim=1)
    p_offsets, offsets = _alpha_require_np(get("offsets"), "offsets", np.uint32, shape=(vocab + 1,))
    if int(offsets[vocab]) > len(pieces):
        raise ValueError(f"offsets[{vocab}]={int(offsets[vocab])} exceeds len(pieces)={len(pieces)}")
    p_cls, tok_class = _alpha_require_np(get("tok_class"), "tok_class", np.uint8, shape=(vocab,))
    p_sid, tok_starts_id = _alpha_require_np(get("tok_starts_id"), "tok_starts_id", np.uint8, shape=(vocab,))
    p_sse, strip_space_exact = _alpha_require_np(get("strip_space_exact"), "strip_space_exact", np.int32, shape=(vocab,))
    p_bfb, bare_first_fb = _alpha_require_np(get("bare_first_fb"), "bare_first_fb", np.int32, shape=(vocab,))
    p_ase, add_space_exact = _alpha_require_np(get("add_space_exact"), "add_space_exact", np.int32, shape=(vocab,))
    p_sfb, space_first_fb = _alpha_require_np(get("space_first_fb"), "space_first_fb", np.int32, shape=(vocab,))

    keepalive = (
        pieces, offsets, tok_class, tok_starts_id,
        strip_space_exact, bare_first_fb, add_space_exact, space_first_fb,
    )
    c_args = (p_pieces, p_offsets, p_cls, p_sid, p_sse, p_bfb, p_ase, p_sfb, vocab, bos)
    return c_args, vocab, bos, keepalive


def _alpha_table_c_args(table_arrays):
    import numpy as np

    if hasattr(table_arrays, "table_arrays"):
        table_arrays = table_arrays.table_arrays
    if isinstance(table_arrays, dict):
        keys_seq = table_arrays["keys"]
        toks_seq = table_arrays["toks"]
        scores_seq = table_arrays["scores"]
        if not (len(keys_seq) == len(toks_seq) == len(scores_seq) == _ALPHA_ORDERS):
            raise ValueError(f"alpha table must have {_ALPHA_ORDERS} orders")
        triples = list(zip(keys_seq, toks_seq, scores_seq))
    else:
        triples = list(table_arrays)
        if len(triples) != _ALPHA_ORDERS:
            raise ValueError(f"alpha table must have {_ALPHA_ORDERS} orders, got {len(triples)}")

    c_args = []
    keepalive = []
    for o, (keys, toks, scores) in enumerate(triples):
        pk, k_arr = _alpha_require_np(keys, f"keys[{o}]", np.uint64, ndim=1)
        nrows = len(k_arr)
        pt, t_arr = _alpha_require_np(toks, f"toks[{o}]", np.uint16, shape=(nrows, _ALPHA_TABLE_K))
        ps, s_arr = _alpha_require_np(scores, f"scores[{o}]", np.uint8, shape=(nrows, _ALPHA_TABLE_K))
        c_args.extend((pk if nrows else 0, pt if nrows else 0, ps if nrows else 0, nrows))
        keepalive.extend((k_arr, t_arr, s_arr))
    return tuple(c_args), tuple(keepalive)


def _alpha_weights_c_arg(weights):
    import math
    import numpy as np

    arr = np.asarray(weights, dtype=np.float64)
    if arr.ndim != 1 or len(arr) != _ALPHA_CHANNELS:
        raise ValueError(f"alpha weights must have length {_ALPHA_CHANNELS}, got shape {arr.shape}")
    arr = np.ascontiguousarray(arr, dtype=np.float64)
    total = 0.0
    for i, w in enumerate(arr.tolist()):
        if not math.isfinite(w) or w < 0.0:
            raise ValueError(f"alpha weight[{i}] must be finite and >= 0, got {w!r}")
        total += w
    if not (total < 1.0):
        raise ValueError(f"sum of alpha weights must be < 1.0, got {total!r}")
    return arr


def _alpha_validate_gate(prior, rate, logit_bound):
    import math

    if isinstance(prior, bool) or isinstance(rate, bool) or isinstance(logit_bound, bool):
        raise ValueError("alpha gate parameters must be real floats, not bool")
    prior_f = float(prior)
    rate_f = float(rate)
    bound_f = float(logit_bound)
    if not math.isfinite(rate_f) or rate_f < 0.0:
        raise ValueError(f"alpha rate must be finite and >= 0, got {rate!r}")
    if not math.isfinite(bound_f) or bound_f <= 0.0:
        raise ValueError(f"alpha logit_bound must be finite and > 0, got {logit_bound!r}")
    if not math.isfinite(prior_f) or prior_f <= 0.0 or prior_f > 1.0:
        raise ValueError(f"alpha prior must be finite and in (0, 1], got {prior!r}")
    if rate_f > 0.0 and not (prior_f < 1.0):
        raise ValueError(f"alpha prior must be in (0, 1) when rate > 0, got {prior!r}")
    return prior_f, rate_f, bound_f


def _alpha_stream_ptr(state_buf):
    req = alpha_stream_sizeof()
    if isinstance(state_buf, ctypes.Array):
        ptr = ctypes.addressof(state_buf)
        nbytes = ctypes.sizeof(state_buf)
    else:
        raise TypeError(f"state_buf must be a ctypes Array buffer, got {type(state_buf).__name__}")
    if nbytes < req:
        raise ValueError(f"state_buf too small: need at least {req} bytes, got {nbytes}")
    return ptr, nbytes


def alpha_canonicalize(tokens, vocab_arrays):
    """Byte-level MTF alpha-canonicalize a 1D int64 token sequence into uint16 alpha symbols (native/alpha_memory.c)."""
    import numpy as np

    if isinstance(tokens, torch.Tensor):
        if tokens.device.type != "cpu":
            raise ValueError("tokens must be a CPU tensor")
        tok_np = np.ascontiguousarray(tokens.detach().numpy(), dtype=np.int64)
    else:
        tok_np = np.ascontiguousarray(np.asarray(tokens, dtype=np.int64))
    if tok_np.ndim != 1:
        raise ValueError(f"tokens must be 1D, got shape {tok_np.shape}")

    vocab_args, _, _, v_keep = _alpha_vocab_c_args(vocab_arrays)
    n = len(tok_np)
    out = np.empty(n, dtype=np.uint16)
    out_len = _size_t(0)
    fn = _alpha_memory_kernels()[0]
    status = fn(
        tok_np.ctypes.data if n else 0, n,
        *vocab_args,
        out.ctypes.data if n else 0, n, ctypes.byref(out_len),
    )
    del v_keep
    _check_alpha_status(status)
    return out[: out_len.value].copy() if out_len.value < n else out


def alpha_extract_ngram_pairs(syms, bos, order):
    """Extract packed 64-bit `(context_hash_48 | target_sym_16)` pairs for one order 1..5 (native/alpha_memory.c)."""
    import numpy as np

    _alpha_validate_int(order, "order", lo=1, hi=_ALPHA_ORDERS)
    _alpha_validate_int(bos, "bos", lo=0, hi=65535)
    if isinstance(syms, torch.Tensor):
        if syms.device.type != "cpu":
            raise ValueError("syms must be a CPU tensor")
        sym_np = syms.detach().numpy()
    else:
        sym_np = syms
    p_sym, sym_arr = _alpha_require_np(sym_np, "syms", np.uint16, ndim=1)
    n = len(sym_arr)
    if n < 2:
        return np.empty(0, dtype=np.uint64)
    out = np.empty(n - 1, dtype=np.uint64)
    fn = _alpha_memory_kernels()[1]
    filled = fn(p_sym, n, bos, order, out.ctypes.data)
    return out[:filled]


def alpha_pack_top8_rows(keys, counts, min_count=2):
    """Pack sorted unique `(pair_key, count)` arrays into 32-byte top-8 quantized rows (native/alpha_memory.c).

    Returns `(out_keys: uint64[R], out_toks: uint16[R, 8], out_scores: uint8[R, 8],
    out_row_counts: uint32[R], stats: tuple[float, float, float])` where `stats` is
    `(kept_occ, entropy_bits, total_occ)`.
    """
    import numpy as np

    _alpha_validate_int(min_count, "min_count", lo=1, hi=0xFFFFFFFF)
    p_keys, k_arr = _alpha_require_np(keys, "keys", np.uint64, ndim=1)
    p_counts, c_arr = _alpha_require_np(counts, "counts", np.uint32, shape=(len(k_arr),))
    n = len(k_arr)
    stats = np.zeros(3, dtype=np.float64)
    if n == 0:
        return (
            np.empty(0, dtype=np.uint64),
            np.empty((0, _ALPHA_TABLE_K), dtype=np.uint16),
            np.empty((0, _ALPHA_TABLE_K), dtype=np.uint8),
            np.empty(0, dtype=np.uint32),
            (0.0, 0.0, 0.0),
        )

    fn = _alpha_memory_kernels()[2]
    nrows = fn(p_keys, p_counts, n, min_count, None, None, None, None, stats.ctypes.data)
    out_keys = np.empty(nrows, dtype=np.uint64)
    out_toks = np.empty((nrows, _ALPHA_TABLE_K), dtype=np.uint16)
    out_scores = np.empty((nrows, _ALPHA_TABLE_K), dtype=np.uint8)
    out_row_counts = np.empty(nrows, dtype=np.uint32)
    if nrows > 0:
        fn(
            p_keys, p_counts, n, min_count,
            out_keys.ctypes.data, out_toks.ctypes.data, out_scores.ctypes.data,
            out_row_counts.ctypes.data, stats.ctypes.data,
        )
    return out_keys, out_toks, out_scores, out_row_counts, (float(stats[0]), float(stats[1]), float(stats[2]))


def alpha_scan_targets(idx, vocab_arrays, table_arrays, y=None):
    """Scan causal alpha-memory + prefix-trie channel probabilities and mapped masses for idx (B, T).

    Returns `(p_ch, s_ch)`, both CPU float64 tensors of shape `(B, T, 7)`.
    """
    if idx.device.type != "cpu":
        raise ValueError("idx must be a CPU tensor")
    idx = _tokens(idx)
    if idx.ndim != 2:
        raise ValueError(f"idx must be 2D (B, T), got shape {tuple(idx.shape)}")
    B, T = idx.shape
    if B > _INT32_MAX or T > _INT32_MAX:
        raise OverflowError("alpha scan dimensions exceed 32-bit C int bounds")

    vocab_args, _, _, v_keep = _alpha_vocab_c_args(vocab_arrays)
    table_args, t_keep = _alpha_table_c_args(table_arrays)

    y_ptr = None
    y_grid = None
    if y is not None:
        if y.device.type != "cpu":
            raise ValueError("y must be a CPU tensor")
        y_grid = _tokens(y)
        if y_grid.numel() != B * T:
            raise ValueError(f"y must have {B * T} elements, got shape {tuple(y_grid.shape)}")
        y_grid = y_grid.reshape(B, T)
        y_ptr = y_grid.data_ptr() if (B and T) else None

    p_ch = torch.empty((B, T, _ALPHA_CHANNELS), dtype=torch.float64)
    s_ch = torch.empty((B, T, _ALPHA_CHANNELS), dtype=torch.float64)
    fn = _alpha_memory_kernels()[3]
    status = fn(
        idx.data_ptr() if (B and T) else None, y_ptr, B, T,
        *vocab_args, *table_args,
        p_ch.data_ptr() if (B and T) else None,
        s_ch.data_ptr() if (B and T) else None,
    )
    del y_grid, v_keep, t_keep
    _check_alpha_status(status)
    return p_ch, s_ch


def alpha_mix_logprobs(
    idx, base_logp, vocab_arrays, table_arrays, weights, prior, rate, logit_bound=6.0, following=None
):
    """Mix full-vocab base log-probs (B, T, V) with causal alpha memory + online log-odds gate (native/alpha_memory.c).

    Returns a fresh CPU float32 tensor of shape `(B, T, V)`.
    """
    if idx.device.type != "cpu" or base_logp.device.type != "cpu":
        raise ValueError("alpha_mix_logprobs requires CPU tensors")
    idx = _tokens(idx)
    if idx.ndim != 2:
        raise ValueError(f"idx must be 2D (B, T), got shape {tuple(idx.shape)}")
    B, T = idx.shape
    if B > _INT32_MAX or T > _INT32_MAX:
        raise OverflowError("alpha mix dimensions exceed 32-bit C int bounds")

    vocab_args, vocab, _, v_keep = _alpha_vocab_c_args(vocab_arrays)
    table_args, t_keep = _alpha_table_c_args(table_arrays)
    w_arr = _alpha_weights_c_arg(weights)
    prior_f, rate_f, bound_f = _alpha_validate_gate(prior, rate, logit_bound)

    base_logp = base_logp.detach().contiguous().to(torch.float32)
    if base_logp.shape != (B, T, vocab):
        raise ValueError(f"base_logp must have shape {(B, T, vocab)}, got {tuple(base_logp.shape)}")

    flw_grid = None
    flw_ptr = None
    if following is not None:
        if following.device.type != "cpu":
            raise ValueError("following must be a CPU tensor")
        flw_grid = _tokens(following)
        if flw_grid.shape != (B, T):
            raise ValueError(f"following must have shape {(B, T)}, got {tuple(flw_grid.shape)}")
        flw_ptr = flw_grid.data_ptr() if (B and T) else None

    out = torch.empty_like(base_logp)
    fn = _alpha_memory_kernels()[4]
    status = fn(
        idx.data_ptr() if (B and T) else None,
        base_logp.data_ptr() if (B and T) else None,
        flw_ptr, B, T,
        *vocab_args, *table_args,
        w_arr.ctypes.data, prior_f, rate_f, bound_f,
        out.data_ptr() if (B and T) else None,
    )
    del flw_grid, w_arr, v_keep, t_keep
    _check_alpha_status(status)
    return out


def alpha_mix_target_nll(
    idx, targets, base_nll, vocab_arrays, table_arrays, weights, prior, rate, logit_bound=6.0, following=None
):
    """Compute exact per-position mixed target NLL (B, T) sharing the native online-gate step helper."""
    if idx.device.type != "cpu" or targets.device.type != "cpu" or base_nll.device.type != "cpu":
        raise ValueError("alpha_mix_target_nll requires CPU tensors")
    idx = _tokens(idx)
    if idx.ndim != 2:
        raise ValueError(f"idx must be 2D (B, T), got shape {tuple(idx.shape)}")
    B, T = idx.shape
    if B > _INT32_MAX or T > _INT32_MAX:
        raise OverflowError("alpha mix dimensions exceed 32-bit C int bounds")

    vocab_args, _, _, v_keep = _alpha_vocab_c_args(vocab_arrays)
    table_args, t_keep = _alpha_table_c_args(table_arrays)
    w_arr = _alpha_weights_c_arg(weights)
    prior_f, rate_f, bound_f = _alpha_validate_gate(prior, rate, logit_bound)

    tgt_grid = _tokens(targets)
    if tgt_grid.numel() != B * T:
        raise ValueError(f"targets must have {B * T} elements, got shape {tuple(tgt_grid.shape)}")
    tgt_grid = tgt_grid.reshape(B, T)

    base_nll = base_nll.detach().contiguous().to(torch.float32)
    if base_nll.numel() != B * T:
        raise ValueError(f"base_nll must have {B * T} elements, got shape {tuple(base_nll.shape)}")
    base_nll = base_nll.reshape(B, T)

    flw_grid = None
    flw_ptr = None
    if following is not None:
        if following.device.type != "cpu":
            raise ValueError("following must be a CPU tensor")
        flw_grid = _tokens(following)
        if flw_grid.shape != (B, T):
            raise ValueError(f"following must have shape {(B, T)}, got {tuple(flw_grid.shape)}")
        flw_ptr = flw_grid.data_ptr() if (B and T) else None

    out = torch.empty((B, T), dtype=torch.float32)
    fn = _alpha_memory_kernels()[5]
    status = fn(
        idx.data_ptr() if (B and T) else None,
        tgt_grid.data_ptr() if (B and T) else None,
        flw_ptr,
        base_nll.data_ptr() if (B and T) else None,
        B, T,
        *vocab_args, *table_args,
        w_arr.ctypes.data, prior_f, rate_f, bound_f,
        out.data_ptr() if (B and T) else None,
    )
    del tgt_grid, flw_grid, w_arr, v_keep, t_keep
    _check_alpha_status(status)
    return out


def alpha_stream_sizeof():
    """Size in bytes of C `AlphaStreamState` for incremental streaming decode."""
    return int(_alpha_memory_kernels()[6]())


def alpha_stream_init(state_buf, prior, rate, logit_bound=6.0):
    """Initialize an aligned `AlphaStreamState` buffer for incremental streaming decode."""
    ptr, nbytes = _alpha_stream_ptr(state_buf)
    prior_f, rate_f, bound_f = _alpha_validate_gate(prior, rate, logit_bound)
    status = _alpha_memory_kernels()[7](ptr, nbytes, prior_f, rate_f, bound_f)
    _check_alpha_status(status)


def alpha_stream_alloc(prior, rate, logit_bound=6.0):
    """Allocate and initialize an 8-byte-aligned `AlphaStreamState` buffer."""
    nbytes = alpha_stream_sizeof()
    buf = (ctypes.c_uint64 * ((nbytes + 7) // 8))()
    alpha_stream_init(buf, prior, rate, logit_bound)
    return buf


def alpha_stream_step_mix(
    state_buf, token, following, base_logp, vocab_arrays, table_arrays, weights, need_logits=True
):
    """Advance incremental `AlphaStreamState` by one token, optionally mixing `base_logp` (vocab,) and updating hedge.

    Returns a fresh CPU float32 tensor of shape `(vocab,)` when `need_logits=True`, or `None` when `need_logits=False`.
    """
    ptr, nbytes = _alpha_stream_ptr(state_buf)
    tok = _alpha_validate_int(token, "token")
    flw = _alpha_validate_int(following, "following")
    vocab_args, vocab, _, v_keep = _alpha_vocab_c_args(vocab_arrays)
    table_args, t_keep = _alpha_table_c_args(table_arrays)
    w_arr = _alpha_weights_c_arg(weights)

    base_ptr = None
    base_f32 = None
    if base_logp is not None:
        if base_logp.device.type != "cpu":
            raise ValueError("base_logp must be a CPU tensor")
        base_f32 = base_logp.detach().contiguous().to(torch.float32)
        if base_f32.shape != (vocab,):
            raise ValueError(f"base_logp must have shape ({vocab},), got {tuple(base_f32.shape)}")
        base_ptr = base_f32.data_ptr()

    out = torch.empty((vocab,), dtype=torch.float32) if need_logits else None
    out_ptr = out.data_ptr() if out is not None else None
    status = _alpha_memory_kernels()[8](
        ptr, nbytes, tok, flw, base_ptr,
        *vocab_args, *table_args,
        w_arr.ctypes.data, out_ptr,
    )
    del base_f32, w_arr, v_keep, t_keep
    _check_alpha_status(status)
    return out


def alpha_stream_step_target(
    state_buf, token, following, base_following_logp, vocab_arrays, table_arrays, weights
):
    """Advance incremental `AlphaStreamState` by one token and update hedge using only `following`'s base log-prob."""
    import math

    ptr, nbytes = _alpha_stream_ptr(state_buf)
    tok = _alpha_validate_int(token, "token")
    flw = _alpha_validate_int(following, "following")
    if isinstance(base_following_logp, bool):
        raise ValueError(f"base_following_logp must be a real float, got {base_following_logp!r}")
    lp = float(base_following_logp)
    if math.isnan(lp) or lp == math.inf:
        raise ValueError(f"base_following_logp must not be NaN or +inf, got {base_following_logp!r}")
    vocab_args, _, _, v_keep = _alpha_vocab_c_args(vocab_arrays)
    table_args, t_keep = _alpha_table_c_args(table_arrays)
    w_arr = _alpha_weights_c_arg(weights)

    status = _alpha_memory_kernels()[9](
        ptr, nbytes, tok, flw, lp,
        *vocab_args, *table_args,
        w_arr.ctypes.data,
    )
    del w_arr, v_keep, t_keep
    _check_alpha_status(status)


class AlphaStreamHandle:
    """Validated, pre-bound ctypes handle for low-overhead incremental streaming alpha-memory calls."""

    def __init__(self, vocab_arrays, table_arrays, weights, prior, rate, logit_bound=6.0):
        vocab_args, vocab, _, v_keep = _alpha_vocab_c_args(vocab_arrays)
        table_args, t_keep = _alpha_table_c_args(table_arrays)
        w_arr = _alpha_weights_c_arg(weights)
        prior_f, rate_f, bound_f = _alpha_validate_gate(prior, rate, logit_bound)

        self._buf = alpha_stream_alloc(prior_f, rate_f, bound_f)
        self._ptr, self._nbytes = _alpha_stream_ptr(self._buf)
        self._vocab = vocab
        self._prior = prior_f
        self._rate = rate_f
        self._bound = bound_f
        self._c_tail = (*vocab_args, *table_args, w_arr.ctypes.data)
        self._keepalive = (v_keep, t_keep, w_arr)

        kernels = _alpha_memory_kernels()
        self._fn_init = kernels[7]
        self._fn_mix = kernels[8]
        self._fn_target = kernels[9]

    def reset(self):
        status = self._fn_init(self._ptr, self._nbytes, self._prior, self._rate, self._bound)
        _check_alpha_status(status)

    def step_mix(self, token, following, base_logp, need_logits=True):
        tok = _alpha_validate_int(token, "token")
        flw = _alpha_validate_int(following, "following")
        base_ptr = None
        base_f32 = None
        if base_logp is not None:
            if base_logp.device.type != "cpu":
                raise ValueError("base_logp must be a CPU tensor")
            base_f32 = base_logp.detach().contiguous().to(torch.float32)
            if base_f32.shape != (self._vocab,):
                raise ValueError(f"base_logp must have shape ({self._vocab},), got {tuple(base_f32.shape)}")
            base_ptr = base_f32.data_ptr()

        out = torch.empty((self._vocab,), dtype=torch.float32) if need_logits else None
        out_ptr = out.data_ptr() if out is not None else None
        status = self._fn_mix(
            self._ptr, self._nbytes, tok, flw, base_ptr, *self._c_tail, out_ptr,
        )
        del base_f32
        _check_alpha_status(status)
        return out

    def step_target(self, token, following, base_following_logp):
        import math

        tok = _alpha_validate_int(token, "token")
        flw = _alpha_validate_int(following, "following")
        if isinstance(base_following_logp, bool):
            raise ValueError(f"base_following_logp must be a real float, got {base_following_logp!r}")
        lp = float(base_following_logp)
        if math.isnan(lp) or lp == math.inf:
            raise ValueError(f"base_following_logp must not be NaN or +inf, got {base_following_logp!r}")
        status = self._fn_target(self._ptr, self._nbytes, tok, flw, lp, *self._c_tail)
        _check_alpha_status(status)
