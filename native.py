"""Native kernels (native/*.c), built by native/build.sh for x86-64 CPUs with AVX2 (x86-64-v3), and called through
ctypes with the tensors' data pointers, so that they depend on neither Python's nor PyTorch's headers."""
import ctypes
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
    return x.detach().contiguous().to(torch.int64)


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


_native.count_lookup.argtypes = [
    _pointer, _int, _int, _int64, _int, _int,
    _pointer, _pointer, _pointer, _pointer,
    _pointer, _pointer, _pointer,
    _pointer, _pointer,
]
_native.count_lookup.restype = None


def _data_ptr(array):
    return array.data_ptr() if isinstance(array, torch.Tensor) else array.ctypes.data


def count_lookup(idx, bos, k, keys, tokens, scores, tokens0, scores0, levels):
    """Look up COUNT n-gram candidates for every position of idx (B, T) across order 0 and orders 1..len(keys)
    (native/count_lookup.c). Returns (tokens: int64[B, T, (len(keys)+1)*k], weights: float32[B, T, (len(keys)+1)*k])."""
    idx = _tokens(idx)
    B, T = idx.shape
    num_orders = len(keys)
    total = (num_orders + 1) * k
    out_tokens = torch.empty((B, T, total), dtype=torch.int64)
    out_weights = torch.empty((B, T, total), dtype=torch.float32)
    key_ptrs = (ctypes.c_void_p * num_orders)(*(_data_ptr(arr) for arr in keys))
    lengths = (ctypes.c_int64 * num_orders)(*(len(arr) for arr in keys))
    tok_ptrs = (ctypes.c_void_p * num_orders)(*(_data_ptr(arr) for arr in tokens))
    score_ptrs = (ctypes.c_void_p * num_orders)(*(_data_ptr(arr) for arr in scores))
    _native.count_lookup(
        idx.data_ptr(), B, T, bos, k, num_orders,
        key_ptrs, lengths, tok_ptrs, score_ptrs,
        _data_ptr(tokens0), _data_ptr(scores0), _data_ptr(levels),
        out_tokens.data_ptr(), out_weights.data_ptr(),
    )
    return out_tokens, out_weights
