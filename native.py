"""Native kernels (native/*.c), built by native/build.sh for x86-64 CPUs with AVX2 (x86-64-v3), and called through
ctypes with the tensors' data pointers, so that they depend on neither Python's nor PyTorch's headers."""
import ctypes
import os

import torch

_library = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "native", "libcpulm.so"))
_library.match_predict.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int,
                                   ctypes.c_void_p, ctypes.c_void_p]
_library.match_predict.restype = None


def match_predict(x, bos, minlen):
    """For every position of the rows of x, the token that followed the earlier occurrence of the match that ends
    there (-1 if none) and the match's length in tokens (0 if none); see native/match.c."""
    x = x.detach().contiguous().to(torch.int64)
    B, T = x.shape
    predicted = torch.empty((B, T), dtype=torch.int64)
    length = torch.empty((B, T), dtype=torch.int32)
    _library.match_predict(x.data_ptr(), B, T, bos, minlen, predicted.data_ptr(), length.data_ptr())
    return predicted, length

BUCKET_BYTES = 32  # native/ngram.c's Bucket
_pointer, _int, _int64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64
_library.ngram_update.argtypes = [_pointer, _int64, _int, _pointer, _pointer, _pointer, _int, _int, _int64]
_library.ngram_targets.argtypes = [_pointer, _int64, _int, _pointer, _int, _pointer, _pointer, _int, _int, _int64,
                                   _pointer, _pointer]
_library.ngram_distributions.argtypes = [_pointer, _int64, _int, _pointer, _int, _pointer, _int, _int, _int64,
                                         _pointer, _pointer]


def _tokens(x):
    return x.detach().contiguous().to(torch.int64)


def ngram_update(tables, buckets, orders, unigram, x, y, bos):
    """Count every target after the contexts that end before it (targets below zero are skipped)."""
    x, y = _tokens(x), _tokens(y)
    _library.ngram_update(tables.data_ptr(), buckets, orders, unigram.data_ptr(), x.data_ptr(), y.data_ptr(),
                          x.shape[0], x.shape[1], bos)


def ngram_targets(tables, buckets, orders, unigram, vocab, x, y, bos):
    """The targets' interpolated log-probabilities (B, T) and the orders' features (B, T, orders)."""
    x, y = _tokens(x), _tokens(y)
    logp = torch.empty(x.shape, dtype=torch.float32)
    features = torch.empty(*x.shape, orders, dtype=torch.float32)
    _library.ngram_targets(tables.data_ptr(), buckets, orders, unigram.data_ptr(), vocab, x.data_ptr(),
                           y.data_ptr(), x.shape[0], x.shape[1], bos, logp.data_ptr(), features.data_ptr())
    return logp, features


def ngram_distributions(tables, buckets, orders, unigram, vocab, x, bos):
    """The interpolated log-probabilities of every token (B, T, vocab) and the orders' features (B, T, orders)."""
    x = _tokens(x)
    out = torch.empty(*x.shape, vocab, dtype=torch.float32)
    features = torch.empty(*x.shape, orders, dtype=torch.float32)
    _library.ngram_distributions(tables.data_ptr(), buckets, orders, unigram.data_ptr(), vocab, x.data_ptr(),
                                 x.shape[0], x.shape[1], bos, out.data_ptr(), features.data_ptr())
    return out, features
