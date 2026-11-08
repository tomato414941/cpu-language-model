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
