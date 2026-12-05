"""Compact causal syntax features from a byte-level tokenizer's vocabulary."""
import ctypes
from array import array
from functools import cache

import torch

from spelling import vocabulary

SYNTAX_FIELDS = 7
SYNTAX_ROWS = 71  # Disjoint ranges defined in native/syntax.c.


@cache
def _kernel():
    try:
        from native import _native

        scan = _native.syntax_scan_v2
        state_size = _native.syntax_state_size
    except (AttributeError, OSError) as error:
        raise RuntimeError("syntax features require rebuilding the native kernels with native/build.sh") from error
    pointer, size, integer, data = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int64, ctypes.c_char_p
    scan.argtypes = [pointer, size, size, data, data, size, integer, pointer, pointer]
    scan.restype = ctypes.c_int
    state_size.argtypes = []
    state_size.restype = size
    return scan, state_size()


class SyntaxVocabulary:
    """The exact bytes of ordinary tokens, packed once per model.

    Each token gets seven embedding IDs from the state after reading its bytes. They represent the three bracket
    depths, leading indentation (tabs advance to the next multiple of eight), line phase, lexical mode and progress
    within that mode. Three backticks return the scanner to code. Each input row and each BOS resets the scan.
    """

    def __init__(self, tokenizer):
        pieces, special = vocabulary(tokenizer)
        offsets = array("I", [0])
        data = bytearray()
        for token, piece in enumerate(pieces):
            if token not in special:
                data.extend(piece)
            offsets.append(len(data))
        self._pieces = bytes(data)
        self._offsets = offsets.tobytes()
        self._bos = tokenizer.bos
        self._vocab = tokenizer.vocab

    def _scan(self, idx, state=None):
        if idx.ndim != 2 or idx.device.type != "cpu" or idx.dtype not in (torch.int32, torch.int64):
            raise ValueError("syntax features require a 2D CPU tensor of token ids")
        idx = idx.to(torch.int64).contiguous()
        rows = torch.empty((*idx.shape, SYNTAX_FIELDS), dtype=torch.int64, device=idx.device)
        scan, _ = _kernel()
        error = scan(idx.data_ptr(), *idx.shape, self._pieces, self._offsets, self._vocab, self._bos,
                     rows.data_ptr(), state)
        if error:
            raise IndexError("token id outside the syntax vocabulary")
        return rows

    def rows(self, idx):
        """The seven embedding IDs for each token in independent rows of input."""
        return self._scan(idx)

    def step(self, idx, state):
        """The next seven embedding IDs and the updated state owned by this reader."""
        if idx.shape != (1, 1):
            raise ValueError("a syntax step takes one token")
        if state is None:
            _, size = _kernel()
            state = ctypes.create_string_buffer(size)
        return self._scan(idx, state), state
