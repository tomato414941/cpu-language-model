"""Precomputed COUNT n-gram tables (orders 0..5, up to 65,536 vocab) for CPU language models.

For each history of 1..5 tokens seen at least `floor` times in overlap-excluded corpus text, stores the `K = 8`
most frequent next tokens (`uint16`) and their quantized conditional probabilities (`uint8`, -log2(p) in sixteenths),
plus the top `K` unigrams for order 0.

History keys use the same 64-bit signed wraparound polynomial hash across NumPy (building), PyTorch (reference lookup),
and C (batched prefetched lookup in native/count_lookup.c): the top 48 bits hold the mixed history key and the low 16
bits hold the next token during counting.

Usage:
    python count_table.py runs/count-table --data data --mix fineweb-edu:2 finemath-4plus:1 --tokens 50e6
"""
import argparse
import itertools
import json
import multiprocessing
import os
import shutil
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np

LENGTHS = (1, 2, 3, 4, 5)  # history lengths with their own tables; order 0 (empty history) has one row
ORDERS = len(LENGTHS) + 1
K = 8
MAX_VOCAB = 65536
NEXT_BITS = 16  # low 16 bits hold the uint16 next token during counting; top 48 bits hold the history key
KEY_MASK = -(1 << NEXT_BITS)
EMPTY = 255  # score byte for an unused slot (weight 0.0)
STEPS_PER_HALVING = 16  # scores stored as round(-log2(p) * 16) in uint8
DEFAULT_COUNT_OUTPUT_MAX_WEIGHT = 0.85
COUNT_OUTPUT_FEATURES = 2 * ORDERS


def signed(value):
    return value - (1 << 64) if value >= 1 << 63 else value


PRIME = signed(0x9E3779B97F4A7C15)
MIX = signed(0xC2B2AE3D27D4EB4F)
LOW_35 = (1 << 35) - 1


def mixed(hashed):
    """Spread the bits of a 64-bit signed polynomial hash identically in NumPy and PyTorch."""
    hashed = hashed * MIX
    hashed = hashed ^ ((hashed >> 29) & LOW_35)
    hashed = hashed * PRIME
    return hashed & KEY_MASK


def history_keys(values, length):
    """Keys of histories of `length` tokens ending at positions length-1..n-1 of the last axis.

    `values` holds token ids plus one as signed int64 (NumPy array or PyTorch tensor).
    """
    n = values.shape[-1]
    hashed = values[..., length - 1 :] * 0
    for back in range(length):
        hashed = hashed * PRIME + values[..., length - 1 - back : n - back]
    return mixed(hashed)


def quantized(scores):
    """Quantize probabilities in (0, 1] into sixteenths of halvings below EMPTY."""
    steps = np.rint(-np.log2(scores) * STEPS_PER_HALVING)
    return np.clip(steps, 0, EMPTY - 1).astype(np.uint8)


def score_levels():
    """Float32 probability value for each of the 256 quantized score bytes."""
    levels = 2.0 ** (-np.arange(256) / STEPS_PER_HALVING)
    levels[EMPTY] = 0.0
    return levels.astype(np.float32)


def balanced_parts(counts, parts):
    """Assign each token id to one of `parts` balanced groups by descending frequency."""
    part_of = np.zeros(len(counts), dtype=np.int32)
    loads = np.zeros(parts, dtype=np.int64)
    for token in np.argsort(-counts, kind="stable"):
        part = int(np.argmin(loads))
        part_of[token] = part
        loads[part] += counts[token]
    return part_of


def top_continuations(pairs, counts, floor, k):
    """For each history seen at least `floor` times, return its top `k` next tokens and quantized scores."""
    history = pairs & KEY_MASK
    starts = np.flatnonzero(np.concatenate(([True], history[1:] != history[:-1]))) if len(pairs) else pairs
    sizes = np.diff(np.concatenate((starts, [len(pairs)])))
    occurrences = np.add.reduceat(counts, starts) if len(starts) else np.zeros(0, dtype=np.int64)
    kept = occurrences >= floor
    if not kept.any():
        return np.zeros(0, dtype=np.int64), np.zeros((0, k), dtype=np.uint16), np.zeros((0, k), dtype=np.uint8)
    wanted = np.repeat(kept, sizes)
    pairs, counts = pairs[wanted], counts[wanted]
    sizes, occurrences = sizes[kept], occurrences[kept]
    starts = np.concatenate(([0], np.cumsum(sizes)[:-1])).astype(np.int64)
    history = pairs & KEY_MASK
    order = np.lexsort((pairs & ~KEY_MASK, -counts, history))
    ranks = np.arange(len(pairs)) - np.repeat(starts, sizes)
    chosen = order[ranks < k]
    row = np.repeat(np.arange(len(starts)), np.minimum(sizes, k))
    slot = ranks[ranks < k]
    tokens = np.zeros((len(starts), k), dtype=np.uint16)
    scores = np.full((len(starts), k), EMPTY, dtype=np.uint8)
    tokens[row, slot] = (pairs[chosen] & ~KEY_MASK).astype(np.uint16)
    scores[row, slot] = quantized(counts[chosen] / np.repeat(occurrences, np.minimum(sizes, k)))
    return history[starts], tokens, scores


def count_pairs(tokens, length, mine, bos, chunk, bound):
    """Return packed (history_key | next_token) pairs for histories whose last token is marked in `mine`.

    A history may start with `bos` at its oldest position but holds no internal `bos`.
    """
    pairs = np.empty(bound, dtype=np.int64)
    filled = 0
    for start in range(0, len(tokens) - length, chunk):
        window = np.asarray(tokens[start : min(len(tokens), start + chunk + length)])
        chosen = np.flatnonzero(mine[window[length - 1 : -1]])
        for back in range(1, length):
            chosen = chosen[window[chosen + back] != bos]
        hashed = np.zeros(len(chosen), dtype=np.int64)
        for back in range(length):
            hashed = hashed * PRIME + (window[chosen + (length - 1 - back)].astype(np.int64) + 1)
        pairs[filled : filled + len(chosen)] = mixed(hashed) | window[chosen + length].astype(np.int64)
        filled += len(chosen)
    return pairs[:filled]


def sorted_counts(pairs):
    """Distinct values of a sorted 1D array and their run lengths."""
    if not len(pairs):
        return pairs, np.zeros(0, dtype=np.int64)
    starts = np.concatenate(([0], np.flatnonzero(pairs[1:] != pairs[:-1]) + 1))
    return pairs[starts], np.diff(np.concatenate((starts, [len(pairs)])))


def history_slices(pairs, size):
    """Consecutive slices of sorted pairs, each about `size` elements, never splitting a history key."""
    start = 0
    while True:
        end = min(start + size, len(pairs))
        if end < len(pairs):
            end = int(np.searchsorted(pairs, (pairs[end - 1] & KEY_MASK) | ~KEY_MASK, side="right"))
        yield pairs[start:end]
        if end == len(pairs):
            return
        start = end


def _count_part(tokens, length, mine, bound, bos, chunk, floor, k):
    if bound <= 0 or len(tokens) <= length:
        return np.zeros(0, dtype=np.int64), np.zeros((0, k), dtype=np.uint16), np.zeros((0, k), dtype=np.uint8)
    pairs = count_pairs(tokens, length, mine, bos, chunk, bound)
    pairs.sort()
    rows = [top_continuations(*sorted_counts(piece), floor, k) for piece in history_slices(pairs, chunk)]
    return tuple(np.concatenate(column) for column in zip(*rows))


def _save_ordered_npy(path, arr, order, chunk):
    """Write `arr[order]` to a standard C-contiguous .npy file in chunks without allocating a full sorted copy."""
    header = {
        "descr": np.lib.format.dtype_to_descr(arr.dtype),
        "fortran_order": False,
        "shape": (len(order), *arr.shape[1:]),
    }
    with open(path, "wb") as file:
        np.lib.format.write_array_header_1_0(file, header)
        for start in range(0, len(order), chunk):
            end = min(start + chunk, len(order))
            np.ascontiguousarray(arr[order[start:end]]).tofile(file)


def _part_rows(task):
    path, total_len, length, mine, bound, bos, chunk, floor, k = task
    tokens = np.memmap(path, dtype=np.uint16, mode="r", shape=(total_len,))
    return _count_part(tokens, length, mine, bound, bos, chunk, floor, k)


def build_from_tokens(
    tokens: np.ndarray,
    output: Path,
    vocab: int,
    bos: int,
    floor: int = 4,
    k: int = K,
    parts: int = 4,
    chunk: int = 1 << 20,
    workers: int = 1,
    metadata: dict | None = None,
) -> dict:
    """Build a COUNT table directory atomically from a 1D uint16 token array or memmap."""
    if vocab <= 0 or vocab > MAX_VOCAB:
        raise ValueError(f"vocab must be in 1..{MAX_VOCAB}, got {vocab}")
    if not (0 <= bos < vocab):
        raise ValueError(f"bos must be in 0..{vocab - 1}, got {bos}")
    if floor < 1 or k < 1 or parts < 1 or chunk < 1 or workers < 1:
        raise ValueError("floor, k, parts, chunk, and workers must all be >= 1")

    output = Path(output)
    if output.exists():
        raise ValueError(f"output already exists: {output}")

    arr = tokens if isinstance(tokens, np.memmap) and tokens.dtype == np.uint16 else np.asarray(tokens)
    if arr.ndim != 1:
        raise ValueError(f"tokens must be 1D, got shape {arr.shape}")
    if arr.dtype != np.uint16:
        if len(arr) and (int(arr.min()) < 0 or int(arr.max()) >= vocab):
            raise ValueError(f"token ids must lie in 0..{vocab - 1}")
        arr = np.ascontiguousarray(arr, dtype=np.uint16)

    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=output.parent))
    spill_dir = None
    try:
        counts = np.zeros(vocab, dtype=np.int64)
        for start in range(0, len(arr), chunk):
            block = np.asarray(arr[start : start + chunk])
            bc = np.bincount(block, minlength=vocab)
            if len(bc) > vocab:
                raise ValueError(f"tokens contain id >= vocab ({vocab})")
            counts += bc

        tokens0 = np.zeros(k, dtype=np.uint16)
        scores0 = np.full(k, EMPTY, dtype=np.uint8)
        total = int(counts.sum())
        if total > 0:
            best = np.argsort(-counts, kind="stable")[:k]
            present = counts[best] > 0
            n_present = int(present.sum())
            if n_present > 0:
                tokens0[:n_present] = best[present].astype(np.uint16)
                scores0[:n_present] = quantized(counts[best[present]] / total)
        np.save(staging / "tokens0.npy", tokens0)
        np.save(staging / "scores0.npy", scores0)

        part_of = balanced_parts(counts, parts)
        groups = [(part_of == part, int(counts[part_of == part].sum())) for part in range(parts)]

        memmap_path = None
        use_pool = workers > 1 and len(arr) > 0
        if use_pool:
            if isinstance(arr, np.memmap) and arr.filename and arr.offset == 0:
                memmap_path = Path(arr.filename)
            else:
                spill_dir = Path(tempfile.mkdtemp(prefix=".count-spill-", dir=output.parent))
                memmap_path = spill_dir / "tokens.bin"
                arr.tofile(memmap_path)

        rows = {}
        pool = multiprocessing.get_context("spawn").Pool(workers) if use_pool else None
        try:
            for length in LENGTHS:
                began = time.time()
                if pool is None:
                    pieces = [list(_count_part(arr, length, mine, bound, bos, chunk, floor, k)) for mine, bound in groups]
                else:
                    tasks = [(memmap_path, len(arr), length, mine, bound, bos, chunk, floor, k)
                             for mine, bound in groups]
                    pieces = [list(piece) for piece in pool.imap(_part_rows, tasks)]
                total_rows = sum(len(piece[0]) for piece in pieces)

                def take_column(col, dtype, shape):
                    col_arr = np.empty(shape, dtype=dtype)
                    offset = 0
                    for piece in pieces:
                        part = piece[col]
                        piece[col] = None
                        n = len(part)
                        col_arr[offset : offset + n] = part
                        offset += n
                        del part
                    return col_arr

                keys = take_column(0, np.int64, (total_rows,))
                order = np.argsort(keys, kind="stable")
                _save_ordered_npy(staging / f"keys{length}.npy", keys, order, chunk)
                del keys
                candidates = take_column(1, np.uint16, (total_rows, k))
                _save_ordered_npy(staging / f"tokens{length}.npy", candidates, order, chunk)
                del candidates
                scores = take_column(2, np.uint8, (total_rows, k))
                del pieces
                _save_ordered_npy(staging / f"scores{length}.npy", scores, order, chunk)
                del scores, order
                rows[length] = int(total_rows)
                if metadata is not None:
                    print(json.dumps({"history_tokens": length, "rows": rows[length],
                                      "seconds": round(time.time() - began, 1)}), flush=True)
        finally:
            if pool is not None:
                pool.close()
                pool.join()

        manifest = {
            "tokens": int(len(arr)),
            "vocab": int(vocab),
            "bos": int(bos),
            "floor": int(floor),
            "k": int(k),
            "orders": ORDERS,
            "lengths": list(LENGTHS),
            "rows": rows,
            "bytes": sum(f.stat().st_size for f in staging.iterdir()),
        }
        if metadata:
            manifest.update(metadata)
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        os.replace(staging, output)
        return manifest
    finally:
        if staging.exists():
            shutil.rmtree(staging)
        if spill_dir is not None and spill_dir.exists():
            shutil.rmtree(spill_dir)


class CountTable:
    """Precomputed COUNT n-gram table on CPU for native C/AVX2 or PyTorch reference lookup."""

    history_length = LENGTHS[-1]

    def __init__(self, directory, use_native=True, mmap=True):
        import torch

        directory = Path(directory)
        manifest_path = directory / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"no COUNT table manifest in {directory}")
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.bos = int(self.manifest["bos"])
        self.vocab = int(self.manifest["vocab"])
        self.k = int(self.manifest["k"])
        self.use_native = bool(use_native)
        self.mmap = bool(mmap)
        if self.vocab <= 0 or self.vocab > MAX_VOCAB:
            raise ValueError(f"COUNT table vocab {self.vocab} out of range 1..{MAX_VOCAB}")
        if not (0 <= self.bos < self.vocab):
            raise ValueError(f"COUNT table bos {self.bos} out of range 0..{self.vocab - 1}")
        if self.k < 1:
            raise ValueError(f"COUNT table k must be >= 1, got {self.k}")

        def load_array(name, expected_dtype, expected_shape=None):
            raw = np.load(directory / f"{name}.npy", mmap_mode="r" if self.mmap else None)
            if raw.dtype != expected_dtype:
                raise ValueError(f"{name}.npy has dtype {raw.dtype}, expected {expected_dtype}")
            if expected_shape is not None and raw.shape != expected_shape:
                raise ValueError(f"{name}.npy has shape {raw.shape}, expected {expected_shape}")
            return raw if raw.flags.c_contiguous else np.ascontiguousarray(raw)

        self._tokens_np = [load_array("tokens0", np.uint16, (self.k,))]
        self._scores_np = [load_array("scores0", np.uint8, (self.k,))]
        self._keys_np = [None]
        for length in LENGTHS:
            keys_arr = load_array(f"keys{length}", np.int64)
            if keys_arr.ndim != 1:
                raise ValueError(f"keys{length}.npy has shape {keys_arr.shape}, expected 1D")
            rows = len(keys_arr)
            self._keys_np.append(keys_arr)
            self._tokens_np.append(load_array(f"tokens{length}", np.uint16, (rows, self.k)))
            self._scores_np.append(load_array(f"scores{length}", np.uint8, (rows, self.k)))
        self._levels_np = np.ascontiguousarray(score_levels())

        # Table arrays are strictly read-only views (backed by mmap_mode="r" when mmap=True);
        # neither native.count_lookup nor candidates_ref ever mutates them.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="The given NumPy array is not writable", category=UserWarning)
            self.keys = [None] + [torch.from_numpy(arr) for arr in self._keys_np[1:]]
            self.tokens = [torch.from_numpy(arr) for arr in self._tokens_np]
            self.scores = [torch.from_numpy(arr) for arr in self._scores_np]
        self.levels = torch.from_numpy(self._levels_np)

    def candidates_ref(self, idx, raw=False, last=False):
        """Pure PyTorch searchsorted reference lookup.

        When raw=False (default), returns (tokens, weights) of shape (B, T, ORDERS * k) with weights divided by ORDERS.
        When raw=True, returns (tokens, probs) of shape (B, T, ORDERS, k) with unscaled per-order probabilities.
        When last=True, returns only the final time position (time dimension 1).
        """
        import torch

        if idx.ndim != 2:
            raise ValueError(f"expected 2D idx (B, T), got shape {tuple(idx.shape)}")
        b, t = idx.shape
        k = self.k
        idx_long = idx.detach().to(torch.int64)
        values = idx_long + 1
        seen = torch.cumsum(idx_long == self.bos, dim=1)
        tok0 = (self.tokens[0].view(torch.int16).to(torch.int64) & 0xFFFF).to(idx.device)
        wt0 = self.levels[self.scores[0].to(torch.int64)].to(idx.device)
        tokens = [tok0.expand(b, t, k)]
        weights = [wt0.expand(b, t, k)]
        for length in LENGTHS:
            table = self.keys[length]
            if length > t or not len(table):
                tokens.append(torch.zeros((b, t, k), dtype=torch.int64, device=idx.device))
                weights.append(torch.zeros((b, t, k), dtype=torch.float32, device=idx.device))
                continue
            keys = history_keys(values, length)
            valid = seen[:, length - 1 :] == seen[:, : t - length + 1]
            table_dev = table.to(idx.device)
            place = torch.searchsorted(table_dev, keys).clamp(max=len(table) - 1)
            found = (table_dev[place] == keys) & valid
            place_cpu = place.cpu()
            cand = (self.tokens[length].view(torch.int16)[place_cpu].to(torch.int64) & 0xFFFF).to(idx.device)
            cand = torch.where(found[..., None], cand, 0)
            weight = self.levels[self.scores[length][place_cpu].to(torch.int64)].to(idx.device) * found[..., None]
            gap = (b, length - 1, k)
            tokens.append(torch.cat((torch.zeros(gap, dtype=torch.int64, device=idx.device), cand), dim=1))
            weights.append(torch.cat((torch.zeros(gap, dtype=torch.float32, device=idx.device), weight), dim=1))
        if raw:
            out_toks, out_wts = torch.stack(tokens, dim=2), torch.stack(weights, dim=2)
        else:
            out_toks, out_wts = torch.cat(tokens, dim=-1), torch.cat(weights, dim=-1) / ORDERS
        return (out_toks[:, -1:], out_wts[:, -1:]) if last else (out_toks, out_wts)

    def candidates(self, idx, use_native=None, raw=False, last=False):
        """Look up candidate next tokens and probabilities/weights for idx (B, T).

        When raw=False (default), returns (tokens: int64[B, T, ORDERS*k], weights: float32[B, T, ORDERS*k]).
        When raw=True, returns (tokens: int64[B, T, ORDERS, k], probs: float32[B, T, ORDERS, k]) unscaled per order.
        When last=True, returns only the final time position (time dimension 1).
        """
        native_flag = self.use_native if use_native is None else use_native
        if not native_flag:
            return self.candidates_ref(idx, raw=raw, last=last)
        if idx.ndim != 2:
            raise ValueError(f"expected 2D idx (B, T), got shape {tuple(idx.shape)}")
        if raw:
            from native import count_lookup_raw

            return count_lookup_raw(
                idx, self.bos, self.k,
                self.keys[1:], self.tokens[1:], self.scores[1:],
                self.tokens[0], self.scores[0], self.levels, last=last,
            )
        from native import count_lookup

        return count_lookup(
            idx, self.bos, self.k,
            self.keys[1:], self.tokens[1:], self.scores[1:],
            self.tokens[0], self.scores[0], self.levels, last=last,
        )


def normalize_count_probs(probs):
    """Renormalize per-order candidate probabilities (..., ORDERS, k) in float64 whenever sum_j p_o[j] > 1.0.

    Returns (p_norm, S) in float64 where 0 <= S <= 1.0 strictly and S == p_norm.sum(dim=-1) identically.
    """
    import torch

    p_d = probs.to(torch.float64).clamp_min(0.0)
    S_d = p_d.sum(dim=-1)
    scale = S_d.clamp_min(1.0)
    p_norm = p_d / scale.unsqueeze(-1)
    S_after = p_norm.sum(dim=-1)
    # Guard against 1-ULP float64 overshoot above 1.0 after division.
    p_norm = torch.where((S_after > 1.0).unsqueeze(-1), p_norm * (1.0 - 1e-15), p_norm)
    S_norm = p_norm.sum(dim=-1)
    return p_norm, S_norm


def count_output_features(p_norm, S):
    """Compact no-grad per-position features [S_o, max_j p_o[j]] for each order o, shape (..., 2 * ORDERS) float32."""
    import torch

    max_p = p_norm.max(dim=-1).values
    return torch.stack((S, max_p), dim=-1).flatten(-2).to(torch.float32)


def _log_mix_count_smooth(base_d, neural_weight, alpha_d, matched_p):
    """Exact log(neural_weight * exp(base_d) + sum_o alpha_o * matched_p_o) in float64 with exact finite gradients
    even when matched_p == 0 or alpha == 0."""
    import torch

    log_neural = base_d + torch.log(neural_weight)
    has_p = matched_p > 0.0
    ones = torch.ones_like(matched_p)
    zeros = torch.zeros_like(matched_p)
    log_p = torch.log(torch.where(has_p, matched_p, ones))
    active = has_p & (alpha_d > 0.0)
    log_terms = torch.where(
        active,
        log_p + torch.log(alpha_d.clamp_min(1e-300)),
        log_neural.unsqueeze(-1),
    )
    m = torch.maximum(log_neural, log_terms.max(dim=-1).values).detach()
    neural_scaled = neural_weight * torch.exp(base_d - m)
    count_scaled = torch.where(
        has_p,
        alpha_d * torch.exp((log_p - m.unsqueeze(-1)).clamp(max=700.0)),
        zeros,
    ).sum(dim=-1)
    return m + torch.log(neural_scaled + count_scaled)


def mix_count_target_nll(nll_neural, alpha, toks, p_norm, S, targets, valid=None):
    """Exact O(1)-per-position NLL for P_mix(y) = (1 - sum_o alpha_o S_o) * P_neural(y) + sum_o alpha_o p_o(y).

    Zeroes ignored positions (`targets == -1` or `valid == False`) and preserves exact finite gradients everywhere.
    """
    import torch

    out_dtype = nll_neural.dtype
    device = nll_neural.device
    target_t = targets.to(device=device, dtype=torch.int64)
    is_valid = (target_t != -1) if valid is None else valid.to(device=device, dtype=torch.bool)
    nll_d = nll_neural.to(torch.float64)
    nll_d = torch.where(is_valid, nll_d, torch.zeros_like(nll_d))
    alpha_d = alpha.to(device=device, dtype=torch.float64)
    p_d = p_norm.to(device=device, dtype=torch.float64)
    S_d = S.to(device=device, dtype=torch.float64)
    toks_t = toks.to(device=device, dtype=torch.int64)

    matched = (toks_t == target_t[..., None, None]) & is_valid[..., None, None]
    matched_p = (p_d * matched.to(torch.float64)).sum(dim=-1)
    neural_weight = (1.0 - (alpha_d * S_d).sum(dim=-1)).clamp_min(1e-12)
    nll = -_log_mix_count_smooth(-nll_d, neural_weight, alpha_d, matched_p)
    nll = torch.where(is_valid, nll, torch.zeros_like(nll))
    return nll.to(out_dtype)


def mix_count_logprobs(base_logp, alpha, toks, p_norm, S):
    """Exact full-vocab log-probabilities for P_mix(v) = (1 - sum_o alpha_o S_o) * P_neural(v) + sum_o alpha_o p_o(v).

    Supports any leading batch shape (including 1D `(V,)` for single-step decoding and `(B, T, V)` for batch forward),
    accumulates duplicate candidate tokens across orders accurately, and preserves exact gradients when active.
    Note: under autograd, the differentiable branch materializes dense float64 full-vocab intermediates (training uses
    the O(1) `mix_count_target_nll` path instead, and eval/decoding run under `no_grad`).
    """
    import torch

    out_dtype = torch.float64 if base_logp.dtype == torch.float64 else torch.float32
    device = base_logp.device
    batch_shape = base_logp.shape[:-1]
    vocab = base_logp.shape[-1]
    n_pos = base_logp[..., 0].numel() if batch_shape else 1
    if n_pos == 0 or vocab == 0:
        return base_logp.to(out_dtype)

    alpha_d = alpha.to(device=device, dtype=torch.float64)
    p_d = p_norm.to(device=device, dtype=torch.float64)
    S_d = S.to(device=device, dtype=torch.float64)
    toks_t = toks.to(device=device, dtype=torch.int64)
    m_slots = toks_t.shape[-2] * toks_t.shape[-1]

    flat_toks = toks_t.reshape(n_pos, m_slots)
    if flat_toks.numel() and (int(flat_toks.min()) < 0 or int(flat_toks.max()) >= vocab):
        raise ValueError(f"COUNT candidate token id out of range [0, {vocab})")

    neural_weight = (1.0 - (alpha_d * S_d).sum(dim=-1)).clamp_min(1e-12)
    flat_contrib = (alpha_d.unsqueeze(-1) * p_d).reshape(n_pos, m_slots)

    if torch.is_grad_enabled() and (base_logp.requires_grad or alpha.requires_grad):
        base_d = base_logp.reshape(n_pos, vocab).to(torch.float64)
        nw_col = neural_weight.reshape(n_pos, 1)
        log_neural = base_d + torch.log(nw_col)
        add_prob = torch.zeros_like(base_d).scatter_add(-1, flat_toks, flat_contrib)
        has_add = add_prob > 0.0
        log_add_est = torch.where(has_add, torch.log(torch.where(has_add, add_prob, torch.ones_like(add_prob))), log_neural)
        m = torch.maximum(log_neural, log_add_est).detach()
        cand_mask = torch.zeros_like(base_d).scatter_add(-1, flat_toks, p_d.reshape(n_pos, m_slots)) > 0.0
        p_scaled = (
            nw_col * torch.exp(base_d - m)
            + torch.where(cand_mask, add_prob * torch.exp((-m).clamp(max=700.0)), torch.zeros_like(add_prob))
        )
        return (m + torch.log(p_scaled)).reshape(*batch_shape, vocab).to(out_dtype)

    base_flat = base_logp.detach().reshape(n_pos, vocab)
    log_nw_flat = torch.log(neural_weight).reshape(n_pos, 1)
    out_flat = base_flat.to(out_dtype) + log_nw_flat.to(out_dtype)
    chunk = 64
    for start in range(0, n_pos, chunk):
        end = min(start + chunk, n_pos)
        t_c = flat_toks[start:end]
        c_c = flat_contrib[start:end]
        same = t_c[:, :, None] == t_c[:, None, :]
        tot_c = (same.to(torch.float64) * c_c[:, None, :]).sum(dim=-1)
        has_add = tot_c > 0.0
        if not has_add.any():
            continue
        base_c = base_flat[start:end].gather(1, t_c).to(torch.float64) + log_nw_flat[start:end]
        log_add = torch.log(torch.where(has_add, tot_c, torch.ones_like(tot_c)))
        mixed_c = torch.where(has_add, torch.logaddexp(base_c, log_add), base_c)
        out_flat[start:end].scatter_(1, t_c, mixed_c.to(out_dtype))
    return out_flat.reshape(*batch_shape, vocab)


def parse_mix(entries):
    """Parse ['fineweb-edu:2:500000', 'common-pile:1'] into [('fineweb-edu', 2, 500000), ('common-pile', 1, 0)].
    Repeated source entries sum their weights and must agree on skip_docs (if specified more than once)."""
    weights = {}
    skips = {}
    for entry in entries:
        parts = entry.split(":")
        if len(parts) > 3:
            raise ValueError(f"invalid mix entry: {entry!r}")
        name = parts[0]
        w = int(parts[1] or 1) if len(parts) >= 2 else 1
        s = parse_count(parts[2]) if len(parts) == 3 and parts[2] != "" else None
        if not name or w < 1:
            raise ValueError(f"invalid mix entry: {entry!r}")
        if s is not None:
            if name in skips and skips[name] != s:
                raise ValueError(f"conflicting skip_docs for {name!r}: {skips[name]} vs {s}")
            skips[name] = s
        weights[name] = weights.get(name, 0) + w
    return [(name, weight, skips.get(name, 0)) for name, weight in weights.items()]


def parse_count(text):
    """Parse an integer or scientific-notation token count such as '50000000' or '50e6'."""
    value = int(text) if text.isdigit() else int(float(text))
    if value < 0:
        raise ValueError(f"token count must be non-negative, got {text!r}")
    return value


def _apportion(total, weights):
    """Split `total` across `weights` proportionally so the parts sum exactly to `total`."""
    denom = sum(weights)
    shares = [total * w // denom for w in weights]
    remainder = total - sum(shares)
    for i in range(remainder):
        shares[i % len(shares)] += 1
    return shares


def build(output, data, mix, tokens, skip_tokens=0, floor=4, k=K, parts=16, chunk=1 << 22, workers=4, encode_batch=1024):
    """Tokenize overlap-excluded corpus sources into a temporary uint16 memmap and build a COUNT table."""
    from stream import source
    from tokenizer import Tokenizer

    output = Path(output)
    if output.exists():
        raise ValueError(f"output already exists: {output}")
    if tokens <= 0:
        raise ValueError(f"tokens must be > 0, got {tokens}")

    sources = parse_mix(mix)
    tokenizer = Tokenizer.load(os.path.join(data, "tokenizer"))
    tokenizer.threads = max(1, workers)
    if tokenizer.vocab > MAX_VOCAB:
        raise ValueError(f"tokenizer vocab {tokenizer.vocab} exceeds {MAX_VOCAB}")

    weights = [w for _, w, _ in sources]
    take_targets = _apportion(tokens, weights)
    skip_targets = _apportion(skip_tokens, weights)

    output.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix=".count-tokens-", dir=output.parent))
    try:
        token_path = tmp_dir / "tokens.bin"
        buf = np.memmap(token_path, dtype=np.uint16, mode="w+", shape=(tokens,))
        filled = 0
        source_stats = {}
        began = time.time()
        overlap_workers = workers if workers > 1 else 0
        for (name, weight, skip_docs), target, skip_target in zip(sources, take_targets, skip_targets):
            skipped_docs = skipped_toks = used_docs = used_toks = 0
            texts = source(data, name, skip=0, workers=overlap_workers).once()
            if skip_docs > 0:
                for _ in itertools.islice(texts, skip_docs):
                    skipped_docs += 1
            done_source = target == 0
            while not done_source:
                chunk_texts = list(itertools.islice(texts, encode_batch))
                if not chunk_texts:
                    break
                for doc in tokenizer.encode(chunk_texts, bos=True):
                    if skipped_toks < skip_target:
                        skipped_toks += len(doc)
                        skipped_docs += 1
                        continue
                    remaining = target - used_toks
                    if remaining <= 0:
                        done_source = True
                        break
                    take = min(len(doc), remaining)
                    buf[filled : filled + take] = np.asarray(doc[:take], dtype=np.uint16)
                    filled += take
                    used_toks += take
                    used_docs += 1
                    if used_toks >= target:
                        done_source = True
                        break
            if target > 0 and used_toks < target:
                raise ValueError(
                    f"source {name!r} exhausted after {skipped_docs} skipped docs and {used_toks}/{target} tokens"
                )
            source_stats[name] = {
                "weight": weight,
                "skipped_documents": skipped_docs,
                "skipped_tokens": skipped_toks,
                "documents": used_docs,
                "tokens": used_toks,
            }
        buf.flush()
        read_seconds = round(time.time() - began, 1)
        print(json.dumps({"event": "tokenized", "tokens": filled, "read_seconds": read_seconds,
                          "sources": source_stats}), flush=True)
        del buf
        mm = np.memmap(token_path, dtype=np.uint16, mode="r", shape=(filled,)) if filled else np.empty(0, dtype=np.uint16)
        return build_from_tokens(
            mm, output, vocab=tokenizer.vocab, bos=tokenizer.bos,
            floor=floor, k=k, parts=parts, chunk=chunk, workers=workers,
            metadata={"sources": source_stats, "skip_tokens": int(skip_tokens), "read_seconds": read_seconds},
        )
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", help="new directory for the COUNT table")
    parser.add_argument("--data", default="data", help="data directory holding tokenizer/ and corpus sources")
    parser.add_argument("--mix", nargs="+", default=["fineweb-edu:2", "finemath-4plus:1", "common-pile:1"],
                        help="sources, weights, and optional document skips (as source:weight[:skip_docs])")
    parser.add_argument("--tokens", type=parse_count, required=True, help="total tokens to count (e.g. 50e6)")
    parser.add_argument("--skip-tokens", type=parse_count, default=0,
                        help="tokens to skip per mix before counting so training does not overlap")
    parser.add_argument("--floor", type=int, default=4, help="minimum occurrences for a history to enter the table")
    parser.add_argument("--parts", type=int, default=16, help="balanced token groups for counting")
    parser.add_argument("--workers", type=int, default=4, help="parallel worker processes")
    args = parser.parse_args()
    manifest = build(
        args.output, args.data, args.mix, args.tokens,
        skip_tokens=args.skip_tokens, floor=args.floor, parts=args.parts, workers=args.workers,
    )
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
