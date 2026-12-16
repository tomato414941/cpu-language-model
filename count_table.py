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
import struct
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

FLAT_FORMAT = "flat-v1"
COMPACT_FORMAT = "compact-v2"
COMPACT_BLOCK_BASE_BYTES = 8
COMPACT_BLOCK_ROWS = 56
COMPACT_BLOCK_BYTES = COMPACT_BLOCK_BASE_BYTES + COMPACT_BLOCK_ROWS
COMPACT_HOT_TOKENS = 63
COMPACT_ESCAPE_IDX = 63
COMPACT_MIN_BUCKET_BITS = 16
COMPACT_MAX_BUCKET_BITS = 22
COMPACT_MAX_K = 63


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


def _manifest_order_int(mapping, length, name):
    if not isinstance(mapping, dict):
        raise ValueError(f"manifest {name} must be a dict")
    if length in mapping:
        val = mapping[length]
    elif str(length) in mapping:
        val = mapping[str(length)]
    else:
        raise ValueError(f"manifest {name} missing length {length}")
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"manifest {name}[{length}] must be an int, got {val!r}")
    return val


def _compact_bucket_bits(rows):
    if rows == 0:
        return 0
    if rows < 0 or rows >= (1 << 32):
        raise ValueError(f"compact-v2 row count out of uint32 range: {rows}")
    if rows < 16:
        return COMPACT_MIN_BUCKET_BITS
    return min(COMPACT_MAX_BUCKET_BITS, max(COMPACT_MIN_BUCKET_BITS, (rows // 16).bit_length() - 1))


def _select_hot_tokens(counts, vocab):
    hot = np.zeros(COMPACT_HOT_TOKENS, dtype=np.uint16)
    if vocab <= 0 or len(counts) == 0:
        return hot
    order = np.argsort(-counts, kind="stable")
    nonzero = order[counts[order] > 0][:COMPACT_HOT_TOKENS]
    hot[: len(nonzero)] = nonzero.astype(np.uint16)
    return hot


def _build_hot_rank(hot_tokens, vocab):
    hot_rank = np.full(vocab, -1, dtype=np.int8)
    for idx in range(COMPACT_HOT_TOKENS):
        tok = int(hot_tokens[idx])
        if tok < vocab and hot_rank[tok] < 0:
            hot_rank[tok] = idx
    return hot_rank


def _fixed_npy_header(shape, descr, total_bytes=128):
    body = f"{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape!r}, }}"
    hdr_len = total_bytes - 10
    pad = hdr_len - len(body) - 1
    if pad < 0:
        raise ValueError(f".npy header exceeds {total_bytes} bytes for shape {shape}")
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", hdr_len) + (body + " " * pad + "\n").encode("ascii")


def _compact_encode_chunk_size(chunk, k):
    max_row_bytes = min(255, 4 * k)
    raw = max(1, min(chunk, (32 << 20) // max_row_bytes))
    return (raw // COMPACT_BLOCK_ROWS) * COMPACT_BLOCK_ROWS if raw >= COMPACT_BLOCK_ROWS else raw


def _iter_slice_chunks(keys, tokens, scores, step):
    total = len(keys)
    for start in range(0, total, step):
        end = min(start + step, total)
        yield (
            np.ascontiguousarray(keys[start:end]),
            np.ascontiguousarray(tokens[start:end]),
            np.ascontiguousarray(scores[start:end]),
        )


def _iter_sorted_chunks(keys, candidates, scores, order, step):
    total = len(order)
    for start in range(0, total, step):
        idx_slice = order[start : min(start + step, total)]
        yield keys[idx_slice], candidates[idx_slice], scores[idx_slice]


def _write_compact_order(staging, length, total_rows, vocab, k, hot_rank, chunk_iter, row_lens_buf, out_buf):
    if total_rows == 0:
        np.save(staging / f"buckets{length}.npy", np.zeros(0, dtype=np.uint32))
        np.save(staging / f"keys{length}.npy", np.zeros(0, dtype=np.uint32))
        np.save(staging / f"blocks{length}.npy", np.zeros((0, COMPACT_BLOCK_BYTES), dtype=np.uint8))
        np.save(staging / f"entries{length}.npy", np.zeros(0, dtype=np.uint8))
        return 0, 0

    from native import count_encode_chunk

    bbits = _compact_bucket_bits(total_rows)
    num_buckets = 1 << bbits
    num_blocks = (total_rows + COMPACT_BLOCK_ROWS - 1) // COMPACT_BLOCK_ROWS
    buckets = np.zeros(num_buckets + 1, dtype=np.uint32)

    keys_hdr = {
        "descr": np.lib.format.dtype_to_descr(np.dtype(np.uint32)),
        "fortran_order": False,
        "shape": (total_rows,),
    }
    blocks_hdr = {
        "descr": np.lib.format.dtype_to_descr(np.dtype(np.uint8)),
        "fortran_order": False,
        "shape": (num_blocks, COMPACT_BLOCK_BYTES),
    }

    prev_last_key = None
    rows_seen = 0
    total_entry_bytes = 0
    block_base_off = 0
    pending_lens = np.zeros(COMPACT_BLOCK_ROWS, dtype=np.uint8)
    pending_n = 0
    blocks_written = 0
    cap_rows = len(row_lens_buf)

    with (
        open(staging / f"keys{length}.npy", "wb") as keys_f,
        open(staging / f"blocks{length}.npy", "wb") as blk_f,
        open(staging / f"entries{length}.npy", "wb") as ent_f,
    ):
        np.lib.format.write_array_header_1_0(keys_f, keys_hdr)
        np.lib.format.write_array_header_1_0(blk_f, blocks_hdr)
        ent_f.write(_fixed_npy_header((0,), "|u1"))

        for k_chunk, t_chunk, s_chunk in chunk_iter:
            m = len(k_chunk)
            if m == 0:
                continue
            k_chunk = np.ascontiguousarray(k_chunk, dtype=np.int64)
            if np.any(k_chunk & np.int64(0xFFFF)):
                raise ValueError(f"keys{length}.npy contains non-zero low 16 bits")
            if prev_last_key is not None and int(k_chunk[0]) < prev_last_key:
                raise ValueError(f"keys{length}.npy is not sorted non-decreasing")
            if m > 1 and np.any(k_chunk[1:] < k_chunk[:-1]):
                raise ValueError(f"keys{length}.npy is not sorted non-decreasing")
            prev_last_key = int(k_chunk[-1])
            rows_seen += m

            k_ord = k_chunk.view(np.uint64) ^ np.uint64(1 << 63)
            k48 = k_ord >> np.uint64(16)
            bkt = (k48 >> np.uint64(48 - bbits)).astype(np.intp)
            suf = (k48 & np.uint64(0xFFFFFFFF)).astype(np.uint32)
            b_min = int(bkt[0])
            b_max = int(bkt[-1])
            buckets[1 + b_min : 1 + b_max + 1] += np.bincount(
                bkt - b_min, minlength=b_max - b_min + 1
            ).astype(np.uint32)
            np.ascontiguousarray(suf).tofile(keys_f)

            for sub in range(0, m, cap_rows):
                sub_end = min(sub + cap_rows, m)
                rlens, encoded = count_encode_chunk(
                    t_chunk[sub:sub_end], s_chunk[sub:sub_end], vocab, hot_rank, row_lens_buf, out_buf,
                )
                if len(encoded):
                    encoded.tofile(ent_f)
                    total_entry_bytes += len(encoded)

                pos = 0
                sub_m = len(rlens)
                if pending_n > 0:
                    take = min(COMPACT_BLOCK_ROWS - pending_n, sub_m)
                    pending_lens[pending_n : pending_n + take] = rlens[:take]
                    pending_n += take
                    pos += take
                    if pending_n == COMPACT_BLOCK_ROWS:
                        blk_one = np.empty(COMPACT_BLOCK_BYTES, dtype=np.uint8)
                        blk_one[:COMPACT_BLOCK_BASE_BYTES] = np.array([block_base_off], dtype="<u8").view(np.uint8)
                        blk_one[COMPACT_BLOCK_BASE_BYTES:] = pending_lens
                        blk_one.tofile(blk_f)
                        block_base_off += int(pending_lens.sum())
                        pending_n = 0
                        blocks_written += 1

                rem = sub_m - pos
                full = rem // COMPACT_BLOCK_ROWS
                if full > 0:
                    lens_2d = rlens[pos : pos + full * COMPACT_BLOCK_ROWS].reshape(full, COMPACT_BLOCK_ROWS)
                    blk_sums = lens_2d.sum(axis=1, dtype=np.uint64)
                    base_offs = np.empty(full, dtype="<u8")
                    base_offs[0] = block_base_off
                    if full > 1:
                        base_offs[1:] = block_base_off + np.cumsum(blk_sums[:-1], dtype=np.uint64)
                    block_base_off += int(blk_sums.sum())
                    blk_buf = np.empty((full, COMPACT_BLOCK_BYTES), dtype=np.uint8)
                    blk_buf[:, :COMPACT_BLOCK_BASE_BYTES] = base_offs.view(np.uint8).reshape(
                        full, COMPACT_BLOCK_BASE_BYTES
                    )
                    blk_buf[:, COMPACT_BLOCK_BASE_BYTES:] = lens_2d
                    blk_buf.tofile(blk_f)
                    blocks_written += full
                    pos += full * COMPACT_BLOCK_ROWS

                tail = sub_m - pos
                if tail > 0:
                    pending_lens[:tail] = rlens[pos:sub_m]
                    pending_n = tail

        if rows_seen != total_rows:
            raise ValueError(f"order {length} yielded {rows_seen} rows, expected {total_rows}")

        if pending_n > 0:
            last_blk = np.zeros(COMPACT_BLOCK_BYTES, dtype=np.uint8)
            last_blk[:COMPACT_BLOCK_BASE_BYTES] = np.array([block_base_off], dtype="<u8").view(np.uint8)
            last_blk[COMPACT_BLOCK_BASE_BYTES : COMPACT_BLOCK_BASE_BYTES + pending_n] = pending_lens[:pending_n]
            last_blk.tofile(blk_f)
            block_base_off += int(pending_lens[:pending_n].sum())
            blocks_written += 1

        if blocks_written != num_blocks or block_base_off != total_entry_bytes:
            raise RuntimeError(
                f"compact block accounting mismatch for order {length}: "
                f"blocks {blocks_written}/{num_blocks}, bytes {block_base_off}/{total_entry_bytes}"
            )

        ent_f.seek(0)
        ent_f.write(_fixed_npy_header((total_entry_bytes,), "|u1"))

    np.cumsum(buckets, dtype=np.uint32, out=buckets)
    if int(buckets[-1]) != total_rows:
        raise RuntimeError(f"bucket count mismatch for order {length}: {int(buckets[-1])} != {total_rows}")
    np.save(staging / f"buckets{length}.npy", buckets)
    return bbits, total_entry_bytes


def _load_npy(directory, name, expected_dtype, mmap, expected_shape=None):
    raw = np.load(directory / f"{name}.npy", mmap_mode="r" if mmap else None)
    if raw.dtype != expected_dtype:
        raise ValueError(f"{name}.npy has dtype {raw.dtype}, expected {expected_dtype}")
    if expected_shape is not None and raw.shape != expected_shape:
        raise ValueError(f"{name}.npy has shape {raw.shape}, expected {expected_shape}")
    return raw if raw.flags.c_contiguous else np.ascontiguousarray(raw)


def _decode_compact_row(entries, off, rlen, hot_tokens, k):
    toks = np.zeros(k, dtype=np.uint16)
    scores = np.full(k, EMPTY, dtype=np.uint8)
    if off < 0 or rlen <= 0 or off > len(entries) or rlen > len(entries) - off:
        return toks, scores
    raw = entries[off : off + rlen].tobytes()
    n = len(raw)
    ptr = 0
    prev_sc = 0
    j = 0
    while ptr < n and j < k:
        b0 = raw[ptr]
        ptr += 1
        has_sc = 1 if (b0 & 0x40) else 0
        if b0 & 0x80:
            if n - ptr < 1 + has_sc:
                break
            tok = ((b0 & 0x3F) << 8) | raw[ptr]
            ptr += 1
        else:
            idx_hot = b0 & 0x3F
            if idx_hot == COMPACT_ESCAPE_IDX:
                if n - ptr < 2 + has_sc:
                    break
                tok = raw[ptr] | (raw[ptr + 1] << 8)
                ptr += 2
            else:
                if n - ptr < has_sc:
                    break
                tok = int(hot_tokens[idx_hot])
        if has_sc:
            prev_sc = raw[ptr]
            ptr += 1
        toks[j] = tok
        scores[j] = prev_sc
        j += 1
    return toks, scores


def pack_count_table(src, dst, *, chunk=1 << 20) -> dict:
    """Atomically convert an existing flat-v1 COUNT table directory into compact-v2 with bounded streaming memory."""
    src = Path(src)
    dst = Path(dst)
    if chunk < 1:
        raise ValueError(f"chunk must be >= 1, got {chunk}")
    if dst.exists():
        raise ValueError(f"output already exists: {dst}")
    manifest_path = src / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"no COUNT table manifest in {src}")
    src_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    src_format = src_manifest.get("format", FLAT_FORMAT)
    if src_format != FLAT_FORMAT:
        raise ValueError(f"pack_count_table requires a {FLAT_FORMAT} source table, got {src_format!r}")

    vocab = int(src_manifest["vocab"])
    bos = int(src_manifest["bos"])
    k = int(src_manifest["k"])
    if vocab <= 0 or vocab > MAX_VOCAB:
        raise ValueError(f"COUNT table vocab {vocab} out of range 1..{MAX_VOCAB}")
    if not (0 <= bos < vocab):
        raise ValueError(f"COUNT table bos {bos} out of range 0..{vocab - 1}")
    if k < 1 or k > COMPACT_MAX_K:
        raise ValueError(f"compact-v2 requires 1 <= k <= {COMPACT_MAX_K}, got {k}")

    tokens0 = _load_npy(src, "tokens0", np.uint16, mmap=False, expected_shape=(k,))
    scores0 = _load_npy(src, "scores0", np.uint8, mmap=False, expected_shape=(k,))
    if len(tokens0) and int(tokens0.max()) >= vocab:
        raise ValueError(f"tokens0.npy contains token id >= vocab ({vocab})")

    src_keys = {}
    src_tokens = {}
    src_scores = {}
    for length in LENGTHS:
        k_mm = np.load(src / f"keys{length}.npy", mmap_mode="r")
        if k_mm.dtype != np.int64 or k_mm.ndim != 1:
            raise ValueError(f"keys{length}.npy must be 1D int64, got shape {k_mm.shape} dtype {k_mm.dtype}")
        n_rows = len(k_mm)
        if n_rows >= (1 << 32):
            raise ValueError(f"order {length} rows {n_rows} exceeds uint32 range")
        t_mm = np.load(src / f"tokens{length}.npy", mmap_mode="r")
        s_mm = np.load(src / f"scores{length}.npy", mmap_mode="r")
        if t_mm.dtype != np.uint16 or t_mm.shape != (n_rows, k):
            raise ValueError(f"tokens{length}.npy must be uint16[{(n_rows, k)}], got {t_mm.dtype}{t_mm.shape}")
        if s_mm.dtype != np.uint8 or s_mm.shape != (n_rows, k):
            raise ValueError(f"scores{length}.npy must be uint8[{(n_rows, k)}], got {s_mm.dtype}{s_mm.shape}")
        src_keys[length] = k_mm
        src_tokens[length] = t_mm
        src_scores[length] = s_mm

    scan_chunk = max(1, min(chunk, (8 << 20) // max(1, k)))
    counts = np.zeros(vocab, dtype=np.int64)
    for length in LENGTHS:
        t_mm = src_tokens[length]
        s_mm = src_scores[length]
        n_rows = len(t_mm)
        for start in range(0, n_rows, scan_chunk):
            end = min(start + scan_chunk, n_rows)
            t_blk = np.asarray(t_mm[start:end])
            s_blk = np.asarray(s_mm[start:end])
            valid = s_blk != EMPTY
            if valid.any():
                bc = np.bincount(t_blk[valid], minlength=vocab)
                if len(bc) > vocab:
                    raise ValueError(f"tokens{length}.npy contains token id >= vocab ({vocab})")
                counts += bc

    hot_tokens = _select_hot_tokens(counts, vocab)
    hot_rank = _build_hot_rank(hot_tokens, vocab)

    dst.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{dst.name}-", dir=dst.parent))
    try:
        np.save(staging / "tokens0.npy", np.ascontiguousarray(tokens0))
        np.save(staging / "scores0.npy", np.ascontiguousarray(scores0))
        np.save(staging / "hot_tokens.npy", hot_tokens)

        encode_chunk = _compact_encode_chunk_size(chunk, k)
        row_lens_buf = np.empty(encode_chunk, dtype=np.uint8)
        out_buf = np.empty(encode_chunk * min(255, 4 * k), dtype=np.uint8)

        rows = {}
        bucket_bits = {}
        entry_bytes = {}
        for length in LENGTHS:
            k_mm = src_keys[length]
            t_mm = src_tokens[length]
            s_mm = src_scores[length]
            n_rows = len(k_mm)

            bbits, ebytes = _write_compact_order(
                staging, length, n_rows, vocab, k, hot_rank,
                _iter_slice_chunks(k_mm, t_mm, s_mm, encode_chunk), row_lens_buf, out_buf,
            )
            rows[length] = int(n_rows)
            bucket_bits[length] = int(bbits)
            entry_bytes[length] = int(ebytes)

        manifest = dict(src_manifest)
        manifest["format"] = COMPACT_FORMAT
        manifest["orders"] = ORDERS
        manifest["lengths"] = list(LENGTHS)
        manifest["rows"] = rows
        manifest["bucket_bits"] = bucket_bits
        manifest["entry_bytes"] = entry_bytes
        manifest["bytes"] = sum(f.stat().st_size for f in staging.iterdir())
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        os.replace(staging, dst)
        return manifest
    finally:
        if staging.exists():
            shutil.rmtree(staging)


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
    format: str = FLAT_FORMAT,
) -> dict:
    """Build a COUNT table directory atomically from a 1D uint16 token array or memmap."""
    if vocab <= 0 or vocab > MAX_VOCAB:
        raise ValueError(f"vocab must be in 1..{MAX_VOCAB}, got {vocab}")
    if not (0 <= bos < vocab):
        raise ValueError(f"bos must be in 0..{vocab - 1}, got {bos}")
    if floor < 1 or k < 1 or parts < 1 or chunk < 1 or workers < 1:
        raise ValueError("floor, k, parts, chunk, and workers must all be >= 1")
    if format not in (FLAT_FORMAT, COMPACT_FORMAT):
        raise ValueError(f"unsupported COUNT table format: {format!r}")
    if format == COMPACT_FORMAT and k > COMPACT_MAX_K:
        raise ValueError(f"compact-v2 requires 1 <= k <= {COMPACT_MAX_K}, got {k}")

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

        is_compact = format == COMPACT_FORMAT
        if is_compact:
            hot_tokens = _select_hot_tokens(counts, vocab)
            hot_rank = _build_hot_rank(hot_tokens, vocab)
            np.save(staging / "hot_tokens.npy", hot_tokens)
            encode_chunk = _compact_encode_chunk_size(chunk, k)
            row_lens_buf = np.empty(encode_chunk, dtype=np.uint8)
            out_buf = np.empty(encode_chunk * min(255, 4 * k), dtype=np.uint8)
            bucket_bits = {}
            entry_bytes = {}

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
                if is_compact:
                    if total_rows >= (1 << 32):
                        raise ValueError(f"order {length} rows {total_rows} exceeds uint32 range")
                    candidates = take_column(1, np.uint16, (total_rows, k))
                    scores = take_column(2, np.uint8, (total_rows, k))
                    del pieces

                    bbits, ebytes = _write_compact_order(
                        staging, length, total_rows, vocab, k, hot_rank,
                        _iter_sorted_chunks(keys, candidates, scores, order, encode_chunk), row_lens_buf, out_buf,
                    )
                    del keys, candidates, scores, order
                    bucket_bits[length] = int(bbits)
                    entry_bytes[length] = int(ebytes)
                else:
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

        manifest = dict(metadata) if metadata else {}
        manifest.update({
            "tokens": int(len(arr)),
            "vocab": int(vocab),
            "bos": int(bos),
            "floor": int(floor),
            "k": int(k),
            "orders": ORDERS,
            "lengths": list(LENGTHS),
            "rows": rows,
        })
        if is_compact:
            manifest["format"] = COMPACT_FORMAT
            manifest["bucket_bits"] = bucket_bits
            manifest["entry_bytes"] = entry_bytes
        else:
            manifest.pop("format", None)
            manifest.pop("bucket_bits", None)
            manifest.pop("entry_bytes", None)
        manifest["bytes"] = sum(f.stat().st_size for f in staging.iterdir())
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        os.replace(staging, output)
        return manifest
    finally:
        if staging.exists():
            shutil.rmtree(staging)
        if spill_dir is not None and spill_dir.exists():
            shutil.rmtree(spill_dir)


class _FlatLayout:
    def __init__(self, keys_np, tokens_np, scores_np, keys, tokens, scores, levels):
        self.keys_np = keys_np
        self.tokens_np = tokens_np
        self.scores_np = scores_np
        self.keys = keys
        self.tokens = tokens
        self.scores = scores
        self.levels = levels

    @classmethod
    def load(cls, directory, k, mmap, levels):
        import torch

        tokens_np = [_load_npy(directory, "tokens0", np.uint16, mmap, (k,))]
        scores_np = [_load_npy(directory, "scores0", np.uint8, mmap, (k,))]
        keys_np = [None]
        for length in LENGTHS:
            keys_arr = _load_npy(directory, f"keys{length}", np.int64, mmap)
            if keys_arr.ndim != 1:
                raise ValueError(f"keys{length}.npy has shape {keys_arr.shape}, expected 1D")
            rows = len(keys_arr)
            keys_np.append(keys_arr)
            tokens_np.append(_load_npy(directory, f"tokens{length}", np.uint16, mmap, (rows, k)))
            scores_np.append(_load_npy(directory, f"scores{length}", np.uint8, mmap, (rows, k)))

        # Table arrays are strictly read-only views (backed by mmap_mode="r" when mmap=True);
        # neither native.count_lookup nor lookup_ref ever mutates them.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="The given NumPy array is not writable", category=UserWarning)
            keys = [None] + [torch.from_numpy(arr) for arr in keys_np[1:]]
            tokens = [torch.from_numpy(arr) for arr in tokens_np]
            scores = [torch.from_numpy(arr) for arr in scores_np]
        return cls(keys_np, tokens_np, scores_np, keys, tokens, scores, levels)

    def lookup_ref(self, idx, bos, k, raw=False, last=False):
        import torch

        b, t = idx.shape
        idx_long = idx.detach().to(torch.int64)
        values = idx_long + 1
        seen = torch.cumsum(idx_long == bos, dim=1)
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

    def lookup_native(self, idx, bos, k, raw=False, last=False):
        if raw:
            from native import count_lookup_raw

            return count_lookup_raw(
                idx, bos, k,
                self.keys[1:], self.tokens[1:], self.scores[1:],
                self.tokens[0], self.scores[0], self.levels, last=last,
            )
        from native import count_lookup

        return count_lookup(
            idx, bos, k,
            self.keys[1:], self.tokens[1:], self.scores[1:],
            self.tokens[0], self.scores[0], self.levels, last=last,
        )


class _CompactLayout:
    def __init__(self, tokens0, scores0, hot_tokens, buckets, bucket_bits, keys, blocks, entries, levels_np):
        self.tokens0 = tokens0
        self.scores0 = scores0
        self.hot_tokens = hot_tokens
        self.buckets = buckets
        self.bucket_bits = bucket_bits
        self.keys = keys
        self.blocks = blocks
        self.entries = entries
        self.levels_np = levels_np

    @classmethod
    def load(cls, directory, manifest, vocab, k, mmap, levels_np):
        if k > COMPACT_MAX_K:
            raise ValueError(f"compact-v2 requires k <= {COMPACT_MAX_K}, got {k}")

        tokens0 = _load_npy(directory, "tokens0", np.uint16, mmap, (k,))
        scores0 = _load_npy(directory, "scores0", np.uint8, mmap, (k,))
        if int(tokens0.max()) >= vocab:
            raise ValueError(f"tokens0.npy contains token id >= vocab ({vocab})")
        hot_tokens = _load_npy(directory, "hot_tokens", np.uint16, mmap, (COMPACT_HOT_TOKENS,))
        if int(hot_tokens.max()) >= vocab:
            raise ValueError(f"hot_tokens.npy contains token id >= vocab ({vocab})")

        buckets_list = []
        bucket_bits_list = []
        keys_list = []
        blocks_list = []
        entries_list = []

        manifest_rows = manifest.get("rows")
        for length in LENGTHS:
            bbits = _manifest_order_int(manifest.get("bucket_bits"), length, "bucket_bits")
            expected_entry_bytes = _manifest_order_int(manifest.get("entry_bytes"), length, "entry_bytes")
            keys_arr = _load_npy(directory, f"keys{length}", np.uint32, mmap)
            if keys_arr.ndim != 1:
                raise ValueError(f"keys{length}.npy has shape {keys_arr.shape}, expected 1D")
            rows = len(keys_arr)
            if manifest_rows is not None:
                expected_rows = _manifest_order_int(manifest_rows, length, "rows")
                if rows != expected_rows:
                    raise ValueError(f"keys{length}.npy has {rows} rows, manifest says {expected_rows}")

            if rows == 0:
                if bbits != 0:
                    raise ValueError(f"empty order {length} must have bucket_bits == 0, got {bbits}")
                if expected_entry_bytes != 0:
                    raise ValueError(f"empty order {length} must have entry_bytes == 0, got {expected_entry_bytes}")
                bkt_arr = _load_npy(directory, f"buckets{length}", np.uint32, mmap, (0,))
                blk_arr = _load_npy(directory, f"blocks{length}", np.uint8, mmap, (0, COMPACT_BLOCK_BYTES))
                ent_arr = _load_npy(directory, f"entries{length}", np.uint8, mmap, (0,))
            else:
                if rows >= (1 << 32):
                    raise ValueError(f"order {length} rows {rows} exceeds uint32 range")
                if not (COMPACT_MIN_BUCKET_BITS <= bbits <= COMPACT_MAX_BUCKET_BITS):
                    raise ValueError(
                        f"order {length} bucket_bits {bbits} out of range "
                        f"{COMPACT_MIN_BUCKET_BITS}..{COMPACT_MAX_BUCKET_BITS}"
                    )
                bkt_arr = _load_npy(directory, f"buckets{length}", np.uint32, mmap, ((1 << bbits) + 1,))
                if int(bkt_arr[0]) != 0 or int(bkt_arr[-1]) != rows:
                    raise ValueError(
                        f"buckets{length}.npy endpoints ({int(bkt_arr[0])}, {int(bkt_arr[-1])}) "
                        f"must be (0, {rows})"
                    )
                if not bool(np.all(bkt_arr[:-1] <= bkt_arr[1:])):
                    raise ValueError(f"buckets{length}.npy is not monotone non-decreasing")

                expected_blocks = (rows + COMPACT_BLOCK_ROWS - 1) // COMPACT_BLOCK_ROWS
                blk_arr = _load_npy(
                    directory, f"blocks{length}", np.uint8, mmap, (expected_blocks, COMPACT_BLOCK_BYTES),
                )
                ent_arr = _load_npy(directory, f"entries{length}", np.uint8, mmap)
                if ent_arr.ndim != 1:
                    raise ValueError(f"entries{length}.npy has shape {ent_arr.shape}, expected 1D")
                if len(ent_arr) != expected_entry_bytes:
                    raise ValueError(
                        f"entries{length}.npy length {len(ent_arr)} does not match manifest entry_bytes "
                        f"{expected_entry_bytes}"
                    )
                last_valid = rows - (expected_blocks - 1) * COMPACT_BLOCK_ROWS
                if last_valid < COMPACT_BLOCK_ROWS and bool(
                    np.any(blk_arr[-1, COMPACT_BLOCK_BASE_BYTES + last_valid :] != 0)
                ):
                    raise ValueError(f"blocks{length}.npy trailing unused row lengths must be zero")
                expected_base = 0
                for start in range(0, expected_blocks, 65536):
                    blk_chunk = blk_arr[start : min(start + 65536, expected_blocks)]
                    bases = np.ascontiguousarray(blk_chunk[:, :COMPACT_BLOCK_BASE_BYTES]).view("<u8").reshape(-1)
                    sums = blk_chunk[:, COMPACT_BLOCK_BASE_BYTES:].sum(axis=1, dtype=np.uint64)
                    ends = np.uint64(expected_base) + np.cumsum(sums, dtype=np.uint64)
                    if int(bases[0]) != expected_base or (len(bases) > 1 and not np.array_equal(bases[1:], ends[:-1])):
                        raise ValueError(f"blocks{length}.npy has inconsistent block offsets")
                    expected_base = int(ends[-1])
                if expected_base != len(ent_arr):
                    raise ValueError(
                        f"blocks{length}.npy final offset {expected_base} != entries length {len(ent_arr)}"
                    )

            buckets_list.append(bkt_arr)
            bucket_bits_list.append(bbits)
            keys_list.append(keys_arr)
            blocks_list.append(blk_arr)
            entries_list.append(ent_arr)

        return cls(
            tokens0, scores0, hot_tokens,
            buckets_list, bucket_bits_list, keys_list, blocks_list, entries_list, levels_np,
        )

    def lookup_ref(self, idx, bos, k, raw=False, last=False):
        import torch

        b, t = idx.shape
        t_out = (1 if t > 0 else 0) if last else t
        out_tokens_np = np.zeros((b, t_out, ORDERS, k), dtype=np.int64)
        out_probs_np = np.zeros((b, t_out, ORDERS, k), dtype=np.float32)

        if b > 0 and t_out > 0:
            out_tokens_np[:, :, 0, :] = self.tokens0.astype(np.int64)
            out_probs_np[:, :, 0, :] = self.levels_np[self.scores0]

            idx_t = idx.detach()
            if idx_t.is_neg():
                idx_t = idx_t.resolve_neg()
            idx_np = idx_t.cpu().to(torch.int64).numpy()
            values = idx_np + 1
            seen = np.cumsum(idx_np == bos, axis=1)
            hot_list = self.hot_tokens.tolist()

            for o, length in enumerate(LENGTHS):
                key_tab = self.keys[o]
                n_rows = len(key_tab)
                if length > t or n_rows == 0:
                    continue
                bkt_tab = self.buckets[o]
                blk_tab = self.blocks[o]
                ent_tab = self.entries[o]
                shift = np.uint64(48 - self.bucket_bits[o])

                if last:
                    keys_i64 = history_keys(values[:, t - length : t], length)
                    valid = (seen[:, t - 1] == seen[:, t - length])[:, None]
                    col_offset = 0
                else:
                    keys_i64 = history_keys(values, length)
                    valid = seen[:, length - 1 :] == seen[:, : t - length + 1]
                    col_offset = length - 1

                k_ord = keys_i64.view(np.uint64) ^ np.uint64(1 << 63)
                k48 = k_ord >> np.uint64(16)
                qbkt = (k48 >> shift).astype(np.intp)
                qsuf = (k48 & np.uint64(0xFFFFFFFF)).astype(np.uint32)

                rows_idx, cols_idx = np.nonzero(valid)
                for r_i, c_i in zip(rows_idx.tolist(), cols_idx.tolist()):
                    bkt = int(qbkt[r_i, c_i])
                    lo = int(bkt_tab[bkt])
                    hi = int(bkt_tab[bkt + 1])
                    if lo >= hi or hi > n_rows:
                        continue
                    suf = qsuf[r_i, c_i]
                    pos = lo + int(np.searchsorted(key_tab[lo:hi], suf, side="left"))
                    if pos >= hi or key_tab[pos] != suf:
                        continue
                    blk_idx = pos // COMPACT_BLOCK_ROWS
                    in_blk = pos % COMPACT_BLOCK_ROWS
                    blk = blk_tab[blk_idx]
                    base_off = int(struct.unpack_from("<Q", blk.tobytes(), 0)[0])
                    delta = (
                        int(blk[COMPACT_BLOCK_BASE_BYTES : COMPACT_BLOCK_BASE_BYTES + in_blk].sum(dtype=np.uint64))
                        if in_blk > 0
                        else 0
                    )
                    rlen = int(blk[COMPACT_BLOCK_BASE_BYTES + in_blk])
                    toks_row, sc_row = _decode_compact_row(ent_tab, base_off + delta, rlen, hot_list, k)
                    t_dst = c_i + col_offset
                    out_tokens_np[r_i, t_dst, length, :] = toks_row.astype(np.int64)
                    out_probs_np[r_i, t_dst, length, :] = self.levels_np[sc_row]

        out_toks = torch.from_numpy(out_tokens_np).to(idx.device)
        out_probs = torch.from_numpy(out_probs_np).to(idx.device)
        if raw:
            return out_toks, out_probs
        return out_toks.reshape(b, t_out, ORDERS * k), (out_probs / ORDERS).reshape(b, t_out, ORDERS * k)

    def lookup_native(self, idx, bos, k, raw=False, last=False):
        if raw:
            from native import count_lookup_compact_raw

            return count_lookup_compact_raw(
                idx, bos, k,
                self.buckets, self.bucket_bits, self.keys, self.blocks, self.entries,
                self.hot_tokens, self.tokens0, self.scores0, self.levels_np, last=last,
            )
        from native import count_lookup_compact

        return count_lookup_compact(
            idx, bos, k,
            self.buckets, self.bucket_bits, self.keys, self.blocks, self.entries,
            self.hot_tokens, self.tokens0, self.scores0, self.levels_np, last=last,
        )


class CountTable:
    """Precomputed COUNT n-gram table on CPU for native C/AVX2 or reference lookup."""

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

        self._levels_np = np.ascontiguousarray(score_levels())
        self.levels = torch.from_numpy(self._levels_np)
        self.format = self.manifest.get("format", FLAT_FORMAT)
        if self.format == FLAT_FORMAT:
            self._layout = _FlatLayout.load(directory, self.k, self.mmap, self.levels)
            self._keys_np = self._layout.keys_np
            self._tokens_np = self._layout.tokens_np
            self._scores_np = self._layout.scores_np
            self.keys = self._layout.keys
            self.tokens = self._layout.tokens
            self.scores = self._layout.scores
        elif self.format == COMPACT_FORMAT:
            self._layout = _CompactLayout.load(directory, self.manifest, self.vocab, self.k, self.mmap, self._levels_np)
        else:
            raise ValueError(f"unsupported COUNT table format: {self.format!r}")

    def candidates_ref(self, idx, raw=False, last=False):
        """Reference lookup matching native C lookup bit-for-bit.

        When raw=False (default), returns (tokens, weights) of shape (B, T, ORDERS * k) with weights divided by ORDERS.
        When raw=True, returns (tokens, probs) of shape (B, T, ORDERS, k) with unscaled per-order probabilities.
        When last=True, returns only the final time position (time dimension 1).
        """
        if idx.ndim != 2:
            raise ValueError(f"expected 2D idx (B, T), got shape {tuple(idx.shape)}")
        return self._layout.lookup_ref(idx, self.bos, self.k, raw=raw, last=last)

    def candidates(self, idx, use_native=None, raw=False, last=False):
        """Look up candidate next tokens and probabilities/weights for idx (B, T).

        When raw=False (default), returns (tokens: int64[B, T, ORDERS*k], weights: float32[B, T, ORDERS*k]).
        When raw=True, returns (tokens: int64[B, T, ORDERS, k], probs: float32[B, T, ORDERS, k]) unscaled per order.
        When last=True, returns only the final time position (time dimension 1).
        """
        if idx.ndim != 2:
            raise ValueError(f"expected 2D idx (B, T), got shape {tuple(idx.shape)}")
        native_flag = self.use_native if use_native is None else use_native
        if not native_flag:
            return self.candidates_ref(idx, raw=raw, last=last)
        return self._layout.lookup_native(idx, self.bos, self.k, raw=raw, last=last)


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


def normalize_count_probs_and_features_step(probs):
    """Single-position CPU fast path returning `(p_norm, S, count_feats)` identical to
    `normalize_count_probs` + `count_output_features` without per-op PyTorch dispatch overhead."""
    import torch

    p_d = np.maximum(probs[0, 0].detach().numpy().astype(np.float64, copy=False), 0.0)
    S_d = p_d.sum(axis=-1)
    scale = np.maximum(S_d, 1.0)
    p_norm = p_d / scale[:, None]
    S_after = p_norm.sum(axis=-1)
    if np.any(S_after > 1.0):
        p_norm = np.where((S_after > 1.0)[:, None], p_norm * (1.0 - 1e-15), p_norm)
    S_norm = p_norm.sum(axis=-1)
    max_p = p_norm.max(axis=-1)
    feats = np.empty((1, 1, 2 * p_norm.shape[0]), dtype=np.float32)
    feats[0, 0, 0::2] = S_norm
    feats[0, 0, 1::2] = max_p
    return (
        torch.from_numpy(p_norm[None, None, ...]),
        torch.from_numpy(S_norm[None, None, ...]),
        torch.from_numpy(feats),
    )


def mix_count_target_logprob_step(base_logp, alpha, toks, p_norm, S, target):
    """Exact scalar float64 mixed log-probability for one target at one CPU position under no_grad."""
    import math

    a = alpha.detach().numpy().astype(np.float64, copy=False).reshape(-1)
    s = S.detach().numpy().astype(np.float64, copy=False).reshape(-1)
    t = toks.detach().numpy()
    p = p_norm.detach().numpy().astype(np.float64, copy=False)
    if t.ndim > 2:
        t = t.reshape(-1, t.shape[-1])
        p = p.reshape(-1, p.shape[-1])
    matched_p = (p * (t == int(target))).sum(axis=-1)
    neural_weight = max(1.0 - float(np.dot(a, s)), 1e-12)
    base_d = float(base_logp)
    log_neural = base_d + math.log(neural_weight)
    m = log_neural
    for o in range(len(a)):
        mp = float(matched_p[o])
        ao = float(a[o])
        if mp > 0.0 and ao > 0.0:
            term = math.log(mp) + math.log(ao)
            if term > m:
                m = term
    if m == -math.inf:
        return -math.inf
    total = neural_weight * math.exp(base_d - m)
    for o in range(len(a)):
        mp = float(matched_p[o])
        ao = float(a[o])
        if mp > 0.0 and ao > 0.0:
            total += ao * math.exp(min(math.log(mp) - m, 700.0))
    return m + math.log(total)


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


def build(
    output, data, mix, tokens, skip_tokens=0, floor=4, k=K, parts=16, chunk=1 << 22, workers=4, encode_batch=1024,
    format=FLAT_FORMAT, inventory=False, fill_from_last=False,
):
    """Tokenize overlap-excluded corpus sources into a temporary uint16 memmap and build a COUNT table."""
    from stream import source
    from tokenizer import Tokenizer

    output = Path(output)
    if output.exists():
        raise ValueError(f"output already exists: {output}")
    if tokens <= 0:
        raise ValueError(f"tokens must be > 0, got {tokens}")
    if format not in (FLAT_FORMAT, COMPACT_FORMAT):
        raise ValueError(f"unsupported COUNT table format: {format!r}")
    if format == COMPACT_FORMAT and (k < 1 or k > COMPACT_MAX_K):
        raise ValueError(f"compact-v2 requires 1 <= k <= {COMPACT_MAX_K}, got {k}")

    if chunk < 1:
        raise ValueError("chunk must be >= 1")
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
            last = name == sources[-1][0]
            if last and fill_from_last:
                target = tokens - filled
            available = previous = 0
            if inventory:
                print(json.dumps({"source": name, "skip": skip_docs, "target": target}), flush=True)
            skipped_docs = skipped_toks = used_docs = used_toks = 0
            texts = source(data, name, skip=0, workers=overlap_workers).once()
            if skip_docs > 0:
                for _ in itertools.islice(texts, skip_docs):
                    skipped_docs += 1
                    if inventory and skipped_docs % 50000 == 0:
                        print(json.dumps({"source": name, "skipped": skipped_docs}), flush=True)
            done_source = target == 0
            while inventory or not done_source:
                chunk_texts = list(itertools.islice(texts, encode_batch))
                if not chunk_texts:
                    break
                for doc in tokenizer.encode(chunk_texts, bos=True):
                    if skipped_toks < skip_target:
                        skipped_toks += len(doc)
                        skipped_docs += 1
                        continue
                    available += len(doc)
                    if done_source:
                        continue
                    remaining = target - used_toks
                    take = min(len(doc), remaining)
                    buf[filled : filled + take] = np.asarray(doc[:take], dtype=np.uint16)
                    filled += take
                    used_toks += take
                    used_docs += 1
                    if used_toks >= target:
                        done_source = True
                        if not inventory:
                            break
                if inventory and available // 50000000 != previous:
                    previous = available // 50000000
                    print(json.dumps({"source": name, "available": available, "used": used_toks}), flush=True)
            if used_toks < target and (last or not fill_from_last):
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
            if inventory:
                source_stats[name]["available_tokens"] = available
                print(json.dumps({"source": name, **source_stats[name]}), flush=True)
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
            format=format,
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
    parser.add_argument("--tokens", type=parse_count, default=None, help="total tokens to count (e.g. 50e6)")
    parser.add_argument("--skip-tokens", type=parse_count, default=0,
                        help="tokens to skip per mix before counting so training does not overlap")
    parser.add_argument("--floor", type=int, default=4, help="minimum occurrences for a history to enter the table")
    parser.add_argument("--parts", type=int, default=16, help="balanced token groups for counting")
    parser.add_argument("--workers", type=int, default=4, help="parallel worker processes")
    parser.add_argument("--format", choices=(FLAT_FORMAT, COMPACT_FORMAT), default=COMPACT_FORMAT,
                        help="COUNT table storage format to build (default: compact-v2)")
    parser.add_argument("--inventory", action="store_true",
                        help="count all available tokens after skips, including those beyond each quota")
    parser.add_argument("--fill-from-last", action="store_true",
                        help="allow exhausted sources and add their missing tokens to the final source quota")
    parser.add_argument("--chunk", type=parse_count, default=1 << 22, help="counting chunk size in tokens")
    parser.add_argument("--pack", default=None, metavar="SRC",
                        help="pack an existing flat-v1 COUNT table directory SRC into compact-v2 at output")
    args = parser.parse_args()
    if args.pack is not None:
        if args.tokens is not None:
            parser.error("--pack cannot be combined with --tokens")
        manifest = pack_count_table(args.pack, args.output)
    else:
        if args.tokens is None:
            parser.error("--tokens is required unless --pack is specified")
        manifest = build(
            args.output, args.data, args.mix, args.tokens,
            skip_tokens=args.skip_tokens, floor=args.floor, parts=args.parts, workers=args.workers,
            format=args.format, chunk=args.chunk, inventory=args.inventory, fill_from_last=args.fill_from_last,
        )
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
