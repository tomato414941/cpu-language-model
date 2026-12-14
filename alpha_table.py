"""Byte-level MTF alpha-normalized n-gram memory, BPE prefix-trie, and causal online log-odds predictor.

Provides:
- `AlphaVocab`: per-token byte/identifier classification and cross-spacing maps built from `Tokenizer`.
- `AlphaTable`: mmap-backed 5-order compact 32 B/row top-8 quantized n-gram table (supports both mainline
  `alpha-v1` and E2 `kind="alpha"` manifests).
- `AlphaGateConfig`: validated weights, prior, online hedge rate, and logit bound with deterministic fingerprint.
- `IncrementalAlphaState`: constant-memory streaming decoder state matching batch evaluation bit-for-bit.
- `AlphaMemoryPredictor`: causal PyTorch `nn.Module` wrapper over any base predictor (`GPT`, `Mixture`,
  `OnlineMixture`, `InContextCachePredictor`) for both full-vocab mixing and O(1) target scoring.
- Table builder (`build_from_tokens`, `build_table`) and CLI (`build`, `info`).

    python alpha_table.py build runs/alpha_128m --data data-v2x16k --sources common-pile --tokens 50e6 --budget-mib 128
    python alpha_table.py info runs/alpha_128m
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import gc
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn

import native

ALPHA_FORMAT = "alpha-v1"
ALPHA_ORDERS = 5
ALPHA_CHANNELS = 7
TABLE_K = 8
BYTES_PER_ROW = 8 + 2 * TABLE_K + TABLE_K
EMPTY_SCORE = 255
STEPS_PER_HALVING = 16.0
MAX_ALPHA_VOCAB = 65535 - 34

TOK_PURE_ID = 0
TOK_SPACE_ID = 1
TOK_OTHER = 2

DEFAULT_ALPHA_WEIGHTS: tuple[float, ...] = (0.009, 0.027, 0.046, 0.060, 0.145, 0.298, 0.162)
DEFAULT_ALPHA_PRIOR = 0.10
DEFAULT_ALPHA_RATE = 2.0
DEFAULT_ALPHA_LOGIT_BOUND = 6.0


def _is_id_byte(b: int) -> bool:
    return (48 <= b <= 57) or (65 <= b <= 90) or (97 <= b <= 122) or b == 95


def _validate_int(value: object, name: str, lo: int | None = None, hi: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int, got {value!r}")
    if lo is not None and value < lo:
        raise ValueError(f"{name} must be >= {lo}, got {value}")
    if hi is not None and value > hi:
        raise ValueError(f"{name} must be <= {hi}, got {value}")
    return value


def _validate_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


@dataclass(frozen=True)
class AlphaVocab:
    """Contiguous per-token byte tables and cross-spacing maps used by native alpha-memory kernels."""

    vocab: int
    bos: int
    pieces: np.ndarray
    offsets: np.ndarray
    tok_class: np.ndarray
    tok_starts_id: np.ndarray
    strip_space_exact: np.ndarray
    bare_first_fb: np.ndarray
    add_space_exact: np.ndarray
    space_first_fb: np.ndarray

    @classmethod
    def from_tokenizer(cls, tokenizer) -> "AlphaVocab":
        enc = tokenizer.encoding
        vocab = _validate_int(int(tokenizer.vocab), "vocab", lo=1, hi=MAX_ALPHA_VOCAB)
        bos = _validate_int(int(tokenizer.bos), "bos", lo=0, hi=vocab - 1)

        special_ids = set(getattr(enc, "_special_tokens", {}).values())
        if not special_ids and hasattr(enc, "special_tokens_set"):
            for tok_str in enc.special_tokens_set:
                try:
                    special_ids.add(int(enc.encode_single_token(tok_str)))
                except KeyError:
                    pass
        special_ids.add(bos)

        raw_pieces: list[bytes] = []
        piece_to_id: dict[bytes, int] = {}
        for tid in range(vocab):
            if tid in special_ids:
                piece = b""
            else:
                piece = enc.decode_single_token_bytes(tid)
                piece_to_id[piece] = tid
            raw_pieces.append(piece)

        offsets = np.zeros(vocab + 1, dtype=np.uint32)
        buf = bytearray()
        tok_class = np.full(vocab, TOK_OTHER, dtype=np.uint8)
        tok_starts_id = np.zeros(vocab, dtype=np.uint8)
        strip_space_exact = np.full(vocab, -1, dtype=np.int32)
        bare_first_fb = np.full(vocab, -1, dtype=np.int32)
        add_space_exact = np.full(vocab, -1, dtype=np.int32)
        space_first_fb = np.full(vocab, -1, dtype=np.int32)

        for tid, piece in enumerate(raw_pieces):
            offsets[tid] = len(buf)
            buf.extend(piece)
            if not piece:
                continue
            if _is_id_byte(piece[0]):
                tok_starts_id[tid] = 1
            if all(_is_id_byte(x) for x in piece):
                tok_class[tid] = TOK_PURE_ID
            elif piece[0] == 32 and len(piece) >= 2 and all(_is_id_byte(x) for x in piece[1:]):
                tok_class[tid] = TOK_SPACE_ID
        offsets[vocab] = len(buf)

        for tid, piece in enumerate(raw_pieces):
            if tok_class[tid] == TOK_SPACE_ID:
                bare = piece[1:]
                if bare in piece_to_id:
                    mapped = piece_to_id[bare]
                    strip_space_exact[tid] = mapped
                    bare_first_fb[tid] = mapped
                else:
                    ids = enc.encode_ordinary(bare.decode("ascii"))
                    if ids and 0 <= ids[0] < vocab:
                        bare_first_fb[tid] = int(ids[0])
            elif tok_class[tid] == TOK_PURE_ID:
                spaced = b" " + piece
                if spaced in piece_to_id:
                    mapped = piece_to_id[spaced]
                    add_space_exact[tid] = mapped
                    space_first_fb[tid] = mapped
                else:
                    ids = enc.encode_ordinary(spaced.decode("ascii"))
                    if ids and 0 <= ids[0] < vocab:
                        space_first_fb[tid] = int(ids[0])

        pieces_arr = np.frombuffer(bytes(buf), dtype=np.uint8).copy()
        for arr in (
            pieces_arr, offsets, tok_class, tok_starts_id,
            strip_space_exact, bare_first_fb, add_space_exact, space_first_fb,
        ):
            arr.setflags(write=False)

        return cls(
            vocab=vocab,
            bos=bos,
            pieces=pieces_arr,
            offsets=offsets,
            tok_class=tok_class,
            tok_starts_id=tok_starts_id,
            strip_space_exact=strip_space_exact,
            bare_first_fb=bare_first_fb,
            add_space_exact=add_space_exact,
            space_first_fb=space_first_fb,
        )


@dataclass(frozen=True)
class AlphaGateConfig:
    """Validated channel weights and causal online log-odds gate configuration."""

    weights: tuple[float, ...] = DEFAULT_ALPHA_WEIGHTS
    prior: float = DEFAULT_ALPHA_PRIOR
    rate: float = DEFAULT_ALPHA_RATE
    logit_bound: float = DEFAULT_ALPHA_LOGIT_BOUND

    def __post_init__(self) -> None:
        if isinstance(self.weights, (str, bytes)):
            raise ValueError(f"weights must be a sequence of {ALPHA_CHANNELS} floats, got {self.weights!r}")
        try:
            raw_weights = list(self.weights)
        except TypeError as error:
            raise ValueError(f"weights must be a sequence of {ALPHA_CHANNELS} floats") from error
        if len(raw_weights) != ALPHA_CHANNELS:
            raise ValueError(f"weights must have length {ALPHA_CHANNELS}, got {len(raw_weights)}")
        parsed: list[float] = []
        total = 0.0
        for i, raw in enumerate(raw_weights):
            w = _validate_float(raw, f"weights[{i}]")
            if w < 0.0:
                raise ValueError(f"weights[{i}] must be >= 0, got {w!r}")
            parsed.append(w)
            total += w
        if not (total < 1.0):
            raise ValueError(f"sum(weights) must be < 1.0, got {total!r}")

        rate = _validate_float(self.rate, "rate")
        if rate < 0.0:
            raise ValueError(f"rate must be >= 0, got {rate!r}")
        logit_bound = _validate_float(self.logit_bound, "logit_bound")
        if logit_bound <= 0.0:
            raise ValueError(f"logit_bound must be > 0, got {logit_bound!r}")
        prior = _validate_float(self.prior, "prior")
        if prior <= 0.0 or prior > 1.0:
            raise ValueError(f"prior must be in (0, 1], got {prior!r}")
        if rate > 0.0 and not (prior < 1.0):
            raise ValueError(f"prior must be in (0, 1) when rate > 0, got {prior!r}")

        object.__setattr__(self, "weights", tuple(parsed))
        object.__setattr__(self, "prior", prior)
        object.__setattr__(self, "rate", rate)
        object.__setattr__(self, "logit_bound", logit_bound)

    def to_dict(self) -> dict[str, object]:
        return {
            "weights": list(self.weights),
            "prior": self.prior,
            "rate": self.rate,
            "logit_bound": self.logit_bound,
        }

    def fingerprint(self) -> str:
        """12-hex-char SHA-256 digest of the canonical gate configuration."""
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:12]


def _validate_order_arrays(
    order_idx: int,
    keys: np.ndarray,
    toks: np.ndarray,
    scores: np.ndarray,
    *,
    check_sorted: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    order = order_idx + 1
    if not isinstance(keys, np.ndarray) or keys.dtype != np.uint64 or keys.ndim != 1 or not keys.flags.c_contiguous:
        raise ValueError(
            f"keys{order} must be a C-contiguous 1D uint64 array, got "
            f"type={type(keys).__name__}, dtype={getattr(keys, 'dtype', None)}, shape={getattr(keys, 'shape', None)}"
        )
    nrows = len(keys)
    if (
        not isinstance(toks, np.ndarray)
        or toks.dtype != np.uint16
        or toks.shape != (nrows, TABLE_K)
        or not toks.flags.c_contiguous
    ):
        raise ValueError(
            f"toks{order} must be a C-contiguous uint16 array of shape {(nrows, TABLE_K)}, got "
            f"type={type(toks).__name__}, dtype={getattr(toks, 'dtype', None)}, shape={getattr(toks, 'shape', None)}"
        )
    if (
        not isinstance(scores, np.ndarray)
        or scores.dtype != np.uint8
        or scores.shape != (nrows, TABLE_K)
        or not scores.flags.c_contiguous
    ):
        raise ValueError(
            f"scores{order} must be a C-contiguous uint8 array of shape {(nrows, TABLE_K)}, got "
            f"type={type(scores).__name__}, dtype={getattr(scores, 'dtype', None)}, shape={getattr(scores, 'shape', None)}"
        )
    if check_sorted and nrows > 1 and not bool(np.all(keys[1:] > keys[:-1])):
        raise ValueError(f"keys{order} must be strictly ascending for binary search")
    return keys, toks, scores


def _save_npy_atomic(path: Path, array: np.ndarray) -> None:
    tmp = path.with_name(path.name + ".part")
    with open(tmp, "wb") as handle:
        np.save(handle, array)
    os.replace(tmp, path)


class AlphaTable:
    """Read-only mmap-backed 5-order compact 32 B/row alpha n-gram table."""

    def __init__(self, directory: str | os.PathLike[str]) -> None:
        d = Path(directory)
        manifest_path = d / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"alpha table manifest not found: {manifest_path}")
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise ValueError(f"invalid JSON in {manifest_path}: {error}") from error
        if not isinstance(manifest, dict):
            raise ValueError(f"manifest in {manifest_path} must be a JSON object")

        fmt = manifest.get("format")
        kind = manifest.get("kind")
        if fmt is not None:
            if fmt != ALPHA_FORMAT:
                raise ValueError(f"unsupported alpha table format {fmt!r} (expected {ALPHA_FORMAT!r})")
        elif kind != "alpha":
            raise ValueError(
                f"unrecognized alpha table manifest in {manifest_path}: "
                f"expected format={ALPHA_FORMAT!r} or kind='alpha', got kind={kind!r}"
            )

        vocab_raw = manifest.get("vocab")
        bos_raw = manifest.get("bos")
        vocab = None if vocab_raw is None else _validate_int(vocab_raw, "manifest.vocab", lo=1, hi=MAX_ALPHA_VOCAB)
        bos = None if bos_raw is None else _validate_int(
            bos_raw, "manifest.bos", lo=0, hi=(vocab - 1) if vocab is not None else MAX_ALPHA_VOCAB - 1
        )

        keys_list: list[np.ndarray] = []
        toks_list: list[np.ndarray] = []
        scores_list: list[np.ndarray] = []
        for i in range(ALPHA_ORDERS):
            o = i + 1
            k_path = d / f"keys{o}.npy"
            t_path = d / f"toks{o}.npy"
            s_path = d / f"scores{o}.npy"
            for p in (k_path, t_path, s_path):
                if not p.is_file():
                    raise FileNotFoundError(f"missing alpha table array: {p}")
            k_arr = np.load(k_path, mmap_mode="r")
            t_arr = np.load(t_path, mmap_mode="r")
            s_arr = np.load(s_path, mmap_mode="r")
            k_arr, t_arr, s_arr = _validate_order_arrays(i, k_arr, t_arr, s_arr, check_sorted=False)
            keys_list.append(k_arr)
            toks_list.append(t_arr)
            scores_list.append(s_arr)

        actual_rows = [len(k) for k in keys_list]
        if "rows" in manifest:
            m_rows = manifest["rows"]
            if (
                not isinstance(m_rows, list)
                or len(m_rows) != ALPHA_ORDERS
                or any(isinstance(r, bool) or not isinstance(r, int) or r < 0 for r in m_rows)
            ):
                raise ValueError(f"manifest.rows must be a list of {ALPHA_ORDERS} non-negative ints, got {m_rows!r}")
            if m_rows != actual_rows:
                raise ValueError(f"manifest.rows {m_rows} does not match array row counts {actual_rows}")
        if "total_rows" in manifest:
            m_total = _validate_int(manifest["total_rows"], "manifest.total_rows", lo=0)
            if m_total != sum(actual_rows):
                raise ValueError(f"manifest.total_rows {m_total} does not match actual {sum(actual_rows)}")
        if "bytes" in manifest:
            m_bytes = _validate_int(manifest["bytes"], "manifest.bytes", lo=0)
            if m_bytes != sum(actual_rows) * BYTES_PER_ROW:
                raise ValueError(
                    f"manifest.bytes {m_bytes} does not match actual {sum(actual_rows) * BYTES_PER_ROW}"
                )
        if "orders" in manifest and manifest["orders"] is not None:
            m_orders = manifest["orders"]
            if not isinstance(m_orders, list) or len(m_orders) != ALPHA_ORDERS:
                raise ValueError(f"manifest.orders must be a list of length {ALPHA_ORDERS}")
            for i, entry in enumerate(m_orders):
                if isinstance(entry, dict) and "rows" in entry:
                    o_rows = _validate_int(entry["rows"], f"manifest.orders[{i}].rows", lo=0)
                    if o_rows != actual_rows[i]:
                        raise ValueError(
                            f"manifest.orders[{i}].rows {o_rows} does not match keys{i + 1} rows {actual_rows[i]}"
                        )

        self._init_fields(
            keys_list, toks_list, scores_list,
            vocab=vocab, bos=bos, meta=dict(manifest), directory=d,
        )

    def _init_fields(
        self,
        keys: Sequence[np.ndarray],
        toks: Sequence[np.ndarray],
        scores: Sequence[np.ndarray],
        *,
        vocab: int | None,
        bos: int | None,
        meta: dict[str, object],
        directory: Path | None,
    ) -> None:
        self._keys = tuple(keys)
        self._toks = tuple(toks)
        self._scores = tuple(scores)
        self._vocab = vocab
        self._bos = bos
        self._meta = meta
        self._directory = directory
        self._table_arrays = tuple((self._keys[i], self._toks[i], self._scores[i]) for i in range(ALPHA_ORDERS))

    @classmethod
    def load(cls, directory: str | os.PathLike[str]) -> "AlphaTable":
        return cls(directory)

    @classmethod
    def from_arrays(
        cls,
        keys: Sequence[np.ndarray],
        toks: Sequence[np.ndarray],
        scores: Sequence[np.ndarray],
        *,
        vocab: int | None = None,
        bos: int | None = None,
        meta: dict[str, object] | None = None,
        directory: str | os.PathLike[str] | None = None,
    ) -> "AlphaTable":
        if not (len(keys) == len(toks) == len(scores) == ALPHA_ORDERS):
            raise ValueError(f"alpha table requires exactly {ALPHA_ORDERS} orders")
        if vocab is not None:
            vocab = _validate_int(vocab, "vocab", lo=1, hi=MAX_ALPHA_VOCAB)
        if bos is not None:
            bos = _validate_int(bos, "bos", lo=0, hi=(vocab - 1) if vocab is not None else MAX_ALPHA_VOCAB - 1)

        k_clean: list[np.ndarray] = []
        t_clean: list[np.ndarray] = []
        s_clean: list[np.ndarray] = []
        for i in range(ALPHA_ORDERS):
            k_arr = np.ascontiguousarray(keys[i], dtype=np.uint64)
            t_arr = np.ascontiguousarray(toks[i], dtype=np.uint16)
            s_arr = np.ascontiguousarray(scores[i], dtype=np.uint8)
            k_arr, t_arr, s_arr = _validate_order_arrays(i, k_arr, t_arr, s_arr, check_sorted=True)
            k_clean.append(k_arr)
            t_clean.append(t_arr)
            s_clean.append(s_arr)

        obj = cls.__new__(cls)
        obj._init_fields(
            k_clean, t_clean, s_clean,
            vocab=vocab,
            bos=bos,
            meta=dict(meta) if meta is not None else {},
            directory=Path(directory) if directory is not None else None,
        )
        return obj

    @classmethod
    def empty(cls, *, vocab: int | None = None, bos: int | None = None) -> "AlphaTable":
        return cls.from_arrays(
            [np.zeros(0, dtype=np.uint64) for _ in range(ALPHA_ORDERS)],
            [np.zeros((0, TABLE_K), dtype=np.uint16) for _ in range(ALPHA_ORDERS)],
            [np.zeros((0, TABLE_K), dtype=np.uint8) for _ in range(ALPHA_ORDERS)],
            vocab=vocab,
            bos=bos,
            meta={"format": ALPHA_FORMAT},
        )

    @property
    def keys(self) -> tuple[np.ndarray, ...]:
        return self._keys

    @property
    def toks(self) -> tuple[np.ndarray, ...]:
        return self._toks

    @property
    def scores(self) -> tuple[np.ndarray, ...]:
        return self._scores

    @property
    def vocab(self) -> int | None:
        return self._vocab

    @property
    def bos(self) -> int | None:
        return self._bos

    @property
    def rows(self) -> tuple[int, ...]:
        return tuple(len(k) for k in self._keys)

    @property
    def total_rows(self) -> int:
        return sum(self.rows)

    @property
    def total_bytes(self) -> int:
        return self.total_rows * BYTES_PER_ROW

    @property
    def directory(self) -> Path | None:
        return self._directory

    @property
    def meta(self) -> dict[str, object]:
        return dict(self._meta)

    @property
    def table_arrays(self) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], ...]:
        return self._table_arrays

    def save(self, directory: str | os.PathLike[str]) -> Path:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        for i in range(ALPHA_ORDERS):
            k_arr, t_arr, s_arr = _validate_order_arrays(
                i, self._keys[i], self._toks[i], self._scores[i], check_sorted=True
            )
            o = i + 1
            _save_npy_atomic(d / f"keys{o}.npy", k_arr)
            _save_npy_atomic(d / f"toks{o}.npy", t_arr)
            _save_npy_atomic(d / f"scores{o}.npy", s_arr)

        manifest = dict(self._meta)
        manifest["format"] = ALPHA_FORMAT
        if self._vocab is not None:
            manifest["vocab"] = self._vocab
        else:
            manifest.pop("vocab", None)
        if self._bos is not None:
            manifest["bos"] = self._bos
        else:
            manifest.pop("bos", None)
        manifest["rows"] = list(self.rows)
        manifest["total_rows"] = self.total_rows
        manifest["bytes"] = self.total_bytes
        manifest["bytes_per_row"] = BYTES_PER_ROW
        manifest["k"] = TABLE_K
        if "orders" not in manifest or not isinstance(manifest["orders"], list) or len(manifest["orders"]) != ALPHA_ORDERS:
            manifest["orders"] = [
                {"order": i + 1, "rows": self.rows[i], "bytes": self.rows[i] * BYTES_PER_ROW}
                for i in range(ALPHA_ORDERS)
            ]

        tmp = d / "manifest.json.part"
        tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, d / "manifest.json")
        self._directory = d
        self._meta = manifest
        return d


class IncrementalAlphaState:
    """Streaming single-row alpha-memory + online log-odds gate state for `write.Reader`."""

    def __init__(self, alpha_vocab: AlphaVocab, table: AlphaTable, gate: AlphaGateConfig) -> None:
        self.alpha_vocab = alpha_vocab
        self.table = table
        self.gate = gate
        self._buf = native.alpha_stream_alloc(gate.prior, gate.rate, gate.logit_bound)

    def reset(self) -> None:
        native.alpha_stream_init(self._buf, self.gate.prior, self.gate.rate, self.gate.logit_bound)

    def advance(self, token: int) -> None:
        native.alpha_stream_step_mix(
            self._buf,
            int(token),
            -1,
            None,
            self.alpha_vocab,
            self.table,
            self.gate.weights,
            need_logits=False,
        )

    def step_mix(
        self,
        token: int,
        following: int,
        base_logp: torch.Tensor | None,
        need_logits: bool = True,
    ) -> torch.Tensor | None:
        return native.alpha_stream_step_mix(
            self._buf,
            int(token),
            int(following),
            base_logp,
            self.alpha_vocab,
            self.table,
            self.gate.weights,
            need_logits=need_logits,
        )


class AlphaMemoryPredictor(nn.Module):
    """Wraps a base predictor with byte-level MTF alpha-normalized memory + BPE prefix-trie and online gating."""

    def __init__(
        self,
        base: nn.Module,
        table: AlphaTable,
        tokenizer,
        gate: AlphaGateConfig | None = None,
        max_context: int = 2048,
    ) -> None:
        super().__init__()
        if isinstance(max_context, bool) or not isinstance(max_context, int) or max_context < 1:
            raise ValueError(f"max_context must be an int >= 1, got {max_context!r}")
        if not isinstance(table, AlphaTable):
            raise TypeError(f"table must be an AlphaTable, got {type(table).__name__}")
        tok_vocab = int(tokenizer.vocab)
        tok_bos = int(tokenizer.bos)
        if table.vocab is not None and table.vocab != tok_vocab:
            raise ValueError(
                f"alpha table vocab ({table.vocab}) does not match tokenizer vocab ({tok_vocab})"
            )
        if table.bos is not None and table.bos != tok_bos:
            raise ValueError(
                f"alpha table bos ({table.bos}) does not match tokenizer bos ({tok_bos})"
            )

        self.base = base
        self.table = table
        self.alpha_vocab = AlphaVocab.from_tokenizer(tokenizer)
        self.gate = AlphaGateConfig() if gate is None else gate
        self.max_context = int(max_context)
        self.bos = tok_bos
        sig = inspect.signature(base.forward)
        self._base_accepts_following = (
            "following" in sig.parameters
            or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        )

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        reduction: str = "mean",
        following: torch.Tensor | None = None,
        **kwargs,
    ):
        if idx.ndim != 2:
            raise ValueError(f"idx must be 2D (B, T), got shape {tuple(idx.shape)}")
        base_kwargs = dict(kwargs)
        if following is not None:
            if following.shape != idx.shape:
                raise ValueError(f"following must have shape {tuple(idx.shape)}, got {tuple(following.shape)}")
            if self._base_accepts_following:
                base_kwargs["following"] = following
            eff_following = following
        else:
            eff_following = torch.full_like(idx, -1)
            if idx.shape[1] > 1:
                eff_following[:, :-1] = idx[:, 1:]
            if targets is not None:
                target_grid = targets.view(idx.shape)
                eff_following = torch.where(target_grid >= 0, target_grid, eff_following)

        if targets is None:
            base_logp = self.base(idx, **base_kwargs)
            return native.alpha_mix_logprobs(
                idx,
                base_logp,
                self.alpha_vocab,
                self.table,
                self.gate.weights,
                self.gate.prior,
                self.gate.rate,
                self.gate.logit_bound,
                following=eff_following,
            )

        if reduction not in ("none", "sum", "mean"):
            raise ValueError(f"unsupported reduction: {reduction!r}")
        target_grid = targets.view(idx.shape)
        valid = target_grid >= 0
        if idx.numel() == 0:
            losses = torch.empty((0,), dtype=torch.float32)
        else:
            need_full_fallback = False
            if self.gate.rate > 0.0:
                if bool(((target_grid >= 0) & (eff_following >= 0) & (target_grid != eff_following)).any()):
                    need_full_fallback = True
            if following is not None and self._base_accepts_following and bool((eff_following < 0).any()):
                need_full_fallback = True

            if need_full_fallback:
                base_logp = self.base(idx, **base_kwargs)
                mixed_logp = native.alpha_mix_logprobs(
                    idx,
                    base_logp,
                    self.alpha_vocab,
                    self.table,
                    self.gate.weights,
                    self.gate.prior,
                    self.gate.rate,
                    self.gate.logit_bound,
                    following=eff_following,
                )
                safe_tgt = target_grid.clamp(min=0)
                gathered = mixed_logp.gather(-1, safe_tgt.unsqueeze(-1)).squeeze(-1)
                losses = torch.where(valid, -gathered, torch.zeros_like(gathered)).reshape(-1)
            elif self.gate.rate > 0.0:
                read = torch.where(valid, target_grid, eff_following.clamp(min=0))
                base_nll = self.base(idx, read, reduction="none", **base_kwargs).view(idx.shape)
                losses = native.alpha_mix_target_nll(
                    idx,
                    target_grid,
                    base_nll,
                    self.alpha_vocab,
                    self.table,
                    self.gate.weights,
                    self.gate.prior,
                    self.gate.rate,
                    self.gate.logit_bound,
                    following=eff_following,
                ).reshape(-1)
            else:
                base_nll = self.base(idx, target_grid, reduction="none", **base_kwargs).view(idx.shape)
                losses = native.alpha_mix_target_nll(
                    idx,
                    target_grid,
                    base_nll,
                    self.alpha_vocab,
                    self.table,
                    self.gate.weights,
                    self.gate.prior,
                    0.0,
                    self.gate.logit_bound,
                    following=None,
                ).reshape(-1)

        if reduction == "none":
            return losses
        if reduction == "sum":
            return losses.sum()
        return losses.sum() / valid.sum()

    @torch.no_grad()
    def next_token_logprobs(self, prefix_ids: Sequence[int] | torch.Tensor) -> torch.Tensor:
        if isinstance(prefix_ids, torch.Tensor):
            if prefix_ids.ndim != 1:
                raise ValueError(f"prefix_ids tensor must be 1D, got shape {tuple(prefix_ids.shape)}")
            ids = prefix_ids.tolist()
        else:
            ids = list(prefix_ids)
        if not ids:
            raise ValueError("prefix_ids must be non-empty")
        window = ids[-self.max_context :]
        x = torch.tensor([window], dtype=torch.long)
        return self(x)[0, -1].float()


def _run_length_encode_u64(pairs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = len(pairs)
    if n == 0:
        return np.empty(0, dtype=np.uint64), np.empty(0, dtype=np.uint32)
    pairs.sort()
    diff = np.empty(n + 1, dtype=bool)
    diff[0] = True
    diff[-1] = True
    if n > 1:
        diff[1:-1] = pairs[1:] != pairs[:-1]
    idx = np.flatnonzero(diff)
    u_keys = np.ascontiguousarray(pairs[idx[:-1]], dtype=np.uint64)
    counts = np.diff(idx)
    u_counts = np.ascontiguousarray(np.minimum(counts, 0xFFFFFFFF), dtype=np.uint32)
    return u_keys, u_counts


def _merge_sorted_counts(
    k1: np.ndarray, c1: np.ndarray, k2: np.ndarray, c2: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    if len(k1) == 0:
        return k2, c2
    if len(k2) == 0:
        return k1, c1
    pos = np.searchsorted(k1, k2)
    in_bounds = pos < len(k1)
    matched = np.zeros(len(k2), dtype=bool)
    matched[in_bounds] = k1[pos[in_bounds]] == k2[in_bounds]
    if matched.any():
        m_pos = pos[matched]
        summed = c1[m_pos].astype(np.uint64) + c2[matched].astype(np.uint64)
        c1[m_pos] = np.minimum(summed, np.uint64(0xFFFFFFFF)).astype(np.uint32)
    new_mask = ~matched
    if not new_mask.any():
        return k1, c1
    new_k = k2[new_mask]
    new_c = c2[new_mask]
    n1, n_new = len(k1), len(new_k)
    out_k = np.empty(n1 + n_new, dtype=np.uint64)
    out_c = np.empty(n1 + n_new, dtype=np.uint32)
    ins_dest = pos[new_mask] + np.arange(n_new, dtype=np.intp)
    is_new = np.zeros(n1 + n_new, dtype=bool)
    is_new[ins_dest] = True
    out_k[ins_dest] = new_k
    out_c[ins_dest] = new_c
    old_dest = ~is_new
    out_k[old_dest] = k1
    out_c[old_dest] = c1
    return out_k, out_c


def _prune_global_top_n(per_order, max_rows: int):
    counts_per_o = [len(x[0]) for x in per_order]
    total_avail = sum(counts_per_o)
    if max_rows <= 0:
        masks = [np.zeros(c, dtype=bool) for c in counts_per_o]
    elif total_avail <= max_rows:
        masks = [np.ones(c, dtype=bool) for c in counts_per_o]
    else:
        ranks = np.empty(total_avail, dtype=np.uint64)
        off = 0
        for o, (_, _, _, totals, _) in enumerate(per_order):
            c = len(totals)
            ranks[off : off + c] = (totals.astype(np.uint64) << np.uint64(3)) | np.uint64(o)
            off += c
        kth_idx = total_avail - max_rows
        part = np.partition(ranks, kth_idx)
        thresh = part[kth_idx]

        above = ranks > thresh
        n_above = int(above.sum())
        need_eq = max_rows - n_above
        keep_flat = above.copy()
        if need_eq > 0:
            eq_idx = np.flatnonzero(ranks == thresh)
            keep_flat[eq_idx[-need_eq:]] = True

        masks = []
        off = 0
        for c in counts_per_o:
            masks.append(keep_flat[off : off + c])
            off += c
        del ranks, part, above, keep_flat

    keys_l: list[np.ndarray] = []
    toks_l: list[np.ndarray] = []
    scores_l: list[np.ndarray] = []
    order_meta: list[dict[str, object]] = []
    for o, (keys, toks, scores, totals, info) in enumerate(per_order):
        m = masks[o]
        ko = np.ascontiguousarray(keys[m], dtype=np.uint64)
        to = np.ascontiguousarray(toks[m], dtype=np.uint16)
        so = np.ascontiguousarray(scores[m], dtype=np.uint8)
        toto = totals[m]
        if len(ko) > 1 and not bool(np.all(ko[1:] > ko[:-1])):
            raise RuntimeError(f"internal error: keys{o + 1} not strictly ascending after pruning")
        keys_l.append(ko)
        toks_l.append(to)
        scores_l.append(so)
        kept_occ = float(toto.sum())
        min_c = int(toto.min()) if len(toto) > 0 else 0
        order_meta.append({
            "order": o + 1,
            "rows": int(len(ko)),
            "bytes": int(len(ko) * BYTES_PER_ROW),
            "min_count_kept": min_c,
            "kept_occ": kept_occ,
            "train_coverage": kept_occ / max(float(info["all_occ"]), 1.0),
            "full_entropy_bits": float(info["entropy_bits"]),
        })
    return keys_l, toks_l, scores_l, order_meta


class _AlphaTableAccumulator:
    def __init__(self, alpha_vocab: AlphaVocab) -> None:
        self.alpha_vocab = alpha_vocab
        self.acc_keys = [np.empty(0, dtype=np.uint64) for _ in range(ALPHA_ORDERS)]
        self.acc_counts = [np.empty(0, dtype=np.uint32) for _ in range(ALPHA_ORDERS)]
        self.raw_tokens = 0
        self.alpha_symbols = 0

    def add_chunk(self, chunk_tokens: np.ndarray) -> None:
        if len(chunk_tokens) == 0:
            return
        self.raw_tokens += int(len(chunk_tokens))
        syms = native.alpha_canonicalize(chunk_tokens, self.alpha_vocab)
        self.alpha_symbols += int(len(syms))
        bos = self.alpha_vocab.bos
        for o in range(ALPHA_ORDERS):
            pairs = native.alpha_extract_ngram_pairs(syms, bos, o + 1)
            if len(pairs) == 0:
                continue
            u_keys, u_counts = _run_length_encode_u64(pairs)
            del pairs
            self.acc_keys[o], self.acc_counts[o] = _merge_sorted_counts(
                self.acc_keys[o], self.acc_counts[o], u_keys, u_counts
            )
            del u_keys, u_counts
        del syms

    def finalize(
        self,
        out_dir: str | os.PathLike[str],
        *,
        budget_mib: float,
        min_count: int,
        sources: Sequence[str] = (),
        documents: int | None = None,
    ) -> AlphaTable:
        budget_f = _validate_float(budget_mib, "budget_mib")
        if budget_f <= 0.0:
            raise ValueError(f"budget_mib must be > 0, got {budget_mib!r}")
        min_c = _validate_int(min_count, "min_count", lo=1, hi=0xFFFFFFFF)
        max_rows = int(budget_f * 1024.0 * 1024.0) // BYTES_PER_ROW

        per_order = []
        for o in range(ALPHA_ORDERS):
            keys, toks, scores, totals, stats = native.alpha_pack_top8_rows(
                self.acc_keys[o], self.acc_counts[o], min_count=min_c
            )
            self.acc_keys[o] = np.empty(0, dtype=np.uint64)
            self.acc_counts[o] = np.empty(0, dtype=np.uint32)
            gc.collect()
            kept_occ, ent_bits, all_occ = stats
            per_order.append((keys, toks, scores, totals, {
                "order": o + 1,
                "kept_occ": kept_occ,
                "entropy_bits": ent_bits,
                "all_occ": all_occ,
            }))

        keys_l, toks_l, scores_l, order_meta = _prune_global_top_n(per_order, max_rows)
        del per_order
        gc.collect()

        meta: dict[str, object] = {
            "format": ALPHA_FORMAT,
            "sources": list(sources),
            "tokens": int(self.raw_tokens),
            "alpha_symbols": int(self.alpha_symbols),
            "budget_mib": budget_f,
            "max_rows": int(max_rows),
            "min_count": min_c,
            "orders": order_meta,
        }
        if documents is not None:
            meta["documents"] = int(documents)

        table = AlphaTable.from_arrays(
            keys_l,
            toks_l,
            scores_l,
            vocab=self.alpha_vocab.vocab,
            bos=self.alpha_vocab.bos,
            meta=meta,
        )
        table.save(out_dir)
        return AlphaTable.load(out_dir)


def _iter_bos_aligned_chunks(tokens: np.ndarray, bos: int, chunk_tokens: int):
    n = len(tokens)
    if n == 0:
        return
    if n <= chunk_tokens:
        yield tokens
        return
    bos_positions = np.flatnonzero(tokens == bos)
    start = 0
    for pos in bos_positions.tolist():
        if pos > start and (pos - start) >= chunk_tokens:
            yield tokens[start:pos]
            start = pos
    if start < n:
        yield tokens[start:]


def build_from_tokens(
    out_dir: str | os.PathLike[str],
    tokens: np.ndarray | torch.Tensor | Sequence[int],
    tokenizer,
    *,
    budget_mib: float = 128.0,
    min_count: int = 2,
    sources: Sequence[str] = (),
    chunk_tokens: int = 4_000_000,
) -> AlphaTable:
    """Build and save an `AlphaTable` from a 1D token sequence, chunked only on BOS document boundaries."""
    chunk_n = _validate_int(chunk_tokens, "chunk_tokens", lo=1)
    alpha_vocab = AlphaVocab.from_tokenizer(tokenizer)
    if isinstance(tokens, torch.Tensor):
        tok_np = np.ascontiguousarray(tokens.detach().cpu().numpy(), dtype=np.int64)
    else:
        tok_np = np.ascontiguousarray(np.asarray(tokens, dtype=np.int64))
    if tok_np.ndim != 1:
        raise ValueError(f"tokens must be 1D, got shape {tok_np.shape}")

    acc = _AlphaTableAccumulator(alpha_vocab)
    for chunk in _iter_bos_aligned_chunks(tok_np, alpha_vocab.bos, chunk_n):
        acc.add_chunk(chunk)
    return acc.finalize(out_dir, budget_mib=budget_mib, min_count=min_count, sources=sources)


def build_table(
    out_dir: str | os.PathLike[str],
    data: str | os.PathLike[str],
    *,
    sources: Sequence[str] = ("common-pile",),
    tokens: int = 50_000_000,
    budget_mib: float = 128.0,
    min_count: int = 2,
    chunk_tokens: int = 4_000_000,
    encode_batch: int = 1024,
    workers: int = 0,
    whole: bool = False,
) -> AlphaTable:
    """Stream documents from `stream.source(data, name)` and build a compact 32 B/row `AlphaTable`."""
    from stream import in_turn, source as open_source
    from tokenizer import Tokenizer

    token_limit = _validate_int(tokens, "tokens", lo=1)
    chunk_n = _validate_int(chunk_tokens, "chunk_tokens", lo=1)
    batch_n = _validate_int(encode_batch, "encode_batch", lo=1)
    source_names = tuple(sources)
    if not source_names:
        raise ValueError("at least one training source is required")

    tokenizer = Tokenizer.load(os.path.join(str(data), "tokenizer"))
    alpha_vocab = AlphaVocab.from_tokenizer(tokenizer)
    acc = _AlphaTableAccumulator(alpha_vocab)

    opened = [open_source(str(data), name, whole=whole, workers=workers) for name in source_names]
    try:
        doc_stream = opened[0].once() if len(opened) == 1 else in_turn(s.once() for s in opened)
        buf_tokens: list[int] = []
        total_tokens = 0
        total_docs = 0
        batch_texts: list[str] = []

        def flush_batch() -> bool:
            nonlocal total_tokens, total_docs
            if not batch_texts:
                return False
            encoded = tokenizer.encode(batch_texts, bos=True)
            batch_texts.clear()
            for row in encoded:
                if total_tokens >= token_limit:
                    return True
                rem = token_limit - total_tokens
                piece = row if len(row) <= rem else row[:rem]
                buf_tokens.extend(piece)
                total_tokens += len(piece)
                total_docs += 1
                if len(buf_tokens) >= chunk_n:
                    acc.add_chunk(np.asarray(buf_tokens, dtype=np.int64))
                    buf_tokens.clear()
                if total_tokens >= token_limit:
                    return True
            return False

        for text in doc_stream:
            batch_texts.append(text)
            if len(batch_texts) >= batch_n:
                if flush_batch():
                    break
        if total_tokens < token_limit and batch_texts:
            flush_batch()
        if buf_tokens:
            acc.add_chunk(np.asarray(buf_tokens, dtype=np.int64))
            buf_tokens.clear()
    finally:
        for s in opened:
            s.close()

    return acc.finalize(
        out_dir,
        budget_mib=budget_mib,
        min_count=min_count,
        sources=source_names,
        documents=total_docs,
    )


def _parse_int_count(raw: str) -> int:
    try:
        val = float(raw)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"invalid integer count: {raw!r}") from error
    if not math.isfinite(val) or val < 1 or val != int(val):
        raise argparse.ArgumentTypeError(f"count must be a positive integer (e.g. 50000000 or 50e6), got {raw!r}")
    return int(val)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build", help="build a compact 32 B/row alpha n-gram table from training sources")
    p_build.add_argument("out_dir", help="output directory for keys{1..5}.npy, toks{1..5}.npy, scores{1..5}.npy, manifest.json")
    p_build.add_argument("--data", default="data", help="data directory containing tokenizer/ and training sources")
    p_build.add_argument("--sources", nargs="+", default=["common-pile"], help="training source names (stream.source)")
    p_build.add_argument("--tokens", type=_parse_int_count, default=50_000_000,
                         help="maximum raw tokens to ingest (supports scientific notation like 50e6)")
    p_build.add_argument("--budget-mib", type=float, default=128.0, help="exact table payload budget in MiB")
    p_build.add_argument("--min-count", type=int, default=2, help="minimum context occurrence count to retain")
    p_build.add_argument("--chunk-tokens", type=_parse_int_count, default=4_000_000,
                         help="target raw tokens per document-aligned canonicalization chunk")
    p_build.add_argument("--encode-batch", type=int, default=1024, help="documents per tokenizer.encode batch")
    p_build.add_argument("--workers", type=int, default=0, help="overlap-filter worker processes for stream.source")

    p_info = sub.add_parser("info", help="inspect an alpha table directory and print its validated summary JSON")
    p_info.add_argument("table_dir", help="directory containing manifest.json and keys/toks/scores arrays")

    args = parser.parse_args(argv)
    if args.command == "build":
        table = build_table(
            args.out_dir,
            args.data,
            sources=args.sources,
            tokens=args.tokens,
            budget_mib=args.budget_mib,
            min_count=args.min_count,
            chunk_tokens=args.chunk_tokens,
            encode_batch=args.encode_batch,
            workers=args.workers,
        )
        summary = {
            "directory": str(table.directory),
            "vocab": table.vocab,
            "bos": table.bos,
            "rows": list(table.rows),
            "total_rows": table.total_rows,
            "bytes": table.total_bytes,
            "mib": round(table.total_bytes / (1024.0 * 1024.0), 4),
            "tokens": table.meta.get("tokens"),
            "sources": table.meta.get("sources"),
        }
        print(json.dumps(summary, indent=2), flush=True)
        return 0

    table = AlphaTable.load(args.table_dir)
    summary = {
        "directory": str(table.directory),
        "format": table.meta.get("format", table.meta.get("kind")),
        "vocab": table.vocab,
        "bos": table.bos,
        "rows": list(table.rows),
        "total_rows": table.total_rows,
        "bytes": table.total_bytes,
        "mib": round(table.total_bytes / (1024.0 * 1024.0), 4),
        "meta": table.meta,
    }
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
