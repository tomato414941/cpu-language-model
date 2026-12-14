"""Causal in-context higher-order suffix working memory and mixture predictor.

Builds exact per-document suffix continuation tables online (resetting at each BOS token) so a base language model can
mix its predictions with exact in-context repeats without extra RAM or mutating model weights.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import inspect
import json
import math
from pathlib import Path
from typing import Iterable, Sequence

import torch
import torch.nn as nn

MAX_ORDER = 64
DEFAULT_MAX_ORDER = 16
DEFAULT_MAX_WEIGHT = 0.55
DEFAULT_POSTHOC_MAX_WEIGHT = 0.45
DEFAULT_ONLINE_RATE = 2.0
DEFAULT_INIT_BIAS = -1.0
DEFAULT_LOGIT_BOUND = 4.0
DEFAULT_TOP_K = 8
CACHE_FEATURES = 4

ORDER_STRENGTH: tuple[float, ...] = (0.0, 0.03, 0.14, 0.30, 0.48, 0.62, 0.74, 0.84, 0.84, 0.95)
DEFAULT_FIT_GRID: tuple[float, ...] = tuple(i / 100.0 for i in range(100))

_ORDER_BUCKETS = 9
_COUNT_BUCKETS = 4
_PURITY_BUCKETS = 3
_ORDER_BUCKET_MAP: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 5, 6, 6, 6, 7, 7, 7, 8)
_ORDER_BUCKET_LUT = torch.tensor(_ORDER_BUCKET_MAP, dtype=torch.long)


def _validate_max_order(max_order: int, name: str = "max_order") -> int:
    if isinstance(max_order, bool) or not isinstance(max_order, int) or not (1 <= max_order <= MAX_ORDER):
        raise ValueError(f"{name} must be an int in 1..{MAX_ORDER}, got {max_order!r}")
    return max_order


def _validate_max_weight(max_weight: float, name: str = "max_weight") -> float:
    if isinstance(max_weight, bool) or not isinstance(max_weight, (int, float)):
        raise ValueError(f"{name} must be a finite float in [0.0, 1.0), got {max_weight!r}")
    val = float(max_weight)
    if not math.isfinite(val) or not (0.0 <= val < 1.0):
        raise ValueError(f"{name} must be finite and in [0.0, 1.0), got {max_weight!r}")
    return val


def _validate_rate(rate: float, name: str = "rate") -> float:
    if isinstance(rate, bool) or not isinstance(rate, (int, float)):
        raise ValueError(f"{name} must be a finite float >= 0.0, got {rate!r}")
    val = float(rate)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be finite and >= 0.0, got {rate!r}")
    return val


def _validate_logit_bound(logit_bound: float, name: str = "logit_bound") -> float:
    if isinstance(logit_bound, bool) or not isinstance(logit_bound, (int, float)):
        raise ValueError(f"{name} must be a finite float > 0.0, got {logit_bound!r}")
    val = float(logit_bound)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and > 0.0, got {logit_bound!r}")
    return val


def _validate_init_bias(init_bias: float, logit_bound: float, rate: float, name: str = "init_bias") -> float:
    if isinstance(init_bias, bool) or not isinstance(init_bias, (int, float)):
        raise ValueError(f"{name} must be a finite float, got {init_bias!r}")
    val = float(init_bias)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {init_bias!r}")
    if rate > 0.0 and abs(val) > logit_bound:
        raise ValueError(f"{name} must lie in [-logit_bound, logit_bound] ([-{logit_bound:g}, {logit_bound:g}]), got {val!r}")
    return val


def _native_missing_error(error: Exception) -> RuntimeError:
    return RuntimeError("in-context cache requires rebuilding the native kernels with native/build.sh")


def _native_online_lambda(
    idx: torch.Tensor,
    following: torch.Tensor | None,
    base_following_lp: torch.Tensor | None,
    lam_prior: torch.Tensor,
    following_prob: torch.Tensor | None,
    bos: int,
    max_weight: float,
    rate: float,
    init_bias: float,
    logit_bound: float,
) -> torch.Tensor:
    """Lazily invoke native.context_cache_online_lambda."""
    try:
        from native import context_cache_online_lambda
    except (AttributeError, OSError) as error:
        raise _native_missing_error(error) from error
    return context_cache_online_lambda(
        idx, following, base_following_lp, lam_prior, following_prob,
        bos, max_weight, rate, init_bias, logit_bound,
    )


def scan_targets(
    idx: torch.Tensor,
    bos: int,
    max_order: int = DEFAULT_MAX_ORDER,
    y: torch.Tensor | None = None,
    top_k: int = 0,
    learn_mask: torch.Tensor | None = None,
):
    """Lazily invoke native.context_cache_scan_targets."""
    _validate_max_order(max_order)
    try:
        from native import context_cache_scan_targets
    except (AttributeError, OSError) as error:
        raise _native_missing_error(error) from error
    return context_cache_scan_targets(idx, bos, max_order=max_order, y=y, top_k=top_k, learn_mask=learn_mask)


def _native_mix_logprobs(
    idx: torch.Tensor,
    lam: torch.Tensor,
    base_logp: torch.Tensor,
    bos: int,
    max_order: int = DEFAULT_MAX_ORDER,
    learn_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Lazily invoke native.context_cache_mix_logprobs."""
    _validate_max_order(max_order)
    try:
        from native import context_cache_mix_logprobs
    except (AttributeError, OSError) as error:
        raise _native_missing_error(error) from error
    return context_cache_mix_logprobs(idx, lam, base_logp, bos, max_order=max_order, learn_mask=learn_mask)


def _gate_buckets(order: int, total: int, top_count: int) -> tuple[int, int, int]:
    if order <= 0:
        order_bucket = 0
    else:
        order_bucket = _ORDER_BUCKET_MAP[min(order, len(_ORDER_BUCKET_MAP) - 1)]
    count_bucket = 0 if total < 1 else min(int(math.log2(total)), _COUNT_BUCKETS - 1)
    purity = 2 if top_count == total else (1 if 2 * top_count > total else 0)
    return order_bucket, count_bucket, purity


def gate_key(order: int, total: int, top_count: int) -> str:
    """Discretize suffix match statistics (order, total, top_count) into a compact lookup key."""
    ob, cb, pb = _gate_buckets(order, total, top_count)
    return f"{ob},{cb},{pb}"


def _parse_gate_key(raw_key: object) -> tuple[int, int, int, str]:
    if not isinstance(raw_key, str):
        raise ValueError(f"gate key must be a string 'ob,cb,pb', got {raw_key!r}")
    parts = raw_key.split(",")
    if len(parts) != 3:
        raise ValueError(f"malformed gate key {raw_key!r}: expected 'ob,cb,pb'")
    nums: list[int] = []
    for part in parts:
        cleaned = part.strip()
        if not cleaned.isdigit():
            raise ValueError(f"malformed gate key {raw_key!r}: expected non-negative integers 'ob,cb,pb'")
        nums.append(int(cleaned))
    ob, cb, pb = nums
    if not (1 <= ob < _ORDER_BUCKETS and 0 <= cb < _COUNT_BUCKETS and 0 <= pb < _PURITY_BUCKETS):
        raise ValueError(
            f"gate key {raw_key!r} out of bucket bounds "
            f"(1..{_ORDER_BUCKETS - 1}, 0..{_COUNT_BUCKETS - 1}, 0..{_PURITY_BUCKETS - 1})"
        )
    return ob, cb, pb, f"{ob},{cb},{pb}"


def _reject_duplicate_json_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    out: dict[str, object] = {}
    for key, val in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key {key!r}")
        out[key] = val
    return out


def default_gate_weight(
    order: int,
    total: int,
    top_count: int,
    max_weight: float = DEFAULT_MAX_WEIGHT,
) -> float:
    """Analytical default mixture weight for an in-context suffix match."""
    if order <= 0 or total <= 0 or max_weight <= 0.0:
        return 0.0
    strength = ORDER_STRENGTH[order] if order < len(ORDER_STRENGTH) else ORDER_STRENGTH[-1]
    count_factor = total / (total + 1.0)
    purity_factor = 0.35 + 0.65 * (top_count / total)
    return min(max_weight, max_weight * strength * count_factor * purity_factor)


def _order_bucket_tensor(order: torch.Tensor) -> torch.Tensor:
    lut = _ORDER_BUCKET_LUT.to(device=order.device)
    return lut[order.to(torch.long).clamp(0, len(_ORDER_BUCKET_MAP) - 1)]


def _count_bucket_tensor(total: torch.Tensor) -> torch.Tensor:
    total_i = total.to(torch.long)
    return (total_i >= 2).to(torch.long) + (total_i >= 4).to(torch.long) + (total_i >= 8).to(torch.long)


def _purity_bucket_tensor(total: torch.Tensor, top_count: torch.Tensor) -> torch.Tensor:
    total_i = total.to(torch.long)
    top_i = top_count.to(torch.long)
    return torch.where(
        top_i == total_i,
        torch.full_like(total_i, 2),
        (2 * top_i > total_i).to(torch.long),
    )


@dataclass(frozen=True)
class GateTable:
    """Mapping from suffix match statistics to cache mixture weight lambda in [0, max_weight],
    with optional causal per-document online log-odds hedging."""

    max_order: int = DEFAULT_MAX_ORDER
    max_weight: float = DEFAULT_POSTHOC_MAX_WEIGHT
    gates: dict[str, float] | None = None
    rate: float | None = None
    init_bias: float | None = None
    logit_bound: float = DEFAULT_LOGIT_BOUND
    _lookup: torch.Tensor | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        max_order = _validate_max_order(self.max_order)
        max_weight = _validate_max_weight(self.max_weight)
        resolved_rate = (0.0 if self.gates is not None else DEFAULT_ONLINE_RATE) if self.rate is None else self.rate
        rate = _validate_rate(resolved_rate)
        logit_bound = _validate_logit_bound(self.logit_bound)
        default_bias = 0.0 if rate == 0.0 else DEFAULT_INIT_BIAS
        resolved_bias = default_bias if self.init_bias is None else self.init_bias
        init_bias = _validate_init_bias(resolved_bias, logit_bound, rate)
        object.__setattr__(self, "max_order", max_order)
        object.__setattr__(self, "max_weight", max_weight)
        object.__setattr__(self, "rate", rate)
        object.__setattr__(self, "logit_bound", logit_bound)
        object.__setattr__(self, "init_bias", init_bias)
        if self.gates is not None:
            if not isinstance(self.gates, dict):
                raise ValueError(f"gates must be a mapping or None, got {type(self.gates).__name__}")
            normalized: dict[str, float] = {}
            lookup = torch.zeros((_ORDER_BUCKETS, _COUNT_BUCKETS, _PURITY_BUCKETS), dtype=torch.float32)
            for raw_key, raw_val in self.gates.items():
                ob, cb, pb, canonical = _parse_gate_key(raw_key)
                if canonical in normalized:
                    raise ValueError(f"duplicate canonical gate key {canonical!r} (from {raw_key!r})")
                val = _validate_max_weight(raw_val, name=f"gate weight for {raw_key!r}")
                normalized[canonical] = val
                lookup[ob, cb, pb] = float(min(max_weight, val))
            object.__setattr__(self, "gates", normalized)
            object.__setattr__(self, "_lookup", lookup)

    def fingerprint(self) -> str:
        """Short SHA-256 hex digest of the normalized gate and online-hedge configuration."""
        payload = {
            "max_order": self.max_order,
            "max_weight": self.max_weight,
            "gates": self.gates,
            "rate": self.rate,
            "init_bias": self.init_bias,
            "logit_bound": self.logit_bound,
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()[:8]

    def weight(self, order: int, total: int, top_count: int) -> float:
        """Scalar mixture weight for a single suffix match."""
        if order <= 0 or total <= 0 or self.max_weight <= 0.0:
            return 0.0
        if self.gates is None:
            return default_gate_weight(order, total, top_count, self.max_weight)
        assert self._lookup is not None
        ob, cb, pb = _gate_buckets(order, total, top_count)
        return float(self._lookup[ob, cb, pb].item())

    def weights_tensor(
        self,
        order: torch.Tensor,
        total: torch.Tensor,
        top_count: torch.Tensor,
    ) -> torch.Tensor:
        """Vectorized float32 mixture weights matching weight() at every element."""
        valid = (order > 0) & (total > 0)
        if self.max_weight <= 0.0:
            return torch.zeros(order.shape, dtype=torch.float32, device=order.device)
        if self.gates is None:
            strength_lut = torch.tensor(ORDER_STRENGTH, dtype=torch.float64, device=order.device)
            idx = order.to(torch.long).clamp(min=0, max=len(ORDER_STRENGTH) - 1)
            strength = strength_lut[idx]
            total_f = total.to(torch.float64)
            top_f = top_count.to(torch.float64)
            safe_total = total_f.clamp(min=1.0)
            count_factor = safe_total / (safe_total + 1.0)
            purity_factor = 0.35 + 0.65 * (top_f / safe_total)
            raw = (float(self.max_weight) * strength * count_factor * purity_factor).clamp(max=float(self.max_weight))
            return torch.where(valid, raw, torch.zeros_like(raw)).to(torch.float32)

        assert self._lookup is not None
        ob = _order_bucket_tensor(order)
        cb = _count_bucket_tensor(total)
        pb = _purity_bucket_tensor(total, top_count)
        lut = self._lookup.to(device=order.device)
        raw = lut[ob, cb, pb]
        return torch.where(valid, raw, torch.zeros_like(raw))

    @classmethod
    def load(
        cls,
        path: str | Path,
        max_order: int | None = None,
        max_weight: float | None = None,
        rate: float | None = None,
        init_bias: float | None = None,
        logit_bound: float | None = None,
    ) -> "GateTable":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f, object_pairs_hook=_reject_duplicate_json_keys)
        if not isinstance(data, dict):
            raise ValueError(f"gate table JSON root must be an object, got {type(data).__name__}")
        raw_gates = data.get("gates", None)
        if raw_gates is not None and not isinstance(raw_gates, dict):
            raise ValueError(f"gates must be a JSON object or null, got {type(raw_gates).__name__}")
        resolved_order = data.get("max_order", DEFAULT_MAX_ORDER) if max_order is None else max_order
        resolved_weight = data.get("max_weight", DEFAULT_POSTHOC_MAX_WEIGHT) if max_weight is None else max_weight
        default_rate = 0.0 if raw_gates is not None else DEFAULT_ONLINE_RATE
        file_rate = _validate_rate(data.get("rate", default_rate), name="rate")
        resolved_rate = file_rate if rate is None else _validate_rate(rate, name="rate")
        if init_bias is not None:
            resolved_bias = init_bias
        elif rate is not None and resolved_rate == 0.0 and file_rate != 0.0:
            resolved_bias = 0.0
        else:
            default_bias = 0.0 if resolved_rate == 0.0 else DEFAULT_INIT_BIAS
            resolved_bias = data.get("init_bias", default_bias)
        resolved_bound = data.get("logit_bound", DEFAULT_LOGIT_BOUND) if logit_bound is None else logit_bound
        return cls(
            max_order=resolved_order,
            max_weight=resolved_weight,
            gates=raw_gates,
            rate=resolved_rate,
            init_bias=resolved_bias,
            logit_bound=resolved_bound,
        )

    def save(self, path: str | Path) -> None:
        dest = Path(path)
        if dest.parent and str(dest.parent) != ".":
            dest.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "max_order": self.max_order,
            "max_weight": self.max_weight,
            "gates": self.gates,
            "rate": self.rate,
            "init_bias": self.init_bias,
            "logit_bound": self.logit_bound,
        }
        with open(dest, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, sort_keys=True)


def cache_features(
    order: torch.Tensor,
    total: torch.Tensor,
    top_count: torch.Tensor,
    max_order: int,
) -> torch.Tensor:
    """Normalized 4-feature summary [matched, log1p(order)/log1p(max_order), log1p(total)/4, purity]."""
    _validate_max_order(max_order)
    valid = (order > 0) & (total > 0)
    matched = valid.to(torch.float32)
    zeros = torch.zeros(order.shape, dtype=torch.float64, device=order.device)
    order_f = torch.where(valid, order.to(torch.float64), zeros)
    total_f = torch.where(valid, total.to(torch.float64), zeros)
    top_f = torch.where(valid, top_count.to(torch.float64), zeros)
    order_feat = (torch.log1p(order_f) / math.log1p(max_order)).to(torch.float32)
    total_feat = (torch.log1p(total_f) / 4.0).to(torch.float32)
    purity = torch.where(valid, top_f / total_f.clamp(min=1.0), zeros).to(torch.float32)
    return torch.stack([matched, order_feat, total_feat, purity], dim=-1)


@dataclass(frozen=True)
class MatchState:
    """Snapshot of the longest suffix match at a single position."""

    order: int
    total: int
    top_count: int
    types: int
    counts: dict[int, int]

    def top_k(self, k: int) -> tuple[list[int], list[float]]:
        """Deterministic top-k continuations sorted by count descending, then token ID ascending."""
        if k <= 0:
            return [], []
        if self.total <= 0 or not self.counts:
            return [0] * k, [0.0] * k
        ranked = sorted(self.counts.items(), key=lambda item: (-item[1], item[0]))[:k]
        toks = [tok for tok, _ in ranked]
        probs = [float(cnt / self.total) for _, cnt in ranked]
        pad = k - len(toks)
        if pad > 0:
            toks.extend([0] * pad)
            probs.extend([0.0] * pad)
        return toks, probs

    def features(self, max_order: int) -> torch.Tensor:
        """4-element float32 feature vector matching cache_features()."""
        _validate_max_order(max_order)
        if self.order <= 0 or self.total <= 0:
            return torch.zeros(CACHE_FEATURES, dtype=torch.float32)
        return torch.tensor(
            [
                1.0,
                math.log1p(self.order) / math.log1p(max_order),
                math.log1p(self.total) / 4.0,
                self.top_count / self.total,
            ],
            dtype=torch.float32,
        )


class IncrementalSuffixCache:
    """Streaming per-document causal suffix table with exact semantics matching native/context_cache.c."""

    def __init__(self, max_order: int = DEFAULT_MAX_ORDER, bos: int = 0) -> None:
        self.max_order = _validate_max_order(max_order)
        self.bos = int(bos)
        self._history: list[int] = []
        self._tables: list[dict[tuple[int, ...], list[object]]] = []
        self.reset()

    def reset(self) -> None:
        self._history = []
        self._tables = [{} for _ in range(self.max_order + 1)]

    def advance(self, token: int, learn: bool = True) -> MatchState:
        """Consume `token` causally and return an immutable snapshot of the longest matching suffix ending at it.

        When `learn` is False, transitions into `token` are not inserted into the suffix tables, while `token` still
        extends the active query suffix (used by post-hoc generation so only prompt transitions are learned).
        """
        tok = int(token)
        if tok == self.bos:
            self.reset()
            self._history.append(tok)
            return MatchState(0, 0, 0, 0, {})

        hist = self._history
        hist_len = len(hist)
        if learn:
            ins_max = self.max_order if self.max_order < hist_len else hist_len
            for k in range(1, ins_max + 1):
                ctx = tuple(hist[hist_len - k :])
                table = self._tables[k]
                entry = table.get(ctx)
                if entry is None:
                    table[ctx] = [{tok: 1}, 1, 1]
                else:
                    counts = entry[0]
                    assert isinstance(counts, dict)
                    c = counts.get(tok, 0) + 1
                    counts[tok] = c
                    entry[1] = int(entry[1]) + 1
                    if c > int(entry[2]):
                        entry[2] = c

        hist.append(tok)
        hist_len += 1
        qry_max = self.max_order if self.max_order < hist_len else hist_len
        best_order = 0
        best_entry: list[object] | None = None
        for k in range(1, qry_max + 1):
            ctx = tuple(hist[hist_len - k :])
            entry = self._tables[k].get(ctx)
            if entry is None:
                break
            best_order = k
            best_entry = entry

        if hist_len > self.max_order:
            self._history = hist[-self.max_order :]

        if best_entry is None:
            return MatchState(0, 0, 0, 0, {})
        counts = best_entry[0]
        assert isinstance(counts, dict)
        return MatchState(
            order=best_order,
            total=int(best_entry[1]),
            top_count=int(best_entry[2]),
            types=len(counts),
            counts=dict(counts),
        )


def _effective_ic_weight(lam_prior: float, bias: float, max_weight: float) -> float:
    """Apply log-odds bias and max_weight cap matching native context_cache_online_lambda_v1."""
    cap = max_weight if max_weight < 1.0 - 1e-7 else (1.0 - 1e-7)
    w0 = float(lam_prior)
    if not (w0 > 0.0) or not (cap > 0.0):
        return 0.0
    if bias == 0.0:
        w = w0
    else:
        l0 = 1e-12 if w0 < 1e-12 else ((1.0 - 1e-12) if w0 > 1.0 - 1e-12 else w0)
        z = math.log(l0 / (1.0 - l0)) + bias
        if z > 30.0:
            z = 30.0
        elif z < -30.0:
            z = -30.0
        w = 1.0 / (1.0 + math.exp(-z))
    return cap if w > cap else w


def _update_ic_bias(
    bias: float,
    lam_eff: float,
    base_lp: float,
    p_cache: float,
    rate: float,
    logit_bound: float,
) -> float:
    """Single-step online log-odds hedge update matching native context_cache_online_lambda_v1."""
    if not (p_cache > 0.0):
        share = 0.0
    else:
        log_cache = math.log(lam_eff) + math.log(p_cache)
        if not math.isfinite(base_lp):
            share = 1.0 if base_lp < 0.0 else 0.0
        else:
            log_base = math.log1p(-lam_eff) + base_lp
            diff = log_base - log_cache
            if diff > 50.0:
                share = 0.0
            elif diff < -50.0:
                share = 1.0
            else:
                share = 1.0 / (1.0 + math.exp(diff))
    updated = bias + rate * (share - lam_eff)
    if updated > logit_bound:
        return logit_bound
    if updated < -logit_bound:
        return -logit_bound
    return updated


class IncrementalInContextState:
    """Streaming single-row suffix cache and causal online log-odds hedge state for `write.Reader`."""

    def __init__(self, gate_table: GateTable, bos: int) -> None:
        self.gate_table = gate_table
        self.bos = int(bos)
        self.cache = IncrementalSuffixCache(gate_table.max_order, self.bos)
        self._learn = False
        self.bias = float(gate_table.init_bias)

    def reset(self) -> None:
        self.cache.reset()
        self._learn = False
        self.bias = float(self.gate_table.init_bias)

    def _effective_weight(self, state: MatchState) -> float:
        w0 = self.gate_table.weight(state.order, state.total, state.top_count)
        return _effective_ic_weight(w0, self.bias, self.gate_table.max_weight)

    def _update_online(self, lam_eff: float, state: MatchState, following: int, base_lp: float) -> None:
        rate = self.gate_table.rate
        if not (rate > 0.0) or following < 0 or not (lam_eff > 0.0) or state.total <= 0:
            return
        cnt = state.counts.get(following, 0)
        p_cache = float(cnt) / float(state.total) if cnt > 0 else 0.0
        self.bias = _update_ic_bias(
            self.bias, lam_eff, base_lp, p_cache, rate, self.gate_table.logit_bound
        )

    def advance(self, token: int, following: int = -1) -> MatchState:
        """Advance suffix state without base probabilities (valid when online rate == 0 or following < 0)."""
        tok = int(token)
        if tok == self.bos:
            self.bias = float(self.gate_table.init_bias)
        state = self.cache.advance(tok, learn=self._learn)
        self._learn = following >= 0
        return state

    def step_target(self, token: int, following: int, base_following_lp: float) -> float:
        """Advance one token with target-only base log-prob; update bias and return mixed target log-prob."""
        tok = int(token)
        if tok == self.bos:
            self.bias = float(self.gate_table.init_bias)
        state = self.cache.advance(tok, learn=self._learn)
        self._learn = following >= 0
        lam_eff = self._effective_weight(state)
        mixed_lp = mix_target_logprob(base_following_lp, lam_eff, state.counts, state.total, following)
        self._update_online(lam_eff, state, following, float(base_following_lp))
        return mixed_lp

    def step_mix(
        self,
        token: int,
        following: int,
        base_logp: torch.Tensor,
        need_logits: bool = True,
    ) -> torch.Tensor:
        """Advance one token with full-vocab base log-probs; update bias and optionally mix full vector."""
        tok = int(token)
        if tok == self.bos:
            self.bias = float(self.gate_table.init_bias)
        state = self.cache.advance(tok, learn=self._learn)
        self._learn = following >= 0
        lam_eff = self._effective_weight(state)
        if following >= 0 and self.gate_table.rate > 0.0:
            self._update_online(lam_eff, state, following, float(base_logp[following].item()))
        if not need_logits:
            return base_logp
        return mix_vector_logprobs(base_logp, lam_eff, state.counts, state.total)


def _log_mix_smooth(base_d: torch.Tensor, eff_lam: torch.Tensor, prob_d: torch.Tensor) -> torch.Tensor:
    """Exact log((1 - lam) * exp(base_d) + lam * prob_d) in float64 with exact right-derivative at lam == 0."""
    log_base = base_d + torch.log1p(-eff_lam)
    has_prob = prob_d > 0.0
    ones = torch.ones_like(prob_d)
    zeros = torch.zeros_like(prob_d)
    log_prob = torch.log(torch.where(has_prob, prob_d, ones))
    log_cache_est = torch.where(has_prob & (eff_lam > 0.0), log_prob + torch.log(eff_lam.clamp_min(1e-300)), log_base)
    m = torch.maximum(log_base, log_cache_est).detach()
    p_scaled = ((1.0 - eff_lam) * torch.exp(base_d - m)
                + torch.where(has_prob, eff_lam * torch.exp((log_prob - m).clamp(max=700.0)), zeros))
    return m + torch.log(p_scaled)


def mix_target_nll(
    nll_base: torch.Tensor,
    lam: torch.Tensor,
    target_prob: torch.Tensor,
    valid: torch.Tensor | None = None,
) -> torch.Tensor:
    """Differentiable -log((1 - lam) * exp(-nll_base) + lam * target_prob), zeroing invalid positions."""
    out_dtype = nll_base.dtype
    nll_d = nll_base.to(torch.float64)
    if valid is not None:
        nll_d = torch.where(valid, nll_d, torch.zeros_like(nll_d))
    lam_d = torch.as_tensor(lam, dtype=torch.float64, device=nll_base.device).clamp(min=0.0, max=1.0 - 1e-7)
    prob_d = torch.as_tensor(target_prob, dtype=torch.float64, device=nll_base.device).clamp(min=0.0)
    nll = -_log_mix_smooth(-nll_d, lam_d, prob_d)
    if valid is not None:
        nll = torch.where(valid, nll, torch.zeros_like(nll))
    return nll.to(out_dtype)


def mix_vector_logprobs(
    base_logp: torch.Tensor,
    lam: float,
    counts: dict[int, int],
    total: int,
) -> torch.Tensor:
    """Exact 1D (vocab,) float32 mixing matching native.context_cache_mix_logprobs."""
    src = base_logp.detach().to(dtype=torch.float32)
    if src.ndim != 1:
        raise ValueError(f"base_logp must be 1D (vocab,), got shape {tuple(src.shape)}")
    vocab = src.shape[0]
    w = float(lam)
    if not math.isfinite(w):
        raise ValueError(f"lam must be finite, got {lam!r}")
    for tok, cnt in counts.items():
        if tok < 0 or tok >= vocab:
            raise ValueError(f"token id {tok} out of range [0, {vocab})")
        if cnt < 0:
            raise ValueError(f"count for token {tok} must be non-negative, got {cnt}")
    if total <= 0 or not counts or not (w > 0.0):
        return src.clone()
    if w > 1.0 - 1e-7:
        w = 1.0 - 1e-7
    log_keep = math.log1p(-w)
    log_w = math.log(w)
    inv_total = 1.0 / float(total)
    out = (src.to(torch.float64) + log_keep).to(torch.float32)
    for tok, cnt in counts.items():
        if cnt > 0:
            a = float(src[tok].item()) + log_keep
            b_term = log_w + math.log(float(cnt) * inv_total)
            m = a if a > b_term else b_term
            out[tok] = float(m + math.log1p(math.exp(-abs(a - b_term))))
    return out


def mix_target_logprob(
    base_logp: float,
    lam: float,
    counts: dict[int, int],
    total: int,
    target: int,
) -> float:
    """Exact single-target log-probability matching mix_vector_logprobs(base, lam, counts, total)[target]."""
    if isinstance(base_logp, bool):
        raise ValueError(f"base_logp must be a real float, got {base_logp!r}")
    if isinstance(lam, bool):
        raise ValueError(f"lam must be a real float, got {lam!r}")
    if isinstance(target, bool) or not isinstance(target, int) or target < 0:
        raise ValueError(f"target must be a non-negative int, got {target!r}")
    lp = float(base_logp)
    if math.isnan(lp) or lp == math.inf:
        raise ValueError(f"base_logp must not be NaN or +inf, got {base_logp!r}")
    w = float(lam)
    if not math.isfinite(w):
        raise ValueError(f"lam must be finite, got {lam!r}")
    cnt = counts.get(target, 0)
    if cnt < 0:
        raise ValueError(f"count for token {target} must be non-negative, got {cnt}")
    if total <= 0 or not counts or not (w > 0.0):
        return lp
    if w > 1.0 - 1e-7:
        w = 1.0 - 1e-7
    log_keep = math.log1p(-w)
    a = lp + log_keep
    if cnt == 0:
        return a
    b_term = math.log(w) + math.log(float(cnt) / float(total))
    if a == -math.inf:
        return b_term
    m = a if a > b_term else b_term
    return float(m + math.log1p(math.exp(-abs(a - b_term))))


def mix_logprobs_differentiable(
    idx: torch.Tensor,
    lam: torch.Tensor,
    base_logp: torch.Tensor,
    bos: int,
    max_order: int = DEFAULT_MAX_ORDER,
    learn_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Differentiable PyTorch full-vocab log-probability mixing matching native.context_cache_mix_logprobs."""
    _validate_max_order(max_order)
    idx_t = idx.detach().to(torch.int64)
    if idx_t.ndim != 2:
        raise ValueError(f"idx must be 2D (B, T), got shape {tuple(idx_t.shape)}")
    B, T = idx_t.shape
    if lam.shape != (B, T):
        raise ValueError(f"lam must have shape {(B, T)}, got {tuple(lam.shape)}")
    if base_logp.ndim != 3 or base_logp.shape[:2] != (B, T):
        raise ValueError(f"base_logp must have shape ({B}, {T}, V), got {tuple(base_logp.shape)}")
    vocab = base_logp.shape[2]
    if B > 0 and T > 0 and vocab <= 0:
        raise ValueError(f"vocab must be positive, got {vocab}")
    if idx_t.numel() > 0 and bool(((idx_t < 0) | (idx_t >= vocab)).any()):
        raise ValueError(f"token id out of range [0, {vocab})")

    mask_rows = None
    if learn_mask is not None:
        mask_t = torch.as_tensor(learn_mask)
        if mask_t.shape != (B, T):
            raise ValueError(f"learn_mask must have shape {(B, T)}, got {tuple(mask_t.shape)}")
        mask_rows = mask_t.detach().to(torch.bool).tolist()

    out_dtype = torch.float64 if base_logp.dtype == torch.float64 else torch.float32
    if B == 0 or T == 0:
        return base_logp.to(out_dtype)

    cache_prob = torch.zeros((B, T, vocab), dtype=torch.float64, device=base_logp.device)
    has_match = torch.zeros((B, T), dtype=torch.bool, device=base_logp.device)
    idx_rows = idx_t.tolist()
    for b in range(B):
        cache = IncrementalSuffixCache(max_order=max_order, bos=int(bos))
        row = idx_rows[b]
        m_row = None if mask_rows is None else mask_rows[b]
        for t, tok in enumerate(row):
            state = cache.advance(tok, learn=True if m_row is None else m_row[t])
            if state.order > 0 and state.total > 0:
                has_match[b, t] = True
                inv_total = 1.0 / float(state.total)
                for cont_tok, cnt in state.counts.items():
                    cache_prob[b, t, cont_tok] = float(cnt) * inv_total

    base_d = base_logp.to(torch.float64)
    lam_d = lam.to(device=base_logp.device, dtype=torch.float64).clamp(min=0.0, max=1.0 - 1e-7)
    eff_lam = torch.where(has_match, lam_d, torch.zeros_like(lam_d))[..., None]
    mixed = _log_mix_smooth(base_d, eff_lam, cache_prob)
    return mixed.to(out_dtype)


def mix_logprobs(
    idx: torch.Tensor,
    lam: torch.Tensor,
    base_logp: torch.Tensor,
    bos: int,
    max_order: int = DEFAULT_MAX_ORDER,
    learn_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Mix base log-probabilities with causal suffix continuations, using PyTorch when gradients are active."""
    if torch.is_grad_enabled() and (base_logp.requires_grad or lam.requires_grad):
        return mix_logprobs_differentiable(idx, lam, base_logp, bos, max_order=max_order, learn_mask=learn_mask)
    return _native_mix_logprobs(idx, lam, base_logp, bos, max_order=max_order, learn_mask=learn_mask)


def _learn_mask_from_following(idx: torch.Tensor, following: torch.Tensor | None) -> torch.Tensor | None:
    if following is None:
        return None
    if following.shape != idx.shape:
        raise ValueError(f"following must have shape {tuple(idx.shape)}, got {tuple(following.shape)}")
    mask = torch.zeros(idx.shape, dtype=torch.uint8)
    if idx.shape[1] > 1:
        mask[:, 1:] = (following[:, :-1] >= 0).to(torch.uint8)
    return mask


class InContextCachePredictor(nn.Module):
    """Wraps a base predictor (GPT, Mixture, or OnlineMixture) with causal in-context suffix mixing."""

    def __init__(
        self,
        base: nn.Module,
        bos: int,
        gate_table: GateTable | None = None,
        max_context: int = 2048,
    ) -> None:
        super().__init__()
        if max_context < 1:
            raise ValueError(f"max_context must be >= 1, got {max_context}")
        self.base = base
        self.bos = int(bos)
        self.gate_table = GateTable() if gate_table is None else gate_table
        self.max_context = int(max_context)
        sig = inspect.signature(base.forward)
        self._base_accepts_following = (
            "following" in sig.parameters
            or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        )

    def _effective_following(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None,
        following: torch.Tensor | None,
    ) -> torch.Tensor:
        if following is not None:
            return following
        eff = torch.full_like(idx, -1)
        if idx.shape[1] > 1:
            eff[:, :-1] = idx[:, 1:]
        if targets is not None:
            target_grid = targets.view(idx.shape)
            eff = torch.where(target_grid >= 0, target_grid, eff)
        return eff

    def _resolve_lam(
        self,
        idx: torch.Tensor,
        lam_prior: torch.Tensor,
        eff_following: torch.Tensor | None = None,
        base_following_lp: torch.Tensor | None = None,
        following_prob: torch.Tensor | None = None,
    ) -> torch.Tensor:
        gt = self.gate_table
        if gt.rate == 0.0 and gt.init_bias == 0.0:
            return lam_prior
        return _native_online_lambda(
            idx,
            eff_following,
            base_following_lp,
            lam_prior,
            following_prob,
            self.bos,
            gt.max_weight,
            gt.rate,
            gt.init_bias,
            gt.logit_bound,
        )

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        reduction: str = "mean",
        following: torch.Tensor | None = None,
        **kwargs,
    ):
        learn_mask = _learn_mask_from_following(idx, following)
        base_kwargs = dict(kwargs)
        if following is not None and self._base_accepts_following:
            base_kwargs["following"] = following

        if targets is None:
            base_logp = self.base(idx, **base_kwargs)
            if self.gate_table.rate > 0.0:
                eff_following = self._effective_following(idx, None, following)
                order, total, top, _, follow_prob, _, _ = scan_targets(
                    idx, self.bos, self.gate_table.max_order, y=eff_following, learn_mask=learn_mask
                )
                lam_prior = self.gate_table.weights_tensor(order, total, top)
                safe_follow = eff_following.clamp(min=0)
                base_follow_lp = base_logp.detach().gather(-1, safe_follow.unsqueeze(-1)).squeeze(-1)
                lam = self._resolve_lam(idx, lam_prior, eff_following, base_follow_lp, follow_prob)
            else:
                order, total, top, _, _, _, _ = scan_targets(
                    idx, self.bos, self.gate_table.max_order, learn_mask=learn_mask
                )
                lam_prior = self.gate_table.weights_tensor(order, total, top)
                lam = self._resolve_lam(idx, lam_prior)
            return mix_logprobs(
                idx, lam, base_logp, self.bos, self.gate_table.max_order, learn_mask=learn_mask
            )

        if reduction not in ("none", "sum", "mean"):
            raise ValueError(f"unsupported reduction: {reduction!r}")
        target_grid = targets.view(idx.shape)
        valid = target_grid >= 0
        if idx.numel() == 0:
            losses = torch.empty((0,), dtype=torch.float32)
        elif self.gate_table.rate == 0.0:
            nll = self.base(idx, target_grid, reduction="none", **base_kwargs).view(idx.shape)
            order, total, top, _, target_prob, _, _ = scan_targets(
                idx, self.bos, self.gate_table.max_order, y=target_grid, learn_mask=learn_mask
            )
            lam_prior = self.gate_table.weights_tensor(order, total, top)
            lam = self._resolve_lam(idx, lam_prior)
            losses = mix_target_nll(nll, lam, target_prob, valid=valid).reshape(-1)
        else:
            eff_following = self._effective_following(idx, target_grid, following)
            need_full_fallback = bool(((target_grid >= 0) & (eff_following >= 0) & (target_grid != eff_following)).any())
            if following is not None and self._base_accepts_following and bool((eff_following < 0).any()):
                need_full_fallback = True
            if need_full_fallback:
                base_logp = self.base(idx, **base_kwargs)
                order, total, top, _, follow_prob, _, _ = scan_targets(
                    idx, self.bos, self.gate_table.max_order, y=eff_following, learn_mask=learn_mask
                )
                lam_prior = self.gate_table.weights_tensor(order, total, top)
                safe_follow = eff_following.clamp(min=0)
                base_follow_lp = base_logp.detach().gather(-1, safe_follow.unsqueeze(-1)).squeeze(-1)
                lam = self._resolve_lam(idx, lam_prior, eff_following, base_follow_lp, follow_prob)
                mixed_logp = mix_logprobs(
                    idx, lam, base_logp, self.bos, self.gate_table.max_order, learn_mask=learn_mask
                )
                safe_tgt = target_grid.clamp(min=0)
                gathered = mixed_logp.gather(-1, safe_tgt.unsqueeze(-1)).squeeze(-1)
                losses = torch.where(valid, -gathered, torch.zeros_like(gathered)).reshape(-1)
            else:
                read = torch.where(valid, target_grid, eff_following)
                nll = self.base(idx, read, reduction="none", **base_kwargs).view(idx.shape)
                order, total, top, _, read_prob, _, _ = scan_targets(
                    idx, self.bos, self.gate_table.max_order, y=read, learn_mask=learn_mask
                )
                lam_prior = self.gate_table.weights_tensor(order, total, top)
                lam = self._resolve_lam(idx, lam_prior, eff_following, -nll.detach(), read_prob)
                losses = mix_target_nll(nll, lam, read_prob, valid=valid).reshape(-1)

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


def fit_gates(
    observations: Iterable[tuple[str, float, float]],
    max_weight: float = DEFAULT_MAX_WEIGHT,
    grid: Sequence[float] = DEFAULT_FIT_GRID,
) -> dict[str, float]:
    """Fit per-gate_key mixture weights minimizing NLL over (key, model_prob, cache_prob) observations."""
    max_weight = _validate_max_weight(max_weight)
    candidates = sorted({float(w) for w in grid if math.isfinite(w) and 0.0 <= float(w) <= max_weight and float(w) < 1.0})
    if not candidates:
        candidates = [0.0]

    grouped: dict[str, list[tuple[float, float]]] = {}
    for key, model_prob, cache_prob in observations:
        _, _, _, canonical = _parse_gate_key(str(key))
        grouped.setdefault(canonical, []).append((float(model_prob), float(cache_prob)))

    ws = torch.tensor(candidates, dtype=torch.float64)[:, None]
    fitted: dict[str, float] = {}
    for key in sorted(grouped):
        pairs = grouped[key]
        mp = torch.tensor([p[0] for p in pairs], dtype=torch.float64)[None, :]
        cp = torch.tensor([p[1] for p in pairs], dtype=torch.float64)[None, :]
        mix_p = ((1.0 - ws) * mp + ws * cp).clamp_min(1e-300)
        nlls = -torch.log(mix_p).sum(dim=1)
        best_idx = int(torch.argmin(nlls).item())
        fitted[key] = candidates[best_idx]
    return fitted
