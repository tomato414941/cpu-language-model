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
from typing import Sequence

import torch
import torch.nn as nn

MAX_ORDER = 64
DEFAULT_MAX_ORDER = 16
DEFAULT_MAX_WEIGHT = 0.55
DEFAULT_POSTHOC_MAX_WEIGHT = 0.45
DEFAULT_ONLINE_RATE = 2.0
DEFAULT_INIT_BIAS = -1.0
DEFAULT_LOGIT_BOUND = 4.0
DEFAULT_CAL_ALPHA = 0.65
DEFAULT_CAL_POWER = 0.25

ORDER_STRENGTH: tuple[float, ...] = (0.0, 0.03, 0.14, 0.30, 0.48, 0.62, 0.74, 0.84, 0.84, 0.95)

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


def _validate_cal_power(power: float, name: str = "cal_power") -> float:
    if isinstance(power, bool) or not isinstance(power, (int, float)):
        raise ValueError(f"{name} must be a finite float >= 0.0, got {power!r}")
    val = float(power)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be finite and >= 0.0, got {power!r}")
    return val


def _validate_cal_alpha(alpha: float, name: str = "cal_alpha") -> float:
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
        raise ValueError(f"{name} must be a finite float > 0.0, got {alpha!r}")
    val = float(alpha)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and > 0.0, got {alpha!r}")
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
    cal_power: float = 0.0
    cal_alpha: float = DEFAULT_CAL_ALPHA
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
        cal_power = _validate_cal_power(self.cal_power)
        cal_alpha = _validate_cal_alpha(self.cal_alpha)
        object.__setattr__(self, "max_order", max_order)
        object.__setattr__(self, "max_weight", max_weight)
        object.__setattr__(self, "rate", rate)
        object.__setattr__(self, "logit_bound", logit_bound)
        object.__setattr__(self, "init_bias", init_bias)
        object.__setattr__(self, "cal_power", cal_power)
        object.__setattr__(self, "cal_alpha", cal_alpha)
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
        if self.cal_power > 0.0:
            payload["cal_power"] = self.cal_power
            payload["cal_alpha"] = self.cal_alpha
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
        self._cal_cum: torch.Tensor | None = None
        self._cal_obs: torch.Tensor | None = None
        self._cal_frozen_log_g: torch.Tensor | None = None

    def reset(self) -> None:
        self.cache.reset()
        self._learn = False
        self.bias = float(self.gate_table.init_bias)
        self._cal_cum = None
        self._cal_obs = None
        self._cal_frozen_log_g = None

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

    def _calibrate_step(self, tok: int, following: int, base_logp: torch.Tensor, need_cal_lp: bool) -> tuple[torch.Tensor, torch.Tensor]:
        own_d = base_logp.detach().to(dtype=torch.float64)
        vocab = own_d.shape[0]
        if self._cal_cum is None or self._cal_cum.shape[0] != vocab:
            self._cal_cum = torch.zeros(vocab, dtype=torch.float64, device=own_d.device)
            self._cal_obs = torch.zeros(vocab, dtype=torch.float64, device=own_d.device)
            self._cal_frozen_log_g = None
        elif tok == self.bos:
            self._cal_cum.zero_()
            assert self._cal_obs is not None
            self._cal_obs.zero_()
            self._cal_frozen_log_g = None
        if not need_cal_lp:
            return base_logp, own_d
        assert self._cal_obs is not None
        if following < 0 and self._cal_frozen_log_g is not None:
            log_g = self._cal_frozen_log_g
        else:
            alpha = self.gate_table.cal_alpha
            log_g = self.gate_table.cal_power * (
                torch.log(self._cal_obs + alpha) - torch.log(self._cal_cum + alpha)
            )
            if following < 0:
                self._cal_frozen_log_g = log_g
        raw = own_d + log_g
        cal_lp = (raw - torch.logsumexp(raw, dim=-1)).to(torch.float32)
        return cal_lp, own_d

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
        cal_active = self.gate_table.cal_power > 0.0
        own_d: torch.Tensor | None = None
        if cal_active:
            need_cal_lp = need_logits or (following >= 0 and self.gate_table.rate > 0.0)
            work_logp, own_d = self._calibrate_step(tok, following, base_logp, need_cal_lp)
        else:
            work_logp = base_logp
        state = self.cache.advance(tok, learn=self._learn)
        self._learn = following >= 0
        lam_eff = self._effective_weight(state)
        if following >= 0 and self.gate_table.rate > 0.0:
            self._update_online(lam_eff, state, following, float(work_logp[following].item()))
        out = work_logp if not need_logits else mix_vector_logprobs(work_logp, lam_eff, state.counts, state.total)
        if cal_active and following >= 0:
            assert self._cal_cum is not None and self._cal_obs is not None and own_d is not None
            self._cal_cum.add_(own_d.exp())
            self._cal_obs[following] += 1.0
            self._cal_frozen_log_g = None
        return out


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


def calibrate_segment_logprobs(
    seg_lp: torch.Tensor,
    seg_following: torch.Tensor,
    alpha: float = DEFAULT_CAL_ALPHA,
    power: float = DEFAULT_CAL_POWER,
) -> torch.Tensor:
    """Strictly causal log-space residual calibration on one BOS-delimited segment.

    Adjusts each position's base distribution `p_0 = exp(seg_lp)` by `((alpha + obs) / (alpha + cum)) ** power`
    and renormalizes, where `obs` and `cum` are strictly exclusive prefix counts/expected counts over prior
    positions with `seg_following >= 0`.
    """
    _validate_cal_alpha(alpha)
    _validate_cal_power(power)
    if seg_lp.ndim != 2:
        raise ValueError(f"seg_lp must be 2D (length, vocab), got shape {tuple(seg_lp.shape)}")
    M, V = seg_lp.shape
    if seg_following.shape != (M,):
        raise ValueError(f"seg_following must have shape ({M},), got {tuple(seg_following.shape)}")
    src = seg_lp.detach().to(torch.float32)
    if M == 0 or power == 0.0:
        return src.clone()

    p0 = src.exp()
    update_mask = seg_following >= 0
    cum = torch.zeros((M, V), dtype=torch.float32, device=src.device)
    obs = torch.zeros((M, V), dtype=torch.float32, device=src.device)
    if M > 1:
        upd_prev = update_mask[:-1]
        if bool(upd_prev.any()):
            masked_p0 = torch.where(upd_prev.unsqueeze(-1), p0[:-1], torch.zeros_like(p0[:-1]))
            torch.cumsum(masked_p0, dim=0, out=cum[1:])
            valid_pos = torch.nonzero(upd_prev, as_tuple=False).squeeze(-1)
            valid_toks = seg_following[:-1][valid_pos]
            obs[1:].index_put_(
                (valid_pos, valid_toks),
                torch.ones(valid_pos.shape, dtype=torch.float32, device=src.device),
                accumulate=True,
            )
            obs.cumsum_(dim=0)

    log_g_pow = power * (torch.log(obs + alpha) - torch.log(cum + alpha))
    raw = (src + log_g_pow).to(torch.float64)
    return (raw - torch.logsumexp(raw, dim=-1, keepdim=True)).to(torch.float32)


def calibrate_logprobs(
    idx: torch.Tensor,
    base_logp: torch.Tensor,
    eff_following: torch.Tensor,
    bos: int,
    alpha: float = DEFAULT_CAL_ALPHA,
    power: float = DEFAULT_CAL_POWER,
) -> torch.Tensor:
    """Apply `calibrate_segment_logprobs` independently to every BOS-delimited document segment in `(B, L)`."""
    B, L = idx.shape
    out = torch.empty_like(base_logp, dtype=torch.float32)
    for b in range(B):
        row_x = idx[b]
        row_f = eff_following[b]
        bos_positions = [0] + [t for t in range(1, L) if int(row_x[t].item()) == bos] + [L]
        for s0, s1 in zip(bos_positions[:-1], bos_positions[1:]):
            out[b, s0:s1] = calibrate_segment_logprobs(
                base_logp[b, s0:s1], row_f[s0:s1], alpha=alpha, power=power
            )
    return out


def mix_logprobs(
    idx: torch.Tensor,
    lam: torch.Tensor,
    base_logp: torch.Tensor,
    bos: int,
    max_order: int = DEFAULT_MAX_ORDER,
    learn_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Mix base log-probabilities with causal suffix continuations via the native kernel."""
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

        if self.gate_table.cal_power > 0.0:
            if targets is not None and reduction not in ("none", "sum", "mean"):
                raise ValueError(f"unsupported reduction: {reduction!r}")
            if targets is not None and idx.numel() == 0:
                losses = torch.empty((0,), dtype=torch.float32)
                if reduction == "none":
                    return losses
                if reduction == "sum":
                    return losses.sum()
                return losses.sum() / torch.tensor(0, dtype=torch.long)
            base_logp = self.base(idx, **base_kwargs).float()
            target_grid = targets.view(idx.shape) if targets is not None else None
            eff_following = self._effective_following(idx, target_grid, following)
            cal_logp = calibrate_logprobs(
                idx,
                base_logp,
                eff_following,
                self.bos,
                alpha=self.gate_table.cal_alpha,
                power=self.gate_table.cal_power,
            )
            if self.gate_table.max_weight > 0.0:
                if self.gate_table.rate > 0.0:
                    order, total, top, _, follow_prob, _, _ = scan_targets(
                        idx, self.bos, self.gate_table.max_order, y=eff_following, learn_mask=learn_mask
                    )
                    lam_prior = self.gate_table.weights_tensor(order, total, top)
                    safe_follow = eff_following.clamp(min=0)
                    cal_follow_lp = cal_logp.detach().gather(-1, safe_follow.unsqueeze(-1)).squeeze(-1)
                    lam = self._resolve_lam(idx, lam_prior, eff_following, cal_follow_lp, follow_prob)
                else:
                    order, total, top, _, _, _, _ = scan_targets(
                        idx, self.bos, self.gate_table.max_order, learn_mask=learn_mask
                    )
                    lam_prior = self.gate_table.weights_tensor(order, total, top)
                    lam = self._resolve_lam(idx, lam_prior)
                mixed_logp = mix_logprobs(
                    idx, lam, cal_logp, self.bos, self.gate_table.max_order, learn_mask=learn_mask
                )
            else:
                mixed_logp = cal_logp
            if targets is None:
                return mixed_logp
            assert target_grid is not None
            valid = target_grid >= 0
            safe_tgt = target_grid.clamp(min=0)
            gathered = mixed_logp.gather(-1, safe_tgt.unsqueeze(-1)).squeeze(-1)
            losses = torch.where(valid, -gathered, torch.zeros_like(gathered)).reshape(-1)
            if reduction == "none":
                return losses
            if reduction == "sum":
                return losses.sum()
            return losses.sum() / valid.sum()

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
