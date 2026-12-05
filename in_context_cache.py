"""Causal in-context higher-order suffix working memory and mixture predictor.

Builds exact per-document suffix continuation tables online (resetting at each BOS token) so a base language model can
mix its predictions with exact in-context repeats without extra RAM or mutating model weights.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Iterable, Sequence

import torch
import torch.nn as nn

from native import context_cache_mix_logprobs, context_cache_scan_targets

DEFAULT_MAX_ORDER = 16
DEFAULT_MAX_WEIGHT = 0.55
DEFAULT_TOP_K = 8
CACHE_FEATURES = 4

ORDER_STRENGTH: tuple[float, ...] = (0.0, 0.03, 0.14, 0.30, 0.48, 0.62, 0.74, 0.84, 0.84, 0.95)
DEFAULT_FIT_GRID: tuple[float, ...] = tuple(i / 100.0 for i in range(100))

_ORDER_BUCKETS = 9
_COUNT_BUCKETS = 4
_PURITY_BUCKETS = 3


def gate_key(order: int, total: int, top_count: int) -> str:
    """Discretize suffix match statistics (order, total, top_count) into a compact lookup key."""
    if order <= 0:
        order_bucket = 0
    elif order <= 5:
        order_bucket = order
    elif order <= 6:
        order_bucket = 5
    elif order <= 9:
        order_bucket = 6
    elif order <= 12:
        order_bucket = 7
    else:
        order_bucket = 8
    count_bucket = 0 if total < 1 else min(int(math.log2(total)), 3)
    purity = 2 if top_count == total else (1 if 2 * top_count > total else 0)
    return f"{order_bucket},{count_bucket},{purity}"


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
    order_i = order.to(torch.long)
    return torch.where(
        order_i <= 0,
        torch.zeros_like(order_i),
        torch.where(
            order_i <= 5,
            order_i,
            torch.where(
                order_i <= 6,
                torch.full_like(order_i, 5),
                torch.where(
                    order_i <= 9,
                    torch.full_like(order_i, 6),
                    torch.where(
                        order_i <= 12,
                        torch.full_like(order_i, 7),
                        torch.full_like(order_i, 8),
                    ),
                ),
            ),
        ),
    )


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
    """Mapping from suffix match statistics to cache mixture weight lambda in [0, max_weight]."""

    max_order: int = DEFAULT_MAX_ORDER
    max_weight: float = DEFAULT_MAX_WEIGHT
    gates: dict[str, float] | None = None
    _lookup: torch.Tensor | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.max_order < 1:
            raise ValueError(f"max_order must be >= 1, got {self.max_order}")
        if not math.isfinite(self.max_weight) or not (0.0 <= self.max_weight < 1.0):
            raise ValueError(f"max_weight must be finite and in [0.0, 1.0), got {self.max_weight}")
        if self.gates is not None:
            normalized: dict[str, float] = {}
            lookup = torch.zeros((_ORDER_BUCKETS, _COUNT_BUCKETS, _PURITY_BUCKETS), dtype=torch.float32)
            for raw_key, raw_val in self.gates.items():
                val = float(raw_val)
                if not math.isfinite(val) or not (0.0 <= val < 1.0):
                    raise ValueError(f"gate weight for {raw_key!r} must be finite and in [0.0, 1.0), got {raw_val!r}")
                key = str(raw_key)
                normalized[key] = val
                parts = key.split(",")
                if len(parts) == 3:
                    try:
                        ob, cb, pb = int(parts[0]), int(parts[1]), int(parts[2])
                    except ValueError:
                        continue
                    if 0 <= ob < _ORDER_BUCKETS and 0 <= cb < _COUNT_BUCKETS and 0 <= pb < _PURITY_BUCKETS:
                        lookup[ob, cb, pb] = float(min(self.max_weight, max(0.0, val)))
            object.__setattr__(self, "gates", normalized)
            object.__setattr__(self, "_lookup", lookup)

    def weight(self, order: int, total: int, top_count: int) -> float:
        """Scalar mixture weight for a single suffix match."""
        if order <= 0 or total <= 0 or self.max_weight <= 0.0:
            return 0.0
        if self.gates is None:
            return default_gate_weight(order, total, top_count, self.max_weight)
        raw = self.gates.get(gate_key(order, total, top_count), 0.0)
        return min(self.max_weight, max(0.0, raw))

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
    ) -> "GateTable":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        resolved_order = data.get("max_order", DEFAULT_MAX_ORDER) if max_order is None else max_order
        resolved_weight = data.get("max_weight", DEFAULT_MAX_WEIGHT) if max_weight is None else max_weight
        raw_gates = data.get("gates", None)
        gates = None if raw_gates is None else {str(k): float(v) for k, v in raw_gates.items()}
        return cls(max_order=int(resolved_order), max_weight=float(resolved_weight), gates=gates)

    def save(self, path: str | Path) -> None:
        dest = Path(path)
        if dest.parent and str(dest.parent) != ".":
            dest.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "max_order": self.max_order,
            "max_weight": self.max_weight,
            "gates": self.gates,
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
    if max_order < 1:
        raise ValueError(f"max_order must be >= 1, got {max_order}")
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
        if max_order < 1:
            raise ValueError(f"max_order must be >= 1, got {max_order}")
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
        if max_order < 1:
            raise ValueError(f"max_order must be >= 1, got {max_order}")
        self.max_order = int(max_order)
        self.bos = int(bos)
        self._history: list[int] = []
        self._tables: list[dict[tuple[int, ...], list[object]]] = []
        self.reset()

    def reset(self) -> None:
        self._history = []
        self._tables = [{} for _ in range(self.max_order + 1)]

    def advance(self, token: int) -> MatchState:
        """Consume `token` causally and return an immutable snapshot of the longest matching suffix ending at it."""
        tok = int(token)
        if tok == self.bos:
            self.reset()
            self._history.append(tok)
            return MatchState(0, 0, 0, 0, {})

        hist = self._history
        hist_len = len(hist)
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


def scan_reference(
    idx: torch.Tensor,
    bos: int,
    max_order: int = DEFAULT_MAX_ORDER,
    y: torch.Tensor | None = None,
    top_k: int = 0,
):
    """Pure-Python reference implementation of native.context_cache_scan_targets."""
    idx_t = idx.detach().to(torch.int64)
    if idx_t.ndim != 2:
        raise ValueError(f"idx must be 2D (B, T), got shape {tuple(idx_t.shape)}")
    B, T = idx_t.shape
    order = torch.zeros((B, T), dtype=torch.int32)
    total = torch.zeros((B, T), dtype=torch.int32)
    top = torch.zeros((B, T), dtype=torch.int32)
    types = torch.zeros((B, T), dtype=torch.int32)
    y_grid = None
    target_prob = None
    if y is not None:
        y_t = y.detach().to(torch.int64)
        if y_t.numel() != B * T:
            raise ValueError(f"y must have {B * T} elements, got shape {tuple(y_t.shape)}")
        y_grid = y_t.reshape(B, T)
        target_prob = torch.zeros((B, T), dtype=torch.float32)
    cand_toks = torch.zeros((B, T, top_k), dtype=torch.int64) if top_k > 0 else None
    cand_probs = torch.zeros((B, T, top_k), dtype=torch.float32) if top_k > 0 else None

    if B == 0 or T == 0 or max_order <= 0:
        return order, total, top, types, target_prob, cand_toks, cand_probs

    idx_rows = idx_t.tolist()
    y_rows = None if y_grid is None else y_grid.tolist()
    for b in range(B):
        cache = IncrementalSuffixCache(max_order=max_order, bos=int(bos))
        row = idx_rows[b]
        y_row = None if y_rows is None else y_rows[b]
        for t, tok in enumerate(row):
            state = cache.advance(tok)
            if state.order > 0:
                order[b, t] = state.order
                total[b, t] = state.total
                top[b, t] = state.top_count
                types[b, t] = state.types
                if target_prob is not None and y_row is not None:
                    yt = y_row[t]
                    if yt >= 0:
                        cnt = state.counts.get(yt, 0)
                        if cnt > 0:
                            target_prob[b, t] = float(cnt / state.total)
                if cand_toks is not None and cand_probs is not None:
                    toks, probs = state.top_k(top_k)
                    cand_toks[b, t] = torch.tensor(toks, dtype=torch.int64)
                    cand_probs[b, t] = torch.tensor(probs, dtype=torch.float32)
    return order, total, top, types, target_prob, cand_toks, cand_probs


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

    log_base = torch.log1p(-lam_d) - nll_d
    cache_mass = lam_d * prob_d
    has_cache = cache_mass > 0.0
    safe_mass = torch.where(has_cache, cache_mass, torch.ones_like(cache_mass))
    log_cache = torch.log(safe_mass)
    mixed_logp = torch.where(has_cache, torch.logaddexp(log_base, log_cache), log_base)
    nll = -mixed_logp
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
    w = float(lam)
    if total <= 0 or not counts or not (w > 0.0):
        return src.clone()
    if w > 1.0 - 1e-7:
        w = 1.0 - 1e-7
    log_keep = math.log1p(-w)
    log_w = math.log(w)
    inv_total = 1.0 / float(total)
    vocab = src.shape[0]
    out = (src.to(torch.float64) + log_keep).to(torch.float32)
    for tok, cnt in counts.items():
        if 0 <= tok < vocab and cnt > 0:
            a = float(src[tok].item()) + log_keep
            b_term = log_w + math.log(float(cnt) * inv_total)
            m = a if a > b_term else b_term
            out[tok] = float(m + math.log1p(math.exp(-abs(a - b_term))))
    return out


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

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None, reduction: str = "mean", **kwargs):
        if targets is None:
            base_logp = self.base(idx, **kwargs)
            order, total, top, _, _, _, _ = context_cache_scan_targets(idx, self.bos, self.gate_table.max_order)
            lam = self.gate_table.weights_tensor(order, total, top)
            return context_cache_mix_logprobs(idx, lam, base_logp, self.bos, self.gate_table.max_order)

        if reduction not in ("none", "sum", "mean"):
            raise ValueError(f"unsupported reduction: {reduction!r}")
        target_grid = targets.view(idx.shape)
        nll = self.base(idx, target_grid, reduction="none", **kwargs).view(idx.shape)
        order, total, top, _, target_prob, _, _ = context_cache_scan_targets(
            idx, self.bos, self.gate_table.max_order, y=target_grid
        )
        lam = self.gate_table.weights_tensor(order, total, top)
        valid = target_grid != -1
        losses = mix_target_nll(nll, lam, target_prob, valid=valid).reshape(-1)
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
    if not math.isfinite(max_weight) or not (0.0 <= max_weight < 1.0):
        raise ValueError(f"max_weight must be finite and in [0.0, 1.0), got {max_weight}")
    candidates = sorted({float(w) for w in grid if math.isfinite(w) and 0.0 <= float(w) <= max_weight and float(w) < 1.0})
    if not candidates:
        candidates = [0.0]

    grouped: dict[str, list[tuple[float, float]]] = {}
    for key, model_prob, cache_prob in observations:
        grouped.setdefault(str(key), []).append((float(model_prob), float(cache_prob)))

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
