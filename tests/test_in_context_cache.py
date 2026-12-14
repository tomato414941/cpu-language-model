import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import subprocess
import sys
import types

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import learn
import native
import score
import write as write_mod
from corpus_index import CorpusIndex
from count_table import CountTable, build_from_tokens
from gpt import GPT, GPTConfig
from in_context_cache import (
    DEFAULT_INIT_BIAS,
    DEFAULT_MAX_ORDER,
    DEFAULT_MAX_WEIGHT,
    DEFAULT_ONLINE_RATE,
    DEFAULT_POSTHOC_MAX_WEIGHT,
    MAX_ORDER,
    GateTable,
    InContextCachePredictor,
    IncrementalInContextState,
    IncrementalSuffixCache,
    cache_features,
    default_gate_weight,
    fit_gates,
    gate_key,
    mix_logprobs_differentiable,
    mix_target_logprob,
    mix_target_nll,
    mix_vector_logprobs,
)
from learn import build, save_scored, spread
from native import context_cache_mix_logprobs, context_cache_online_lambda, context_cache_scan_targets
from parts import Gate, Mixture, OnlineMixture
from write import Reader, write

BOS = 0


def scan_reference(
    idx: torch.Tensor,
    bos: int,
    max_order: int = DEFAULT_MAX_ORDER,
    y: torch.Tensor | None = None,
    top_k: int = 0,
    learn_mask: torch.Tensor | None = None,
):
    """Pure-Python reference implementation of native.context_cache_scan_targets."""
    idx_t = idx.detach().to(torch.int64)
    if idx_t.ndim != 2:
        raise ValueError(f"idx must be 2D (B, T), got shape {tuple(idx_t.shape)}")
    B, T = idx_t.shape
    order = torch.zeros((B, T), dtype=torch.int32)
    total = torch.zeros((B, T), dtype=torch.int32)
    top = torch.zeros((B, T), dtype=torch.int32)
    types_t = torch.zeros((B, T), dtype=torch.int32)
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
    mask_rows = None if learn_mask is None else torch.as_tensor(learn_mask).to(torch.bool).tolist()

    if B == 0 or T == 0:
        return order, total, top, types_t, target_prob, cand_toks, cand_probs

    idx_rows = idx_t.tolist()
    y_rows = None if y_grid is None else y_grid.tolist()
    for b in range(B):
        cache = IncrementalSuffixCache(max_order=max_order, bos=int(bos))
        row = idx_rows[b]
        y_row = None if y_rows is None else y_rows[b]
        m_row = None if mask_rows is None else mask_rows[b]
        for t, tok in enumerate(row):
            state = cache.advance(tok, learn=True if m_row is None else m_row[t])
            if state.order > 0:
                order[b, t] = state.order
                total[b, t] = state.total
                top[b, t] = state.top_count
                types_t[b, t] = state.types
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
    return order, total, top, types_t, target_prob, cand_toks, cand_probs


class CausalToyLM(nn.Module):
    """Deterministic causal base predictor whose log-probs at t depend only on idx[:, :t + 1]."""

    def __init__(self, vocab: int, bos: int = BOS):
        super().__init__()
        self.vocab = vocab
        self.bos = bos
        self.last_kwargs: dict = {}

    def forward(self, idx, targets=None, reduction="mean", **kwargs):
        self.last_kwargs = dict(kwargs)
        B, T = idx.shape
        logits = torch.zeros((B, T, self.vocab), dtype=torch.float32)
        v_idx = torch.arange(self.vocab, dtype=torch.float32)
        for b in range(B):
            acc = 17
            for t in range(T):
                tok = int(idx[b, t].item())
                acc = (acc * 31 + tok + 7) % 997
                logits[b, t] = torch.sin(v_idx * 0.13 + acc * 0.07) * 1.5
        logp = F.log_softmax(logits, dim=-1)
        if targets is None:
            return logp
        target_grid = targets.view(B, T)
        valid = target_grid != -1
        safe_y = target_grid.clamp(min=0)
        nll = -logp.gather(-1, safe_y[..., None])[..., 0]
        nll = torch.where(valid, nll, torch.zeros_like(nll)).reshape(-1)
        if reduction == "none":
            return nll
        if reduction == "sum":
            return nll.sum()
        return nll.sum() / valid.sum()


def _small_gpt(vocab: int = 64) -> GPT:
    torch.manual_seed(0)
    cfg = GPTConfig(
        sequence_len=64,
        vocab_size=vocab,
        n_layer=2,
        n_embd=32,
        short_window=16,
        train_length=32,
        head_group=16,
    )
    gpt = GPT(cfg)
    gpt.init_weights()
    with torch.no_grad():
        for block in gpt.transformer.h:
            block.attn.c_proj.weight.normal_(0, 0.1)
            block.mlp.c_proj.weight.normal_(0, 0.1)
    gpt.eval()
    return gpt


def _assert_scan_equal(native_out, ref_out):
    for n_val, r_val in zip(native_out, ref_out):
        if r_val is None:
            assert n_val is None
        else:
            assert n_val is not None
            assert n_val.dtype == r_val.dtype
            assert n_val.shape == r_val.shape
            assert torch.equal(n_val, r_val)


@pytest.mark.parametrize("B", [1, 2, 4])
@pytest.mark.parametrize("T", [1, 2, 7, 64, 256])
def test_native_scan_matches_reference_across_shapes(B, T):
    gen = torch.Generator().manual_seed(B * 1000 + T)
    idx = torch.randint(0, 6, (B, T), generator=gen, dtype=torch.int64)
    y = torch.randint(0, 6, (B, T), generator=gen, dtype=torch.int64)
    if T >= 3:
        y[:, -1] = -1
    for max_order in (1, 4, 16):
        native_out = context_cache_scan_targets(idx, BOS, max_order=max_order, y=y, top_k=5)
        ref_out = scan_reference(idx, BOS, max_order=max_order, y=y, top_k=5)
        _assert_scan_equal(native_out, ref_out)


def test_native_scan_and_mix_learn_mask_matches_reference():
    gen = torch.Generator().manual_seed(99)
    vocab = 12
    idx = torch.randint(0, 6, (2, 40), generator=gen, dtype=torch.int64)
    y = torch.randint(0, 6, (2, 40), generator=gen, dtype=torch.int64)
    # Row 0 learns only prefix [:15]; row 1 has non-contiguous learn mask.
    mask = torch.zeros_like(idx, dtype=torch.bool)
    mask[0, :15] = True
    mask[1, ::2] = True

    native_out = context_cache_scan_targets(idx, BOS, max_order=8, y=y, top_k=4, learn_mask=mask)
    ref_out = scan_reference(idx, BOS, max_order=8, y=y, top_k=4, learn_mask=mask)
    _assert_scan_equal(native_out, ref_out)

    base_logp = F.log_softmax(torch.randn(2, 40, vocab, generator=gen), dim=-1)
    lam = torch.rand(2, 40, generator=gen) * 0.5
    c_mixed = context_cache_mix_logprobs(idx, lam, base_logp, BOS, max_order=8, learn_mask=mask)
    pt_mixed = mix_logprobs_differentiable(idx, lam, base_logp, BOS, max_order=8, learn_mask=mask)
    assert torch.allclose(c_mixed, pt_mixed, atol=1e-6)
    lse = torch.logsumexp(c_mixed.double(), dim=-1)
    assert torch.allclose(lse, torch.zeros_like(lse), atol=1e-5)


def test_native_scan_matches_reference_large_vocab_and_high_token_ids():
    gen = torch.Generator().manual_seed(42)
    vocab = 16384
    base = torch.randint(1, vocab, (2, 48), generator=gen, dtype=torch.int64)
    idx = torch.cat([base, base[:, 5:35], base[:, :20]], dim=1)
    idx[0, 0] = BOS
    idx[1, 30] = BOS
    y = torch.roll(idx, shifts=-1, dims=1)
    y[:, -1] = -1
    _assert_scan_equal(
        context_cache_scan_targets(idx, BOS, max_order=16, y=y, top_k=8),
        scan_reference(idx, BOS, max_order=16, y=y, top_k=8),
    )

    offset = 10**11
    high = torch.tensor(
        [[BOS, offset + 1, offset + 2, offset + 3, offset + 1, offset + 2, offset + 9, offset + 1, offset + 2]],
        dtype=torch.int64,
    )
    high_y = torch.tensor(
        [[offset + 1, offset + 2, offset + 3, offset + 1, offset + 2, offset + 9, offset + 1, offset + 2, offset + 3]],
        dtype=torch.int64,
    )
    native_out = context_cache_scan_targets(high, BOS, max_order=8, y=high_y, top_k=4)
    ref_out = scan_reference(high, BOS, max_order=8, y=high_y, top_k=4)
    _assert_scan_equal(native_out, ref_out)
    assert native_out[5][0, -1].tolist() == [offset + 3, offset + 9, 0, 0]
    assert native_out[6][0, -1].tolist() == [0.5, 0.5, 0.0, 0.0]


def test_native_scan_special_sequences_and_deterministic_top_k():
    sequences = [
        [BOS, BOS, BOS, 5, 6, BOS, BOS, 5, 6, 5, 6],
        [5, 6, 7, 5, 6, 8, 5, 6, 7, 5, 6],
        [BOS] * 200,
        [5] * 200,
    ]
    for seq in sequences:
        idx = torch.tensor([seq], dtype=torch.int64)
        y = torch.roll(idx, shifts=-1, dims=1)
        _assert_scan_equal(
            context_cache_scan_targets(idx, BOS, max_order=16, y=y, top_k=4),
            scan_reference(idx, BOS, max_order=16, y=y, top_k=4),
        )

    ones = torch.full((1, 200), 5, dtype=torch.int64)
    order, total, top, types_t, tp, ct, cp = context_cache_scan_targets(ones, BOS, max_order=16, y=ones, top_k=2)
    assert order[0, 0].item() == 0 and total[0, 0].item() == 0
    for t in range(1, 200):
        expected_order = min(16, t)
        expected_total = 1 if t < 16 else (t - 16 + 1)
        assert order[0, t].item() == expected_order
        assert total[0, t].item() == expected_total
        assert top[0, t].item() == expected_total
        assert types_t[0, t].item() == 1
        assert tp[0, t].item() == 1.0
        assert ct[0, t].tolist() == [5, 0]
        assert cp[0, t].tolist() == [1.0, 0.0]

    all_bos = torch.full((2, 200), BOS, dtype=torch.int64)
    order, total, top, types_t, tp, ct, cp = context_cache_scan_targets(all_bos, BOS, max_order=16, y=all_bos, top_k=3)
    assert (order == 0).all() and (total == 0).all() and (top == 0).all() and (types_t == 0).all()
    assert (tp == 0.0).all() and (ct == 0).all() and (cp == 0.0).all()

    seq_zero = torch.tensor([[999, 7, 3, 7, 0, 7, 0, 7, 3, 7, 2, 7]], dtype=torch.int64)
    order, total, top, types_t, _, ct, cp = context_cache_scan_targets(seq_zero, bos=999, max_order=4, y=None, top_k=4)
    assert order[0, -1].item() == 1
    assert total[0, -1].item() == 5
    assert top[0, -1].item() == 2
    assert types_t[0, -1].item() == 3
    assert ct[0, -1].tolist() == [0, 3, 2, 0]
    assert torch.allclose(cp[0, -1], torch.tensor([0.4, 0.4, 0.2, 0.0]), atol=1e-7)

    o, tot, tp_cnt, ty, tp, ct, cp = context_cache_scan_targets(seq_zero, bos=999, max_order=4, y=None, top_k=0)
    assert tp is None and ct is None and cp is None
    assert torch.equal(o, order) and torch.equal(tot, total)
    empty = torch.empty((0, 5), dtype=torch.int64)
    _assert_scan_equal(
        context_cache_scan_targets(empty, BOS, max_order=4, y=empty, top_k=2),
        scan_reference(empty, BOS, max_order=4, y=empty, top_k=2),
    )


def test_max_order_bounds_overflow_and_error_codes(monkeypatch):
    idx = torch.tensor([[BOS, 1, 2, 1, 2]], dtype=torch.int64)
    lam = torch.full((1, 5), 0.25, dtype=torch.float32)
    base_logp = F.log_softmax(torch.zeros((1, 5, 8)), dim=-1)

    for bad_order in (0, -1, MAX_ORDER + 1, True):
        with pytest.raises(ValueError):
            GateTable(max_order=bad_order)
        with pytest.raises(ValueError):
            IncrementalSuffixCache(max_order=bad_order)
        with pytest.raises(ValueError):
            context_cache_scan_targets(idx, BOS, max_order=bad_order)
        with pytest.raises(ValueError):
            context_cache_mix_logprobs(idx, lam, base_logp, BOS, max_order=bad_order)
        with pytest.raises(ValueError):
            mix_logprobs_differentiable(idx, lam, base_logp, BOS, max_order=bad_order)
        with pytest.raises(ValueError):
            GPT(GPTConfig(vocab_size=64, n_layer=2, n_embd=32, head_group=16, in_context_cache=True,
                          in_context_order=bad_order))

    # Upper boundary max_order=64 works cleanly.
    o64, *_ = context_cache_scan_targets(idx, BOS, max_order=MAX_ORDER)
    assert o64.shape == idx.shape

    # Int-bound and table-size overflow raise OverflowError instead of silently disabling the cache.
    with pytest.raises(OverflowError):
        native._validate_context_cache_args(1, 40_000_000, BOS, max_order=64)
    with pytest.raises(OverflowError):
        native._validate_context_cache_args(1, (1 << 31), BOS, max_order=1)
    with pytest.raises(OverflowError):
        native._validate_context_cache_args(1, 5, 1 << 63, max_order=4)

    # C return status codes map to explicit exceptions (never silently zeroed/unmixed).
    with pytest.raises(ValueError):
        native._check_context_cache_status(1)
    with pytest.raises(OverflowError):
        native._check_context_cache_status(2)
    with pytest.raises(MemoryError):
        native._check_context_cache_status(3)
    with pytest.raises(ValueError):
        native._check_context_cache_status(4)

    # Simulate C returning ENOMEM (status 3) from scan/mix/online_lambda.
    monkeypatch.setattr(native, "_context_cache_kernels", lambda: (lambda *a: 3, lambda *a: 3, lambda *a: 3))
    with pytest.raises(MemoryError):
        context_cache_scan_targets(idx, BOS, max_order=4)
    with pytest.raises(MemoryError):
        context_cache_mix_logprobs(idx, lam, base_logp, BOS, max_order=4)
    with pytest.raises(MemoryError):
        context_cache_online_lambda(idx, idx, lam, lam, lam, BOS, 0.45, 2.0, -1.0, 4.0)


def test_oob_and_negative_token_ids_rejected_in_mix_apis():
    vocab = 8
    base_1d = F.log_softmax(torch.randn(vocab), dim=-1)

    for bad_counts in ({-1: 1}, {vocab: 1}, {vocab + 5: 2}, {2: 1, -3: 1}, {2: -1}):
        with pytest.raises(ValueError):
            mix_vector_logprobs(base_1d, 0.3, bad_counts, 2)
        # Even when lam == 0, invalid token IDs are rejected.
        with pytest.raises(ValueError):
            mix_vector_logprobs(base_1d, 0.0, bad_counts, 2)

    for bad_seq in ([BOS, 1, -1, 1], [BOS, 1, vocab, 1], [-1], [vocab]):
        idx = torch.tensor([bad_seq], dtype=torch.int64)
        lam = torch.full(idx.shape, 0.3, dtype=torch.float32)
        base_logp = F.log_softmax(torch.randn(1, len(bad_seq), vocab), dim=-1)
        with pytest.raises(ValueError):
            context_cache_mix_logprobs(idx, lam, base_logp, BOS, max_order=4)
        with pytest.raises(ValueError):
            mix_logprobs_differentiable(idx, lam, base_logp, BOS, max_order=4)


def test_lazy_native_loading_allows_default_off_startup_and_errors_clearly_on_cache_use():
    # Subprocess with a fake CDLL missing context_cache_* symbols proves importing gpt, in_context_cache, and native
    # succeeds and default-off GPT runs without touching context_cache_* symbols, while cache use fails clearly.
    script = """
import ctypes
import torch

real_cdll = ctypes.CDLL
class OlderLib:
    def __init__(self, inner):
        self._inner = inner
    def __getattr__(self, name):
        if name.startswith("context_cache_"):
            raise AttributeError(name)
        return getattr(self._inner, name)

ctypes.CDLL = lambda *a, **kw: OlderLib(real_cdll(*a, **kw))

import gpt
import in_context_cache
import native

plain = gpt.GPT(gpt.GPTConfig(sequence_len=16, vocab_size=32, n_layer=2, n_embd=16, head_group=8))
plain.init_weights()
x = torch.tensor([[0, 1, 2, 1, 2]], dtype=torch.long)
with torch.no_grad():
    out = plain(x)
assert out.shape == (1, 5, 32)

ic = gpt.GPT(gpt.GPTConfig(sequence_len=16, vocab_size=32, n_layer=2, n_embd=16, head_group=8, in_context_cache=True))
ic.init_weights()
try:
    ic(x)
except RuntimeError as err:
    assert "native/build.sh" in str(err), str(err)
else:
    raise AssertionError("expected RuntimeError on missing context_cache symbols")
"""
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"


def test_strict_causality_scan_weights_and_predictor():
    vocab = 32
    base = CausalToyLM(vocab, bos=BOS)
    gate_table = GateTable(max_order=8, max_weight=0.55)
    predictor = InContextCachePredictor(base, bos=BOS, gate_table=gate_table)

    x1 = torch.tensor(
        [
            [BOS, 3, 4, 5, 3, 4, 6, 3, 4, 5, 7, 8, 3, 4, 5],
            [2, 9, 2, 9, 2, 9, 1, 2, 9, 2, 9, 1, 5, 6, 7],
        ],
        dtype=torch.int64,
    )
    y1 = torch.roll(x1, shifts=-1, dims=1)

    for split in (1, 4, 8, 12):
        x2 = x1.clone()
        x2[:, split:] = (x2[:, split:] + 11) % (vocab - 1) + 1
        y2 = y1.clone()
        y2[:, split:] = (y2[:, split:] + 5) % (vocab - 1) + 1

        s1 = context_cache_scan_targets(x1, BOS, max_order=8, y=y1, top_k=4)
        s2 = context_cache_scan_targets(x2, BOS, max_order=8, y=y2, top_k=4)
        for a, b in zip(s1, s2):
            assert torch.equal(a[:, :split], b[:, :split])

        lam1 = gate_table.weights_tensor(s1[0], s1[1], s1[2])
        lam2 = gate_table.weights_tensor(s2[0], s2[1], s2[2])
        assert torch.equal(lam1[:, :split], lam2[:, :split])

        with torch.no_grad():
            lp1, lp2 = predictor(x1), predictor(x2)
            assert torch.equal(lp1[:, :split], lp2[:, :split])
            loss1 = predictor(x1, y1, reduction="none").view(x1.shape)
            loss2 = predictor(x2, y2, reduction="none").view(x2.shape)
            assert torch.equal(loss1[:, :split], loss2[:, :split])


def test_strict_bos_document_isolation():
    vocab = 32
    base = CausalToyLM(vocab, bos=BOS)
    predictor = InContextCachePredictor(base, bos=BOS, gate_table=GateTable(max_order=8, max_weight=0.55))

    doc_a1 = [BOS, 5, 6, 7, 5, 6]
    doc_a2 = [BOS, 9, 10, 11, 12, 13]
    doc_b = [BOS, 5, 6, 7, 5, 6]

    x1 = torch.tensor([doc_a1 + doc_b], dtype=torch.int64)
    x2 = torch.tensor([doc_a2 + doc_b], dtype=torch.int64)
    y = torch.tensor([[5, 6, 7, 5, 6, 7, 5, 6, 7, 5, 6, 7]], dtype=torch.int64)

    s1 = context_cache_scan_targets(x1, BOS, max_order=8, y=y, top_k=4)
    s2 = context_cache_scan_targets(x2, BOS, max_order=8, y=y, top_k=4)
    for a, b in zip(s1, s2):
        assert torch.equal(a[:, 6:], b[:, 6:])

    order = s1[0][0].tolist()
    assert order[6:10] == [0, 0, 0, 0]
    assert order[10] == 1 and s1[4][0, 10].item() == 1.0
    assert order[11] == 2 and s1[4][0, 11].item() == 1.0

    torch.manual_seed(7)
    base_logp = F.log_softmax(torch.randn(1, len(doc_a1) + len(doc_b), vocab), dim=-1)
    lam1 = predictor.gate_table.weights_tensor(s1[0], s1[1], s1[2])
    lam2 = predictor.gate_table.weights_tensor(s2[0], s2[1], s2[2])
    m1 = context_cache_mix_logprobs(x1, lam1, base_logp, BOS, max_order=8)
    m2 = context_cache_mix_logprobs(x2, lam2, base_logp, BOS, max_order=8)
    assert torch.equal(m1[:, 6:], m2[:, 6:])
    assert torch.equal(m1[:, 6:10], base_logp[:, 6:10])


@pytest.mark.parametrize(
    "gate_table",
    [
        GateTable(max_order=8, max_weight=0.55, gates=None, rate=0.0, init_bias=0.0),
        GateTable(
            max_order=8,
            max_weight=0.45,
            gates={"1,0,2": 0.15, "2,0,2": 0.35, "3,0,2": 0.70, "2,1,1": 0.25},
        ),
        GateTable(max_order=8, max_weight=0.45, gates=None, rate=2.0, init_bias=-1.0),
    ],
    ids=["static-analytical", "static-gates", "online-analytical"],
)
def test_predictor_four_views_agree_with_real_gpt(gate_table):
    gpt = _small_gpt(vocab=64)
    predictor = InContextCachePredictor(gpt, bos=BOS, gate_table=gate_table, max_context=64)

    x = torch.tensor(
        [
            [BOS, 5, 6, 7, 8, 5, 6, 7, 8, 5, 6, 9, BOS, 5, 6, 7, 5, 6],
            [BOS, 11, 12, 11, 12, 11, 13, 11, 12, 11, 12, 11, 13, 14, 15, 11, 12, 11],
        ],
        dtype=torch.long,
    )
    y = torch.roll(x, shifts=-1, dims=1)
    y[0, 3] = -1
    y[1, -1] = -1

    with torch.no_grad():
        base_logp = gpt(x)
        full_logp = predictor(x)
        losses_none = predictor(x, y, reduction="none")
        loss_sum = predictor(x, y, reduction="sum")
        loss_mean = predictor(x, y, reduction="mean")

    valid = y != -1
    gathered = -full_logp.gather(-1, y.clamp(min=0)[..., None])[..., 0]
    expected_none = torch.where(valid, gathered, torch.zeros_like(gathered)).reshape(-1)
    assert torch.allclose(losses_none, expected_none, atol=1e-5)
    assert (losses_none[~valid.reshape(-1)] == 0.0).all()
    assert torch.allclose(loss_sum, losses_none.sum(), atol=1e-5)
    assert torch.allclose(loss_mean, losses_none.sum() / valid.sum(), atol=1e-5)

    row0 = x[0].tolist()
    for t in range(len(row0)):
        prefix_lp = predictor.next_token_logprobs(row0[: t + 1])
        assert torch.allclose(prefix_lp, full_logp[0, t], atol=1e-5)

    order, total, top, _, _, _, _ = context_cache_scan_targets(x, BOS, max_order=gate_table.max_order)
    feats_batch = cache_features(order, total, top, gate_table.max_order)
    for b in range(x.shape[0]):
        cache = IncrementalSuffixCache(max_order=gate_table.max_order, bos=BOS)
        inc_full = IncrementalInContextState(gate_table, BOS)
        inc_tgt = IncrementalInContextState(gate_table, BOS)
        snapshots = []
        T = x.shape[1]
        for t in range(T):
            tok = int(x[b, t].item())
            flw = int(x[b, t + 1].item()) if t + 1 < T else -1
            state = cache.advance(tok)
            snapshots.append((state, dict(state.counts)))
            vec_lp = inc_full.step_mix(tok, flw, base_logp[b, t], need_logits=True)
            assert torch.allclose(vec_lp, full_logp[b, t], atol=1e-5)
            if flw >= 0:
                tgt_lp = inc_tgt.step_target(tok, flw, float(base_logp[b, t, flw].item()))
                assert math.isclose(tgt_lp, float(full_logp[b, t, flw].item()), abs_tol=1e-5)
            else:
                vec_last = inc_tgt.step_mix(tok, -1, base_logp[b, t], need_logits=True)
                assert torch.allclose(vec_last, full_logp[b, t], atol=1e-5)
            assert torch.equal(state.features(gate_table.max_order), feats_batch[b, t])
        for state, original_counts in snapshots:
            assert state.counts == original_counts


def test_predictor_kwargs_forwarding_and_next_token_boundaries():
    base = CausalToyLM(vocab=16, bos=BOS)
    predictor = InContextCachePredictor(base, bos=BOS, max_context=4)

    x = torch.tensor([[BOS, 1, 2, 1, 2, 1]], dtype=torch.long)
    y = torch.tensor([[1, 2, 1, 2, 1, 2]], dtype=torch.long)
    following = torch.tensor([[1, 2, -1, -1, -1, -1]], dtype=torch.long)

    _ = predictor(x, following=following)
    assert base.last_kwargs.get("following") is following
    _ = predictor(x, y, reduction="none", following=following)
    assert base.last_kwargs.get("following") is following

    # Wrapping a plain GPT (whose forward does not accept `following`) still handles `following` cleanly.
    gpt = _small_gpt(vocab=64)
    wrapped_gpt = InContextCachePredictor(gpt, bos=BOS, gate_table=GateTable(max_order=8, max_weight=0.4))
    gx = torch.tensor([[BOS, 4, 5, 6, 4, 5, 6, 4, 5]], dtype=torch.long)
    gfollowing = torch.tensor([[4, 5, 6, 4, -1, -1, -1, -1, -1]], dtype=torch.long)
    with torch.no_grad():
        glp = wrapped_gpt(gx, following=gfollowing)
    assert glp.shape == (1, 9, 64)

    online = OnlineMixture(Mixture(gpt, [], Gate(32, [])), rate=0.2)
    wrapped = InContextCachePredictor(online, bos=BOS, gate_table=GateTable(max_order=8, max_weight=0.4))
    oy = torch.tensor([[4, 5, 6, 4, 5, 6, 4, 5, -1]], dtype=torch.long)
    with torch.no_grad():
        o_full = wrapped(gx, following=gfollowing)
        o_loss = wrapped(gx, oy, reduction="none", following=gfollowing)
    valid = oy != -1
    expected = -o_full.gather(-1, oy.clamp(min=0)[..., None])[..., 0]
    assert torch.allclose(o_loss, torch.where(valid, expected, torch.zeros_like(expected)).reshape(-1), atol=1e-5)

    lp_full = predictor.next_token_logprobs([BOS, 1, 2, 1, 2, 1])
    lp_win = predictor.next_token_logprobs([2, 1, 2, 1])
    assert torch.equal(lp_full, lp_win)

    with pytest.raises(ValueError):
        predictor.next_token_logprobs([])
    with pytest.raises(ValueError):
        predictor(x, y, reduction="invalid")


def test_normalization_and_extreme_logprob_stability():
    vocab = 128
    idx = torch.tensor([[BOS, 3, 4, 5, 3, 4, 5, 3, 4, 5]], dtype=torch.int64)
    torch.manual_seed(11)

    logits = torch.full((1, idx.shape[1], vocab), -100.0)
    logits[:, :, 1] = 0.0
    base_logp = F.log_softmax(logits, dim=-1)
    assert base_logp[0, 5, 5].item() <= -99.0

    for weight in (0.0, 0.25, 0.55, 0.9999999):
        lam = torch.full(idx.shape, weight, dtype=torch.float32)
        mixed = context_cache_mix_logprobs(idx, lam, base_logp, BOS, max_order=8)
        assert torch.isfinite(mixed).all()
        lse = torch.logsumexp(mixed.double(), dim=-1)
        assert torch.allclose(lse, torch.zeros_like(lse), atol=1e-5)

    nll_base = torch.tensor([1.5, 2.3, 100.0, 4.0], dtype=torch.float32, requires_grad=True)
    lam = torch.tensor([0.3, 0.4, 0.5, 0.2], dtype=torch.float32, requires_grad=True)
    target_prob = torch.tensor([0.6, 0.0, 0.8, 0.5], dtype=torch.float32)
    valid = torch.tensor([True, True, True, False])

    out = mix_target_nll(nll_base, lam, target_prob, valid=valid)
    assert torch.isfinite(out).all()
    assert out[3].item() == 0.0
    assert math.isclose(out[2].item(), -math.log(0.4), rel_tol=1e-5)
    out.sum().backward()
    assert nll_base.grad is not None and lam.grad is not None
    assert torch.isfinite(nll_base.grad).all() and torch.isfinite(lam.grad).all()
    assert nll_base.grad[3].item() == 0.0 and lam.grad[3].item() == 0.0
    assert math.isclose(nll_base.grad[1].item(), 1.0, rel_tol=1e-5)
    assert math.isclose(lam.grad[1].item(), 1.0 / 0.6, rel_tol=1e-5)

    eps = 1e-4
    f_plus_nll = mix_target_nll(torch.tensor([1.5 + eps]), torch.tensor([0.3]), torch.tensor([0.6])).item()
    f_minus_nll = mix_target_nll(torch.tensor([1.5 - eps]), torch.tensor([0.3]), torch.tensor([0.6])).item()
    assert math.isclose(nll_base.grad[0].item(), (f_plus_nll - f_minus_nll) / (2 * eps), rel_tol=1e-3)
    f_plus_lam = mix_target_nll(torch.tensor([1.5]), torch.tensor([0.3 + eps]), torch.tensor([0.6])).item()
    f_minus_lam = mix_target_nll(torch.tensor([1.5]), torch.tensor([0.3 - eps]), torch.tensor([0.6])).item()
    assert math.isclose(lam.grad[0].item(), (f_plus_lam - f_minus_lam) / (2 * eps), rel_tol=1e-3)

    nll0 = torch.tensor([2.0, 3.0], requires_grad=True)
    lam0 = torch.tensor([0.0, 0.0], requires_grad=True)
    mix_target_nll(nll0, lam0, torch.tensor([0.5, 0.0])).sum().backward()
    assert torch.isfinite(nll0.grad).all() and torch.isfinite(lam0.grad).all()


def test_gate_table_canonicalization_vectorization_persistence_and_fit_gates(tmp_path):
    for bad_kwargs in (
        dict(max_order=0),
        dict(max_order=MAX_ORDER + 1),
        dict(max_weight=-0.1),
        dict(max_weight=1.0),
        dict(gates={"1,0,2": 1.0}),
        dict(gates={"1,0,2": float("nan")}),
        dict(gates={"malformed": 0.2}),
        dict(gates={"1,0": 0.2}),
        dict(gates={"1,0,2,3": 0.2}),
        dict(gates={"0,0,2": 0.2}),
        dict(gates={"9,0,2": 0.2}),
        dict(gates={"1,4,2": 0.2}),
        dict(gates={"1,0,3": 0.2}),
        dict(gates={"-1,0,2": 0.2}),
        dict(gates={"1,0,2": 0.2, "01,0,2": 0.3}),
        dict(gates={"1,0,2": 0.2, " 1, 0, 2 ": 0.2}),
        dict(rate=-0.1),
        dict(rate=float("nan")),
        dict(rate=True),
        dict(logit_bound=0.0),
        dict(logit_bound=-1.0),
        dict(init_bias=float("nan")),
        dict(rate=2.0, init_bias=5.0, logit_bound=4.0),
    ):
        with pytest.raises(ValueError):
            GateTable(**bad_kwargs)

    # Defaults: analytical GateTable enables online hedging; static rate=0 and fitted gates default to bias=0.
    default_online = GateTable()
    assert default_online.max_weight == DEFAULT_POSTHOC_MAX_WEIGHT
    assert default_online.rate == DEFAULT_ONLINE_RATE
    assert default_online.init_bias == DEFAULT_INIT_BIAS
    static_analytical = GateTable(rate=0.0)
    assert static_analytical.rate == 0.0 and static_analytical.init_bias == 0.0
    assert default_online.fingerprint() != static_analytical.fingerprint()
    assert GateTable(rate=2.0, init_bias=-1.0).fingerprint() != GateTable(rate=2.0, init_bias=-0.5).fingerprint()

    # Whitespace and leading zeros canonicalize cleanly to 'ob,cb,pb' and scalar weight() matches weights_tensor().
    canon = GateTable(max_order=16, max_weight=0.50, gates={" 01, 0, 2 ": 0.12, "05,02,02": 0.42})
    assert canon.rate == 0.0 and canon.init_bias == 0.0
    assert canon.gates == {"1,0,2": 0.12, "5,2,2": 0.42}
    assert canon.fingerprint() == GateTable(max_order=16, max_weight=0.50, gates={"1,0,2": 0.12, "5,2,2": 0.42}).fingerprint()
    assert canon.fingerprint() != GateTable(max_order=16, max_weight=0.50, gates={"1,0,2": 0.13, "5,2,2": 0.42}).fingerprint()

    # Duplicate exact JSON keys in a file are rejected on load.
    dup_json = tmp_path / "dup.json"
    dup_json.write_text('{"max_order": 8, "max_weight": 0.5, "gates": {"1,0,2": 0.1, "1,0,2": 0.2}}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        GateTable.load(dup_json)

    orders = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 16, 20], dtype=torch.int32)
    totals = torch.tensor([0, 1, 1, 2, 3, 4, 5, 7, 8, 9, 16, 2, 4, 8, 3], dtype=torch.int32)
    tops = torch.tensor([0, 1, 1, 1, 2, 4, 3, 3, 8, 5, 6, 2, 3, 4, 2], dtype=torch.int32)

    default_tbl = GateTable(max_order=16, max_weight=0.55)
    vec_default = default_tbl.weights_tensor(orders, totals, tops)
    for i in range(len(orders)):
        expected = default_tbl.weight(int(orders[i]), int(totals[i]), int(tops[i]))
        assert math.isclose(vec_default[i].item(), expected, abs_tol=1e-7)
        assert math.isclose(
            expected,
            default_gate_weight(int(orders[i]), int(totals[i]), int(tops[i]), 0.55),
            abs_tol=1e-12,
        )

    custom_gates = {
        gate_key(1, 1, 1): 0.10,
        gate_key(5, 4, 4): 0.42,
        gate_key(8, 8, 8): 0.80,
        gate_key(15, 8, 4): 0.30,
    }
    custom_tbl = GateTable(max_order=16, max_weight=0.50, gates=custom_gates)
    vec_custom = custom_tbl.weights_tensor(orders, totals, tops)
    for i in range(len(orders)):
        expected = custom_tbl.weight(int(orders[i]), int(totals[i]), int(tops[i]))
        assert expected <= 0.50
        assert vec_custom[i].item() == expected
    assert math.isclose(custom_tbl.weight(8, 8, 8), 0.50, abs_tol=1e-7)

    default_path = tmp_path / "default_gates.json"
    default_tbl.save(default_path)
    assert GateTable.load(default_path) == default_tbl
    static_override = GateTable.load(default_path, rate=0.0)
    assert static_override.rate == 0.0 and static_override.init_bias == 0.0

    # Legacy static gates JSON without rate/init_bias keys loads as static (rate=0, init_bias=0).
    legacy_path = tmp_path / "legacy_gates.json"
    legacy_path.write_text('{"max_order": 8, "max_weight": 0.45, "gates": {"2,0,2": 0.3}}', encoding="utf-8")
    legacy_tbl = GateTable.load(legacy_path)
    assert legacy_tbl.rate == 0.0 and legacy_tbl.init_bias == 0.0

    path = tmp_path / "subdir" / "gates.json"
    custom_tbl.save(path)
    assert GateTable.load(path) == custom_tbl
    capped = GateTable.load(path, max_order=12, max_weight=0.25)
    assert capped.max_order == 12 and capped.max_weight == 0.25
    assert math.isclose(capped.weight(8, 8, 8), 0.25, abs_tol=1e-7)
    assert (capped.weights_tensor(orders, totals, tops) <= 0.25 + 1e-7).all()

    vocab = 32
    pattern = [4, 7, 11, 15, 19, 23]
    seq = [BOS] + pattern * 8
    x = torch.tensor([seq[:-1]], dtype=torch.int64)
    y = torch.tensor([seq[1:]], dtype=torch.int64)
    base_prob = 1.0 / vocab
    order, total, top, _, target_prob, _, _ = context_cache_scan_targets(x, BOS, max_order=DEFAULT_MAX_ORDER, y=y)
    observations = [
        (gate_key(int(order[0, t]), int(total[0, t]), int(top[0, t])), base_prob, float(target_prob[0, t].item()))
        for t in range(x.shape[1])
        if int(order[0, t]) > 0 and int(total[0, t]) > 0
    ]
    fitted = fit_gates(observations, max_weight=DEFAULT_MAX_WEIGHT)
    assert fitted and all(0.0 <= w <= DEFAULT_MAX_WEIGHT for w in fitted.values())

    fitted_tbl = GateTable(max_order=DEFAULT_MAX_ORDER, max_weight=DEFAULT_MAX_WEIGHT, gates=fitted)
    lam_fitted = fitted_tbl.weights_tensor(order, total, top)
    base_nll = torch.full(x.shape, math.log(vocab), dtype=torch.float32)
    mixed_nll = mix_target_nll(base_nll, lam_fitted, target_prob)
    assert mixed_nll.mean().item() < base_nll.mean().item() - 0.5


def test_thread_safety_concurrent_native_calls():
    vocab = 64
    jobs = []
    for i in range(16):
        gen = torch.Generator().manual_seed(100 + i)
        idx = torch.randint(0, 12, (3, 128), generator=gen, dtype=torch.int64)
        y = torch.randint(0, 12, (3, 128), generator=gen, dtype=torch.int64)
        lam = torch.rand((3, 128), generator=gen, dtype=torch.float32) * 0.55
        base_logp = F.log_softmax(torch.randn((3, 128, vocab), generator=gen), dim=-1)
        max_order = 4 + (i % 13)
        jobs.append((idx, y, lam, base_logp, max_order))

    def run_job(job):
        idx, y, lam, base_logp, max_order = job
        return (
            context_cache_scan_targets(idx, BOS, max_order=max_order, y=y, top_k=4),
            context_cache_mix_logprobs(idx, lam, base_logp, BOS, max_order=max_order),
        )

    sequential = [run_job(job) for job in jobs]
    with ThreadPoolExecutor(max_workers=8) as pool:
        concurrent = list(pool.map(run_job, jobs))

    for (seq_scan, seq_mix), (con_scan, con_mix) in zip(sequential, concurrent):
        _assert_scan_equal(con_scan, seq_scan)
        assert torch.equal(con_mix, seq_mix)


def _small_ic_gpt(vocab: int = 64, seed: int = 0, **overrides) -> GPT:
    torch.manual_seed(seed)
    cfg = GPTConfig(
        **{
            **dict(
                sequence_len=64,
                vocab_size=vocab,
                n_layer=2,
                n_embd=32,
                short_window=16,
                train_length=32,
                head_group=16,
                in_context_cache=True,
                in_context_order=8,
                in_context_bos=BOS,
                in_context_max_weight=0.55,
            ),
            **overrides,
        }
    )
    model = GPT(cfg)
    model.init_weights()
    with torch.no_grad():
        for block in model.transformer.h:
            block.attn.c_proj.weight.normal_(0, 0.1)
            block.mlp.c_proj.weight.normal_(0, 0.1)
            if hasattr(block.attn, "average_weights"):
                block.attn.average_weights.normal_(0, 0.3)
                block.attn.temporal.normal_(0, 0.3)
        if model.pairs is not None:
            model.pairs.weight.normal_(0, 0.3)
        if model.in_context_resid_gates is not None:
            model.in_context_resid_gates.copy_(torch.tensor([0.25, -0.15, 0.30]))
            model.in_context_gate.weight.normal_(0, 0.15)
            model.in_context_gate.bias.fill_(0.5)
    return model.eval()


def _build_args(**overrides) -> argparse.Namespace:
    base = dict(
        width=32,
        layers=2,
        window_pattern=None,
        long_window=0,
        ngram_orders=[],
        ngram_rows=0,
        ngram_width=0,
        match_table=0,
        state_heads=0,
        state_keys=256,
        state_dims=16,
    )
    base.update(overrides)
    return argparse.Namespace(**base)


def test_baseline_invariance_and_config_validation(tmp_path, monkeypatch):
    cfg = GPTConfig()
    assert cfg.in_context_cache is False

    torch.manual_seed(0)
    plain = build("ours", 512, _build_args(), bos=BOS)
    plain.init_weights()
    torch.manual_seed(0)
    explicit_off = build("ours", 512, _build_args(in_context_cache=False), bos=BOS)
    explicit_off.init_weights()

    assert plain.estimate_flops(128) == explicit_off.estimate_flops(128)
    x = torch.randint(0, 512, (2, 24))
    with torch.no_grad():
        assert torch.equal(plain(x), explicit_off(x))

    with pytest.raises(ValueError, match="original"):
        build("original", 512, argparse.Namespace(depth=2, in_context_cache=True), bos=BOS)
    with pytest.raises(ValueError, match="original"):
        build("original", 512, argparse.Namespace(depth=2, in_context_order=8), bos=BOS)

    for bad in (
        dict(in_context_order=0),
        dict(in_context_order=MAX_ORDER + 1),
        dict(in_context_max_weight=-0.01),
        dict(in_context_max_weight=1.0),
        dict(in_context_max_weight=float("nan")),
        dict(in_context_max_weight=float("inf")),
    ):
        with pytest.raises(ValueError):
            GPT(GPTConfig(vocab_size=64, n_layer=2, n_embd=32, head_group=16, in_context_cache=True, **bad))

    ic = build("ours", 512, _build_args(in_context_cache=True, in_context_order=12, in_context_max_weight=0.45), bos=BOS)
    ic.init_weights()
    assert ic.config.in_context_order == 12 and ic.config.in_context_max_weight == 0.45 and ic.config.in_context_bos == BOS
    assert ic.estimate_flops(128) == plain.estimate_flops(128)

    point = tmp_path / "base_point"
    point.mkdir()
    save_scored(point, plain.eval(), [], Gate(32, []), shared=False, kind="ours", hours=1.0, cooldown=0.0)
    monkeypatch.setattr(score.Tokenizer, "load", lambda path: types.SimpleNamespace(vocab=512, bos=BOS))
    _, loaded_predictor, _, _, _ = score.predictor_of(point)
    assert isinstance(loaded_predictor, GPT)
    with torch.no_grad():
        assert torch.allclose(loaded_predictor(x), plain(x), atol=1e-6)


@pytest.mark.parametrize(
    "arch",
    [
        {},
        dict(
            n_layer=4,
            attention_dim=24,
            mixers="CACA",
            mlp="swiglu",
            mlp_hidden=16,
            conv_hidden=16,
            shared_decays=True,
            pair_buckets=(61, 67),
        ),
        dict(
            n_layer=4,
            attention_dim=24,
            mixers="MAMA",
            mlp="swiglu",
            mlp_hidden=16,
            pair_buckets=(61, 67),
        ),
        dict(
            n_layer=4,
            attention_dim=24,
            mixers="MAMA",
            mlp="swiglu",
            mlp_hidden=16,
            exit_layer=2,
            deep_loops=2,
            pair_buckets=(61, 67),
        ),
    ],
    ids=["attention", "hybrid-caca", "gated-memory-mama", "exits-and-loops"],
)
def test_gpt_in_context_cache_causality_bos_isolation_and_four_views(arch):
    model = _small_ic_gpt(vocab=64, **arch)
    assert model.steps() is True

    x = torch.tensor(
        [
            [BOS, 5, 6, 7, 8, 5, 6, 7, 8, 5, 6, 9, BOS, 5, 6, 7, 5, 6, 7, 8],
            [BOS, 11, 12, 11, 12, 11, 13, 11, 12, 11, 12, 11, 13, 14, 15, 11, 12, 11, 12, 11],
        ],
        dtype=torch.long,
    )
    y = torch.roll(x, shifts=-1, dims=1)
    y[0, 4] = -1
    y[1, -1] = -1

    for split in (1, 6, 13):
        x_mut = x.clone()
        x_mut[:, split:] = (x_mut[:, split:] + 13) % 63 + 1
        y_mut = y.clone()
        y_mut[:, split:] = (y_mut[:, split:] + 7) % 63 + 1
        with torch.no_grad():
            assert torch.allclose(model(x)[:, :split], model(x_mut)[:, :split], atol=1e-5)
            l1 = model(x, y, reduction="none").view(x.shape)
            l2 = model(x_mut, y_mut, reduction="none").view(x.shape)
            assert torch.allclose(l1[:, :split], l2[:, :split], atol=1e-5)

    with torch.no_grad():
        full_logp, full_hidden = model(x, hidden=True)
        assert torch.allclose(full_hidden, model.states(x), atol=1e-6)
        losses_none = model(x, y, reduction="none")
        loss_sum = model(x, y, reduction="sum")
        loss_mean = model(x, y, reduction="mean")

    valid = y != -1
    gathered = -full_logp.gather(-1, y.clamp(min=0)[..., None])[..., 0]
    expected_none = torch.where(valid, gathered, torch.zeros_like(gathered)).reshape(-1)
    assert torch.allclose(losses_none, expected_none, atol=1e-5)
    assert (losses_none[~valid.reshape(-1)] == 0.0).all()
    assert torch.allclose(loss_sum, losses_none.sum(), atol=1e-5)
    assert torch.allclose(loss_mean, losses_none.sum() / valid.sum(), atol=1e-5)

    row0 = x[0].tolist()
    cache = {}
    first_ic_obj = None
    for t, tok in enumerate(row0):
        step_logp, step_h = model.step(tok, cache)
        if first_ic_obj is None:
            first_ic_obj = cache["in_context"]
        else:
            assert cache["in_context"] is first_ic_obj
        prefix_lp = model.next_token_logprobs(row0[: t + 1])
        assert torch.allclose(step_logp, full_logp[0, t], atol=1e-4), t
        assert torch.allclose(step_h, full_hidden[0, t], atol=1e-4), t
        assert torch.allclose(prefix_lp, full_logp[0, t], atol=1e-5), t
        assert torch.allclose(torch.logsumexp(step_logp.double(), dim=-1), torch.tensor(0.0, dtype=torch.float64), atol=1e-5)

    assert torch.equal(model.next_token_logprobs(x[0]), model.next_token_logprobs(row0))
    long_prefix = [BOS] + [((i * 7) % 63) + 1 for i in range(model.config.sequence_len + 15)]
    assert torch.equal(
        model.next_token_logprobs(long_prefix),
        model.next_token_logprobs(long_prefix[-model.config.sequence_len :]),
    )
    with pytest.raises(ValueError):
        model.next_token_logprobs([])
    with pytest.raises(ValueError):
        model.next_token_logprobs(x)
    with pytest.raises(ValueError):
        model(x, y, reduction="invalid")

    base_cfg = GPTConfig(**{**model.config.__dict__, "in_context_cache": False})
    plain = GPT(base_cfg).eval()
    base_weights = {k: v for k, v in model.state_dict().items() if not k.startswith("in_context_")}
    plain.load_state_dict(base_weights)
    zero_resid = GPT(model.config).eval()
    zero_resid.load_state_dict(model.state_dict())
    with torch.no_grad():
        zero_resid.in_context_resid_gates.zero_()
    doc_seq = torch.tensor([[BOS, 5, 6, 7, 5, 6, 7, BOS, 5, 6, 7, 5, 6]], dtype=torch.long)
    with torch.no_grad():
        lp_plain = plain(doc_seq)
        lp_ic = zero_resid(doc_seq)
    assert torch.allclose(lp_ic[0, 7:11], lp_plain[0, 7:11], atol=1e-6)
    assert not torch.allclose(lp_ic[0, 11:13], lp_plain[0, 11:13], atol=1e-3)


def test_full_vocab_forward_preserves_gradients_and_cpu_bf16_autocast_parity():
    model = _small_ic_gpt(vocab=64).train()
    x = torch.tensor([[BOS, 5, 6, 7, 5, 6, 7, 8, 5, 6, 7, 8]], dtype=torch.long)
    y = torch.tensor([[5, 6, 7, 5, 6, 7, 8, 5, 6, 7, 8, 9]], dtype=torch.long)
    y_ign = y.clone()
    y_ign[0, 5] = -1
    valid_ign = y_ign != -1

    full_lp = model(x)
    assert full_lp.requires_grad
    expected_none = torch.where(
        valid_ign, -full_lp.detach().gather(-1, y_ign.clamp_min(0)[..., None])[..., 0], torch.zeros(x.shape)
    ).reshape(-1)
    train_none = model(x, y_ign, reduction="none")
    train_sum = model(x, y_ign, reduction="sum")
    train_mean = model(x, y_ign, reduction="mean")
    assert torch.allclose(train_none.detach(), expected_none, atol=1e-5)
    assert (train_none.detach()[~valid_ign.reshape(-1)] == 0.0).all()
    assert torch.allclose(train_sum.detach(), expected_none.sum(), atol=1e-5)
    assert torch.allclose(train_mean.detach(), expected_none.sum() / valid_ign.sum(), atol=1e-5)
    model.eval()
    with torch.no_grad():
        assert torch.equal(model(x, y_ign, reduction="none"), train_none.detach())
        assert torch.equal(model(x, y_ign, reduction="sum"), train_sum.detach())
        assert torch.equal(model(x, y_ign, reduction="mean"), train_mean.detach())
    model.train()

    loss_from_full = (-full_lp.gather(-1, y_ign.clamp_min(0)[..., None])[..., 0] * valid_ign).sum() / valid_ign.sum()
    loss_from_full.backward()
    grads_full = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    assert grads_full["in_context_gate.bias"].abs().sum() > 0
    assert grads_full["in_context_gate.weight"].abs().sum() > 0
    assert grads_full["lm_head.router.weight"].abs().sum() > 0
    model.zero_grad(set_to_none=True)

    train_mean.backward()
    grads_target = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    for name in ("in_context_gate.weight", "in_context_gate.bias"):
        assert torch.allclose(grads_target[name], grads_full[name], atol=1e-4, rtol=1e-3), name

    ref = GPT(model.config).train()
    ref.load_state_dict(model.state_dict())
    ref.lm_head(ref.states(x), y_ign, reduction="mean").backward()
    grads_own = {name: p.grad.clone() for name, p in ref.named_parameters() if p.grad is not None}
    backbone_target = {k: v for k, v in grads_target.items() if not k.startswith("in_context_gate.")}
    assert backbone_target.keys() == grads_own.keys()
    assert "in_context_resid_gates" in backbone_target and backbone_target["in_context_resid_gates"].abs().sum() > 0
    for name in grads_own:
        assert torch.allclose(backbone_target[name], grads_own[name], atol=1e-6, rtol=1e-5), name
    # Coupled full-vocab backbone gradient genuinely differs under active cache mixing, proving parity is non-vacuous.
    assert not torch.allclose(grads_target["lm_head.router.weight"], grads_full["lm_head.router.weight"], atol=1e-4)
    model.zero_grad(set_to_none=True)

    model64 = GPT(model.config).double().train()
    model64.load_state_dict({k: v.double() for k, v in model.state_dict().items()})
    model64(x, y_ign, reduction="mean").backward()
    eps = 1e-6
    for param, coords in (
        (model64.in_context_gate.bias, [(0,)]),
        (model64.in_context_gate.weight, [(0, 0), (0, model64.config.n_embd + 1), (0, model64.config.n_embd + 3)]),
    ):
        analytic = param.grad.clone()
        assert torch.isfinite(analytic).all()
        with torch.no_grad():
            for idx_c in coords:
                orig = float(param[idx_c].item())
                param[idx_c] = orig + eps
                lp = float(model64(x, y_ign, reduction="mean").item())
                param[idx_c] = orig - eps
                lm = float(model64(x, y_ign, reduction="mean").item())
                param[idx_c] = orig
                fd = (lp - lm) / (2.0 * eps)
                assert math.isclose(float(analytic[idx_c].item()), fd, rel_tol=1e-4, abs_tol=1e-6), idx_c

    ign_none = model(x, y_ign, reduction="none")[~valid_ign.reshape(-1)]
    assert (ign_none == 0.0).all()
    ign_none.sum().backward()
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.equal(p.grad, torch.zeros_like(p.grad)), name
    model.zero_grad(set_to_none=True)

    all_ign = model(x, torch.full_like(y, -1), reduction="sum")
    assert float(all_ign.item()) == 0.0
    all_ign.backward()
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.equal(p.grad, torch.zeros_like(p.grad)), name
    model.zero_grad(set_to_none=True)

    opt_cfg = dict(
        unembedding_lr=0.008,
        embedding_lr=0.3,
        matrix_lr=0.05,
        weight_decay=0.2,
        adam_betas=(0.8, 0.95),
        scalar_lr=5.0,
    )
    ic_step = _small_ic_gpt(vocab=64).train()
    with torch.no_grad():
        ic_step.in_context_gate.weight.zero_()
        ic_step.in_context_gate.bias.fill_(-4.0)
    # in_context_max_weight=0.0 disables only the output mix while keeping x_head and in_context_resid_gates identical.
    ic_zero = GPT(GPTConfig(**{**ic_step.config.__dict__, "in_context_max_weight": 0.0})).train()
    ic_zero.load_state_dict(ic_step.state_dict())
    opt_ic = ic_step.setup_optimizer(**opt_cfg)
    opt_zero = ic_zero.setup_optimizer(**opt_cfg)
    eval_rep = torch.tensor([[BOS] + [3, 17, 29, 43, 57] * 5, [BOS] + [8, 22, 36, 50, 61] * 5], dtype=torch.long)
    with torch.no_grad():
        init_eval_ic = ic_step(eval_rep[:, :-1], eval_rep[:, 1:]).item()
        init_eval_zero = ic_zero(eval_rep[:, :-1], eval_rep[:, 1:]).item()
    gen = torch.Generator().manual_seed(17)
    w_before = ic_step.in_context_gate.weight.detach().clone()
    b_before = ic_step.in_context_gate.bias.detach().clone()
    for _ in range(10):
        p1 = torch.randint(1, 64, (5,), generator=gen).tolist()
        p2 = torch.randint(1, 64, (5,), generator=gen).tolist()
        rep = torch.tensor([[BOS] + p1 * 5, [BOS] + p2 * 5], dtype=torch.long)
        ic_step(rep[:, :-1], rep[:, 1:]).backward()
        opt_ic.step()
        ic_step.zero_grad(set_to_none=True)
        ic_zero(rep[:, :-1], rep[:, 1:]).backward()
        opt_zero.step()
        ic_zero.zero_grad(set_to_none=True)
    ic_params = dict(ic_step.named_parameters())
    for name, p_zero in ic_zero.named_parameters():
        if name.startswith("in_context_gate."):
            continue
        assert torch.allclose(ic_params[name].detach(), p_zero.detach(), atol=1e-6, rtol=1e-5), name
    assert not torch.equal(ic_step.in_context_gate.weight.detach(), w_before)
    assert not torch.equal(ic_step.in_context_gate.bias.detach(), b_before)
    with torch.no_grad():
        final_eval_ic = ic_step(eval_rep[:, :-1], eval_rep[:, 1:]).item()
        final_eval_zero = ic_zero(eval_rep[:, :-1], eval_rep[:, 1:]).item()
    assert final_eval_ic < init_eval_ic - 0.5
    assert (final_eval_zero - final_eval_ic) > (init_eval_zero - init_eval_ic) + 0.3

    # 2. InContextCachePredictor full-vocab forward(idx) also backpropagates into the wrapped base model.
    base = _small_gpt(vocab=64).train()
    wrapped = InContextCachePredictor(base, bos=BOS, gate_table=GateTable(max_order=8, max_weight=0.45))
    w_lp = wrapped(x)
    assert w_lp.requires_grad
    (-w_lp.gather(-1, y[..., None])[..., 0].mean()).backward()
    w_grads_full = {name: p.grad.clone() for name, p in base.named_parameters() if p.grad is not None}
    base.zero_grad(set_to_none=True)
    wrapped(x, y, reduction="mean").backward()
    for name, p in base.named_parameters():
        if p.grad is not None:
            assert torch.allclose(w_grads_full[name], p.grad, atol=1e-4, rtol=1e-3), name
    base.zero_grad(set_to_none=True)

    # 3. CPU BF16 autocast: target loss matches -full_logp.gather(-1, y), step() matches within BF16 block rounding,
    # and backward stays finite.
    model.eval()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        with torch.no_grad():
            bf_full = model(x)
            bf_nll = model(x, y, reduction="none").view(x.shape)
            expected = -bf_full.gather(-1, y[..., None])[..., 0]
            assert torch.allclose(bf_nll, expected, atol=1e-5)
            cache = {}
            for t, tok in enumerate(x[0].tolist()):
                step_lp, _ = model.step(tok, cache)
                assert torch.allclose(step_lp, bf_full[0, t], atol=5e-3), t

    model.train()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        bf_train_loss = model(x, y)
    assert torch.isfinite(bf_train_loss)
    bf_train_loss.backward()
    assert model.in_context_gate.bias.grad is not None and torch.isfinite(model.in_context_gate.bias.grad).all()
    assert model.in_context_resid_gates.grad is not None and torch.isfinite(model.in_context_resid_gates.grad).all()


def test_gpt_in_context_cache_trains_updates_gates_and_matches_spread():
    torch.manual_seed(0)
    model = GPT(
        GPTConfig(
            sequence_len=64,
            vocab_size=64,
            n_layer=2,
            n_embd=32,
            short_window=16,
            train_length=32,
            head_group=16,
            in_context_cache=True,
            in_context_order=8,
            in_context_bos=BOS,
            in_context_max_weight=0.55,
        )
    )
    model.init_weights()
    optimizer = model.setup_optimizer(
        unembedding_lr=0.008,
        embedding_lr=0.3,
        matrix_lr=0.05,
        weight_decay=0.0,
        adam_betas=(0.8, 0.95),
        scalar_lr=0.5,
    )

    all_bos = torch.full((2, 16), BOS, dtype=torch.long)
    bos_loss = model(all_bos[:, :-1], all_bos[:, 1:])
    assert torch.isfinite(bos_loss)
    bos_loss.backward()
    for p in model.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()
    model.zero_grad(set_to_none=True)

    pattern_a = [BOS] + [4, 7, 11, 15, 19, 23] * 5
    pattern_b = [BOS] + [9, 13, 17, 21, 25, 29] * 5
    x = torch.tensor([pattern_a, pattern_b], dtype=torch.long)
    resid_before = model.in_context_resid_gates.detach().clone()
    gate_w_before = model.in_context_gate.weight.detach().clone()
    gate_b_before = model.in_context_gate.bias.detach().clone()

    first_loss = model(x[:, :-1], x[:, 1:]).item()
    for _ in range(20):
        loss = model(x[:, :-1], x[:, 1:])
        assert torch.isfinite(loss)
        loss.backward()
        optimizer.step()
        model.zero_grad(set_to_none=True)

    final_loss = model(x[:, :-1], x[:, 1:]).item()
    assert final_loss < first_loss - 0.5
    assert not torch.equal(model.in_context_resid_gates.detach(), resid_before)
    assert not torch.equal(model.in_context_gate.weight.detach(), gate_w_before)
    assert not torch.equal(model.in_context_gate.bias.detach(), gate_b_before)

    microbatches = [(torch.randint(0, 12, (2, 24)), torch.randint(0, 12, (2, 24))) for _ in range(3)]
    seq_loss = 0.0
    for mx, my in microbatches:
        loss = model(mx, my) / len(microbatches)
        loss.backward()
        seq_loss += loss.item()
    expected = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)

    threads = torch.get_num_threads()
    with ThreadPoolExecutor(3) as pool:
        par_loss = spread(model, microbatches, pool, 1)
    torch.set_num_threads(threads)

    got = {name: p.grad for name, p in model.named_parameters() if p.grad is not None}
    assert par_loss == pytest.approx(seq_loss)
    assert got.keys() == expected.keys()
    assert all(torch.allclose(got[name], expected[name], atol=1e-6) for name in expected)


def test_gpt_in_context_cache_orthogonal_to_hybrid_pairs_findings_and_count_table(tmp_path):
    torch.manual_seed(0)
    hp_model = build(
        "hybrid-pairs",
        512,
        _build_args(width=64, layers=2, findings=["layers", "memory"], in_context_cache=True),
        bos=BOS,
    )
    hp_model.init_weights()
    assert hp_model.config.attention_local and hp_model.config.mlp_shift and hp_model.config.mixers == "MAMA"
    assert hp_model.config.pair_buckets and hp_model.config.in_context_cache
    assert hp_model.steps() is True

    hp_opt = hp_model.setup_optimizer(
        unembedding_lr=0.004,
        embedding_lr=0.3,
        matrix_lr=0.05,
        weight_decay=0.0,
        adam_betas=(0.8, 0.95),
        scalar_lr=0.5,
        router_lr_scale=2.0,
        equilibrate=True,
    )
    hx = torch.tensor([[BOS, 5, 6, 7, 5, 6, 7, 5, 6, 7, 8, 9, 5, 6, 7]], dtype=torch.long)
    hloss = hp_model(hx[:, :-1], hx[:, 1:])
    assert torch.isfinite(hloss)
    hloss.backward()
    hp_opt.step()
    hp_model.zero_grad(set_to_none=True)
    hp_model.eval()
    with torch.no_grad():
        hlp = hp_model(hx[:, :-1])
        hnll = hp_model(hx[:, :-1], hx[:, 1:], reduction="none").view(1, -1)
        assert torch.allclose(hnll, -hlp.gather(-1, hx[:, 1:, None])[..., 0], atol=1e-5)
        hcache = {}
        for t, tok in enumerate(hx[0, :-1].tolist()):
            step_lp, _ = hp_model.step(tok, hcache)
            assert torch.allclose(step_lp, hlp[0, t], atol=1e-4), t

    vocab = 64
    phrase = np.array([BOS, 5, 9, 13, 17, 21, 5, 9, 13, 17, 21], dtype=np.uint16)
    stream = np.tile(phrase, 12)
    table_dir = tmp_path / "count_tbl"
    build_from_tokens(stream, table_dir, vocab=vocab, bos=BOS, floor=4, parts=2, workers=1)

    torch.manual_seed(0)
    plain = GPT(GPTConfig(sequence_len=64, vocab_size=vocab, n_layer=4, n_embd=32, short_window=8, head_group=16))
    both = GPT(
        GPTConfig(
            sequence_len=64,
            vocab_size=vocab,
            n_layer=4,
            n_embd=32,
            short_window=8,
            head_group=16,
            count_table=True,
            in_context_cache=True,
            in_context_order=8,
            in_context_bos=BOS,
        )
    )
    both.init_weights()
    both.count = CountTable(table_dir)
    assert both.steps() is True
    assert both.estimate_flops(32) == plain.estimate_flops(32)

    both_opt = both.setup_optimizer(
        unembedding_lr=0.008,
        embedding_lr=0.3,
        matrix_lr=0.05,
        weight_decay=0.0,
        adam_betas=(0.8, 0.95),
        scalar_lr=0.5,
    )
    cx = torch.tensor(stream[:44].astype(np.int64)).view(2, 22)
    closs = both(cx[:, :-1], cx[:, 1:])
    assert torch.isfinite(closs)
    closs.backward()
    assert both.count_gates.grad is not None and both.count_gates.grad.abs().sum() > 0
    assert both.in_context_resid_gates.grad is not None and both.in_context_resid_gates.grad.abs().sum() > 0
    both_opt.step()
    both.zero_grad(set_to_none=True)
    both.eval()
    with torch.no_grad():
        clp = both(cx[:, :-1])
        cnll = both(cx[:, :-1], cx[:, 1:], reduction="none").view(2, -1)
        assert torch.allclose(cnll, -clp.gather(-1, cx[:, 1:, None])[..., 0], atol=1e-5)
        ccache = {}
        for t, tok in enumerate(cx[0, :-1].tolist()):
            step_lp, _ = both.step(tok, ccache)
            assert torch.allclose(step_lp, clp[0, t], atol=1e-4), t


@pytest.mark.parametrize("shared", [False, True], ids=["cooled", "averaged"])
def test_checkpoint_and_point_compatibility_old_and_new(tmp_path, monkeypatch, shared):
    vocab = 64
    monkeypatch.setattr(score.Tokenizer, "load", lambda path: types.SimpleNamespace(vocab=vocab, bos=BOS))
    x = torch.tensor([[BOS, 4, 5, 6, 4, 5, 6, 4, 5, 7, 8, 4, 5, 6]], dtype=torch.long)

    base_model = _small_gpt(vocab=vocab)
    old_point = tmp_path / "old_point"
    old_point.mkdir()
    if shared:
        torch.save(dict(model=base_model.state_dict(), part_states={}), old_point / "checkpoint.pt")
    save_scored(old_point, base_model, [], Gate(32, []), shared=shared, kind="ours", hours=1.0, cooldown=0.0)
    saved_blob = torch.load(old_point / "scored.pt", weights_only=False)
    for key in ("in_context_cache", "in_context_order", "in_context_bos", "in_context_max_weight"):
        saved_blob["config"].pop(key, None)
    torch.save(saved_blob, old_point / "scored.pt")

    _, loaded_base, _, _, _ = score.load_point(old_point)
    assert loaded_base.config.in_context_cache is False
    with torch.no_grad():
        assert torch.allclose(loaded_base(x), base_model(x), atol=1e-6)

    _, wrapped_default, _, _, _ = score.predictor_of(
        old_point, in_context_cache=True, in_context_cache_order=8, in_context_cache_max_weight=0.5
    )
    assert isinstance(wrapped_default, InContextCachePredictor)
    expected_default = InContextCachePredictor(
        base_model, bos=BOS, gate_table=GateTable(max_order=8, max_weight=0.5), max_context=base_model.config.sequence_len
    )
    with torch.no_grad():
        assert torch.allclose(wrapped_default(x), expected_default(x), atol=1e-6)
        assert not torch.allclose(wrapped_default(x), base_model(x), atol=1e-3)

    gates_path = tmp_path / "fitted_gates.json"
    GateTable(max_order=8, max_weight=0.5, gates={"1,0,2": 0.2, "2,0,2": 0.45, "3,0,2": 0.48}).save(gates_path)
    _, wrapped_gates, _, _, _ = score.predictor_of(
        old_point, in_context_cache_order=8, in_context_cache_max_weight=0.35, in_context_cache_gates=str(gates_path)
    )
    assert isinstance(wrapped_gates, InContextCachePredictor)
    assert wrapped_gates.gate_table.max_weight == 0.35
    expected_gates = InContextCachePredictor(
        base_model,
        bos=BOS,
        gate_table=GateTable.load(gates_path, max_order=8, max_weight=0.35),
        max_context=base_model.config.sequence_len,
    )
    with torch.no_grad():
        assert torch.allclose(wrapped_gates(x), expected_gates(x), atol=1e-6)

    ic_model = _small_ic_gpt(vocab=vocab, pair_buckets=(61, 67))
    new_point = tmp_path / "ic_point"
    new_point.mkdir()
    if shared:
        torch.save(dict(model=ic_model.state_dict(), part_states={}), new_point / "checkpoint.pt")
    save_scored(new_point, ic_model, [], Gate(32, []), shared=shared, kind="ours", hours=2.0, cooldown=0.0)
    _, loaded_ic, _, _, _ = score.load_point(new_point)
    assert loaded_ic.config.in_context_cache is True
    with torch.no_grad():
        assert torch.allclose(loaded_ic(x), ic_model(x), atol=1e-6)
        assert torch.allclose(loaded_ic(x[:, :-1], x[:, 1:], reduction="none"),
                              ic_model(x[:, :-1], x[:, 1:], reduction="none"), atol=1e-6)

    with pytest.raises(ValueError, match="double-mixing"):
        score.predictor_of(new_point, in_context_cache=True)
    with pytest.raises(ValueError, match="double-mixing"):
        score.predictor_of(new_point, in_context_cache_gates=str(gates_path))


def test_gpt_in_context_cache_optimizer_checkpoint_resume(tmp_path):
    opt_settings = dict(
        unembedding_lr=0.004,
        embedding_lr=0.3,
        matrix_lr=0.02,
        weight_decay=0.2,
        adam_betas=(0.8, 0.95),
        scalar_lr=0.5,
        router_lr_scale=2.0,
        equilibrate=True,
    )
    model = _small_ic_gpt(
        vocab=64,
        n_layer=4,
        attention_dim=24,
        mixers="CACA",
        mlp="swiglu",
        mlp_hidden=16,
        conv_hidden=16,
        shared_decays=True,
        pair_buckets=(61, 67),
    ).train()
    optimizer = model.setup_optimizer(**opt_settings)
    x = torch.tensor([[BOS, 4, 5, 6, 4, 5, 6, 4, 5, 6, 7, 8, 4, 5, 6, 7, 8]], dtype=torch.long)

    def update(m, opt):
        m(x[:, :-1], x[:, 1:]).backward()
        opt.step()
        m.zero_grad(set_to_none=True)

    update(model, optimizer)
    ckpt = tmp_path / "checkpoint.pt"
    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict()), ckpt)

    saved = torch.load(ckpt, weights_only=False)
    resumed = GPT(model.config)
    resumed.load_state_dict(saved["model"])
    resumed_opt = resumed.setup_optimizer(**opt_settings)
    resumed_opt.load_state_dict(saved["optimizer"])

    update(model, optimizer)
    update(resumed, resumed_opt)
    model.eval()
    resumed.eval()
    with torch.no_grad():
        assert torch.equal(resumed(x), model(x))


def _hybrid_base_gpt(vocab: int = 64) -> GPT:
    torch.manual_seed(0)
    model = GPT(
        GPTConfig(
            sequence_len=64,
            vocab_size=vocab,
            n_layer=4,
            n_embd=32,
            short_window=8,
            train_length=16,
            head_group=16,
            attention_dim=24,
            mixers="CACA",
            mlp="swiglu",
            mlp_hidden=16,
            conv_hidden=16,
            shared_decays=True,
            pair_buckets=(61, 67),
        )
    )
    model.init_weights()
    with torch.no_grad():
        for block in model.transformer.h:
            block.attn.c_proj.weight.normal_(0, 0.1)
            block.mlp.c_proj.weight.normal_(0, 0.1)
            if hasattr(block.attn, "average_weights"):
                block.attn.average_weights.normal_(0, 0.5)
                block.attn.temporal.normal_(0, 0.5)
        model.pairs.weight.normal_(0, 0.5)
    return model.eval()


def _synthetic_corpus(length: int = 1200, vocab: int = 64) -> list[int]:
    gen = torch.Generator().manual_seed(1)
    phrases = [torch.randint(1, vocab, (int(n),), generator=gen).tolist() for n in torch.randint(3, 10, (30,), generator=gen)]
    tokens = [BOS]
    while len(tokens) < length:
        tokens += phrases[int(torch.randint(0, 30, (), generator=gen))] + ([BOS] if torch.rand((), generator=gen) < 0.1 else [])
    return tokens


def test_post_hoc_write_learns_only_from_prompt_not_generated_tokens():
    base = _hybrid_base_gpt(vocab=64)
    wrapped = InContextCachePredictor(
        base, bos=BOS, gate_table=GateTable(max_order=8, max_weight=0.55), max_context=64
    )

    # With BOS alone, no prompt transitions exist so post-hoc cache learns nothing from generated tokens and matches base.
    base_gen = list(write(base, [BOS], 24, context=64, temperature=0, cached=True))
    assert list(write(wrapped, [BOS], 24, context=64, temperature=0, cached=True)) == base_gen
    assert list(write(wrapped, [BOS], 24, context=64, temperature=0, cached=False)) == base_gen

    # With a prompt containing transitions and generated tokens introducing new repeats, only prompt transitions fire.
    prompt = [BOS, 5, 6, 7, 5, 6]
    generated = [19, 20, 21, 19, 20]  # 19->20->21 appears ONLY in generated tokens, never in prompt
    row = prompt + generated
    given = len(prompt)

    reader = Reader.of(wrapped)
    assert reader is not None
    with torch.no_grad():
        base_lp = base(torch.tensor([row], dtype=torch.long))[0]
        for at, tok in enumerate(row):
            step_lp = reader.next(tok, row[at + 1] if at + 1 < given else -1)
            x = torch.tensor([row[: at + 1]], dtype=torch.long)
            following = torch.full_like(x, -1)
            known = min(at, given - 1)
            following[0, :known] = x[0, 1 : known + 1]
            recomp_lp = wrapped(x, following=following)[0, -1]
            assert torch.allclose(step_lp, recomp_lp, atol=1e-4), at
            # At generated repeat 19, 20 (indices 9 and 10), no prompt suffix ends in 19 or 20 -> equals base_lp exactly.
            if at >= given:
                assert torch.allclose(step_lp, base_lp[at], atol=1e-4), at


@pytest.mark.parametrize("kind", ["wrapper-gpt", "wrapper-online-ic", "wrapper-online-corpus", "builtin-ic-gpt"])
def test_batch_vs_incremental_write_exact_equivalence_and_sliding_window(kind):
    vocab = 64
    corpus_toks = _synthetic_corpus(vocab=vocab)
    prompt = [BOS, 5, 6, 7, 5, 6, 7, 8, 5, 6]

    if kind == "wrapper-gpt":
        base = _hybrid_base_gpt(vocab=vocab)
        tbl = GateTable(max_order=8, max_weight=0.50, gates={"1,0,2": 0.12, "2,0,2": 0.35, "3,0,2": 0.48, "2,1,2": 0.40})
        predictor = InContextCachePredictor(base, bos=BOS, gate_table=tbl, max_context=64)
        uses_following = True
    elif kind == "wrapper-online-ic":
        base = _hybrid_base_gpt(vocab=vocab)
        tbl = GateTable(max_order=8, max_weight=0.45, rate=2.0, init_bias=-1.0)
        predictor = InContextCachePredictor(base, bos=BOS, gate_table=tbl, max_context=64)
        uses_following = True
    elif kind == "wrapper-online-corpus":
        base = _hybrid_base_gpt(vocab=vocab)
        index = CorpusIndex.of(corpus_toks, vocab, BOS)
        online = OnlineMixture(Mixture(base, [], Gate(32, [])), 0.3, corpus_indexes=[index], corpus_index_prior=0.1)
        predictor = InContextCachePredictor(online, bos=BOS, gate_table=GateTable(max_order=8, max_weight=0.45), max_context=64)
        uses_following = True
    else:
        predictor = _small_ic_gpt(
            vocab=vocab,
            n_layer=4,
            attention_dim=24,
            mixers="CACA",
            mlp="swiglu",
            mlp_hidden=16,
            conv_hidden=16,
            shared_decays=True,
            pair_buckets=(61, 67),
        )
        uses_following = False

    assert Reader.of(predictor) is not None

    cached_tokens = list(write(predictor, prompt, 24, context=64, temperature=0, cached=True))
    recomputed_tokens = list(write(predictor, prompt, 24, context=64, temperature=0, cached=False))
    assert cached_tokens == recomputed_tokens

    full_row = prompt + cached_tokens
    given = len(prompt)
    reader = Reader.of(predictor)
    with torch.no_grad():
        if not uses_following:
            batch_inputs = torch.tensor([full_row[:-1]], dtype=torch.long)
            batch_targets = torch.tensor([full_row[1:]], dtype=torch.long)
            batch_nll = predictor(batch_inputs, batch_targets, reduction="none")
        for at, tok in enumerate(full_row[:-1]):
            following_tok = full_row[at + 1] if at + 1 < given else -1
            step_lp = reader.next(tok, following_tok)
            x = torch.tensor([full_row[: at + 1]], dtype=torch.long)
            if uses_following:
                following = torch.full_like(x, -1)
                known = min(at, given - 1)
                following[0, :known] = x[0, 1 : known + 1]
                ref_lp = predictor(x, following=following)[0, -1]
            else:
                ref_lp = predictor(x)[0, -1]
                assert math.isclose(
                    float(-step_lp[full_row[at + 1]].item()),
                    float(batch_nll[at].item()),
                    abs_tol=1e-4,
                ), at
            assert torch.allclose(step_lp, ref_lp, atol=1e-4), at

    sw_cached = list(write(predictor, prompt, 12, context=16, temperature=0, cached=True))
    sw_recomputed = list(write(predictor, prompt, 12, context=16, temperature=0, cached=False))
    assert sw_cached == sw_recomputed

    if kind == "wrapper-online-corpus":
        with_cc = InContextCachePredictor(
            OnlineMixture(Mixture(_hybrid_base_gpt(vocab=vocab), [], Gate(32, [])), 0.3, sharpness=(10.0,), prior=0.4),
            bos=BOS,
            gate_table=GateTable(max_order=8, max_weight=0.45),
        )
        assert Reader.of(with_cc) is None
        out_cc = list(write(with_cc, [BOS], 12, context=64, temperature=0, cached=True))
        assert out_cc == list(write(with_cc, [BOS], 12, context=64, temperature=0, cached=False))


def test_score_text_bpb_improves_and_cli_validation_and_cache_hashes(tmp_path, monkeypatch):
    vocab = 128
    base = _small_gpt(vocab=vocab)
    wrapped = InContextCachePredictor(base, bos=BOS, gate_table=GateTable(max_order=12, max_weight=0.55), max_context=64)

    ic_cfg = GPTConfig(**{**base.config.__dict__, "in_context_cache": True, "in_context_order": 12, "in_context_bos": BOS})
    builtin = GPT(ic_cfg).eval()
    builtin.load_state_dict(base.state_dict(), strict=False)
    with torch.no_grad():
        builtin.in_context_resid_gates.zero_()
        builtin.in_context_gate.weight.zero_()
        builtin.in_context_gate.bias.fill_(2.0)

    tokenizer = types.SimpleNamespace(
        vocab=vocab,
        bos=BOS,
        encode=lambda texts: [[b if 1 <= b < vocab else 1 for b in t.encode("utf-8")] for t in texts],
    )
    docs = [
        ("alpha beta gamma delta " * 6).strip(),
        ("def compute_value(x): return x + 1\n" * 4).strip(),
    ]
    text_path = tmp_path / "rep.txt"
    text_path.write_text("<|endoftext|>".join(docs) + "<|endoftext|>\n", encoding="utf-8")

    bpb_base = score.text_bits_per_byte(base, tokenizer, text_path, context=64)
    bpb_wrap = score.text_bits_per_byte(wrapped, tokenizer, text_path, context=64)
    bpb_builtin = score.text_bits_per_byte(builtin, tokenizer, text_path, context=64)
    assert bpb_wrap < bpb_base - 0.5
    assert bpb_builtin < bpb_base - 0.5

    point = tmp_path / "pt"
    point.mkdir()
    save_scored(point, base, [], Gate(32, []), shared=False, kind="ours", hours=1.0, cooldown=0.0)
    gates_a = tmp_path / "a" / "gates.json"
    gates_b = tmp_path / "b" / "gates.json"
    tbl_a = GateTable(max_order=10, max_weight=0.45, gates={"2,0,2": 0.25})
    tbl_b = GateTable(max_order=10, max_weight=0.45, gates={"2,0,2": 0.40})
    tbl_a.save(gates_a)
    tbl_b.save(gates_b)

    seen_score_files: list[str] = []
    monkeypatch.setattr(score.Tokenizer, "load", lambda path: tokenizer)
    monkeypatch.setattr(score.olmes_measure, "check", lambda sel: None)
    monkeypatch.setattr(
        score,
        "score",
        lambda pred, tok, data, sel, scores_file, context=2048: (seen_score_files.append(scores_file), {"bpb": 1.0})[1],
    )

    monkeypatch.setattr(sys, "argv", ["score.py", str(point), "--selection", "sel"])
    score.main()
    monkeypatch.setattr(
        sys,
        "argv",
        ["score.py", str(point), "--selection", "sel", "--in-context-cache", "--in-context-cache-order", "10",
         "--in-context-cache-max-weight", "0.45"],
    )
    score.main()
    monkeypatch.setattr(
        sys,
        "argv",
        ["score.py", str(point), "--selection", "sel", "--in-context-cache", "--in-context-cache-order", "10",
         "--in-context-cache-max-weight", "0.45", "--in-context-cache-rate", "0"],
    )
    score.main()
    monkeypatch.setattr(
        sys,
        "argv",
        ["score.py", str(point), "--selection", "sel", "--in-context-cache-gates", str(gates_a)],
    )
    score.main()
    monkeypatch.setattr(
        sys,
        "argv",
        ["score.py", str(point), "--selection", "sel", "--in-context-cache-gates", str(gates_b)],
    )
    score.main()

    # Online vs static defaults and different gates.json contents all get distinct score files and fingerprints.
    assert len(set(seen_score_files)) == 5
    assert seen_score_files[0].endswith("sel-model-alone.jsonl")
    assert tbl_a.fingerprint() in seen_score_files[3]
    assert tbl_b.fingerprint() in seen_score_files[4]
    assert seen_score_files[1] != seen_score_files[2]
    assert seen_score_files[3] != seen_score_files[4]

    records = [json.loads(line) for line in (point / "scores.jsonl").read_text().splitlines()]
    assert len(records) == 5
    assert "in_context_cache" not in records[0]
    assert records[1]["in_context_cache_rate"] == DEFAULT_ONLINE_RATE
    assert records[1]["in_context_cache_bias"] == DEFAULT_INIT_BIAS
    assert records[2]["in_context_cache_rate"] == 0.0
    assert records[2]["in_context_cache_bias"] == 0.0
    assert records[3]["in_context_cache_hash"] == tbl_a.fingerprint()
    assert records[4]["in_context_cache_hash"] == tbl_b.fingerprint()

    # Sub-flags without enabling --in-context-cache / --in-context-cache-gates are rejected via parser.error (exit 2).
    for bad_argv in (
        ["score.py", str(point), "--in-context-cache-order", "8"],
        ["score.py", str(point), "--in-context-cache-max-weight", "0.3"],
        ["score.py", str(point), "--in-context-cache-rate", "1.0"],
        ["score.py", str(point), "--in-context-cache-bias", "-0.5"],
    ):
        monkeypatch.setattr(sys, "argv", bad_argv)
        with pytest.raises(SystemExit) as exc:
            score.main()
        assert exc.value.code == 2

    for bad_argv in (
        ["write.py", str(point), "hello", "--in-context-cache-order", "8"],
        ["write.py", str(point), "hello", "--in-context-cache-max-weight", "0.3"],
        ["write.py", str(point), "hello", "--in-context-cache-rate", "1.0"],
        ["write.py", str(point), "hello", "--in-context-cache-bias", "-0.5"],
    ):
        monkeypatch.setattr(sys, "argv", bad_argv)
        with pytest.raises(SystemExit) as exc:
            write_mod.main()
        assert exc.value.code == 2

    for bad_argv in (
        ["learn.py", "--in-context-order", "8"],
        ["learn.py", "--in-context-max-weight", "0.3"],
        ["learn.py", "--in-context-cache", "--in-context-order", "65"],
    ):
        monkeypatch.setattr(sys, "argv", bad_argv)
        with pytest.raises(SystemExit) as exc:
            learn.main()
        assert exc.value.code == 2

    for bad_kw in (
        dict(in_context_cache_order=8),
        dict(in_context_cache_rate=1.0),
        dict(in_context_cache_bias=-0.5),
    ):
        with pytest.raises(ValueError):
            score.predictor_of(point, **bad_kw)


def test_cpu_normalization_and_non_degenerate_sampling():
    vocab = 128
    base = _small_gpt(vocab=vocab)
    with torch.no_grad():
        base.lm_head.router.weight.normal_(0, 0.2)
        for tail in base.lm_head.tails:
            tail.weight.normal_(0, 0.2)
    wrapped = InContextCachePredictor(
        base, bos=BOS, gate_table=GateTable(max_order=12, max_weight=DEFAULT_MAX_WEIGHT), max_context=64
    )
    builtin = _small_ic_gpt(vocab=vocab, in_context_order=12, in_context_max_weight=DEFAULT_MAX_WEIGHT)
    with torch.no_grad():
        builtin.lm_head.router.weight.normal_(0, 0.2)
        for tail in builtin.lm_head.tails:
            tail.weight.normal_(0, 0.2)
        builtin.in_context_gate.bias.fill_(-2.5)
        builtin.in_context_gate.weight[0, -4:].copy_(torch.tensor([0.2, 2.5, 0.8, 1.0]))

    prompts = [
        [BOS, 5, 6, 7, 8, 5, 6, 7, 8, 5, 6, 7],
        [BOS, 10, 20, 30, 40, 10, 20, 30, 40, 50, 10, 20],
        [BOS, 3, 3, 3, 3, 3, 3, 3, 3],
        [BOS, 12, 25, 37, 48, 59, 71, 83, 95, 107, 119],
    ]

    for predictor in (wrapped, builtin):
        assert all(p.device.type == "cpu" for p in predictor.parameters())
        for idx_p, prompt in enumerate(prompts):
            lp = predictor.next_token_logprobs(prompt)
            assert lp.device.type == "cpu" and lp.shape == (vocab,)
            assert torch.isfinite(lp).all()
            assert abs(float(torch.logsumexp(lp.double(), dim=-1).item())) < 1e-5

            gen = torch.Generator().manual_seed(100 + idx_p)
            out = list(write(predictor, prompt, 64, context=64, temperature=0.8, top_k=40, generator=gen, cached=True))
            assert len(out) == 64
            four_grams = [tuple(out[i : i + 4]) for i in range(len(out) - 3)]
            unique_4gram = len(set(four_grams)) / len(four_grams)
            assert unique_4gram >= 0.35, f"degenerate generation: unique_4gram={unique_4gram:.3f}"


def test_zero_lambda_preserves_right_derivative_in_mix():
    idx = torch.tensor([[BOS, 1, 2, 1]], dtype=torch.long)
    base_logp = torch.log_softmax(torch.randn(1, 4, 8, dtype=torch.float64), dim=-1)
    lam = torch.zeros(1, 4, dtype=torch.float64, requires_grad=True)
    mixed = mix_logprobs_differentiable(idx, lam, base_logp, BOS, max_order=4)
    # Total probability stays 1 identically for all lam >= 0, so its right-derivative at lam == 0 must be 0.
    mixed.exp().sum(-1)[0, 3].backward()
    assert abs(float(lam.grad[0, 3].item())) < 1e-12

    nll_base = -base_logp[0, 3, 2]
    lam_scalar = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    target_prob = torch.tensor(1.0, dtype=torch.float64)
    nll = mix_target_nll(nll_base, lam_scalar, target_prob)
    nll.backward()
    expected = -(1.0 / float(base_logp[0, 3, 2].exp().item()) - 1.0)
    assert abs(float(lam_scalar.grad.item()) - expected) < 1e-10


def test_posthoc_wrapper_matches_target_and_full_under_cpu_bf16():
    torch.manual_seed(0)
    base = _small_gpt(vocab=64)
    with torch.no_grad():
        base.lm_head.router.weight.normal_(0, 0.3)
        for tail in base.lm_head.tails:
            tail.weight.normal_(0, 0.3)
    wrapped = InContextCachePredictor(base, bos=BOS, gate_table=GateTable(max_order=8, max_weight=0.5))
    x = torch.tensor([[BOS, 1, 2, 3, 1, 2, 3, 4], [BOS, 5, 6, 5, 6, 5, 6, 7]], dtype=torch.long)
    y = torch.tensor([[1, 2, 3, 1, 2, 3, 4, -1], [5, 6, 5, 6, 5, 6, 7, 8]], dtype=torch.long)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        full = wrapped(x)
        nll = wrapped(x, y, reduction="none").view_as(y)
    valid = y != -1
    gathered = -full.gather(-1, y.clamp_min(0).unsqueeze(-1)).squeeze(-1)
    assert torch.allclose(nll[valid].float(), gathered[valid].float(), atol=1e-5)
    assert float(torch.logsumexp(full.double(), dim=-1).abs().max().item()) < 1e-5


def test_mix_target_logprob_matches_mix_vector_logprobs_and_validates():
    torch.manual_seed(11)
    vocab = 16
    base = F.log_softmax(torch.randn(vocab), dim=-1)
    counts = {2: 3, 7: 1, 11: 2}
    total = 6
    for lam in (0.0, 0.15, 0.55, 1.0, 1.5):
        vec = mix_vector_logprobs(base, lam, counts, total)
        for tgt in range(vocab):
            got = mix_target_logprob(float(base[tgt].item()), lam, counts, total, tgt)
            assert math.isclose(got, float(vec[tgt].item()), abs_tol=1e-6), (lam, tgt)

    assert mix_target_logprob(-2.5, 0.4, {}, 0, 3) == -2.5
    assert mix_target_logprob(-2.5, 0.0, counts, total, 2) == -2.5
    assert mix_target_logprob(-math.inf, 0.5, counts, total, 1) == -math.inf
    assert math.isclose(
        mix_target_logprob(-math.inf, 0.5, counts, total, 2),
        math.log(0.5) + math.log(3.0 / 6.0),
        abs_tol=1e-12,
    )

    for args in [
        (True, 0.3, counts, total, 2),
        (-1.0, True, counts, total, 2),
        (-1.0, 0.3, counts, total, True),
        (-1.0, 0.3, counts, total, -1),
        (math.nan, 0.3, counts, total, 2),
        (math.inf, 0.3, counts, total, 2),
        (-1.0, math.nan, counts, total, 2),
        (-1.0, 0.3, {2: -1}, 1, 2),
    ]:
        with pytest.raises(ValueError):
            mix_target_logprob(*args)


def test_online_ic_hedge_bos_reset_following_freeze_and_stacking_parity(tmp_path):
    from alpha_table import AlphaGateConfig, AlphaMemoryPredictor
    from alpha_table import build_from_tokens as build_alpha

    vocab = 64
    base = _small_gpt(vocab=vocab)
    gate_table = GateTable(max_order=8, max_weight=0.45, rate=2.0, init_bias=-1.0)
    predictor = InContextCachePredictor(base, bos=BOS, gate_table=gate_table, max_context=64).eval()

    # 1. BOS isolation: prior document that drives online bias positive or negative must not leak across BOS.
    doc_rep = [BOS, 5, 6, 7, 5, 6, 7, 5, 6, 7, 5, 6, 7]
    doc_mis = [BOS, 5, 6, 8, 5, 6, 9, 5, 6, 10, 5, 6, 11]
    doc_tail = [BOS, 12, 13, 14, 12, 13, 14, 12, 13]
    x_a = torch.tensor([doc_rep + doc_tail], dtype=torch.long)
    x_b = torch.tensor([doc_mis + doc_tail], dtype=torch.long)
    with torch.no_grad():
        base_a = base(x_a)
        base_b = base(x_b)
        lp_a = predictor(x_a)
        lp_b = predictor(x_b)
    # Using native context_cache_online_lambda directly on identical tail base_logp proves BOS resets bias.
    tail_start = len(doc_rep)
    order_a, total_a, top_a, _, prob_a, _, _ = context_cache_scan_targets(
        x_a, BOS, max_order=8, y=torch.roll(x_a, shifts=-1, dims=1)
    )
    order_b, total_b, top_b, _, prob_b, _, _ = context_cache_scan_targets(
        x_b, BOS, max_order=8, y=torch.roll(x_b, shifts=-1, dims=1)
    )
    lam_prior_a = gate_table.weights_tensor(order_a, total_a, top_a)
    lam_prior_b = gate_table.weights_tensor(order_b, total_b, top_b)
    flw_a = torch.full_like(x_a, -1)
    flw_a[:, :-1] = x_a[:, 1:]
    flw_b = torch.full_like(x_b, -1)
    flw_b[:, :-1] = x_b[:, 1:]
    base_flw_a = base_a.gather(-1, flw_a.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    base_flw_b = base_b.gather(-1, flw_b.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    # Force identical base_flw on the tail so any difference could only come from leaked bias across BOS.
    base_flw_b[:, tail_start:] = base_flw_a[:, tail_start:]
    lam_a = context_cache_online_lambda(x_a, flw_a, base_flw_a, lam_prior_a, prob_a, BOS, 0.45, 2.0, -1.0, 4.0)
    lam_b = context_cache_online_lambda(x_b, flw_b, base_flw_b, lam_prior_b, prob_b, BOS, 0.45, 2.0, -1.0, 4.0)
    assert not torch.allclose(lam_a[:, :tail_start], lam_b[:, :tail_start])
    assert torch.equal(lam_a[:, tail_start:], lam_b[:, tail_start:])
    assert torch.isfinite(lp_a).all() and torch.isfinite(lp_b).all()

    # 2. following < 0 freezes online bias updates as well as suffix learning.
    x_f = torch.tensor([[BOS, 5, 6, 7, 5, 6, 7, 5, 6, 7, 5, 6]], dtype=torch.long)
    flw_frozen = torch.tensor([[5, 6, 7, 5, 6, 7, -1, -1, -1, -1, -1, -1]], dtype=torch.long)
    state = IncrementalInContextState(gate_table, BOS)
    with torch.no_grad():
        base_f = base(x_f)[0]
    bias_after_prompt = None
    for t in range(x_f.shape[1]):
        ft = int(flw_frozen[0, t].item())
        state.step_mix(int(x_f[0, t].item()), ft, base_f[t], need_logits=False)
        if t == 5:
            bias_after_prompt = state.bias
        elif t >= 6:
            assert state.bias == bias_after_prompt

    # 3. Target-only NLL parity on OLMES-style masked prefix, target != following fallback, and OnlineMixture.
    x = torch.tensor(
        [
            [BOS, 5, 6, 7, 5, 6, 7, 8, 5, 6, 7, 8],
            [BOS, 9, 10, 9, 10, 9, 11, 9, 10, 9, 10, 9],
        ],
        dtype=torch.long,
    )
    y_masked = torch.roll(x, shifts=-1, dims=1)
    y_masked[:, :5] = -1
    y_masked[0, -1] = -1
    y_alt = y_masked.clone()
    y_alt[0, 7] = 17  # differs from x[0, 8] when explicit following=flw_x is supplied
    flw_x = torch.full_like(x, -1)
    flw_x[:, :-1] = x[:, 1:]
    with torch.no_grad():
        full = predictor(x)
        nll_masked = predictor(x, y_masked, reduction="none").view_as(y_masked)
        full_flw = predictor(x, following=flw_x)
        nll_fallback = predictor(x, y_alt, reduction="none", following=flw_x).view_as(y_alt)
    valid_m = y_masked >= 0
    exp_m = torch.where(valid_m, -full.gather(-1, y_masked.clamp(min=0)[..., None])[..., 0], torch.zeros_like(nll_masked))
    assert torch.allclose(nll_masked, exp_m, atol=1e-5)
    valid_a = y_alt >= 0
    exp_a = torch.where(valid_a, -full_flw.gather(-1, y_alt.clamp(min=0)[..., None])[..., 0], torch.zeros_like(nll_fallback))
    assert torch.allclose(nll_fallback, exp_a, atol=1e-5)

    # 4. Stacked AlphaMemoryPredictor(InContextCachePredictor(gpt)) exact full vs target-only NLL parity.
    tok_pieces = [b""] + [f"id{i}".encode("ascii") if i % 2 else f" id{i}".encode("ascii") for i in range(1, vocab)]
    piece_map = {p: i for i, p in enumerate(tok_pieces) if p}
    fake_tok = types.SimpleNamespace(
        vocab=vocab,
        bos=BOS,
        encoding=types.SimpleNamespace(
            _special_tokens={"<bos>": BOS},
            decode_single_token_bytes=lambda tid: tok_pieces[tid],
            encode_ordinary=lambda s: [piece_map[s.encode("ascii")]] if s.encode("ascii") in piece_map else [],
        ),
    )
    corpus_arr = np.array([BOS, 5, 6, 7, 8] * 80 + [BOS, 9, 10, 11] * 80, dtype=np.int64)
    alpha_dir = tmp_path / "alpha"
    alpha_tbl = build_alpha(alpha_dir, corpus_arr, fake_tok, budget_mib=1.0, min_count=2)
    stacked = AlphaMemoryPredictor(
        predictor,
        alpha_tbl,
        fake_tok,
        gate=AlphaGateConfig(prior=0.12, rate=2.0),
    ).eval()
    with torch.no_grad():
        s_full = stacked(x)
        s_nll = stacked(x, y_masked, reduction="none").view_as(y_masked)
    exp_s = torch.where(valid_m, -s_full.gather(-1, y_masked.clamp(min=0)[..., None])[..., 0], torch.zeros_like(s_nll))
    assert torch.allclose(s_nll, exp_s, atol=1e-5)
