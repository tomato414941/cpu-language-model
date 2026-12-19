from concurrent.futures import ThreadPoolExecutor
import json
import math
import subprocess
import sys
import types

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import native
import score
import write as write_mod
from corpus_index import CorpusIndex
from gpt import GPT, GPTConfig
from in_context_cache import (
    DEFAULT_CAL_ALPHA,
    DEFAULT_CAL_POWER,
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
    calibrate_logprobs,
    calibrate_segment_logprobs,
    default_gate_weight,
    gate_key,
    mix_target_logprob,
    mix_target_nll,
    mix_vector_logprobs,
)
from learn import save_scored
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
    ref_mixed = torch.empty_like(base_logp)
    for b in range(2):
        cache = IncrementalSuffixCache(max_order=8, bos=BOS)
        for t in range(40):
            state = cache.advance(int(idx[b, t].item()), learn=bool(mask[b, t].item()))
            ref_mixed[b, t] = mix_vector_logprobs(base_logp[b, t], float(lam[b, t].item()), state.counts, state.total)
    assert torch.allclose(c_mixed, ref_mixed, atol=1e-6)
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

ic = in_context_cache.InContextCachePredictor(plain, bos=0)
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


def test_gate_table_canonicalization_and_vectorization():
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


@pytest.mark.parametrize("shared", [False, True], ids=["cooled", "averaged"])
def test_posthoc_predictor_of_wraps_saved_points(tmp_path, monkeypatch, shared):
    vocab = 64
    monkeypatch.setattr(score.Tokenizer, "load", lambda path: types.SimpleNamespace(vocab=vocab, bos=BOS))
    x = torch.tensor([[BOS, 4, 5, 6, 4, 5, 6, 4, 5, 7, 8, 4, 5, 6]], dtype=torch.long)

    base_model = _small_gpt(vocab=vocab)
    point = tmp_path / "point"
    point.mkdir()
    if shared:
        torch.save(dict(model=base_model.state_dict(), part_states={}), point / "checkpoint.pt")
    save_scored(point, base_model, [], Gate(32, []), shared=shared, kind="ours", hours=1.0, cooldown=0.0)

    _, loaded_base, _, _, _ = score.load_point(point)
    with torch.no_grad():
        assert torch.allclose(loaded_base(x), base_model(x), atol=1e-6)

    _, wrapped_default, _, _, _ = score.predictor_of(
        point, in_context_cache=True, in_context_cache_order=8, in_context_cache_max_weight=0.5
    )
    assert isinstance(wrapped_default, InContextCachePredictor)
    expected_default = InContextCachePredictor(
        base_model, bos=BOS, gate_table=GateTable(max_order=8, max_weight=0.5), max_context=base_model.config.sequence_len
    )
    with torch.no_grad():
        assert torch.allclose(wrapped_default(x), expected_default(x), atol=1e-6)
        assert not torch.allclose(wrapped_default(x), base_model(x), atol=1e-3)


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


@pytest.mark.parametrize("kind", ["wrapper-gpt", "wrapper-online-ic", "wrapper-online-corpus"])
def test_batch_vs_incremental_write_exact_equivalence_and_sliding_window(kind):
    vocab = 64
    corpus_toks = _synthetic_corpus(vocab=vocab)
    prompt = [BOS, 5, 6, 7, 5, 6, 7, 8, 5, 6]

    if kind == "wrapper-gpt":
        base = _hybrid_base_gpt(vocab=vocab)
        tbl = GateTable(max_order=8, max_weight=0.50, gates={"1,0,2": 0.12, "2,0,2": 0.35, "3,0,2": 0.48, "2,1,2": 0.40})
        predictor = InContextCachePredictor(base, bos=BOS, gate_table=tbl, max_context=64)
    elif kind == "wrapper-online-ic":
        base = _hybrid_base_gpt(vocab=vocab)
        tbl = GateTable(max_order=8, max_weight=0.45, rate=2.0, init_bias=-1.0)
        predictor = InContextCachePredictor(base, bos=BOS, gate_table=tbl, max_context=64)
    else:
        base = _hybrid_base_gpt(vocab=vocab)
        index = CorpusIndex.of(corpus_toks, vocab, BOS)
        online = OnlineMixture(Mixture(base, [], Gate(32, [])), 0.3, corpus_indexes=[index], corpus_index_prior=0.1)
        predictor = InContextCachePredictor(online, bos=BOS, gate_table=GateTable(max_order=8, max_weight=0.45), max_context=64)

    assert Reader.of(predictor) is not None

    cached_tokens = list(write(predictor, prompt, 24, context=64, temperature=0, cached=True))
    recomputed_tokens = list(write(predictor, prompt, 24, context=64, temperature=0, cached=False))
    assert cached_tokens == recomputed_tokens

    full_row = prompt + cached_tokens
    given = len(prompt)
    reader = Reader.of(predictor)
    with torch.no_grad():
        for at, tok in enumerate(full_row[:-1]):
            following_tok = full_row[at + 1] if at + 1 < given else -1
            step_lp = reader.next(tok, following_tok)
            x = torch.tensor([full_row[: at + 1]], dtype=torch.long)
            following = torch.full_like(x, -1)
            known = min(at, given - 1)
            following[0, :known] = x[0, 1 : known + 1]
            ref_lp = predictor(x, following=following)[0, -1]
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
    assert bpb_wrap < bpb_base - 0.5

    point = tmp_path / "pt"
    point.mkdir()
    save_scored(point, base, [], Gate(32, []), shared=False, kind="ours", hours=1.0, cooldown=0.0)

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

    # Plain, online IC, and static IC all get distinct score files and fingerprints.
    assert len(set(seen_score_files)) == 3
    assert seen_score_files[0].endswith("sel-model-alone.jsonl")
    assert seen_score_files[1] != seen_score_files[2]

    records = [json.loads(line) for line in (point / "scores.jsonl").read_text().splitlines()]
    assert len(records) == 3
    assert "in_context_cache" not in records[0]
    assert records[1]["in_context_cache_rate"] == DEFAULT_ONLINE_RATE
    assert records[1]["in_context_cache_bias"] == DEFAULT_INIT_BIAS
    assert records[2]["in_context_cache_rate"] == 0.0
    assert records[2]["in_context_cache_bias"] == 0.0

    # Sub-flags without enabling --in-context-cache are rejected via parser.error (exit 2).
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

    prompts = [
        [BOS, 5, 6, 7, 8, 5, 6, 7, 8, 5, 6, 7],
        [BOS, 10, 20, 30, 40, 10, 20, 30, 40, 50, 10, 20],
        [BOS, 3, 3, 3, 3, 3, 3, 3, 3],
        [BOS, 12, 25, 37, 48, 59, 71, 83, 95, 107, 119],
    ]

    assert all(p.device.type == "cpu" for p in wrapped.parameters())
    for idx_p, prompt in enumerate(prompts):
        lp = wrapped.next_token_logprobs(prompt)
        assert lp.device.type == "cpu" and lp.shape == (vocab,)
        assert torch.isfinite(lp).all()
        assert abs(float(torch.logsumexp(lp.double(), dim=-1).item())) < 1e-5

        gen = torch.Generator().manual_seed(100 + idx_p)
        out = list(write(wrapped, prompt, 64, context=64, temperature=0.8, top_k=40, generator=gen, cached=True))
        assert len(out) == 64
        four_grams = [tuple(out[i : i + 4]) for i in range(len(out) - 3)]
        unique_4gram = len(set(four_grams)) / len(four_grams)
        assert unique_4gram >= 0.35, f"degenerate generation: unique_4gram={unique_4gram:.3f}"


def test_zero_lambda_preserves_right_derivative_in_mix():
    base_logp = torch.log_softmax(torch.randn(1, 4, 8, dtype=torch.float64), dim=-1)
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


def test_online_ic_hedge_bos_reset_following_freeze_and_target_parity():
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


def test_residual_calibration_validation_causality_bos_reset_and_parity(tmp_path, monkeypatch):
    # Validation & fingerprint stability
    base_tbl = GateTable()
    assert base_tbl.cal_power == 0.0
    assert base_tbl.cal_alpha == DEFAULT_CAL_ALPHA
    assert base_tbl.fingerprint() == GateTable(cal_power=0.0).fingerprint()
    cal_tbl = GateTable(cal_power=DEFAULT_CAL_POWER)
    assert cal_tbl.fingerprint() != base_tbl.fingerprint()

    for bad_kwargs in (
        {"cal_power": -0.1},
        {"cal_power": math.nan},
        {"cal_power": math.inf},
        {"cal_power": True},
        {"cal_alpha": 0.0},
        {"cal_alpha": -1.0},
        {"cal_alpha": math.nan},
        {"cal_alpha": False},
    ):
        with pytest.raises(ValueError):
            GateTable(**bad_kwargs)

    # Exact parity vs float64 direct reference, normalization, and strict causality
    vocab = 64
    base = _small_gpt(vocab=vocab)
    doc_a = [BOS, 5, 11, 17, 5, 11, 23, 5, 11, 17, 29, 5, 11, 17]
    doc_b = [BOS, 7, 13, 19, 7, 13, 27, 7, 13, 19, 31]
    combo = torch.tensor(doc_a + doc_b, dtype=torch.long)
    cx, cy = combo[:-1], combo[1:]
    with torch.no_grad():
        seg_lp = base(cx[: len(doc_a)].unsqueeze(0))[0].float()

    cal_lp = calibrate_segment_logprobs(seg_lp, cy[: len(doc_a)], alpha=DEFAULT_CAL_ALPHA, power=DEFAULT_CAL_POWER)
    p0 = seg_lp.double().exp()
    m_len = len(doc_a)
    cum = torch.zeros_like(p0)
    cum[1:] = torch.cumsum(p0[:-1], dim=0)
    obs = torch.zeros_like(p0)
    obs[1:].scatter_add_(1, cy[: m_len - 1].unsqueeze(1), torch.ones((m_len - 1, 1), dtype=torch.float64))
    obs.cumsum_(dim=0)
    q_ref = p0 * ((obs + DEFAULT_CAL_ALPHA) / (cum + DEFAULT_CAL_ALPHA)).pow(DEFAULT_CAL_POWER)
    cal_ref = torch.log(q_ref / q_ref.sum(dim=-1, keepdim=True)).float()
    assert float((cal_lp - cal_ref).abs().max().item()) <= 1e-5
    assert float(torch.logsumexp(cal_lp.double(), dim=-1).abs().max().item()) <= 1e-5

    # Strict causality: perturbing future targets/logits must leave prefix bitwise identical
    t_cut = 6
    y_pert = cy[:m_len].clone()
    y_pert[t_cut:] = (y_pert[t_cut:] + 3) % (vocab - 1) + 1
    lp_pert = seg_lp.clone()
    lp_pert[t_cut + 1 :] = F.log_softmax(torch.randn_like(lp_pert[t_cut + 1 :]), dim=-1)
    cal_pert = calibrate_segment_logprobs(lp_pert, y_pert, alpha=DEFAULT_CAL_ALPHA, power=DEFAULT_CAL_POWER)
    assert torch.equal(cal_lp[:t_cut], cal_pert[:t_cut])

    # Multi-BOS reset & forward(idx) vs forward(idx, targets) parity for both cal_only and ic_plus_cal25
    for tbl in (
        GateTable(max_order=8, max_weight=0.0, rate=0.0, cal_power=DEFAULT_CAL_POWER),
        GateTable(max_order=8, max_weight=0.45, rate=2.0, init_bias=-1.0, cal_power=DEFAULT_CAL_POWER),
    ):
        pred = InContextCachePredictor(base, bos=BOS, gate_table=tbl, max_context=64).eval()
        with torch.no_grad():
            full_lp = pred(cx.unsqueeze(0))[0].float()
            y_masked = cy.clone()
            y_masked[:4] = -1
            nll = pred(cx.unsqueeze(0), y_masked.unsqueeze(0), reduction="none")
            expected = torch.where(
                y_masked >= 0,
                -full_lp.gather(-1, y_masked.clamp(min=0).unsqueeze(-1)).squeeze(-1),
                torch.zeros_like(nll),
            )
            assert torch.allclose(nll, expected, atol=1e-5)

            # Prompt-only following freezes calibration after prompt
            flw = torch.full_like(cx, -1)
            flw[:10] = cx[1:11]
            full_flw = pred(cx.unsqueeze(0), following=flw.unsqueeze(0))[0].float()
            nll_flw = pred(cx.unsqueeze(0), y_masked.unsqueeze(0), reduction="none", following=flw.unsqueeze(0))
            exp_flw = torch.where(
                y_masked >= 0,
                -full_flw.gather(-1, y_masked.clamp(min=0).unsqueeze(-1)).squeeze(-1),
                torch.zeros_like(nll_flw),
            )
            assert torch.allclose(nll_flw, exp_flw, atol=1e-5)

            # BOS reset on second document using identical base logits
            base_all = base(cx.unsqueeze(0))[0].float()
            b0 = len(doc_a)
            solo_cal = calibrate_segment_logprobs(base_all[b0:], cy[b0:], alpha=tbl.cal_alpha, power=tbl.cal_power)
            comb_cal = calibrate_logprobs(
                cx.unsqueeze(0), base_all.unsqueeze(0), cy.unsqueeze(0), BOS, alpha=tbl.cal_alpha, power=tbl.cal_power
            )[0, b0:]
            assert float((solo_cal - comb_cal).abs().max().item()) <= 1e-6

    # score.predictor_of wires in_context_cache_cal and rejects it without in_context_cache
    tok = types.SimpleNamespace(vocab=vocab, bos=BOS)
    point = tmp_path / "point"
    point.mkdir()
    save_scored(point, base, [], Gate(32, []), shared=False, kind="ours", hours=1.0, cooldown=0.0)
    monkeypatch.setattr(score.Tokenizer, "load", lambda path: tok)
    with pytest.raises(ValueError, match="in_context_cache_cal"):
        score.predictor_of(str(point), in_context_cache=False, in_context_cache_cal=0.25)
    _, wrapped, _, _, _ = score.predictor_of(str(point), in_context_cache=True, in_context_cache_cal=0.25)
    assert isinstance(wrapped, InContextCachePredictor)
    assert wrapped.gate_table.cal_power == 0.25
