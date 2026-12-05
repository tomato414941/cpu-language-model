from concurrent.futures import ThreadPoolExecutor
import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from gpt import GPT, GPTConfig
from in_context_cache import (
    CACHE_FEATURES,
    DEFAULT_MAX_ORDER,
    DEFAULT_MAX_WEIGHT,
    GateTable,
    InContextCachePredictor,
    IncrementalSuffixCache,
    cache_features,
    default_gate_weight,
    fit_gates,
    gate_key,
    mix_target_nll,
    mix_vector_logprobs,
    scan_reference,
)
from native import context_cache_mix_logprobs, context_cache_scan_targets
from parts import Gate, Mixture, OnlineMixture

BOS = 0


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
        # Running causal hash of tokens up to t gives deterministic per-position logits.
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
    # Small alphabet creates dense multi-order repeats; also include occasional BOS.
    idx = torch.randint(0, 6, (B, T), generator=gen, dtype=torch.int64)
    y = torch.randint(0, 6, (B, T), generator=gen, dtype=torch.int64)
    if T >= 3:
        y[:, -1] = -1  # exercise masked targets
    for max_order in (1, 4, 16):
        native_out = context_cache_scan_targets(idx, BOS, max_order=max_order, y=y, top_k=5)
        ref_out = scan_reference(idx, BOS, max_order=max_order, y=y, top_k=5)
        _assert_scan_equal(native_out, ref_out)


def test_native_scan_matches_reference_large_vocab_and_high_token_ids():
    gen = torch.Generator().manual_seed(42)
    vocab = 16384
    base = torch.randint(1, vocab, (2, 48), generator=gen, dtype=torch.int64)
    # Repeat a slice so higher-order matches fire even at vocab=16384.
    idx = torch.cat([base, base[:, 5:35], base[:, :20]], dim=1)
    idx[0, 0] = BOS
    idx[1, 30] = BOS
    y = torch.roll(idx, shifts=-1, dims=1)
    y[:, -1] = -1
    _assert_scan_equal(
        context_cache_scan_targets(idx, BOS, max_order=16, y=y, top_k=8),
        scan_reference(idx, BOS, max_order=16, y=y, top_k=8),
    )

    # Token IDs exceeding uint16 and int32 must not truncate or collide.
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
    # At the final position ("offset+1, offset+2"), both offset+3 and offset+9 occurred once -> deterministic tie-break.
    cand_toks = native_out[5][0, -1].tolist()
    cand_probs = native_out[6][0, -1].tolist()
    assert cand_toks == [offset + 3, offset + 9, 0, 0]
    assert cand_probs == [0.5, 0.5, 0.0, 0.0]


def test_native_scan_special_sequences_and_deterministic_top_k():
    # Consecutive BOS, internal BOS, no initial BOS, and token 0 as a real continuation when bos != 0.
    sequences = [
        [BOS, BOS, BOS, 5, 6, BOS, BOS, 5, 6, 5, 6],
        [5, 6, 7, 5, 6, 8, 5, 6, 7, 5, 6],
        [BOS] * 200,
        [5] * 200,
    ]
    for seq in sequences:
        idx = torch.tensor([seq], dtype=torch.int64)
        y = torch.roll(idx, shifts=-1, dims=1)
        native_out = context_cache_scan_targets(idx, BOS, max_order=16, y=y, top_k=4)
        ref_out = scan_reference(idx, BOS, max_order=16, y=y, top_k=4)
        _assert_scan_equal(native_out, ref_out)

    # Verify exact analytical counts on [5] * 200.
    ones = torch.full((1, 200), 5, dtype=torch.int64)
    order, total, top, types, tp, ct, cp = context_cache_scan_targets(ones, BOS, max_order=16, y=ones, top_k=2)
    assert order[0, 0].item() == 0 and total[0, 0].item() == 0
    for t in range(1, 200):
        expected_order = min(16, t)
        expected_total = 1 if t < 16 else (t - 16 + 1)
        assert order[0, t].item() == expected_order
        assert total[0, t].item() == expected_total
        assert top[0, t].item() == expected_total
        assert types[0, t].item() == 1
        assert tp[0, t].item() == 1.0
        assert ct[0, t].tolist() == [5, 0]
        assert cp[0, t].tolist() == [1.0, 0.0]

    # Verify all-BOS emits all zeros.
    all_bos = torch.full((2, 200), BOS, dtype=torch.int64)
    order, total, top, types, tp, ct, cp = context_cache_scan_targets(all_bos, BOS, max_order=16, y=all_bos, top_k=3)
    assert (order == 0).all() and (total == 0).all() and (top == 0).all() and (types == 0).all()
    assert (tp == 0.0).all() and (ct == 0).all() and (cp == 0.0).all()

    # Token 0 as a genuine continuation when bos=999: ties break by ascending token ID, unused slots are (0, 0.0).
    seq_zero = torch.tensor([[999, 7, 3, 7, 0, 7, 0, 7, 3, 7, 2, 7]], dtype=torch.int64)
    order, total, top, types, _, ct, cp = context_cache_scan_targets(seq_zero, bos=999, max_order=4, y=None, top_k=4)
    assert order[0, -1].item() == 1
    assert total[0, -1].item() == 5
    assert top[0, -1].item() == 2
    assert types[0, -1].item() == 3
    # Counts after 7: {0: 2, 3: 2, 2: 1} -> sorted order: (0, 2/5), (3, 2/5), (2, 1/5), pad (0, 0.0).
    assert ct[0, -1].tolist() == [0, 3, 2, 0]
    assert torch.allclose(cp[0, -1], torch.tensor([0.4, 0.4, 0.2, 0.0]), atol=1e-7)

    # Edge cases: y=None, top_k=0, max_order=0, empty batch/length.
    o, tot, tp_cnt, ty, tp, ct, cp = context_cache_scan_targets(seq_zero, bos=999, max_order=4, y=None, top_k=0)
    assert tp is None and ct is None and cp is None
    assert torch.equal(o, order) and torch.equal(tot, total)
    _assert_scan_equal(
        context_cache_scan_targets(seq_zero, bos=999, max_order=0, y=seq_zero, top_k=2),
        scan_reference(seq_zero, bos=999, max_order=0, y=seq_zero, top_k=2),
    )
    empty = torch.empty((0, 5), dtype=torch.int64)
    _assert_scan_equal(
        context_cache_scan_targets(empty, BOS, max_order=4, y=empty, top_k=2),
        scan_reference(empty, BOS, max_order=4, y=empty, top_k=2),
    )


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

    # Two documents separated by internal BOS at index 6.
    doc_a1 = [BOS, 5, 6, 7, 5, 6]
    doc_a2 = [BOS, 9, 10, 11, 12, 13]
    doc_b = [BOS, 5, 6, 7, 5, 6]

    x1 = torch.tensor([doc_a1 + doc_b], dtype=torch.int64)
    x2 = torch.tensor([doc_a2 + doc_b], dtype=torch.int64)
    y = torch.tensor([[5, 6, 7, 5, 6, 7, 5, 6, 7, 5, 6, 7]], dtype=torch.int64)

    s1 = context_cache_scan_targets(x1, BOS, max_order=8, y=y, top_k=4)
    s2 = context_cache_scan_targets(x2, BOS, max_order=8, y=y, top_k=4)
    # Everything in the second document (indices >= 6) must be identical regardless of the first document.
    for a, b in zip(s1, s2):
        assert torch.equal(a[:, 6:], b[:, 6:])

    # Specifically: right after internal BOS, "5" (idx 7) and "6" (idx 8) must NOT match doc_a1's "5 6 -> 7".
    order = s1[0][0].tolist()
    assert order[6] == 0  # BOS itself
    assert order[7] == 0  # "5" first time in doc_b
    assert order[8] == 0  # "6" first time in doc_b
    assert order[9] == 0  # "7" first time in doc_b
    # Within doc_b, repeats DO match: at idx 10 ("5") matches "5 -> 6", at idx 11 ("5, 6") matches "5 6 -> 7".
    assert order[10] == 1
    assert s1[4][0, 10].item() == 1.0  # y[10] == 6 matches doc_b's 5 -> 6
    assert order[11] == 2
    assert s1[4][0, 11].item() == 1.0  # y[11] == 7 matches doc_b's 5 6 -> 7

    # Also verify mix_logprobs isolates doc_b from doc_a when given identical base_logp on doc_b.
    torch.manual_seed(7)
    base_logp = F.log_softmax(torch.randn(1, len(doc_a1) + len(doc_b), vocab), dim=-1)
    lam1 = predictor.gate_table.weights_tensor(s1[0], s1[1], s1[2])
    lam2 = predictor.gate_table.weights_tensor(s2[0], s2[1], s2[2])
    m1 = context_cache_mix_logprobs(x1, lam1, base_logp, BOS, max_order=8)
    m2 = context_cache_mix_logprobs(x2, lam2, base_logp, BOS, max_order=8)
    assert torch.equal(m1[:, 6:], m2[:, 6:])
    # On BOS and unmatched positions in doc_b, output equals base_logp exactly.
    assert torch.equal(m1[:, 6:10], base_logp[:, 6:10])


@pytest.mark.parametrize(
    "gate_table",
    [
        GateTable(max_order=8, max_weight=0.55, gates=None),
        GateTable(
            max_order=8,
            max_weight=0.45,
            gates={"1,0,2": 0.15, "2,0,2": 0.35, "3,0,2": 0.70, "2,1,1": 0.25},
        ),
    ],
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

    # 1. Full distribution vs target losses (including -1 masking and reductions).
    valid = y != -1
    gathered = -full_logp.gather(-1, y.clamp(min=0)[..., None])[..., 0]
    expected_none = torch.where(valid, gathered, torch.zeros_like(gathered)).reshape(-1)
    assert torch.allclose(losses_none, expected_none, atol=1e-5)
    assert (losses_none[~valid.reshape(-1)] == 0.0).all()
    assert torch.allclose(loss_sum, losses_none.sum(), atol=1e-5)
    assert torch.allclose(loss_mean, losses_none.sum() / valid.sum(), atol=1e-5)

    # 2. Full distribution vs next_token_logprobs at every prefix of row 0.
    row0 = x[0].tolist()
    for t in range(len(row0)):
        prefix_lp = predictor.next_token_logprobs(row0[: t + 1])
        assert torch.allclose(prefix_lp, full_logp[0, t], atol=1e-5)

    # 3. Full distribution vs IncrementalSuffixCache + mix_vector_logprobs at every position.
    order, total, top, _, _, _, _ = context_cache_scan_targets(x, BOS, max_order=gate_table.max_order)
    feats_batch = cache_features(order, total, top, gate_table.max_order)
    for b in range(x.shape[0]):
        cache = IncrementalSuffixCache(max_order=gate_table.max_order, bos=BOS)
        snapshots = []
        for t in range(x.shape[1]):
            state = cache.advance(int(x[b, t].item()))
            snapshots.append((state, dict(state.counts)))
            w = gate_table.weight(state.order, state.total, state.top_count)
            vec_lp = mix_vector_logprobs(base_logp[b, t], w, state.counts, state.total)
            assert torch.allclose(vec_lp, full_logp[b, t], atol=1e-6)
            assert torch.equal(state.features(gate_table.max_order), feats_batch[b, t])
        # Verify earlier MatchState snapshots were never mutated by later advances.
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

    # Integration with real OnlineMixture forwarding `following`.
    gpt = _small_gpt(vocab=64)
    online = OnlineMixture(Mixture(gpt, [], Gate(32, [])), rate=0.2)
    wrapped = InContextCachePredictor(online, bos=BOS, gate_table=GateTable(max_order=8, max_weight=0.4))
    ox = torch.tensor([[BOS, 4, 5, 6, 4, 5, 6, 4, 5]], dtype=torch.long)
    oy = torch.tensor([[4, 5, 6, 4, 5, 6, 4, 5, -1]], dtype=torch.long)
    ofollowing = torch.tensor([[4, 5, 6, 4, -1, -1, -1, -1, -1]], dtype=torch.long)
    with torch.no_grad():
        o_full = wrapped(ox, following=ofollowing)
        o_loss = wrapped(ox, oy, reduction="none", following=ofollowing)
    valid = oy != -1
    expected = -o_full.gather(-1, oy.clamp(min=0)[..., None])[..., 0]
    assert torch.allclose(o_loss, torch.where(valid, expected, torch.zeros_like(expected)).reshape(-1), atol=1e-5)

    # max_context truncation: prefix of length 6 uses only the last 4 tokens.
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

    # Normal random distributions + extreme sharp distributions with -100.0 log-probs.
    logits = torch.randn(1, idx.shape[1], vocab)
    logits[:, :, :] = -100.0
    logits[:, :, 1] = 0.0  # token 1 gets ~1.0 probability; cache predicts 5/3/4 with -100 base logp!
    base_logp = F.log_softmax(logits, dim=-1)
    assert base_logp[0, 5, 5].item() <= -99.0

    for weight in (0.0, 0.25, 0.55, 0.9999999):
        lam = torch.full(idx.shape, weight, dtype=torch.float32)
        mixed = context_cache_mix_logprobs(idx, lam, base_logp, BOS, max_order=8)
        assert torch.isfinite(mixed).all()
        lse = torch.logsumexp(mixed.double(), dim=-1)
        assert torch.allclose(lse, torch.zeros_like(lse), atol=1e-5)

    # Differentiability of mix_target_nll across normal, zero-prob, extreme-nll, and masked positions.
    nll_base = torch.tensor([1.5, 2.3, 100.0, 4.0], dtype=torch.float32, requires_grad=True)
    lam = torch.tensor([0.3, 0.4, 0.5, 0.2], dtype=torch.float32, requires_grad=True)
    target_prob = torch.tensor([0.6, 0.0, 0.8, 0.5], dtype=torch.float32)
    valid = torch.tensor([True, True, True, False])

    out = mix_target_nll(nll_base, lam, target_prob, valid=valid)
    assert torch.isfinite(out).all()
    assert out[3].item() == 0.0
    # Extreme nll_base=100 -> dominated by lam*target_prob = 0.4 -> -log(0.4).
    assert math.isclose(out[2].item(), -math.log(0.4), rel_tol=1e-5)
    out.sum().backward()
    assert nll_base.grad is not None and lam.grad is not None
    assert torch.isfinite(nll_base.grad).all() and torch.isfinite(lam.grad).all()
    assert nll_base.grad[3].item() == 0.0 and lam.grad[3].item() == 0.0
    # Analytical check at index 1 (target_prob == 0): dL/dnll = 1, dL/dlam = 1/(1 - 0.4).
    assert math.isclose(nll_base.grad[1].item(), 1.0, rel_tol=1e-5)
    assert math.isclose(lam.grad[1].item(), 1.0 / 0.6, rel_tol=1e-5)

    # Finite-difference gradient check at interior point (lam=0.3, nll=1.5, target_prob=0.6).
    eps = 1e-4
    f_plus_nll = mix_target_nll(torch.tensor([1.5 + eps]), torch.tensor([0.3]), torch.tensor([0.6])).item()
    f_minus_nll = mix_target_nll(torch.tensor([1.5 - eps]), torch.tensor([0.3]), torch.tensor([0.6])).item()
    assert math.isclose(nll_base.grad[0].item(), (f_plus_nll - f_minus_nll) / (2 * eps), rel_tol=1e-3)
    f_plus_lam = mix_target_nll(torch.tensor([1.5]), torch.tensor([0.3 + eps]), torch.tensor([0.6])).item()
    f_minus_lam = mix_target_nll(torch.tensor([1.5]), torch.tensor([0.3 - eps]), torch.tensor([0.6])).item()
    assert math.isclose(lam.grad[0].item(), (f_plus_lam - f_minus_lam) / (2 * eps), rel_tol=1e-3)

    # Zero-lam backward produces finite gradients (no 0 * inf = NaN).
    nll0 = torch.tensor([2.0, 3.0], requires_grad=True)
    lam0 = torch.tensor([0.0, 0.0], requires_grad=True)
    mix_target_nll(nll0, lam0, torch.tensor([0.5, 0.0])).sum().backward()
    assert torch.isfinite(nll0.grad).all() and torch.isfinite(lam0.grad).all()


def test_gate_table_vectorization_persistence_and_fit_gates(tmp_path):
    # Validation checks.
    with pytest.raises(ValueError):
        GateTable(max_order=0)
    with pytest.raises(ValueError):
        GateTable(max_weight=-0.1)
    with pytest.raises(ValueError):
        GateTable(max_weight=1.0)
    with pytest.raises(ValueError):
        GateTable(gates={"1,0,2": 1.0})
    with pytest.raises(ValueError):
        GateTable(gates={"1,0,2": float("nan")})

    # Scalar weight() vs vectorized weights_tensor() across all buckets.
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
        gate_key(8, 8, 8): 0.80,  # exceeds max_weight=0.50 -> must be capped at 0.50
        gate_key(15, 8, 4): 0.30,
    }
    custom_tbl = GateTable(max_order=16, max_weight=0.50, gates=custom_gates)
    vec_custom = custom_tbl.weights_tensor(orders, totals, tops)
    for i in range(len(orders)):
        expected = custom_tbl.weight(int(orders[i]), int(totals[i]), int(tops[i]))
        assert expected <= 0.50
        assert math.isclose(vec_custom[i].item(), expected, abs_tol=1e-7)
    assert math.isclose(custom_tbl.weight(8, 8, 8), 0.50, abs_tol=1e-12)

    # JSON save/load round-trip (both analytical default and explicit gates) and override cap enforcement.
    default_path = tmp_path / "default_gates.json"
    default_tbl.save(default_path)
    assert GateTable.load(default_path) == default_tbl

    path = tmp_path / "subdir" / "gates.json"
    custom_tbl.save(path)
    loaded = GateTable.load(path)
    assert loaded == custom_tbl
    capped = GateTable.load(path, max_order=12, max_weight=0.25)
    assert capped.max_order == 12
    assert capped.max_weight == 0.25
    assert math.isclose(capped.weight(8, 8, 8), 0.25, abs_tol=1e-12)
    assert (capped.weights_tensor(orders, totals, tops) <= 0.25 + 1e-7).all()

    # fit_gates reduces NLL on repetitive synthetic sequences and respects max_weight.
    vocab = 32
    pattern = [4, 7, 11, 15, 19, 23]
    seq = [BOS] + pattern * 8
    x = torch.tensor([seq[:-1]], dtype=torch.int64)
    y = torch.tensor([seq[1:]], dtype=torch.int64)
    base_prob = 1.0 / vocab  # weak uniform base model
    order, total, top, _, target_prob, _, _ = context_cache_scan_targets(x, BOS, max_order=DEFAULT_MAX_ORDER, y=y)
    observations = []
    for t in range(x.shape[1]):
        o, tot, tp_cnt = int(order[0, t]), int(total[0, t]), int(top[0, t])
        if o > 0 and tot > 0:
            observations.append((gate_key(o, tot, tp_cnt), base_prob, float(target_prob[0, t].item())))

    fitted = fit_gates(observations, max_weight=DEFAULT_MAX_WEIGHT)
    assert fitted
    assert all(0.0 <= w <= DEFAULT_MAX_WEIGHT for w in fitted.values())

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
        scan = context_cache_scan_targets(idx, BOS, max_order=max_order, y=y, top_k=4)
        mixed = context_cache_mix_logprobs(idx, lam, base_logp, BOS, max_order=max_order)
        return scan, mixed

    sequential = [run_job(job) for job in jobs]
    with ThreadPoolExecutor(max_workers=8) as pool:
        concurrent = list(pool.map(run_job, jobs))

    for (seq_scan, seq_mix), (con_scan, con_mix) in zip(sequential, concurrent):
        _assert_scan_equal(con_scan, seq_scan)
        assert torch.equal(con_mix, seq_mix)
