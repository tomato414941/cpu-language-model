import argparse
from concurrent.futures import ThreadPoolExecutor
import math
import sys
import types

import numpy as np
import pytest
import torch

import learn
import score
from count_table import (
    COUNT_OUTPUT_FEATURES,
    DEFAULT_COUNT_OUTPUT_MAX_WEIGHT,
    ORDERS,
    CountTable,
    build_from_tokens,
    count_output_features,
    mix_count_logprobs,
    mix_count_target_logprob_step,
    mix_count_target_nll,
    normalize_count_probs,
    normalize_count_probs_and_features_step,
)
from gpt import GPT, GPTConfig
from in_context_cache import GateTable, InContextCachePredictor
from learn import build, save_scored, spread
from parts import Gate
from write import Reader, write

BOS = 0


def _build_args(**overrides):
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
        count_table=None,
        count_output=False,
        count_output_max_weight=None,
    )
    base.update(overrides)
    return argparse.Namespace(**base)


def _quantization_overshoot_stream(vocab=64, bos=BOS):
    """Stream with 3 equal continuations (1/3 each -> quantized 2^(-25/16) = 0.33856 -> sum = 1.0157 > 1.0)
    AND deterministic multi-order repeats where the same token hits orders 0..5 simultaneously."""
    blocks = []
    # 3 equal continuations after [bos, 10, 11, 12, 13]: tokens 20, 21, 22 each appear 10 times (p = 1/3 -> sum > 1.0).
    for _ in range(10):
        for nxt in (20, 21, 22):
            blocks.append(np.array([bos, 10, 11, 12, 13, nxt, 30, 31], dtype=np.uint16))
    # Dominant repeated token 5 following [bos, 5, 6, 7, 8, 9] so token 5 appears in orders 0, 1, 2, 3, 4, 5.
    for _ in range(25):
        blocks.append(np.array([bos, 5, 6, 7, 8, 9, 5, 5, 5], dtype=np.uint16))
    # Also make token 0 (BOS) appear as a genuine next token after [bos, 40, 41, 42] to test tok==0 overlap with misses.
    for _ in range(12):
        blocks.append(np.array([bos, 40, 41, 42, bos], dtype=np.uint16))
    return np.concatenate(blocks)


def _make_table(tmp_path, vocab=64, bos=BOS, name="count_tbl"):
    stream = _quantization_overshoot_stream(vocab=vocab, bos=bos)
    table_dir = tmp_path / name
    build_from_tokens(stream, table_dir, vocab=vocab, bos=bos, floor=4, parts=2, workers=1)
    return CountTable(table_dir), table_dir, stream


def _small_count_output_gpt(table, vocab=64, **cfg_overrides):
    torch.manual_seed(0)
    cfg = dict(
        sequence_len=64,
        vocab_size=vocab,
        n_layer=2,
        n_embd=32,
        short_window=8,
        train_length=16,
        head_group=16,
        count_table=True,
        count_output=True,
        count_output_max_weight=DEFAULT_COUNT_OUTPUT_MAX_WEIGHT,
    )
    cfg.update(cfg_overrides)
    model = GPT(GPTConfig(**cfg))
    model.init_weights()
    with torch.no_grad():
        for block in model.transformer.h:
            block.attn.c_proj.weight.normal_(0, 0.1)
            block.mlp.c_proj.weight.normal_(0, 0.1)
            if hasattr(block.attn, "average_weights"):
                block.attn.average_weights.normal_(0, 0.4)
                block.attn.temporal.normal_(0, 0.4)
        if model.pairs is not None:
            model.pairs.weight.normal_(0, 0.4)
        model.lm_head.router.weight.normal_(0, 0.2)
        for tail in model.lm_head.tails:
            tail.weight.normal_(0, 0.2)
        model.count_out_gate.weight.normal_(0, 0.15)
        model.count_out_gate.bias.copy_(torch.tensor([0.8, 0.2, 0.3, 0.5, 0.7, 0.9, 1.1]))
        if model.in_context_gate is not None:
            model.in_context_resid_gates.fill_(0.2)
            model.in_context_gate.weight.normal_(0, 0.15)
            model.in_context_gate.bias.fill_(0.4)
    model.count = table
    return model


def test_normalize_count_probs_and_pure_mixture_math_overshoot_duplicates_and_gradcheck():
    # 1. Quantization overshoot (sum > 1.0) is strictly renormalized; valid sums <= 1.0 are untouched.
    raw_probs = torch.tensor(
        [
            [0.35, 0.35, 0.35, 0.0],  # sum = 1.05 > 1.0 -> must rescale
            [0.60, 0.50, 0.25, 0.10],  # sum = 1.45 > 1.0 -> must rescale
            [0.40, 0.30, 0.20, 0.0],  # sum = 0.90 <= 1.0 -> unchanged
            [0.0, 0.0, 0.0, 0.0],  # all-miss order -> 0.0
            [1.0, 0.0, 0.0, 0.0],  # exact 1.0 -> unchanged
            [0.33856, 0.33856, 0.33856, 0.0],  # realistic score_levels() 3x(1/3) overshoot
        ],
        dtype=torch.float32,
    )
    p_norm, S = normalize_count_probs(raw_probs)
    assert (S >= 0.0).all() and (S <= 1.0).all()
    assert torch.allclose(S, p_norm.sum(dim=-1), atol=1e-15, rtol=0)
    assert torch.allclose(S[0], torch.tensor(1.0, dtype=torch.float64), atol=1e-12)
    assert torch.allclose(S[1], torch.tensor(1.0, dtype=torch.float64), atol=1e-12)
    assert torch.allclose(S[5], torch.tensor(1.0, dtype=torch.float64), atol=1e-12)
    assert torch.allclose(p_norm[2], raw_probs[2].double(), atol=1e-12)
    assert torch.equal(p_norm[3], torch.zeros(4, dtype=torch.float64))

    feats = count_output_features(p_norm, S)
    assert feats.shape == (COUNT_OUTPUT_FEATURES,) and feats.dtype == torch.float32
    for o in range(ORDERS):
        assert math.isclose(float(feats[2 * o]), float(S[o]), abs_tol=1e-6)
        assert math.isclose(float(feats[2 * o + 1]), float(p_norm[o].max()), abs_tol=1e-6)

    # 2. Exact normalization and target-NLL vs full-vocab parity with:
    #    - duplicate token 7 across ALL 6 orders AND twice within order 1
    #    - token 0 as both real candidate in order 0 and unused placeholder (prob 0) in order 3
    #    - quantization overshoot in multiple orders
    vocab = 32
    toks = torch.tensor(
        [
            [
                [
                    [7, 0, 3, 4],  # order 0: token 7 + genuine token 0
                    [7, 7, 5, 0],  # order 1: duplicate token 7 within same order + miss slot tok 0
                    [7, 6, 8, 9],  # order 2: token 7 again
                    [0, 0, 0, 0],  # order 3: all misses (tok 0, prob 0)
                    [7, 11, 12, 13],  # order 4: token 7 again
                    [7, 3, 14, 15],  # order 5: token 7 + token 3 again
                ],
                [
                    [7, 2, 3, 4],
                    [0, 0, 0, 0],
                    [0, 0, 0, 0],
                    [0, 0, 0, 0],
                    [0, 0, 0, 0],
                    [0, 0, 0, 0],
                ],
            ]
        ],
        dtype=torch.int64,
    )
    probs = torch.tensor(
        [
            [
                [
                    [0.45, 0.35, 0.30, 0.0],  # sum = 1.10 > 1.0
                    [0.25, 0.25, 0.20, 0.0],  # duplicate 7 sums to 0.50
                    [0.34, 0.34, 0.34, 0.0],  # sum = 1.02 > 1.0
                    [0.0, 0.0, 0.0, 0.0],
                    [0.80, 0.10, 0.05, 0.05],
                    [0.50, 0.50, 0.10, 0.0],  # sum = 1.10 > 1.0
                ],
                [
                    [0.30, 0.20, 0.10, 0.0],
                    [0.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0],
                ],
            ]
        ],
        dtype=torch.float32,
    )
    p_n, S_n = normalize_count_probs(probs)
    torch.manual_seed(3)
    base_logp = torch.log_softmax(torch.randn(1, 2, vocab, dtype=torch.float64), dim=-1)
    alpha = torch.tensor([[[0.12, 0.10, 0.14, 0.15, 0.16, 0.18], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]], dtype=torch.float64)

    mixed_lp_nograd = mix_count_logprobs(base_logp, alpha, toks, p_n, S_n)
    assert torch.allclose(torch.logsumexp(mixed_lp_nograd, dim=-1), torch.zeros(1, 2, dtype=torch.float64), atol=1e-12)

    # Check every single vocab token matches mix_count_target_nll and scalar step fast path
    for t_pos in range(2):
        p_step, S_step, f_step = normalize_count_probs_and_features_step(probs[:, t_pos : t_pos + 1])
        assert torch.allclose(p_step, p_n[:, t_pos : t_pos + 1], atol=1e-15)
        assert torch.allclose(S_step, S_n[:, t_pos : t_pos + 1], atol=1e-15)
        assert torch.equal(f_step, count_output_features(p_n[:, t_pos : t_pos + 1], S_n[:, t_pos : t_pos + 1]))
    for v in range(vocab):
        tgt = torch.full((1, 2), v, dtype=torch.int64)
        nll_base = -base_logp[..., v]
        nll_mix = mix_count_target_nll(nll_base, alpha, toks, p_n, S_n, tgt)
        assert torch.allclose(nll_mix, -mixed_lp_nograd[..., v], atol=1e-12), v
        for t_pos in range(2):
            lp_step = mix_count_target_logprob_step(
                float(base_logp[0, t_pos, v].item()),
                alpha[:, t_pos : t_pos + 1],
                toks[:, t_pos : t_pos + 1],
                p_n[:, t_pos : t_pos + 1],
                S_n[:, t_pos : t_pos + 1],
                v,
            )
            assert math.isclose(lp_step, float(mixed_lp_nograd[0, t_pos, v].item()), rel_tol=0.0, abs_tol=1e-12), (t_pos, v)

    # Check -inf base logprob edge case: unmatched token returns -inf (not NaN); matched token returns finite COUNT term.
    lp_inf_unmatched = mix_count_target_logprob_step(
        -math.inf, alpha[:, :1], toks[:, :1], p_n[:, :1], S_n[:, :1], 29
    )
    assert lp_inf_unmatched == -math.inf
    lp_inf_matched = mix_count_target_logprob_step(
        -math.inf, alpha[:, :1], toks[:, :1], p_n[:, :1], S_n[:, :1], 7
    )
    expected_matched_prob = float((alpha[0, 0] * (p_n[0, 0] * (toks[0, 0] == 7)).sum(dim=-1)).sum().item())
    assert math.isclose(lp_inf_matched, math.log(expected_matched_prob), rel_tol=0.0, abs_tol=1e-12)

    # Check 1D (V,) shape matches batch slice identically
    lp_1d = mix_count_logprobs(base_logp[0, 0], alpha[0, 0], toks[0, 0], p_n[0, 0], S_n[0, 0])
    assert torch.allclose(lp_1d, mixed_lp_nograd[0, 0], atol=1e-12)

    # Check differentiable full-vocab path matches no-grad path and passes torch.autograd.gradcheck!
    # Include: matched duplicate token (7), unmatched token (29), ignored target (-1), and alpha == 0.
    base_req = base_logp.clone().requires_grad_(True)
    alpha_req = torch.tensor(
        [[[0.10, 0.08, 0.12, 0.05, 0.15, 0.14], [0.0, 0.1, 0.05, 0.0, 0.0, 0.0]]],
        dtype=torch.float64,
        requires_grad=True,
    )
    mixed_lp_grad = mix_count_logprobs(base_req, alpha_req, toks, p_n, S_n)
    assert torch.allclose(mixed_lp_grad.detach(), mix_count_logprobs(base_logp, alpha_req.detach(), toks, p_n, S_n), atol=1e-12)

    targets_test = torch.tensor([[7, 29]], dtype=torch.int64)
    assert torch.autograd.gradcheck(
        lambda b, a: mix_count_target_nll(-b.gather(-1, targets_test[..., None])[..., 0], a, toks, p_n, S_n, targets_test),
        (base_req, alpha_req),
        eps=1e-6,
        atol=1e-5,
    )
    assert torch.autograd.gradcheck(
        lambda b, a: -mix_count_logprobs(b, a, toks, p_n, S_n).gather(-1, targets_test[..., None])[..., 0],
        (base_req, alpha_req),
        eps=1e-6,
        atol=1e-5,
    )

    # Ignored targets (-1) produce zero loss and strictly zero gradient.
    targets_ign = torch.tensor([[-1, 29]], dtype=torch.int64)
    b_ign = base_logp.clone().requires_grad_(True)
    a_ign = alpha_req.detach().clone().requires_grad_(True)
    nll_ign = mix_count_target_nll(
        -b_ign.gather(-1, targets_ign.clamp_min(0)[..., None])[..., 0], a_ign, toks, p_n, S_n, targets_ign
    )
    assert float(nll_ign[0, 0].item()) == 0.0
    nll_ign.sum().backward()
    assert torch.equal(b_ign.grad[0, 0], torch.zeros(vocab, dtype=torch.float64))
    assert torch.equal(a_ign.grad[0, 0], torch.zeros(ORDERS, dtype=torch.float64))
    assert torch.isfinite(a_ign.grad[0, 1]).all() and a_ign.grad[0, 1].abs().sum() > 0

    # Right-derivative at alpha == 0 is exact and finite (no 0/0 NaN).
    a_zero = torch.zeros(1, 2, ORDERS, dtype=torch.float64, requires_grad=True)
    nll_z = mix_count_target_nll(-base_logp.gather(-1, targets_test[..., None])[..., 0], a_zero, toks, p_n, S_n, targets_test)
    nll_z.sum().backward()
    assert torch.isfinite(a_zero.grad).all()
    eps = 1e-7
    for o in range(ORDERS):
        a_plus = torch.zeros(1, 2, ORDERS, dtype=torch.float64)
        a_plus[0, 0, o] = eps
        fd = (
            mix_count_target_nll(-base_logp.gather(-1, targets_test[..., None])[..., 0], a_plus, toks, p_n, S_n, targets_test)[0, 0]
            - nll_z[0, 0].detach()
        ) / eps
        assert math.isclose(float(a_zero.grad[0, 0, o]), float(fd), rel_tol=1e-4, abs_tol=1e-5)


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
            attention_local=True,
            mlp_shift=True,
            head_slope=True,
            output_spelling=True,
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
    ids=["attention", "hybrid-pairs-findings", "exits-and-loops"],
)
def test_gpt_count_output_normalization_parity_causality_single_lookup_and_step(tmp_path, arch):
    vocab = 64
    table, _, stream = _make_table(tmp_path, vocab=vocab)

    # Confirm the real built table genuinely exhibits BOTH quantization overshoot (S > 1.0) AND multi-order duplicates!
    probe_x = torch.tensor(
        [
            [BOS, 10, 11, 12, 13, 20, 30, 31, BOS, 5, 6, 7, 8, 9, 5, 5, BOS, 40, 41, 42],
            [BOS, 5, 6, 7, 8, 9, 5, 5, BOS, 10, 11, 12, 13, 21, 30, 31, BOS, 1, 2, 3],
        ],
        dtype=torch.long,
    )
    raw_toks, raw_probs = table.candidates(probe_x, raw=True)
    assert float(raw_probs.sum(dim=-1).max()) > 1.0  # real quantization overshoot at [bos, 10, 11, 12, 13]
    # At pos 13 (token 9 after [bos, 5, 6, 7, 8, 9]), token 5 appears in multiple orders 0..5.
    assert int((raw_toks[0, 13] == 5).any(dim=-1).sum()) >= 5

    model = _small_count_output_gpt(table, vocab=vocab, **arch).eval()
    if model.lm_head.places is not None:
        with torch.no_grad():
            model.lm_head.places.copy_(torch.randperm(vocab, generator=torch.Generator().manual_seed(11)))
    assert model.steps() is True

    y = torch.roll(probe_x, shifts=-1, dims=1)
    y[0, 5] = -1
    y[1, -1] = -1

    with torch.no_grad():
        full_lp, full_h = model(probe_x, hidden=True)
        assert torch.allclose(full_h, model.states(probe_x), atol=1e-6)
        losses_none = model(probe_x, y, reduction="none")
        loss_sum = model(probe_x, y, reduction="sum")
        loss_mean = model(probe_x, y, reduction="mean")

    # 1. Exact normalization: |logsumexp(logp) - 0| < 1e-5 at every position.
    lse = torch.logsumexp(full_lp.double(), dim=-1)
    assert torch.allclose(lse, torch.zeros_like(lse), atol=1e-5)

    # 2. Exact __call__ NLL vs forward(x) full logprobs parity (atol < 1e-5).
    valid = y != -1
    gathered = -full_lp.gather(-1, y.clamp_min(0)[..., None])[..., 0]
    expected_none = torch.where(valid, gathered, torch.zeros_like(gathered)).reshape(-1)
    assert torch.allclose(losses_none, expected_none, atol=1e-5)
    assert (losses_none[~valid.reshape(-1)] == 0.0).all()
    assert torch.allclose(loss_sum, losses_none.sum(), atol=1e-5)
    assert torch.allclose(loss_mean, losses_none.sum() / valid.sum(), atol=1e-5)

    # 3. Strict causality: mutating future tokens >= split leaves prefix NLL and logprobs unchanged.
    for split in (1, 5, 13):
        x_mut = probe_x.clone()
        x_mut[:, split:] = (x_mut[:, split:] + 13) % (vocab - 1) + 1
        y_mut = y.clone()
        y_mut[:, split:] = (y_mut[:, split:] + 7) % (vocab - 1) + 1
        with torch.no_grad():
            assert torch.allclose(model(probe_x)[:, :split], model(x_mut)[:, :split], atol=1e-5)
            l1 = model(probe_x, y, reduction="none").view(probe_x.shape)
            l2 = model(x_mut, y_mut, reduction="none").view(probe_x.shape)
            assert torch.allclose(l1[:, :split], l2[:, :split], atol=1e-5)

    # 4. Cached GPT.step() vs whole-row forward() AND next_token_logprobs exact parity (atol < 1e-5).
    row0 = probe_x[0].tolist()
    cache = {}
    with torch.no_grad():
        for t, tok in enumerate(row0):
            step_lp, step_h = model.step(tok, cache)
            prefix_lp = model.next_token_logprobs(row0[: t + 1])
            assert torch.allclose(step_lp, full_lp[0, t], atol=1e-5), t
            assert torch.allclose(step_h, full_h[0, t], atol=1e-5), t
            assert torch.allclose(prefix_lp, full_lp[0, t], atol=1e-5), t
            assert math.isclose(float(torch.logsumexp(step_lp.double(), dim=-1)), 0.0, abs_tol=1e-5)


def test_gpt_count_output_stacked_with_in_context_cache_forward_step_and_training(tmp_path):
    vocab = 64
    table, _, _ = _make_table(tmp_path, vocab=vocab)
    model = _small_count_output_gpt(
        table,
        vocab=vocab,
        n_layer=4,
        attention_dim=24,
        mixers="MAMA",
        mlp="swiglu",
        mlp_hidden=16,
        pair_buckets=(61, 67),
        in_context_cache=True,
        in_context_order=8,
        in_context_bos=BOS,
        in_context_max_weight=0.55,
    )
    assert model.steps() is True

    x = torch.tensor(
        [
            [BOS, 10, 11, 12, 13, 20, 10, 11, 12, 13, 20, BOS, 5, 6, 7, 8, 9, 5, 6, 7],
            [BOS, 5, 6, 7, 8, 9, 5, 6, 7, 8, 9, 5, BOS, 40, 41, 42, BOS, 10, 11, 12],
        ],
        dtype=torch.long,
    )
    y = torch.roll(x, shifts=-1, dims=1)
    y[0, 3] = -1
    y[1, -1] = -1

    model.eval()
    with torch.no_grad():
        full_lp, full_h = model(x, hidden=True)
        lse = torch.logsumexp(full_lp.double(), dim=-1)
        assert torch.allclose(lse, torch.zeros_like(lse), atol=1e-5)

        nll = model(x, y, reduction="none").view(x.shape)
        valid = y != -1
        expected = torch.where(valid, -full_lp.gather(-1, y.clamp_min(0)[..., None])[..., 0], torch.zeros_like(nll))
        assert torch.allclose(nll, expected, atol=1e-5)

        for row, expected_row, expected_h in zip(x, full_lp, full_h):
            cache = {}
            for t, tok in enumerate(row.tolist()):
                step_lp, step_h = model.step(tok, cache)
                assert torch.allclose(step_lp, expected_row[t], atol=1e-5), t
                assert torch.allclose(step_h, expected_h[t], atol=1e-5), t
                assert math.isclose(float(torch.logsumexp(step_lp.double(), dim=-1)), 0.0, abs_tol=1e-5)

    model.train()
    train_none = model(x, y, reduction="none")
    train_sum = model(x, y, reduction="sum")
    train_mean = model(x, y, reduction="mean")
    assert torch.allclose(train_none.detach().view(x.shape), expected, atol=1e-5)
    assert (train_none.detach()[~valid.reshape(-1)] == 0.0).all()
    assert torch.allclose(train_sum.detach(), train_none.detach().sum(), atol=1e-5)
    assert torch.allclose(train_mean.detach(), train_none.detach().sum() / valid.sum(), atol=1e-5)

    train_mean.backward()
    grads_stacked = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    for name in (
        "count_gates",
        "count_out_gate.weight",
        "count_out_gate.bias",
        "in_context_resid_gates",
        "in_context_gate.weight",
        "in_context_gate.bias",
        "lm_head.router.weight",
    ):
        assert name in grads_stacked and torch.isfinite(grads_stacked[name]).all() and grads_stacked[name].abs().sum() > 0, name
    model.zero_grad(set_to_none=True)

    def _dense(t):
        return t.to_dense() if t.is_sparse else t

    ref_backbone = GPT(model.config).train()
    ref_backbone.load_state_dict(model.state_dict())
    ref_backbone.count = table
    ref_backbone.lm_head(ref_backbone.states(x), y, reduction="mean").backward()
    grads_own = {name: p.grad.clone() for name, p in ref_backbone.named_parameters() if p.grad is not None}
    gate_prefixes = ("count_out_gate.", "in_context_gate.")
    backbone_stacked = {k: v for k, v in grads_stacked.items() if not k.startswith(gate_prefixes)}
    assert backbone_stacked.keys() == grads_own.keys()
    for name in grads_own:
        assert torch.allclose(_dense(backbone_stacked[name]), _dense(grads_own[name]), atol=1e-6, rtol=1e-5), name

    # in_context_max_weight=0.0 disables only the output mix while keeping x_head and in_context_resid_gates identical.
    count_only = GPT(GPTConfig(**{**model.config.__dict__, "in_context_max_weight": 0.0})).train()
    count_only.load_state_dict(model.state_dict())
    count_only.count = table
    co_lp = count_only(x)
    ((-co_lp.gather(-1, y.clamp_min(0)[..., None])[..., 0] * valid).sum() / valid.sum()).backward()
    for name in ("count_out_gate.weight", "count_out_gate.bias"):
        co_grad = dict(count_only.named_parameters())[name].grad
        assert torch.allclose(grads_stacked[name], co_grad, atol=1e-4, rtol=1e-3), name

    stacked_full_lp = model(x)
    ((-stacked_full_lp.gather(-1, y.clamp_min(0)[..., None])[..., 0] * valid).sum() / valid.sum()).backward()
    grads_full = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    for name in ("in_context_gate.weight", "in_context_gate.bias"):
        assert torch.allclose(grads_stacked[name], grads_full[name], atol=1e-4, rtol=1e-3), name
    # Coupled full-vocab grads diverge on upstream stages, proving the decoupling parity checks above are non-vacuous.
    assert not torch.allclose(grads_stacked["lm_head.router.weight"], grads_full["lm_head.router.weight"], atol=1e-4)
    assert not torch.allclose(grads_stacked["count_out_gate.bias"], grads_full["count_out_gate.bias"], atol=1e-4)
    model.zero_grad(set_to_none=True)

    stacked64 = GPT(model.config).double().train()
    stacked64.load_state_dict({k: v.double() for k, v in model.state_dict().items()})
    stacked64.count = table
    stacked64(x, y, reduction="mean").backward()
    eps = 1e-6
    for param, coords in (
        (stacked64.in_context_gate.bias, [(0,)]),
        (stacked64.in_context_gate.weight, [(0, 0), (0, stacked64.config.n_embd + 1)]),
    ):
        analytic = param.grad.clone()
        with torch.no_grad():
            for idx_c in coords:
                orig = float(param[idx_c].item())
                param[idx_c] = orig + eps
                lp = float(stacked64(x, y, reduction="mean").item())
                param[idx_c] = orig - eps
                lm = float(stacked64(x, y, reduction="mean").item())
                param[idx_c] = orig
                fd = (lp - lm) / (2.0 * eps)
                assert math.isclose(float(analytic[idx_c].item()), fd, rel_tol=1e-4, abs_tol=1e-6), idx_c

    ign_losses = model(x, y, reduction="none")[~valid.reshape(-1)]
    assert (ign_losses == 0.0).all()
    ign_losses.sum().backward()
    for name, p in model.named_parameters():
        if p.grad is not None:
            g = _dense(p.grad)
            assert torch.equal(g, torch.zeros_like(g)), name
    model.zero_grad(set_to_none=True)

    all_ign = model(x, torch.full_like(y, -1), reduction="sum")
    assert float(all_ign.item()) == 0.0
    all_ign.backward()
    for name, p in model.named_parameters():
        if p.grad is not None:
            g = _dense(p.grad)
            assert torch.equal(g, torch.zeros_like(g)), name
    model.zero_grad(set_to_none=True)

    opt = model.setup_optimizer(
        unembedding_lr=0.008,
        embedding_lr=0.3,
        matrix_lr=0.05,
        weight_decay=0.0,
        adam_betas=(0.8, 0.95),
        scalar_lr=0.5,
    )
    loss = model(x, y)
    assert torch.isfinite(loss)
    loss.backward()
    opt.step()
    model.zero_grad(set_to_none=True)


def test_gpt_count_output_gradients_full_vocab_parity_bf16_and_training(tmp_path):
    vocab = 64
    table, _, stream = _make_table(tmp_path, vocab=vocab)
    model = _small_count_output_gpt(table, vocab=vocab).train()

    # Include matched positions (multi-order hits), unmatched target (count_target_prob == 0), and ignored target (-1).
    x = torch.tensor([[BOS, 10, 11, 12, 13, 5, 6, 7, 8, 9, 40, 41, 42]], dtype=torch.long)
    y = torch.tensor([[10, 11, 12, 13, 20, 6, 7, 8, 9, 5, 63, -1, 62]], dtype=torch.long)
    valid = y != -1

    # Confirm target 63 at pos 10 has count_target_prob == 0.
    rtoks, _ = table.candidates(x, raw=True)
    assert not bool((rtoks[0, 10] == 63).any())

    full_lp = model(x)
    assert full_lp.requires_grad
    expected_none = torch.where(
        valid, -full_lp.detach().gather(-1, y.clamp_min(0)[..., None])[..., 0], torch.zeros(x.shape)
    ).reshape(-1)
    train_none = model(x, y, reduction="none")
    train_sum = model(x, y, reduction="sum")
    train_mean = model(x, y, reduction="mean")
    assert torch.allclose(train_none.detach(), expected_none, atol=1e-5)
    assert (train_none.detach()[~valid.reshape(-1)] == 0.0).all()
    assert torch.allclose(train_sum.detach(), expected_none.sum(), atol=1e-5)
    assert torch.allclose(train_mean.detach(), expected_none.sum() / valid.sum(), atol=1e-5)
    model.eval()
    with torch.no_grad():
        assert torch.equal(model(x, y, reduction="none"), train_none.detach())
        assert torch.equal(model(x, y, reduction="sum"), train_sum.detach())
        assert torch.equal(model(x, y, reduction="mean"), train_mean.detach())
    model.train()

    loss_full = (-full_lp.gather(-1, y.clamp_min(0)[..., None])[..., 0] * valid).sum() / valid.sum()
    loss_full.backward()
    grads_full = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    assert grads_full["count_out_gate.weight"].abs().sum() > 0
    assert grads_full["count_out_gate.bias"].abs().sum() > 0
    assert grads_full["lm_head.router.weight"].abs().sum() > 0
    model.zero_grad(set_to_none=True)

    train_mean.backward()
    grads_target = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    for name in ("count_out_gate.weight", "count_out_gate.bias"):
        assert torch.allclose(grads_target[name], grads_full[name], atol=1e-4, rtol=1e-3), name

    plain_ct = GPT(GPTConfig(**{**model.config.__dict__, "count_output": False})).train()
    plain_ct.load_state_dict({k: v for k, v in model.state_dict().items() if not k.startswith("count_out_gate.")})
    plain_ct.count = table
    plain_ct(x, y, reduction="mean").backward()
    grads_plain = {name: p.grad.clone() for name, p in plain_ct.named_parameters() if p.grad is not None}
    backbone_target = {k: v for k, v in grads_target.items() if not k.startswith("count_out_gate.")}
    assert backbone_target.keys() == grads_plain.keys()
    for name in grads_plain:
        assert torch.allclose(backbone_target[name], grads_plain[name], atol=1e-6, rtol=1e-5), name
    # Active alpha genuinely changes coupled backbone gradients, proving the parity above is non-vacuous.
    assert not torch.allclose(grads_target["lm_head.router.weight"], grads_full["lm_head.router.weight"], atol=1e-4)
    model.zero_grad(set_to_none=True)

    ign_none = model(x, y, reduction="none")[~valid.reshape(-1)]
    assert (ign_none == 0.0).all()
    ign_none.sum().backward()
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.equal(p.grad, torch.zeros_like(p.grad)), name
    model.zero_grad(set_to_none=True)

    all_ign_loss = model(x, torch.full_like(y, -1), reduction="sum")
    assert float(all_ign_loss.item()) == 0.0
    all_ign_loss.backward()
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.equal(p.grad, torch.zeros_like(p.grad)), name
    model.zero_grad(set_to_none=True)

    model64 = _small_count_output_gpt(table, vocab=vocab).double().train()
    plain64 = GPT(GPTConfig(**{**model64.config.__dict__, "count_output": False})).double().train()
    plain64.load_state_dict({k: v for k, v in model64.state_dict().items() if not k.startswith("count_out_gate.")})
    plain64.count = table
    loss64 = model64(x, y, reduction="mean")
    loss64.backward()
    eps = 1e-6
    for param, coords in (
        (model64.count_out_gate.bias, [(0,), (1,), (3,), (6,)]),
        (model64.count_out_gate.weight, [(0, 0), (2, 10), (5, model64.config.n_embd + 2)]),
    ):
        analytic = param.grad.clone()
        assert torch.isfinite(analytic).all()
        with torch.no_grad():
            for idx_c in coords:
                orig = float(param[idx_c].item())
                param[idx_c] = orig + eps
                lp = float(model64(x, y, reduction="mean").item())
                param[idx_c] = orig - eps
                lm = float(model64(x, y, reduction="mean").item())
                param[idx_c] = orig
                fd = (lp - lm) / (2.0 * eps)
                assert math.isclose(float(analytic[idx_c].item()), fd, rel_tol=1e-4, abs_tol=1e-6), idx_c
    router_analytic = model64.lm_head.router.weight.grad.clone()
    with torch.no_grad():
        for idx_c in ((0, 0), (1, 5)):
            orig = float(plain64.lm_head.router.weight[idx_c].item())
            plain64.lm_head.router.weight[idx_c] = orig + eps
            lp = float(plain64(x, y, reduction="mean").item())
            plain64.lm_head.router.weight[idx_c] = orig - eps
            lm = float(plain64(x, y, reduction="mean").item())
            plain64.lm_head.router.weight[idx_c] = orig
            fd = (lp - lm) / (2.0 * eps)
            assert math.isclose(float(router_analytic[idx_c].item()), fd, rel_tol=1e-4, abs_tol=1e-6), idx_c

    # 3. CPU BF16 autocast: forward/target/step parity and finite backward.
    model.eval()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        with torch.no_grad():
            bf_full = model(x)
            bf_nll = model(x, y, reduction="none").view(x.shape)
            expected_bf = torch.where(valid, -bf_full.gather(-1, y.clamp_min(0)[..., None])[..., 0], torch.zeros_like(bf_nll))
            assert torch.allclose(bf_nll, expected_bf, atol=1e-5)
            cache = {}
            for t, tok in enumerate(x[0].tolist()):
                step_lp, _ = model.step(tok, cache)
                assert torch.allclose(step_lp, bf_full[0, t], atol=2e-2), t

    model.train()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        bf_loss = model(x, y)
    assert torch.isfinite(bf_loss)
    bf_loss.backward()
    assert model.count_out_gate.bias.grad is not None and torch.isfinite(model.count_out_gate.bias.grad).all()
    assert model.count_out_gate.weight.grad is not None and torch.isfinite(model.count_out_gate.weight.grad).all()
    model.zero_grad(set_to_none=True)

    # 4. Optimizer placement (AdamW small-param group, NOT Muon), FLOPs accounting, training loop & spread parity.
    plain = GPT(GPTConfig(sequence_len=64, vocab_size=vocab, n_layer=2, n_embd=32, short_window=8, train_length=16, head_group=16))
    assert model.estimate_flops(32) == plain.estimate_flops(32)
    opt_cfg = dict(
        unembedding_lr=0.008,
        embedding_lr=0.3,
        matrix_lr=0.05,
        weight_decay=0.2,
        adam_betas=(0.8, 0.95),
        scalar_lr=0.5,
    )
    opt = model.setup_optimizer(**opt_cfg)
    gate_groups = [
        g for g in opt.param_groups
        if any(p is model.count_out_gate.weight or p is model.count_out_gate.bias for p in g["params"])
    ]
    assert len(gate_groups) == 1
    assert gate_groups[0]["kind"] == "adamw"
    assert gate_groups[0]["lr"] == pytest.approx(0.5 * 0.01)
    assert gate_groups[0]["weight_decay"] == 0.0

    plain_step = GPT(GPTConfig(**{**model.config.__dict__, "count_output": False})).train()
    plain_step.load_state_dict({k: v for k, v in model.state_dict().items() if not k.startswith("count_out_gate.")})
    plain_step.count = table
    plain_opt = plain_step.setup_optimizer(**opt_cfg)

    train_batches = [torch.tensor(stream[i * 64 : (i + 1) * 64].astype(np.int64)).view(2, 32) for i in range(6)]
    eval_x = torch.tensor(stream[-64:].astype(np.int64)).view(2, 32)
    w_before = model.count_out_gate.weight.detach().clone()
    b_before = model.count_out_gate.bias.detach().clone()
    with torch.no_grad():
        init_train0_mix = model(train_batches[0][:, :-1], train_batches[0][:, 1:]).item()
        init_eval_mix = model(eval_x[:, :-1], eval_x[:, 1:]).item()
        init_eval_neural = plain_step(eval_x[:, :-1], eval_x[:, 1:]).item()
    for bx in train_batches:
        loss = model(bx[:, :-1], bx[:, 1:])
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()
        model.zero_grad(set_to_none=True)

        p_loss = plain_step(bx[:, :-1], bx[:, 1:])
        p_loss.backward()
        plain_opt.step()
        plain_step.zero_grad(set_to_none=True)

    model_params = dict(model.named_parameters())
    for name, p_plain in plain_step.named_parameters():
        assert torch.allclose(model_params[name].detach(), p_plain.detach(), atol=1e-6, rtol=1e-5), name
    with torch.no_grad():
        final_train0_mix = model(train_batches[0][:, :-1], train_batches[0][:, 1:]).item()
        final_train0_neural = plain_step(train_batches[0][:, :-1], train_batches[0][:, 1:]).item()
        final_eval_mix = model(eval_x[:, :-1], eval_x[:, 1:]).item()
        final_eval_neural = plain_step(eval_x[:, :-1], eval_x[:, 1:]).item()
    assert final_train0_mix < init_train0_mix - 0.5
    assert final_train0_mix < final_train0_neural
    assert final_eval_mix < init_eval_mix - 0.3
    assert final_eval_mix < final_eval_neural - 1.0
    assert (final_eval_neural - final_eval_mix) > (init_eval_neural - init_eval_mix) + 0.5
    assert not torch.equal(model.count_out_gate.weight.detach(), w_before)
    assert not torch.equal(model.count_out_gate.bias.detach(), b_before)

    # Spread across worker threads matches sequential gradients identically.
    microbatches = [(torch.randint(vocab, (2, 20)), torch.randint(vocab, (2, 20))) for _ in range(3)]
    seq_loss = 0.0
    for mx, my in microbatches:
        l = model(mx, my) / len(microbatches)
        l.backward()
        seq_loss += l.item()
    expected_grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    threads = torch.get_num_threads()
    with ThreadPoolExecutor(3) as pool:
        par_loss = spread(model, microbatches, pool, 1)
    torch.set_num_threads(threads)
    got_grads = {name: p.grad for name, p in model.named_parameters() if p.grad is not None}
    assert par_loss == pytest.approx(seq_loss)
    assert got_grads.keys() == expected_grads.keys()
    assert all(torch.allclose(got_grads[name], expected_grads[name], atol=1e-6) for name in expected_grads)


def test_gpt_count_output_fp16_own_nll_overflow_and_jvp(tmp_path):
    vocab = 64
    table, _, _ = _make_table(tmp_path, vocab=vocab)
    model = _small_count_output_gpt(table, vocab=vocab).half().train()
    x = torch.tensor([[BOS, 5, 6, 7, 8, 9]], dtype=torch.long)
    y = torch.tensor([[-1, -1, -1, -1, -1, 5]], dtype=torch.long)

    with torch.no_grad():
        h = model.states(x)
        direction = h[0, -1].float()
        direction = direction / direction.norm()
        model.lm_head.router.weight.zero_()
        model.lm_head.router.weight[0].copy_((-10000.0 * direction).half())
        model.lm_head.router.weight[1].copy_((10000.0 * direction).half())
        own_nll = model.lm_head(h, y, reduction="none")
        assert torch.isinf(own_nll[-1])
        nograd_loss = model(x, y, reduction="mean")

    grad_loss = model(x, y, reduction="mean")
    assert torch.isfinite(grad_loss)
    assert torch.equal(grad_loss.detach(), nograd_loss)
    grad_loss.backward()
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), name
    assert model.count_out_gate.bias.grad.abs().sum() > 0
    assert model.lm_head.router.weight.grad.abs().sum() > 0

    model64 = _small_count_output_gpt(table, vocab=vocab).double().train()
    y_all = torch.tensor([[5, 6, 7, 8, 9, 5]], dtype=torch.long)
    gen = torch.Generator().manual_seed(9)
    vb = torch.randn(model64.count_out_gate.bias.shape, generator=gen, dtype=torch.float64)
    vr = torch.randn(model64.lm_head.router.weight.shape, generator=gen, dtype=torch.float64)
    loss64 = model64(x, y_all, reduction="mean")
    loss64.backward()
    expected_tangent = float(
        (model64.count_out_gate.bias.grad * vb).sum().item()
        + (model64.lm_head.router.weight.grad * vr).sum().item()
    )
    model64.zero_grad(set_to_none=True)
    for p in model64.parameters():
        p.requires_grad_(False)
    orig_b = model64.count_out_gate.bias.data
    orig_r = model64.lm_head.router.weight.data
    with torch.autograd.forward_ad.dual_level():
        model64.count_out_gate._parameters["bias"] = torch.autograd.forward_ad.make_dual(orig_b, vb)
        model64.lm_head.router._parameters["weight"] = torch.autograd.forward_ad.make_dual(orig_r, vr)
        primal, tangent = torch.autograd.forward_ad.unpack_dual(model64(x, y_all, reduction="mean"))
    assert math.isclose(float(primal.item()), float(loss64.item()), rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(float(tangent.item()), expected_tangent, rel_tol=1e-10, abs_tol=1e-10)


def test_default_off_bit_identity_and_cli_config_validation(tmp_path, monkeypatch):
    vocab = 512
    table, table_dir, stream = _make_table(tmp_path, vocab=vocab)
    assert GPTConfig().count_output is False
    assert GPTConfig().count_output_max_weight == DEFAULT_COUNT_OUTPUT_MAX_WEIGHT

    # 1. Default-off (count_output=False) is bit-identical to baseline (both without and with count_table).
    for use_ct in (False, True):
        torch.manual_seed(7)
        m1 = build("ours", vocab, _build_args(count_table=str(table_dir) if use_ct else None), bos=BOS)
        m1.init_weights()
        torch.manual_seed(7)
        m2 = build("ours", vocab, _build_args(count_table=str(table_dir) if use_ct else None, count_output=False), bos=BOS)
        m2.init_weights()
        if use_ct:
            m1.count = table
            m2.count = table
        x = torch.tensor(stream[:48].astype(np.int64)).view(2, 24)
        y = torch.roll(x, shifts=-1, dims=1)
        assert torch.equal(m1(x), m2(x))
        l1 = m1(x, y)
        l2 = m2(x, y)
        assert torch.equal(l1, l2)
        l1.backward()
        l2.backward()
        for (n1, p1), (n2, p2) in zip(m1.named_parameters(), m2.named_parameters()):
            assert n1 == n2
            assert torch.equal(p1.grad, p2.grad), n1

    # 2. GPTConfig / build() validation.
    with pytest.raises(ValueError, match="count_table=True"):
        GPT(GPTConfig(vocab_size=vocab, n_layer=2, n_embd=32, head_group=16, count_table=False, count_output=True))
    with pytest.raises(ValueError, match="count_table=True"):
        build("ours", vocab, _build_args(count_table=None, count_output=True), bos=BOS)
    with pytest.raises(ValueError, match="original"):
        build("original", vocab, argparse.Namespace(depth=2, count_output=True, count_table=str(table_dir)), bos=BOS)
    with pytest.raises(ValueError, match="original"):
        build("original", vocab, argparse.Namespace(depth=2, count_output_max_weight=0.5), bos=BOS)
    with pytest.raises(ValueError, match="count-output-max-weight"):
        build("ours", vocab, _build_args(count_table=str(table_dir), count_output=False, count_output_max_weight=0.5), bos=BOS)
    for bad_w in (-0.01, 1.0, 1.5, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            GPT(GPTConfig(vocab_size=vocab, n_layer=2, n_embd=32, head_group=16,
                          count_table=True, count_output=True, count_output_max_weight=bad_w))

    # 3. CLI parser validation in learn.main() exits with code 2.
    for bad_argv in (
        ["learn.py", "--count-output"],
        ["learn.py", "--model", "original", "--count-table", str(table_dir), "--count-output"],
        ["learn.py", "--count-table", str(table_dir), "--count-output-max-weight", "0.5"],
        ["learn.py", "--count-table", str(table_dir), "--count-output", "--count-output-max-weight", "1.0"],
        ["learn.py", "--count-table", str(table_dir), "--count-output", "--count-output-max-weight", "-0.1"],
        ["learn.py", "--count-table", str(table_dir), "--count-output", "--count-output-max-weight", "nan"],
    ):
        monkeypatch.setattr(sys, "argv", bad_argv)
        with pytest.raises(SystemExit) as exc:
            learn.main()
        assert exc.value.code == 2, bad_argv


@pytest.mark.parametrize("shared", [False, True], ids=["cooled", "averaged"])
def test_checkpoint_scored_roundtrip_old_compat_and_write_generation(tmp_path, monkeypatch, shared):
    vocab = 512
    table, table_dir, stream = _make_table(tmp_path, vocab=vocab, name="tbl_a")
    alt_stream = np.concatenate([np.array([BOS, 10, 11, 12, 13, 55, 56], dtype=np.uint16)] * 16)
    alt_dir = tmp_path / "tbl_b"
    build_from_tokens(alt_stream, alt_dir, vocab=vocab, bos=BOS, floor=4, parts=2, workers=1)

    monkeypatch.setattr(score.Tokenizer, "load", lambda path: types.SimpleNamespace(vocab=vocab, bos=BOS))
    x = torch.tensor([[BOS, 10, 11, 12, 13, 20, BOS, 5, 6, 7, 8, 9, 5, 5]], dtype=torch.long)

    # 1. Old checkpoint omitting count_output / count_output_max_weight loads cleanly with count_output=False.
    old_model = build("ours", vocab, _build_args(count_table=str(table_dir)), bos=BOS)
    old_model.init_weights()
    old_model.count = table
    old_model.eval()
    old_pt = tmp_path / "old_point"
    old_pt.mkdir()
    if shared:
        torch.save(dict(model=old_model.state_dict(), part_states={}), old_pt / "checkpoint.pt")
    save_scored(old_pt, old_model, [], Gate(32, []), shared=shared, kind="ours", hours=1.0, cooldown=0.0,
                count_table=str(table_dir))
    blob = torch.load(old_pt / "scored.pt", weights_only=False)
    blob["config"].pop("count_output", None)
    blob["config"].pop("count_output_max_weight", None)
    torch.save(blob, old_pt / "scored.pt")
    _, loaded_old, _, _, _ = score.load_point(old_pt)
    assert loaded_old.config.count_output is False
    with torch.no_grad():
        assert torch.allclose(loaded_old(x), old_model(x), atol=1e-6)

    # 2. New count_output=True checkpoint + scored.pt round-trip, table override, and optimizer resume.
    model = _small_count_output_gpt(table, vocab=vocab, head_group=128, count_output_max_weight=0.75, pair_buckets=(61, 67))
    opt_cfg = dict(unembedding_lr=0.008, embedding_lr=0.3, matrix_lr=0.05, weight_decay=0.1,
                   adam_betas=(0.8, 0.95), scalar_lr=0.5)
    opt = model.setup_optimizer(**opt_cfg)
    model(x[:, :-1], x[:, 1:]).backward()
    opt.step()
    model.zero_grad(set_to_none=True)

    # Optimizer checkpoint resume bit-exactness
    ckpt = tmp_path / "resume.pt"
    torch.save(dict(model=model.state_dict(), optimizer=opt.state_dict()), ckpt)
    saved_ckpt = torch.load(ckpt, weights_only=False)
    resumed = GPT(model.config)
    resumed.load_state_dict(saved_ckpt["model"])
    resumed.count = table
    resumed_opt = resumed.setup_optimizer(**opt_cfg)
    resumed_opt.load_state_dict(saved_ckpt["optimizer"])
    for m, o in ((model, opt), (resumed, resumed_opt)):
        m(x[:, :-1], x[:, 1:]).backward()
        o.step()
        m.zero_grad(set_to_none=True)
    model.eval()
    resumed.eval()
    with torch.no_grad():
        assert torch.equal(model(x), resumed(x))

    # scored.pt round-trip through score.load_point and score.predictor_of
    new_pt = tmp_path / "new_point"
    new_pt.mkdir()
    if shared:
        torch.save(dict(model=model.state_dict(), part_states={}), new_pt / "checkpoint.pt")
    save_scored(new_pt, model, [], Gate(32, []), shared=shared, kind="ours", hours=2.0, cooldown=0.0,
                count_table=str(table_dir))
    _, loaded, _, _, _ = score.load_point(new_pt)
    assert loaded.config.count_output is True and loaded.config.count_output_max_weight == 0.75
    assert loaded.count.mmap is True
    with torch.no_grad():
        assert torch.allclose(loaded(x), model(x), atol=1e-6)
        assert torch.allclose(
            loaded(x[:, :-1], x[:, 1:], reduction="none"),
            model(x[:, :-1], x[:, 1:], reduction="none"),
            atol=1e-6,
        )

    # Override --count-table switches output predictions
    _, overridden, _, _, _ = score.load_point(new_pt, count_table=str(alt_dir))
    with torch.no_grad():
        assert not torch.allclose(overridden(x), model(x), atol=1e-4)

    # 3. write.py generation (greedy + sampled, cached == recomputed, plus post-hoc InContextCachePredictor wrapper).
    prompt = [BOS, 10, 11, 12, 13]
    assert Reader.of(loaded) is not None
    greedy_cached = list(write(loaded, prompt, 20, context=64, temperature=0, cached=True))
    greedy_recomp = list(write(loaded, prompt, 20, context=64, temperature=0, cached=False))
    assert greedy_cached == greedy_recomp
    assert all(0 <= tok < vocab for tok in greedy_cached)

    sampled_cached = list(write(loaded, prompt, 32, context=64, temperature=0.8,
                                generator=torch.Generator().manual_seed(42), cached=True))
    sampled_recomp = list(write(loaded, prompt, 32, context=64, temperature=0.8,
                                generator=torch.Generator().manual_seed(42), cached=False))
    assert sampled_cached == sampled_recomp
    assert len(set(sampled_cached)) > 2  # non-degenerate sampling

    # Post-hoc InContextCachePredictor wrapping a count_output=True model via score.predictor_of
    _, wrapped, _, _, _ = score.predictor_of(new_pt, in_context_cache=True, in_context_cache_order=8,
                                             in_context_cache_max_weight=0.45)
    assert isinstance(wrapped, InContextCachePredictor)
    assert Reader.of(wrapped) is not None
    assert list(write(wrapped, [BOS, 5, 6, 7, 5, 6], 16, context=64, temperature=0, cached=True)) == \
        list(write(wrapped, [BOS, 5, 6, 7, 5, 6], 16, context=64, temperature=0, cached=False))

    # 4. max_weight=0.0 reduces exactly to neural predictions (with finite gradients) and text_bits_per_byte works.
    zero_w = _small_count_output_gpt(table, vocab=vocab, head_group=128, count_output_max_weight=0.0)
    plain_ct = GPT(GPTConfig(**{**zero_w.config.__dict__, "count_output": False}))
    plain_ct.load_state_dict({k: v for k, v in zero_w.state_dict().items() if not k.startswith("count_out_gate.")})
    plain_ct.count = table
    zero_w.eval()
    plain_ct.eval()
    with torch.no_grad():
        assert torch.allclose(zero_w(x), plain_ct(x), atol=1e-6)
        assert torch.allclose(zero_w(x[:, :-1], x[:, 1:]), plain_ct(x[:, :-1], x[:, 1:]), atol=1e-6)
    zero_w.train()
    zero_w(x[:, :-1], x[:, 1:]).backward()
    assert torch.isfinite(zero_w.count_out_gate.bias.grad).all()

    text_path = tmp_path / "docs.txt"
    text_path.write_text("abcde<|endoftext|>abcde<|endoftext|>\n", encoding="utf-8")
    fake_tok = types.SimpleNamespace(bos=BOS, encode=lambda texts: [[10, 11, 12, 13, 20] for _ in texts])
    bpb_zero = score.text_bits_per_byte(zero_w.eval(), fake_tok, text_path, context=32)
    bpb_mix = score.text_bits_per_byte(loaded, fake_tok, text_path, context=32)
    assert math.isfinite(bpb_zero) and math.isfinite(bpb_mix)
    assert bpb_mix < bpb_zero


@pytest.mark.parametrize("table_format", ["flat-v1", "compact-v2"])
def test_spread_multithreaded_count_table_mmap_parity_with_new_features(tmp_path, table_format):
    vocab = 64
    stream = _quantization_overshoot_stream(vocab=vocab, bos=BOS)
    table_dir = tmp_path / f"count_{table_format}"
    build_from_tokens(stream, table_dir, vocab=vocab, bos=BOS, floor=4, parts=2, workers=1, format=table_format)
    table = CountTable(table_dir, mmap=True)
    assert table.mmap is True

    model = _small_count_output_gpt(
        table,
        vocab=vocab,
        sequence_len=96,
        train_length=96,
        n_layer=4,
        n_head=4,
        n_kv_head=2,
        n_embd=32,
        mlp="swiglu",
        mlp_hidden=24,
        mixers="CACA",
        conv_hidden=16,
        short_window=32,
        long_window=96,
        window_pattern="SL",
        pair_buckets=(61, 67),
        pair_signs=True,
        stem=True,
        exclusive_attention=True,
        doc_mask=True,
        doc_bos=BOS,
        in_context_cache=True,
        in_context_order=8,
        in_context_bos=BOS,
    )
    with torch.no_grad():
        for emb in model.stem_embeds.values():
            emb.weight.normal_(0, 0.2)
    model.attention_window = 24
    model.train()

    # T=72 >= _ATTN_BLOCK(64) so native tiled doc-masked attention, mmap COUNT lookup, and in-context cache run together.
    gen = torch.Generator().manual_seed(7)
    pattern = torch.tensor([BOS, 10, 11, 12, 13, 20, 30, 31, BOS, 5, 6, 7, 8, 9, 5, 5, 5], dtype=torch.long)
    microbatches = []
    for _ in range(8):
        seq = torch.randint(1, vocab, (2, 73), generator=gen)
        seq[:, :len(pattern)] = pattern
        seq[:, 23] = BOS
        seq[:, 47] = BOS
        seq[:, 48 : 48 + len(pattern)] = pattern
        microbatches.append((seq[:, :-1], seq[:, 1:]))

    seq_loss = 0.0
    for mx, my in microbatches:
        loss = model(mx, my) / len(microbatches)
        loss.backward()
        seq_loss += loss.item()
    expected_grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)

    prev_threads = torch.get_num_threads()
    try:
        with ThreadPoolExecutor(4) as pool:
            par_loss = spread(model, microbatches, pool, processors=2)
    finally:
        torch.set_num_threads(prev_threads)

    got_grads = {name: p.grad for name, p in model.named_parameters() if p.grad is not None}
    assert par_loss == pytest.approx(seq_loss, abs=1e-6)
    assert got_grads.keys() == expected_grads.keys()
    to_dense = lambda t: t.to_dense() if t.is_sparse else t
    for required in (
        "count_out_gate.weight",
        "count_out_gate.bias",
        "in_context_gate.weight",
        "pairs.weight",
        "transformer.h.1.attn.exclusive_shares",
    ):
        assert required in got_grads
        g = to_dense(got_grads[required])
        assert torch.isfinite(g).all() and g.abs().max().item() > 0.0
    assert any(name.startswith("stem_embeds.") and to_dense(g).abs().max().item() > 0.0 for name, g in got_grads.items())
    for name, expected in expected_grads.items():
        assert torch.allclose(to_dense(got_grads[name]), to_dense(expected), atol=1e-5, rtol=1e-5), name


