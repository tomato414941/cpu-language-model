import copy
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
import torch.nn.functional as F

import gpt
import native
from gpt import (
    GPT,
    DynamicTanh,
    GatedState,
    GPTConfig,
    HierarchicalHead,
    _scalar_prelu,
    _tiled_attention,
    affine_prefix,
    apply_rotary_emb,
    attention,
    doc_starts,
    local_mix,
    mix_previous,
    norm,
    residual_mix,
    rope_rms_norm,
    swiglu_rms_norm,
)


def _ref_gated_state(values, decay):
    class _RefGatedState(torch.autograd.Function):
        @staticmethod
        def forward(ctx, v, d):
            states = affine_prefix(d, (1 - d) * v)
            ctx.save_for_backward(v, d, states)
            return states

        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx, go):
            v, d, states = ctx.saved_tensors
            next_decay = F.pad(d[..., 1:, :], (0, 0, 0, 1))
            adjoint = affine_prefix(next_decay.flip(-2), go.flip(-2)).flip(-2)
            previous = F.pad(states[..., :-1, :], (0, 0, 1, 0))
            return (1 - d) * adjoint, (previous - v) * adjoint

    return _RefGatedState.apply(values, decay)


def _ref_dynamic_tanh(x, alpha, weight, bias):
    return torch.tanh(alpha * x) * weight + bias


def _ref_local_mix(x, weights):
    mixed = x * weights[0]
    for lag in (1, 2):
        mixed = mixed + F.pad(x, (0, 0, lag, 0))[:, :x.size(1)] * weights[lag]
    return mixed


def _ref_mix_previous(x, share, previous=None):
    if previous is None:
        previous = F.pad(x[:, :-1], (0, 0, 1, 0))
    return torch.lerp(x, previous, share)


def _ref_hierarchical_head(head, hidden, targets=None, reduction="mean"):
    flat = hidden.reshape(-1, hidden.size(-1))
    router = head.router(flat)
    if targets is None:
        acc = torch.promote_types(router.dtype, torch.float32)
        root = F.log_softmax(router.to(acc), dim=-1)
        parts = []
        for group, tail in enumerate(head.tails):
            logits = tail(flat)
            if head.log_slope is not None:
                logits = F.prelu(logits, head.log_slope.exp())
            parts.append(root[:, group:group + 1] + F.log_softmax(logits.to(acc), dim=-1))
        logp = torch.cat(parts, dim=-1)
        if head.places is not None:
            logp = logp.index_select(-1, head.places)
        return logp.reshape(*hidden.shape[:-1], head.vocab_size)
    target = targets.reshape(-1)
    if torch.any((target < -1) | (target >= head.vocab_size)):
        raise ValueError("target outside the vocabulary")
    if head.places is not None:
        target = head.places[target.clamp_min(0)].masked_fill(target == -1, -1)
    groups = torch.div(target, head.group_size, rounding_mode="floor")
    losses = F.cross_entropy(router, groups, ignore_index=-1, reduction="none")
    for group, tail in enumerate(head.tails):
        rows = (groups == group).nonzero(as_tuple=True)[0]
        if rows.numel():
            logits = tail(flat.index_select(0, rows))
            if head.log_slope is not None:
                logits = F.prelu(logits, head.log_slope.exp())
            local = F.cross_entropy(logits, target.index_select(0, rows) % head.group_size, reduction="none")
            losses = losses.index_add(0, rows, local)
    if reduction == "none":
        return losses
    if reduction == "sum":
        return losses.sum()
    return losses.sum() / (target != -1).sum()


def test_native_ops_are_compiled_and_loaded():
    assert native.has_ops()


@pytest.mark.parametrize(
    "shape",
    [(1, 1, 1), (1, 1, 7), (2, 2, 13), (3, 17, 1), (4, 64, 240), (2, 16, 1200), (13, 9), (2, 2, 9, 15)],
)
def test_gated_state_forward_and_backward_match_pytorch(shape):
    torch.manual_seed(0)
    v = torch.randn(shape)
    d = 0.9999 * torch.sigmoid(torch.randn(shape))
    go = torch.randn(shape) * 0.05

    v_ref, d_ref = v.clone().requires_grad_(True), d.clone().requires_grad_(True)
    out_ref = _ref_gated_state(v_ref, d_ref)
    out_ref.backward(go)

    v_got, d_got = v.clone().requires_grad_(True), d.clone().requires_grad_(True)
    out_got = GatedState.apply(v_got, d_got)
    out_got.backward(go)

    assert torch.allclose(out_got, out_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(v_got.grad, v_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(d_got.grad, d_ref.grad, atol=1e-5, rtol=1e-5)


def test_gated_state_edge_cases_noncontiguous_requires_grad_and_float64():
    torch.manual_seed(1)
    # Non-contiguous inputs and grad_output
    base_v = torch.randn(2, 19, 12).transpose(0, 1)
    base_d = 0.99 * torch.sigmoid(torch.randn(2, 19, 12)).transpose(0, 1)
    go = torch.randn(19, 2, 12).transpose(0, 1).transpose(0, 1)
    assert not base_v.is_contiguous()
    v1, d1 = base_v.clone().requires_grad_(True), base_d.clone().requires_grad_(True)
    v2, d2 = base_v.clone().requires_grad_(True), base_d.clone().requires_grad_(True)
    o1 = _ref_gated_state(v1, d1)
    o2 = GatedState.apply(v2, d2)
    o1.backward(go)
    o2.backward(go)
    assert torch.allclose(o2, o1, atol=1e-5)
    assert torch.allclose(v2.grad, v1.grad, atol=1e-5)
    assert torch.allclose(d2.grad, d1.grad, atol=1e-5)

    # Partial requires_grad=False combinations
    for req_v, req_d in [(True, False), (False, True), (False, False)]:
        v = torch.randn(2, 11, 9, requires_grad=req_v)
        d = (0.9 * torch.rand(2, 11, 9)).requires_grad_(req_d)
        out = GatedState.apply(v, d)
        ref = _ref_gated_state(v.detach().requires_grad_(req_v), d.detach().requires_grad_(req_d))
        assert torch.allclose(out, ref, atol=1e-5)
        if req_v or req_d:
            g = torch.randn_like(out)
            out.backward(g)
            assert (v.grad is not None) == req_v
            assert (d.grad is not None) == req_d

    # float64 fallback passes exact gradcheck
    v64 = torch.randn(2, 7, 5, dtype=torch.float64, requires_grad=True)
    d64 = (0.9 * torch.rand(2, 7, 5, dtype=torch.float64)).requires_grad_(True)
    assert torch.autograd.gradcheck(GatedState.apply, (v64, d64))

    # Empty time dimension
    ve = torch.empty(2, 0, 8, requires_grad=True)
    de = torch.empty(2, 0, 8, requires_grad=True)
    oe = GatedState.apply(ve, de)
    assert oe.shape == (2, 0, 8)


@pytest.mark.parametrize("shape", [(1, 1, 1), (1, 1, 7), (2, 13, 15), (4, 64, 384), (2, 8, 1200), (17, 11)])
def test_dynamic_tanh_forward_and_backward_match_pytorch(shape):
    torch.manual_seed(2)
    C = shape[-1]
    mod = DynamicTanh(C)
    with torch.no_grad():
        mod.alpha.fill_(1.35)
        mod.weight.normal_(0, 1.0)
        mod.bias.normal_(0, 0.5)
    # Cover small values, normal range, and deep saturation (|alpha*x| > 9)
    x = torch.randn(shape) * 4.0
    go = torch.randn(shape) * 0.01

    x_ref = x.clone().requires_grad_(True)
    a_ref = mod.alpha.detach().clone().requires_grad_(True)
    w_ref = mod.weight.detach().clone().requires_grad_(True)
    b_ref = mod.bias.detach().clone().requires_grad_(True)
    out_ref = _ref_dynamic_tanh(x_ref, a_ref, w_ref, b_ref)
    out_ref.backward(go)

    x_got = x.clone().requires_grad_(True)
    mod.zero_grad(set_to_none=True)
    out_got = mod(x_got)
    out_got.backward(go)

    assert torch.allclose(out_got, out_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(x_got.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(mod.alpha.grad, a_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(mod.weight.grad, w_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(mod.bias.grad, b_ref.grad, atol=1e-5, rtol=1e-5)


def test_dynamic_tanh_edge_cases_special_values_fallback_and_grad_masks():
    torch.manual_seed(3)
    mod = DynamicTanh(13)
    with torch.no_grad():
        mod.alpha.fill_(0.8)
        mod.weight.normal_()
        mod.bias.normal_()

    # Non-contiguous input & extreme values including +/-inf and NaN propagation
    x_nc = torch.randn(5, 3, 13).transpose(0, 1)
    assert not x_nc.is_contiguous()
    with torch.no_grad():
        assert torch.allclose(mod(x_nc), _ref_dynamic_tanh(x_nc, mod.alpha, mod.weight, mod.bias), atol=1e-5)

    special = torch.tensor([[-1e6, -10.0, -9.0, -1e-7, 0.0, 1e-7, 9.0, 10.0, 1e6, float("-inf"), float("inf"), float("nan"), 1.5]])
    with torch.no_grad():
        out_sp = mod(special)
        ref_sp = _ref_dynamic_tanh(special, mod.alpha, mod.weight, mod.bias)
    assert torch.isnan(out_sp[0, 11])
    mask = ~torch.isnan(ref_sp)
    assert torch.allclose(out_sp[mask], ref_sp[mask], atol=1e-5)

    # requires_grad combinations (frozen params vs frozen input)
    x = torch.randn(2, 7, 13, requires_grad=True)
    for p in mod.parameters():
        p.requires_grad_(False)
    out = mod(x)
    out.sum().backward()
    assert x.grad is not None and all(p.grad is None for p in mod.parameters())
    for p in mod.parameters():
        p.requires_grad_(True)
    x_nograd = torch.randn(2, 7, 13, requires_grad=False)
    mod.zero_grad(set_to_none=True)
    mod(x_nograd).sum().backward()
    assert x_nograd.grad is None and all(p.grad is not None for p in mod.parameters())

    # float64 fallback passes exact gradcheck
    mod64 = DynamicTanh(7).double()
    mod64.reset_parameters()
    x64 = torch.randn(2, 5, 7, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda inp, a, w, b: DynamicTanh.forward(mod64, inp), (x64, mod64.alpha, mod64.weight, mod64.bias))

    # BF16 autocast fallback
    x_bf = torch.randn(2, 5, 13, dtype=torch.bfloat16, requires_grad=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out_bf = mod(x_bf)
        out_bf.sum().backward()
    assert torch.isfinite(out_bf).all() and x_bf.grad is not None


@pytest.mark.parametrize("shape", [(1, 1, 1), (1, 1, 7), (1, 2, 13), (2, 3, 9), (4, 64, 288), (2, 12, 1200)])
def test_local_mix_forward_and_backward_match_pytorch(shape):
    torch.manual_seed(4)
    C = shape[-1]
    x = torch.randn(shape)
    w = torch.randn(3, C)
    go = torch.randn(shape) * 0.05

    x1, w1 = x.clone().requires_grad_(True), w.clone().requires_grad_(True)
    o1 = _ref_local_mix(x1, w1)
    o1.backward(go)

    x2, w2 = x.clone().requires_grad_(True), w.clone().requires_grad_(True)
    o2 = local_mix(x2, w2)
    o2.backward(go)

    assert torch.allclose(o2, o1, atol=1e-5, rtol=1e-5)
    assert torch.allclose(x2.grad, x1.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(w2.grad, w1.grad, atol=1e-5, rtol=1e-5)


def test_local_mix_noncontiguous_split_weights_requires_grad_and_float64():
    torch.manual_seed(5)
    # Non-contiguous split of qkv_temporal (exact CausalSelfAttention pattern) + non-contiguous x
    x_base = torch.randn(11, 2, 17).transpose(0, 1)
    qkv = torch.randn(3, 51)
    go = torch.randn(2, 11, 17)

    x1, q1 = x_base.clone().requires_grad_(True), qkv.clone().requires_grad_(True)
    o1 = _ref_local_mix(x1, q1.split((17, 17, 17), dim=-1)[1])
    o1.backward(go)

    x2, q2 = x_base.clone().requires_grad_(True), qkv.clone().requires_grad_(True)
    o2 = local_mix(x2, q2.split((17, 17, 17), dim=-1)[1])
    o2.backward(go)

    assert torch.allclose(o2, o1, atol=1e-5)
    assert torch.allclose(x2.grad, x1.grad, atol=1e-5)
    assert torch.allclose(q2.grad, q1.grad, atol=1e-5)

    # Non-contiguous stride(1) != 1 weights
    w_t = torch.randn(17, 3).transpose(0, 1)
    assert w_t.stride(1) != 1
    assert torch.allclose(local_mix(x_base, w_t), _ref_local_mix(x_base, w_t), atol=1e-5)

    # Partial requires_grad
    for req_x, req_w in [(True, False), (False, True), (False, False)]:
        x = torch.randn(2, 9, 11, requires_grad=req_x)
        w = torch.randn(3, 11, requires_grad=req_w)
        out = local_mix(x, w)
        if req_x or req_w:
            out.sum().backward()
            assert (x.grad is not None) == req_x
            assert (w.grad is not None) == req_w

    # float64 fallback gradcheck
    x64 = torch.randn(2, 6, 5, dtype=torch.float64, requires_grad=True)
    w64 = torch.randn(3, 5, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(local_mix, (x64, w64))


@pytest.mark.parametrize("shape", [(1, 1, 1), (1, 1, 7), (1, 2, 13), (4, 64, 384), (2, 12, 1200)])
def test_mix_previous_forward_and_backward_match_pytorch(shape):
    torch.manual_seed(6)
    C = shape[-1]
    x = torch.randn(shape)
    share = torch.randn(C)
    go = torch.randn(shape) * 0.05

    x1, s1 = x.clone().requires_grad_(True), share.clone().requires_grad_(True)
    o1 = _ref_mix_previous(x1, s1, None)
    o1.backward(go)

    x2, s2 = x.clone().requires_grad_(True), share.clone().requires_grad_(True)
    o2 = mix_previous(x2, s2, None)
    o2.backward(go)

    assert torch.allclose(o2, o1, atol=1e-5, rtol=1e-5)
    assert torch.allclose(x2.grad, x1.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(s2.grad, s1.grad, atol=1e-5, rtol=1e-5)


def test_mix_previous_explicit_previous_noncontiguous_requires_grad_and_float64():
    torch.manual_seed(7)
    # Explicit `previous` argument (used during cached generation step())
    x = torch.randn(1, 1, 19, requires_grad=True)
    prev = torch.randn(1, 1, 19, requires_grad=True)
    share = torch.randn(19, requires_grad=True)
    got = mix_previous(x, share, prev)
    ref = _ref_mix_previous(x, share, prev)
    assert torch.equal(got, ref)

    # Non-contiguous x and partial requires_grad
    x_nc = torch.randn(9, 2, 15).transpose(0, 1)
    assert not x_nc.is_contiguous()
    s = torch.randn(15)
    assert torch.allclose(mix_previous(x_nc, s, None), _ref_mix_previous(x_nc, s, None), atol=1e-5)
    for req_x, req_s in [(True, False), (False, True), (False, False)]:
        xt = torch.randn(2, 7, 11, requires_grad=req_x)
        st = torch.randn(11, requires_grad=req_s)
        out = mix_previous(xt, st, None)
        if req_x or req_s:
            out.sum().backward()
            assert (xt.grad is not None) == req_x
            assert (st.grad is not None) == req_s

    # float64 fallback gradcheck
    x64 = torch.randn(2, 6, 5, dtype=torch.float64, requires_grad=True)
    s64 = torch.randn(5, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda a, b: mix_previous(a, b, None), (x64, s64))


def test_scalar_prelu_matches_pytorch_including_zero_boundary_and_float64():
    torch.manual_seed(8)
    x = torch.randn(37, 29)
    x[0, 0] = 0.0
    slope = torch.tensor([0.37])
    go = torch.randn(37, 29) * 0.1

    x1, s1 = x.clone().requires_grad_(True), slope.clone().requires_grad_(True)
    o1 = F.prelu(x1, s1)
    o1.backward(go)

    x2, s2 = x.clone().requires_grad_(True), slope.clone().requires_grad_(True)
    o2 = _scalar_prelu(x2, s2)
    o2.backward(go)

    assert torch.allclose(o2, o1, atol=1e-6)
    assert torch.allclose(x2.grad, x1.grad, atol=1e-6)
    assert torch.allclose(s2.grad, s1.grad, atol=1e-5)

    x64 = torch.randn(5, 7, dtype=torch.float64, requires_grad=True)
    s64 = torch.tensor([0.4], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(_scalar_prelu, (x64, s64))


@pytest.mark.parametrize("slope", [False, True])
@pytest.mark.parametrize("places", [False, True])
@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
def test_hierarchical_head_parity_across_options_and_ignore_index(slope, places, reduction):
    torch.manual_seed(9)
    head_ref = HierarchicalHead(width=24, vocab_size=64, group_size=8, slope=slope, places=places)
    with torch.no_grad():
        head_ref.router.weight.normal_(0, 0.2)
        for tail in head_ref.tails:
            tail.weight.normal_(0, 0.2)
        if head_ref.log_slope is not None:
            head_ref.log_slope.fill_(-0.35)
        if head_ref.places is not None:
            head_ref.places.copy_(torch.randperm(64))
    head_got = copy.deepcopy(head_ref)

    hidden = torch.randn(3, 19, 24)
    # Leave several groups empty (only sample tokens from a subset) and sprinkle ignore_index=-1
    targets = torch.randint(0, 40, (3, 19))
    targets[0, :5] = -1
    targets[2, -4:] = -1

    h1 = hidden.clone().requires_grad_(True)
    out1 = _ref_hierarchical_head(head_ref, h1, targets, reduction=reduction)
    loss1 = out1.sum() if reduction == "none" else out1
    loss1.backward()

    h2 = hidden.clone().requires_grad_(True)
    out2 = head_got(h2, targets, reduction=reduction)
    loss2 = out2.sum() if reduction == "none" else out2
    loss2.backward()

    assert torch.allclose(out2, out1, atol=1e-5, rtol=1e-5)
    assert torch.allclose(h2.grad, h1.grad, atol=1e-5, rtol=1e-5)
    for (n, p1), (_, p2) in zip(head_ref.named_parameters(), head_got.named_parameters()):
        assert (p1.grad is None) == (p2.grad is None), f"grad presence mismatch on {n}"
        if p1.grad is not None:
            assert torch.allclose(p2.grad, p1.grad, atol=1e-5, rtol=1e-5), n

    # Eval full-vocab logprobs parity
    with torch.no_grad():
        lp1 = _ref_hierarchical_head(head_ref, hidden, targets=None)
        lp2 = head_got(hidden, targets=None)
    assert torch.allclose(lp2, lp1, atol=1e-5)


def test_hierarchical_head_all_ignored_empty_and_out_of_range_targets():
    torch.manual_seed(10)
    head_ref = HierarchicalHead(width=16, vocab_size=32, group_size=8, slope=True, places=True)
    with torch.no_grad():
        head_ref.places.copy_(torch.randperm(32))
    head_got = copy.deepcopy(head_ref)

    hidden = torch.randn(2, 5, 16)
    all_ignored = torch.full((2, 5), -1, dtype=torch.long)
    for reduction in ("none", "sum", "mean"):
        h1, h2 = hidden.clone().requires_grad_(True), hidden.clone().requires_grad_(True)
        head_ref.zero_grad(set_to_none=True)
        head_got.zero_grad(set_to_none=True)
        o1 = _ref_hierarchical_head(head_ref, h1, all_ignored, reduction=reduction)
        o2 = head_got(h2, all_ignored, reduction=reduction)
        if reduction == "mean":
            assert torch.isnan(o1) and torch.isnan(o2)
        else:
            assert torch.equal(o2, o1)
            (o1.sum() if reduction == "none" else o1).backward()
            (o2.sum() if reduction == "none" else o2).backward()
            assert head_got.log_slope.grad is None and head_ref.log_slope.grad is None
            assert all(t.weight.grad is None for t in head_got.tails)

    # Empty batch
    empty_h = torch.empty(0, 16)
    empty_t = torch.empty(0, dtype=torch.long)
    assert head_got(empty_h, empty_t, reduction="none").shape == (0,)
    assert head_got(empty_h, empty_t, reduction="sum").item() == 0.0

    # Out-of-range targets raise ValueError
    with pytest.raises(ValueError, match="target outside the vocabulary"):
        head_got(hidden, torch.full((2, 5), 32, dtype=torch.long))
    with pytest.raises(ValueError, match="target outside the vocabulary"):
        head_got(hidden, torch.full((2, 5), -2, dtype=torch.long))


def test_missing_native_symbols_fallback_matches_native(monkeypatch):
    torch.manual_seed(11)
    v = torch.randn(2, 13, 17, requires_grad=True)
    d = (0.9 * torch.rand(2, 13, 17)).requires_grad_(True)
    dt = DynamicTanh(17)
    dt.reset_parameters()
    w = torch.randn(3, 17, requires_grad=True)
    s = torch.randn(17, requires_grad=True)
    sl = torch.tensor([0.6], requires_grad=True)

    out_nat = (
        GatedState.apply(v, d),
        dt(v),
        local_mix(v, w),
        mix_previous(v, s, None),
        _scalar_prelu(v, sl),
    )

    monkeypatch.setattr(native, "has_ops", lambda: False)
    out_fb = (
        GatedState.apply(v, d),
        dt(v),
        local_mix(v, w),
        mix_previous(v, s, None),
        _scalar_prelu(v, sl),
    )
    for a, b in zip(out_nat, out_fb):
        assert torch.allclose(a, b, atol=1e-5)


def test_full_hybrid_pairs_model_training_step_and_cached_step_parity(monkeypatch):
    torch.manual_seed(12)
    cfg = GPTConfig(
        sequence_len=64,
        vocab_size=64,
        n_layer=4,
        n_embd=32,
        n_head=1,
        n_kv_head=1,
        attention_dim=24,
        mixers="MAMA",
        mlp="swiglu",
        mlp_hidden=16,
        short_window=16,
        train_length=32,
        pair_buckets=(61, 67),
        head_group=8,
        attention_local=True,
        attention_norm=True,
        mlp_norm=True,
        mlp_shift=True,
        branch_tanh=True,
        head_slope=True,
        output_spelling=True,
    )
    model_nat = GPT(cfg)
    model_nat.init_weights()
    with torch.no_grad():
        for block in model_nat.transformer.h:
            block.attn.c_proj.weight.normal_(0, 0.1)
            block.mlp.c_proj.weight.normal_(0, 0.1)
        model_nat.lm_head.router.weight.normal_(0, 0.05)
        for tail in model_nat.lm_head.tails:
            tail.weight.normal_(0, 0.05)
        model_nat.lm_head.places.copy_(torch.randperm(64))
        for name, p in model_nat.named_parameters():
            if name.endswith(("qkv_temporal", "time_mix", "log_slope", "forget_bias")) or "_norm." in name:
                p.add_(torch.randn_like(p) * 0.25)
    model_ref = copy.deepcopy(model_nat)

    x = torch.randint(0, 64, (3, 32))
    y = torch.randint(0, 64, (3, 32))

    # 1-step forward + backward + optimizer step parity against PyTorch reference
    loss_nat = model_nat(x, y)
    loss_nat.backward()

    with monkeypatch.context() as mp:
        mp.setattr(gpt, "_native", None)
        mp.setattr(HierarchicalHead, "forward", _ref_hierarchical_head)
        loss_ref = model_ref(x, y)
        loss_ref.backward()

    assert abs(loss_nat.item() - loss_ref.item()) < 1e-5
    for (name, p_nat), (_, p_ref) in zip(model_nat.named_parameters(), model_ref.named_parameters()):
        assert (p_nat.grad is None) == (p_ref.grad is None), name
        if p_nat.grad is not None:
            g_nat = p_nat.grad.to_dense() if p_nat.grad.is_sparse else p_nat.grad
            g_ref = p_ref.grad.to_dense() if p_ref.grad.is_sparse else p_ref.grad
            assert torch.allclose(g_nat, g_ref, atol=1e-5), name

    # Post-update weight parity with SGD (exact linear map of gradients) and MuonAdamW post-step loss parity
    opt_kw = dict(
        unembedding_lr=0.004, embedding_lr=0.05, matrix_lr=0.04, weight_decay=0.1,
        adam_betas=(0.8, 0.95), scalar_lr=0.1, router_lr_scale=2.0, equilibrate=True, muon_beta2=0.95,
    )
    opt_nat = model_nat.setup_optimizer(**opt_kw)
    opt_ref = model_ref.setup_optimizer(**opt_kw)
    opt_nat.step()
    opt_ref.step()
    for (name, p_nat), (_, p_ref) in zip(model_nat.named_parameters(), model_ref.named_parameters()):
        assert torch.allclose(p_nat.detach(), p_ref.detach(), atol=1e-4), name

    # Cached generation step() parity with full-sequence forward()
    model_nat.eval()
    seq = torch.randint(0, 64, (1, 32))
    with torch.no_grad():
        whole, hidden = model_nat(seq, hidden=True)
    cache = {}
    for t in range(32):
        logp, state = model_nat.step(int(seq[0, t]), cache)
        assert torch.allclose(logp, whole[0, t], atol=1e-4), t
        assert torch.allclose(state, hidden[0, t], atol=1e-4), t


def test_native_ops_are_thread_safe_under_concurrent_openmp_teams():
    torch.manual_seed(13)
    prev_threads = torch.get_num_threads()
    try:
        # > 65,536 elements per call so ops.c genuinely spawns OpenMP teams (PAR_MIN_FLOATS=65536)
        B, T, C = 4, 256, 96  # 98,304 elements
        dt = DynamicTanh(C)
        dt.reset_parameters()
        with torch.no_grad():
            dt.alpha.fill_(1.1)
            dt.weight.normal_(1.0, 0.2)
            dt.bias.normal_(0.0, 0.2)
        w_lm = torch.randn(3, C)
        s_mp = torch.randn(C) * 0.3
        slope = torch.tensor([0.65])
        inputs = [
            (
                torch.randn(B, T, C),
                0.99 * torch.sigmoid(torch.randn(B, T, C)),
                torch.randn(B, T, C) * 0.05,
            )
            for _ in range(4)
        ]

        def run_all_ops(triple, nt):
            torch.set_num_threads(nt)
            x0, d0, go = triple
            x = x0.clone().requires_grad_(True)
            d = d0.clone().requires_grad_(True)
            w = w_lm.clone().requires_grad_(True)
            s = s_mp.clone().requires_grad_(True)
            sl = slope.clone().requires_grad_(True)
            y = GatedState.apply(x, d)
            y = dt(y)
            y = local_mix(y, w)
            y = mix_previous(y, s, None)
            y = _scalar_prelu(y, sl)
            grads = torch.autograd.grad((y * go).sum(), (x, d, w, s, sl, dt.alpha, dt.weight, dt.bias))
            return y.detach(), grads

        refs = [run_all_ops(item, 1) for item in inputs]
        with ThreadPoolExecutor(max_workers=4) as pool:
            got = list(pool.map(lambda item: run_all_ops(item, 2), inputs))

        for (y_ref, gs_ref), (y_got, gs_got) in zip(refs, got):
            assert torch.allclose(y_got, y_ref, atol=1e-5)
            for gr, gg in zip(gs_ref, gs_got):
                assert torch.allclose(gg, gr, atol=1e-5, rtol=1e-5)
    finally:
        torch.set_num_threads(prev_threads)


def test_gpt_import_survives_native_attribute_error(tmp_path):
    import subprocess
    import sys

    stub = tmp_path / "native.py"
    stub.write_text('raise AttributeError("stale libcpulm.so missing symbol")\n')
    code = (
        f"import sys; sys.path.insert(0, {str(tmp_path)!r}); "
        "import gpt; assert gpt._native is None; "
        "import torch; x = torch.randn(2, 5, 8); "
        "dt = gpt.DynamicTanh(8); dt.reset_parameters(); "
        "assert torch.allclose(dt(x), torch.tanh(x))"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr


def test_mix_previous_avoids_cancellation_at_share_one():
    # Covers both AVX2 lanes (0..7) and scalar tail (8)
    C = 9
    x = torch.zeros(1, 3, C)
    x[0, 0] = 1.0
    x[0, 1] = 1e8
    x[0, 2] = -1e8
    share = torch.ones(C)
    go = torch.zeros(1, 3, C)
    go[0, 0] = 1e8
    go[0, 1] = 1.0
    go[0, 2] = 2.0

    x_ref, s_ref = x.clone().requires_grad_(True), share.clone().requires_grad_(True)
    o_ref = _ref_mix_previous(x_ref, s_ref, None)
    o_ref.backward(go)

    x_got, s_got = x.clone().requires_grad_(True), share.clone().requires_grad_(True)
    o_got = mix_previous(x_got, s_got, None)
    o_got.backward(go)

    assert torch.equal(o_got[0, 1], torch.ones(C))
    assert torch.equal(o_got, o_ref)
    assert torch.equal(x_got.grad[0, 0], torch.ones(C))
    assert torch.equal(x_got.grad[0, 1], torch.full((C,), 2.0))
    assert torch.allclose(x_got.grad, x_ref.grad, atol=1e-5)
    assert torch.allclose(s_got.grad, s_ref.grad, atol=1e-5)


def test_hierarchical_head_bf16_reduction_parity():
    torch.manual_seed(14)
    head_ref = HierarchicalHead(width=24, vocab_size=64, group_size=8, slope=True, places=True)
    with torch.no_grad():
        head_ref.router.weight.normal_(0, 0.3)
        for tail in head_ref.tails:
            tail.weight.normal_(0, 0.3)
        head_ref.log_slope.fill_(-0.2)
        head_ref.places.copy_(torch.randperm(64))
    head_got = copy.deepcopy(head_ref)

    hidden = torch.randn(3, 17, 24)
    targets = torch.randint(0, 64, (3, 17))
    targets[0, :4] = -1

    with torch.autocast("cpu", dtype=torch.bfloat16):
        h_none = hidden.clone().requires_grad_(True)
        losses_none = head_got(h_none, targets, reduction="none")
        for reduction in ("sum", "mean"):
            h_ref = hidden.clone().requires_grad_(True)
            h_got = hidden.clone().requires_grad_(True)
            head_ref.zero_grad(set_to_none=True)
            head_got.zero_grad(set_to_none=True)
            out_ref = _ref_hierarchical_head(head_ref, h_ref, targets, reduction=reduction)
            out_got = head_got(h_got, targets, reduction=reduction)
            expected_from_none = losses_none.sum() if reduction == "sum" else losses_none.sum() / (targets != -1).sum()
            assert torch.allclose(out_got.float(), out_ref.float(), atol=1e-2, rtol=1e-2)
            assert torch.allclose(out_got.float(), expected_from_none.float(), atol=1e-2, rtol=1e-2)
            out_ref.backward()
            out_got.backward()
            assert torch.allclose(h_got.grad.float(), h_ref.grad.float(), atol=1e-2, rtol=1e-2)


def test_dynamic_tanh_saturation_boundary_avx2_matches_scalar_and_torch():
    # Identical value across AVX2 lanes (0..7) and scalar tail (8) at exact boundaries including 9.0
    C = 9
    mod = DynamicTanh(C)
    mod.reset_parameters()
    vals = torch.tensor([7.5, 8.0, 8.5, 8.99, 9.0, 9.01, 9.02, 9.1, 10.0, -9.0], dtype=torch.float32)
    x = vals[:, None].expand(-1, C).contiguous()
    go = torch.ones_like(x)

    x_ref = x.clone().requires_grad_(True)
    a_ref = mod.alpha.detach().clone().requires_grad_(True)
    w_ref = mod.weight.detach().clone().requires_grad_(True)
    b_ref = mod.bias.detach().clone().requires_grad_(True)
    o_ref = _ref_dynamic_tanh(x_ref, a_ref, w_ref, b_ref)
    o_ref.backward(go)

    x_got = x.clone().requires_grad_(True)
    mod.zero_grad(set_to_none=True)
    o_got = mod(x_got)
    o_got.backward(go)

    # AVX2 lane 0 and scalar tail lane 8 must match bit-for-bit on both forward and backward
    assert torch.equal(o_got[:, 0], o_got[:, 8])
    assert torch.equal(x_got.grad[:, 0], x_got.grad[:, 8])
    # At |z| == 9.0, derivative 1 - tanh(9.0)^2 == 1.192e-7 must match torch.tanh
    assert torch.equal(o_got[4], o_ref[4])
    assert torch.allclose(x_got.grad[4], x_ref.grad[4], atol=1e-10, rtol=1e-6)
    assert torch.allclose(o_got, o_ref, atol=1e-6)
    assert torch.allclose(x_got.grad, x_ref.grad, atol=1e-6)


def test_dynamic_tanh_bias_grad_avoids_fp32_cancellation():
    C = 9  # 8 AVX2 lanes + 1 scalar tail
    mod = DynamicTanh(C)
    mod.reset_parameters()
    x = torch.zeros(8, C, requires_grad=True)
    go = torch.tensor([1e8, 1.0, 1.0, 1.0, -1e8, 1.0, 1.0, 1.0], dtype=torch.float32)[:, None].expand(8, C).contiguous()
    mod.zero_grad(set_to_none=True)
    mod(x).backward(go)
    assert torch.equal(mod.bias.grad, torch.full((C,), 6.0))


def test_lazy_negative_views_match_pytorch_on_all_native_ops():
    torch.manual_seed(15)

    def neg_view(t):
        # Produces a contiguous float32 tensor with is_neg() == True
        v = torch._neg_view(t)
        assert v.is_neg() and v.is_contiguous()
        return v

    # GatedState
    v = neg_view(torch.randn(2, 9, 11)).requires_grad_(True)
    d = (0.9 * torch.rand(2, 9, 11)).requires_grad_(True)
    go = neg_view(torch.randn(2, 9, 11))
    o_got = GatedState.apply(v, d)
    gv_got, gd_got = torch.autograd.grad(o_got, (v, d), go)
    v_ref, d_ref = v.detach().resolve_neg().clone().requires_grad_(True), d.detach().clone().requires_grad_(True)
    o_ref = _ref_gated_state(v_ref, d_ref)
    gv_ref, gd_ref = torch.autograd.grad(o_ref, (v_ref, d_ref), go.resolve_neg())
    assert torch.allclose(o_got, o_ref, atol=1e-5)
    assert torch.allclose(gv_got, gv_ref, atol=1e-5)
    assert torch.allclose(gd_got, gd_ref, atol=1e-5)

    # DynamicTanh
    dt = DynamicTanh(11)
    dt.reset_parameters()
    x = neg_view(torch.randn(2, 9, 11)).requires_grad_(True)
    o_got = dt(x)
    gx_got = torch.autograd.grad(o_got, x, go)[0]
    x_ref = x.detach().resolve_neg().clone().requires_grad_(True)
    o_ref = _ref_dynamic_tanh(x_ref, dt.alpha, dt.weight, dt.bias)
    gx_ref = torch.autograd.grad(o_ref, x_ref, go.resolve_neg())[0]
    assert torch.allclose(o_got, o_ref, atol=1e-5)
    assert torch.allclose(gx_got, gx_ref, atol=1e-5)

    # local_mix (both x and non-contiguous split weights as negative views)
    qkv = neg_view(torch.randn(3, 33)).requires_grad_(True)
    w_split = qkv.split((11, 11, 11), dim=-1)[1]
    assert w_split.is_neg()
    o_got = local_mix(x, w_split)
    gx_got, gq_got = torch.autograd.grad(o_got, (x, qkv), go)
    qkv_ref = qkv.detach().resolve_neg().clone().requires_grad_(True)
    o_ref = _ref_local_mix(x_ref, qkv_ref.split((11, 11, 11), dim=-1)[1])
    gx_ref, gq_ref = torch.autograd.grad(o_ref, (x_ref, qkv_ref), go.resolve_neg())
    assert torch.allclose(o_got, o_ref, atol=1e-5)
    assert torch.allclose(gx_got, gx_ref, atol=1e-5)
    assert torch.allclose(gq_got, gq_ref, atol=1e-5)

    # mix_previous
    s = neg_view(torch.randn(11)).requires_grad_(True)
    o_got = mix_previous(x, s, None)
    gx_got, gs_got = torch.autograd.grad(o_got, (x, s), go)
    s_ref = s.detach().resolve_neg().clone().requires_grad_(True)
    o_ref = _ref_mix_previous(x_ref, s_ref, None)
    gx_ref, gs_ref = torch.autograd.grad(o_ref, (x_ref, s_ref), go.resolve_neg())
    assert torch.allclose(o_got, o_ref, atol=1e-5)
    assert torch.allclose(gx_got, gx_ref, atol=1e-5)
    assert torch.allclose(gs_got, gs_ref, atol=1e-5)

    # _scalar_prelu
    sl = torch.tensor([0.4], requires_grad=True)
    o_got = _scalar_prelu(x, sl)
    gx_got, gsl_got = torch.autograd.grad(o_got, (x, sl), go)
    sl_ref = sl.detach().clone().requires_grad_(True)
    o_ref = F.prelu(x_ref, sl_ref)
    gx_ref, gsl_ref = torch.autograd.grad(o_ref, (x_ref, sl_ref), go.resolve_neg())
    assert torch.allclose(o_got, o_ref, atol=1e-6)
    assert torch.allclose(gx_got, gx_ref, atol=1e-6)
    assert torch.allclose(gsl_got, gsl_ref, atol=1e-5)


def test_forward_mode_ad_dual_tensors_and_second_order_autograd():
    torch.manual_seed(16)
    fwAD = torch.autograd.forward_ad

    # 1. Forward-mode AD tangents match PyTorch reference on all formerly pure-PyTorch ops
    x = torch.randn(2, 7, 9)
    tx = torch.randn_like(x)
    dt = DynamicTanh(9)
    dt.reset_parameters()
    w = torch.randn(3, 9)
    s = torch.randn(9)
    sl = torch.tensor([0.55])

    with fwAD.dual_level():
        dx = fwAD.make_dual(x, tx)
        pairs = [
            (dt(dx), _ref_dynamic_tanh(dx, dt.alpha, dt.weight, dt.bias)),
            (local_mix(dx, w), _ref_local_mix(dx, w)),
            (mix_previous(dx, s, None), _ref_mix_previous(dx, s, None)),
            (_scalar_prelu(dx, sl), F.prelu(dx, sl)),
        ]
        for got, ref in pairs:
            gp, gt = fwAD.unpack_dual(got)
            rp, rt = fwAD.unpack_dual(ref)
            assert gt is not None and rt is not None
            assert torch.allclose(gp, rp, atol=1e-5)
            assert torch.allclose(gt, rt, atol=1e-5)

    # 2. Second-order autograd (create_graph=True) matches PyTorch reference
    def check_second_order(fn_got, fn_ref, tensors):
        ts1 = [t.clone().requires_grad_(True) for t in tensors]
        g1 = torch.autograd.grad(fn_got(*ts1).pow(2).sum(), ts1, create_graph=True)
        h1 = torch.autograd.grad(sum((g * g).sum() for g in g1), ts1)

        ts2 = [t.clone().requires_grad_(True) for t in tensors]
        g2 = torch.autograd.grad(fn_ref(*ts2).pow(2).sum(), ts2, create_graph=True)
        h2 = torch.autograd.grad(sum((g * g).sum() for g in g2), ts2)

        for a, b in zip(h1, h2):
            assert torch.allclose(a, b, atol=1e-4, rtol=1e-4)

    # DynamicTanh (3D and 1D)
    a0, w0, b0 = torch.tensor([1.2]), torch.randn(9), torch.randn(9)
    for x0 in (torch.randn(2, 5, 9), torch.randn(9)):
        check_second_order(
            lambda inp, a, wt, bi: gpt._DynamicTanhFn.apply(inp, a, wt, bi),
            _ref_dynamic_tanh,
            (x0, a0, w0, b0),
        )
    # local_mix (T=5 and T=1)
    for T in (5, 1):
        check_second_order(local_mix, _ref_local_mix, (torch.randn(2, T, 9), torch.randn(3, 9)))
    # mix_previous (T=5 and T=1)
    for T in (5, 1):
        check_second_order(
            lambda inp, sh: mix_previous(inp, sh, None),
            lambda inp, sh: _ref_mix_previous(inp, sh, None),
            (torch.randn(2, T, 9), torch.randn(9)),
        )
    # _scalar_prelu (keep inputs away from 0 kink for clean 2nd derivative)
    x_nz = torch.randn(4, 9)
    x_nz = torch.where(x_nz.abs() < 0.2, x_nz.sign() * 0.5 + 0.5, x_nz)
    check_second_order(_scalar_prelu, F.prelu, (x_nz, torch.tensor([0.4])))


def test_local_mix_backward_ignores_global_meta_default_device():
    x = torch.randn(2, 5, 9, requires_grad=True)
    w = torch.randn(3, 9, requires_grad=True)
    go = torch.randn(2, 5, 9)
    prev_device = torch.get_default_device()
    try:
        torch.set_default_device("meta")
        out = local_mix(x, w)
        out.backward(go)
    finally:
        torch.set_default_device(prev_device)
    assert x.grad is not None and x.grad.device.type == "cpu"
    assert w.grad is not None and w.grad.device.type == "cpu"


def _ref_rms_norm(x):
    return F.rms_norm(x, (x.size(-1),))


def _ref_rope_rms_norm(x, cos, sin):
    return _ref_rms_norm(apply_rotary_emb(x, cos, sin))


def _ref_swiglu_rms_norm(fc_out):
    gate, value = fc_out.chunk(2, dim=-1)
    return _ref_rms_norm(F.silu(gate) * value)


def _ref_attention(q, k, v, window):
    qt, kt, vt = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    T = qt.size(2)
    gqa = kt.size(1) != qt.size(1)
    if window >= T:
        y = F.scaled_dot_product_attention(qt, kt, vt, is_causal=True, enable_gqa=gqa)
    else:
        i = torch.arange(T, device=q.device)
        mask = (i[None, :] <= i[:, None]) & (i[:, None] - i[None, :] <= window)
        y = F.scaled_dot_product_attention(qt, kt, vt, attn_mask=mask, enable_gqa=gqa)
    return y.transpose(1, 2)


def test_native_ops_v2_are_compiled_and_loaded():
    assert native.has_ops_v2()


@pytest.mark.parametrize("shape", [(1, 1), (1, 7), (3, 13, 15), (4, 64, 384), (2, 8, 1200)])
def test_rms_norm_forward_and_backward_match_pytorch(shape):
    torch.manual_seed(20)
    x = torch.randn(shape)
    if shape[0] >= 2:
        x[0] = 0.0
    go = torch.randn(shape) * 0.1
    x1, x2 = x.clone().requires_grad_(True), x.clone().requires_grad_(True)
    o1, o2 = _ref_rms_norm(x1), norm(x2)
    o1.backward(go)
    o2.backward(go)
    assert torch.allclose(o2, o1, atol=1e-5, rtol=1e-5)
    assert torch.allclose(x2.grad, x1.grad, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("shape", [(1, 1, 1, 2), (2, 17, 3, 26), (4, 64, 1, 288), (2, 8, 2, 1200)])
def test_rope_rms_norm_forward_and_backward_match_pytorch(shape):
    torch.manual_seed(21)
    B, T, H, D = shape
    x = torch.randn(shape)
    theta = torch.randn(1, T, 1, D // 2)
    cos, sin = theta.cos(), theta.sin()
    go = torch.randn(shape) * 0.1
    x1, x2 = x.clone().requires_grad_(True), x.clone().requires_grad_(True)
    o1, o2 = _ref_rope_rms_norm(x1, cos, sin), rope_rms_norm(x2, cos, sin)
    o1.backward(go)
    o2.backward(go)
    assert torch.allclose(o2, o1, atol=1e-5, rtol=1e-5)
    assert torch.allclose(x2.grad, x1.grad, atol=1e-5, rtol=1e-5)

    c_req = cos.clone().requires_grad_(True)
    s_req = sin.clone().requires_grad_(True)
    x3 = x.clone().requires_grad_(True)
    rope_rms_norm(x3, c_req, s_req).backward(go)
    assert c_req.grad is not None and s_req.grad is not None


@pytest.mark.parametrize("shape", [(1, 2), (2, 13, 14), (4, 64, 384), (2, 8, 2400)])
def test_swiglu_rms_norm_forward_and_backward_match_pytorch(shape):
    torch.manual_seed(22)
    fc = torch.randn(shape) * 2.0
    go = torch.randn((*shape[:-1], shape[-1] // 2)) * 0.1
    f1, f2 = fc.clone().requires_grad_(True), fc.clone().requires_grad_(True)
    o1, o2 = _ref_swiglu_rms_norm(f1), swiglu_rms_norm(f2)
    o1.backward(go)
    o2.backward(go)
    assert torch.allclose(o2, o1, atol=1e-5, rtol=1e-5)
    assert torch.allclose(f2.grad, f1.grad, atol=1e-5, rtol=1e-5)

    gates = torch.tensor([[-1e6, -100.0, -87.5, -1.0, 0.0, 1.0, 87.5, 100.0, 1e6]])
    vals = torch.linspace(-2.0, 2.0, 9)[None, :]
    ext = torch.cat((gates, vals), dim=-1)
    e1, e2 = ext.clone().requires_grad_(True), ext.clone().requires_grad_(True)
    oe1, oe2 = _ref_swiglu_rms_norm(e1), swiglu_rms_norm(e2)
    oe1.sum().backward()
    oe2.sum().backward()
    assert torch.allclose(oe2, oe1, atol=1e-5, rtol=1e-5)
    assert torch.allclose(e2.grad, e1.grad, atol=1e-5, rtol=1e-5)


def test_residual_mix_parity_grad_masks_and_cancellation_immunity():
    torch.manual_seed(23)
    x = torch.randn(4, 64, 384)
    x0 = torch.randn(4, 64, 384)
    a = torch.tensor(1.07)
    b = torch.tensor(-0.23)
    go = torch.randn(4, 64, 384) * 0.1

    for req_x in (False, True):
        for req_x0 in (False, True):
            for req_a in (False, True):
                for req_b in (False, True):
                    tx1, tx01 = x.clone().requires_grad_(req_x), x0.clone().requires_grad_(req_x0)
                    ta1, tb1 = a.clone().requires_grad_(req_a), b.clone().requires_grad_(req_b)
                    o1 = ta1 * tx1 + tb1 * tx01

                    tx2, tx02 = x.clone().requires_grad_(req_x), x0.clone().requires_grad_(req_x0)
                    ta2, tb2 = a.clone().requires_grad_(req_a), b.clone().requires_grad_(req_b)
                    o2 = residual_mix(tx2, tx02, ta2, tb2)
                    assert torch.allclose(o2, o1, atol=1e-6)
                    if req_x or req_x0 or req_a or req_b:
                        o1.backward(go)
                        o2.backward(go)
                        for g2, g1, req in ((tx2.grad, tx1.grad, req_x), (tx02.grad, tx01.grad, req_x0),
                                            (ta2.grad, ta1.grad, req_a), (tb2.grad, tb1.grad, req_b)):
                            assert (g2 is not None) == req
                            if req:
                                assert torch.allclose(g2, g1, atol=1e-4, rtol=1e-5)

    xc = torch.tensor([1e8, 1.0, 1.0, 1.0, -1e8, 1.0, 1.0, 1.0, 2.0])
    x0c = torch.ones_like(xc)
    ac, bc = torch.tensor(1.0, requires_grad=True), torch.tensor(0.5, requires_grad=True)
    residual_mix(xc, x0c, ac, bc).backward(torch.ones_like(xc))
    assert ac.grad.item() == pytest.approx(8.0, abs=1e-5)
    assert bc.grad.item() == pytest.approx(9.0, abs=1e-5)


@pytest.mark.parametrize(
    "B,T,H,H_kv,D,window",
    [
        (1, 1, 1, 1, 16, 0),
        (2, 7, 2, 2, 19, 3),
        (2, 127, 1, 1, 32, 127),
        (2, 128, 1, 1, 48, 64),
        (2, 129, 2, 1, 32, 0),
        (2, 129, 4, 2, 32, 40),
        (2, 257, 1, 1, 64, 128),
        (2, 257, 1, 1, 64, 512),
    ],
)
def test_tiled_attention_forward_and_backward_match_pytorch(B, T, H, H_kv, D, window):
    torch.manual_seed(24)
    q = torch.randn(B, T, H, D) * 0.5
    k = torch.randn(B, T, H_kv, D) * 0.5
    v = torch.randn(B, T, H_kv, D) * 0.5
    go = torch.randn(B, T, H, D) * 0.1

    q1, k1, v1 = q.clone().requires_grad_(True), k.clone().requires_grad_(True), v.clone().requires_grad_(True)
    o1 = _ref_attention(q1, k1, v1, window)
    o1.backward(go)

    q2, k2, v2 = q.clone().requires_grad_(True), k.clone().requires_grad_(True), v.clone().requires_grad_(True)
    o2 = _tiled_attention(q2, k2, v2, window)
    o2.backward(go)

    assert torch.allclose(o2, o1, atol=1e-5, rtol=1e-5)
    assert torch.allclose(q2.grad, q1.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(k2.grad, k1.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(v2.grad, v1.grad, atol=1e-5, rtol=1e-5)

    with torch.no_grad():
        o_eval = _tiled_attention(q, k, v, window)
    assert torch.allclose(o_eval, o1.detach(), atol=1e-5, rtol=1e-5)

    if T >= 128:
        q3, k3, v3 = q.clone().requires_grad_(True), k.clone().requires_grad_(True), v.clone().requires_grad_(True)
        o3 = attention(q3, k3, v3, window, chunk_above=128)
        o3.backward(go)
        assert torch.allclose(o3, o1, atol=1e-5, rtol=1e-5)
        assert torch.allclose(q3.grad, q1.grad, atol=1e-5, rtol=1e-5)


def test_tiled_attention_edge_cases_partial_grads_nan_saved_cap_and_dtypes(monkeypatch):
    torch.manual_seed(25)
    q = torch.randn(2, 130, 2, 24) * 0.5
    k = torch.randn(2, 130, 1, 24) * 0.5
    v = torch.randn(2, 130, 1, 24) * 0.5
    go = torch.randn_like(q) * 0.1

    for req_q, req_k, req_v in [(True, False, False), (False, True, False), (False, False, True),
                                (True, True, False), (False, False, False)]:
        qt = q.clone().requires_grad_(req_q)
        kt = k.clone().requires_grad_(req_k)
        vt = v.clone().requires_grad_(req_v)
        out = _tiled_attention(qt, kt, vt, window=64)
        ref = _ref_attention(q.clone().requires_grad_(req_q), k.clone().requires_grad_(req_k),
                             v.clone().requires_grad_(req_v), window=64)
        assert torch.allclose(out, ref, atol=1e-5)
        if req_q or req_k or req_v:
            out.backward(go)
            assert (qt.grad is not None) == req_q
            assert (kt.grad is not None) == req_k
            assert (vt.grad is not None) == req_v

    q_nan = q.clone()
    k_nan = k.clone()
    k_nan[0, 3, 0, 0] = float("nan")
    with torch.no_grad():
        o_nan = _tiled_attention(q_nan, k_nan, v, window=64)
    assert torch.isnan(o_nan[0, 5]).all()
    assert torch.isnan(o_nan[0, 15]).all()
    assert torch.isfinite(o_nan[1]).all()

    with torch.autocast("cpu", dtype=torch.bfloat16):
        qb = q.clone().requires_grad_(True)
        kb = k.clone().requires_grad_(True)
        vb = v.clone().requires_grad_(True)
        ob = attention(qb, kb, vb, window=64, chunk_above=128)
        ob.sum().backward()
    assert torch.isfinite(ob).all() and qb.grad is not None

    q_fp, k_fp, v_fp = q.clone().requires_grad_(True), k.clone().requires_grad_(True), v.clone().requires_grad_(True)
    o_fp = attention(q_fp, k_fp, v_fp, window=64, chunk_above=128)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        o_fp.backward(go)
    assert torch.isfinite(q_fp.grad).all()

    q_big = torch.zeros(1, 129, 1, 8)
    k_big = torch.zeros(1, 129, 1, 8)
    q_big[..., 0] = 1e11
    k_big[..., 0] = 1.0
    v_one = torch.ones(1, 129, 1, 8)
    with torch.no_grad():
        assert torch.allclose(attention(q_big, k_big, v_one, 129, 256), v_one, atol=1e-5)
        q_ninf = torch.full((1, 129, 1, 8), -1e19)
        k_ninf = torch.full((1, 129, 1, 8), 1e19)
        assert torch.equal(attention(q_ninf, k_ninf, v_one, 129, 256), torch.zeros_like(v_one))

    q_zero_d = torch.empty(1, 129, 1, 0)
    assert attention(q_zero_d, q_zero_d, q_zero_d, 64, 128).shape == (1, 129, 1, 0)

    q_inf = torch.ones(1, 128, 1, 1, requires_grad=True)
    k_inf = torch.ones(1, 128, 1, 1, requires_grad=True)
    v_inf = torch.zeros(1, 128, 1, 1, requires_grad=True)
    with torch.no_grad():
        v_inf[0, 1, 0, 0] = 1e30
    go_inf = torch.zeros(1, 128, 1, 1)
    go_inf[0, 0, 0, 0] = 1e20
    gq_2nd = torch.autograd.grad(_tiled_attention(q_inf, k_inf, v_inf, 0), q_inf, go_inf, create_graph=True)[0]
    assert gq_2nd[0, 0, 0, 0].item() == 0.0

    with monkeypatch.context() as mp:
        mp.setattr(gpt, "_ATTN_MAX_SAVED_FLOATS", 1)
        q_cap, k_cap, v_cap = q.clone().requires_grad_(True), k.clone().requires_grad_(True), v.clone().requires_grad_(True)
        o_cap = attention(q_cap, k_cap, v_cap, window=64, chunk_above=128)
        o_cap.backward(go)
        assert torch.allclose(o_cap, _ref_attention(q, k, v, 64), atol=1e-5)

    q64 = torch.randn(1, 5, 1, 8, dtype=torch.float64, requires_grad=True)
    k64 = torch.randn(1, 5, 1, 8, dtype=torch.float64, requires_grad=True)
    v64 = torch.randn(1, 5, 1, 8, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda a, b, c: attention(a, b, c, 3, 128), (q64, k64, v64))

    sub_fc = torch.cat((torch.full((1, 9), -88.0), torch.full((1, 9), 1e35)), dim=-1)
    assert torch.allclose(swiglu_rms_norm(sub_fc), _ref_swiglu_rms_norm(sub_fc), atol=1e-4, rtol=1e-4)

    vm_a = torch.randn(2, 1, 129, 2, 4)
    vm_fc = torch.randn(2, 4, 16)
    assert torch.vmap(lambda z: attention(z, z, z, 64, 128))(vm_a).shape == vm_a.shape
    assert torch.vmap(swiglu_rms_norm)(vm_fc).shape == (2, 4, 8)

    rx = torch.randn(4)
    assert residual_mix(rx, rx, torch.ones(1, 1), torch.ones(1, 1)).shape == (1, 4)


def test_round2_ops_lazy_neg_forward_ad_second_order_and_meta_device():
    torch.manual_seed(26)
    fwAD = torch.autograd.forward_ad

    def neg_view(t):
        v = torch._neg_view(t)
        assert v.is_neg() and v.is_contiguous()
        return v

    x_neg = neg_view(torch.randn(2, 5, 1, 12)).requires_grad_(True)
    theta = torch.randn(1, 5, 1, 6)
    cos, sin = theta.cos(), theta.sin()
    go = neg_view(torch.randn(2, 5, 1, 12))
    o_got = rope_rms_norm(x_neg, cos, sin)
    gx_got = torch.autograd.grad(o_got, x_neg, go)[0]
    x_ref = x_neg.detach().resolve_neg().clone().requires_grad_(True)
    o_ref = _ref_rope_rms_norm(x_ref, cos, sin)
    gx_ref = torch.autograd.grad(o_ref, x_ref, go.resolve_neg())[0]
    assert torch.allclose(o_got, o_ref, atol=1e-5)
    assert torch.allclose(gx_got, gx_ref, atol=1e-5)

    fc_neg = neg_view(torch.randn(2, 5, 16)).requires_grad_(True)
    go_sw = neg_view(torch.randn(2, 5, 8))
    sw_got = swiglu_rms_norm(fc_neg)
    gsw_got = torch.autograd.grad(sw_got, fc_neg, go_sw)[0]
    fc_ref = fc_neg.detach().resolve_neg().clone().requires_grad_(True)
    sw_ref = _ref_swiglu_rms_norm(fc_ref)
    gsw_ref = torch.autograd.grad(sw_ref, fc_ref, go_sw.resolve_neg())[0]
    assert torch.allclose(sw_got, sw_ref, atol=1e-5)
    assert torch.allclose(gsw_got, gsw_ref, atol=1e-5)

    q_neg = neg_view(torch.randn(1, 9, 1, 12)).requires_grad_(True)
    k_neg = neg_view(torch.randn(1, 9, 1, 12)).requires_grad_(True)
    v_neg = neg_view(torch.randn(1, 9, 1, 12)).requires_grad_(True)
    go_a = neg_view(torch.randn(1, 9, 1, 12))
    oa_got = _tiled_attention(q_neg, k_neg, v_neg, 5)
    gqa, gka, gva = torch.autograd.grad(oa_got, (q_neg, k_neg, v_neg), go_a)
    qr, kr, vr = (t.detach().resolve_neg().clone().requires_grad_(True) for t in (q_neg, k_neg, v_neg))
    oa_ref = _ref_attention(qr, kr, vr, 5)
    gqr, gkr, gvr = torch.autograd.grad(oa_ref, (qr, kr, vr), go_a.resolve_neg())
    assert torch.allclose(oa_got, oa_ref, atol=1e-5)
    assert torch.allclose(gqa, gqr, atol=1e-5)
    assert torch.allclose(gka, gkr, atol=1e-5)
    assert torch.allclose(gva, gvr, atol=1e-5)

    x = torch.randn(2, 5, 1, 12)
    tx = torch.randn_like(x)
    x0 = torch.randn_like(x)
    tx0 = torch.randn_like(x0)
    a, b = torch.tensor(0.9), torch.tensor(0.2)
    fc = torch.randn(2, 5, 16)
    tfc = torch.randn_like(fc)
    with fwAD.dual_level():
        dx = fwAD.make_dual(x, tx)
        dx0 = fwAD.make_dual(x0, tx0)
        dfc = fwAD.make_dual(fc, tfc)
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            pairs = [
                (norm(dx), _ref_rms_norm(dx)),
                (rope_rms_norm(dx, cos, sin), _ref_rope_rms_norm(dx, cos, sin)),
                (swiglu_rms_norm(dfc), _ref_swiglu_rms_norm(dfc)),
                (residual_mix(dx, dx0, a, b), a * dx + b * dx0),
                (attention(dx, dx, dx, 3, 128), _ref_attention(dx, dx, dx, 3)),
            ]
        for got, ref in pairs:
            gp, gt = fwAD.unpack_dual(got)
            rp, rt = fwAD.unpack_dual(ref)
            assert gt is not None and rt is not None
            assert torch.allclose(gp, rp, atol=1e-5)
            assert torch.allclose(gt, rt, atol=1e-5)

    def check_second_order(fn_got, fn_ref, tensors):
        ts1 = [t.clone().requires_grad_(True) for t in tensors]
        g1 = torch.autograd.grad(fn_got(*ts1).pow(2).sum(), ts1, create_graph=True)
        h1 = torch.autograd.grad(sum((g * g).sum() for g in g1), ts1)
        ts2 = [t.clone().requires_grad_(True) for t in tensors]
        g2 = torch.autograd.grad(fn_ref(*ts2).pow(2).sum(), ts2, create_graph=True)
        h2 = torch.autograd.grad(sum((g * g).sum() for g in g2), ts2)
        for u, v_t in zip(h1, h2):
            assert torch.allclose(u, v_t, atol=1e-4, rtol=1e-4)

    check_second_order(norm, _ref_rms_norm, (torch.randn(2, 5, 12),))
    check_second_order(lambda z: rope_rms_norm(z, cos, sin), lambda z: _ref_rope_rms_norm(z, cos, sin), (x,))
    check_second_order(swiglu_rms_norm, _ref_swiglu_rms_norm, (fc,))
    check_second_order(residual_mix, lambda u, v_t, c, d: c * u + d * v_t, (x, x0, a, b))
    q_s, k_s, v_s = torch.randn(1, 6, 2, 8) * 0.5, torch.randn(1, 6, 1, 8) * 0.5, torch.randn(1, 6, 1, 8) * 0.5
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        check_second_order(lambda u, w, z: _tiled_attention(u, w, z, 3),
                           lambda u, w, z: _ref_attention(u, w, z, 3), (q_s, k_s, v_s))

    prev_device = torch.get_default_device()
    try:
        torch.set_default_device("meta")
        xm = torch.randn(2, 5, 1, 12, device="cpu", requires_grad=True)
        fcm = torch.randn(2, 5, 16, device="cpu", requires_grad=True)
        x0m = torch.randn(2, 5, 1, 12, device="cpu", requires_grad=True)
        am, bm = torch.tensor(1.0, device="cpu", requires_grad=True), torch.tensor(0.2, device="cpu", requires_grad=True)
        qm = torch.randn(1, 6, 1, 12, device="cpu", requires_grad=True)
        km = torch.randn(1, 6, 1, 12, device="cpu", requires_grad=True)
        vm = torch.randn(1, 6, 1, 12, device="cpu", requires_grad=True)
        cm, sm = cos.to("cpu"), sin.to("cpu")
        (norm(xm).sum() + rope_rms_norm(xm, cm, sm).sum() + swiglu_rms_norm(fcm).sum()
         + residual_mix(xm, x0m, am, bm).sum() + _tiled_attention(qm, km, vm, 4).sum()).backward()
    finally:
        torch.set_default_device(prev_device)
    assert all(t.grad is not None and t.grad.device.type == "cpu" for t in (xm, fcm, x0m, am, bm, qm, km, vm))


@pytest.mark.parametrize("slope", [False, True])
@pytest.mark.parametrize("places", [False, True])
def test_hierarchical_head_full_vocab_native_and_vectorized_parity(slope, places):
    torch.manual_seed(27)
    head = HierarchicalHead(width=19, vocab_size=65, group_size=13, slope=slope, places=places)
    with torch.no_grad():
        head.router.weight.normal_(0, 0.3)
        for tail in head.tails:
            tail.weight.normal_(0, 0.3)
        if head.log_slope is not None:
            head.log_slope.fill_(-0.4)
        if head.places is not None:
            head.places.copy_(torch.randperm(65))

    x1 = torch.randn(1, 1, 19)
    with torch.no_grad():
        got1 = head(x1, targets=None)
        ref1 = _ref_hierarchical_head(head, x1, targets=None)
    assert torch.allclose(got1, ref1, atol=1e-5, rtol=1e-5)
    assert torch.allclose(got1.exp().sum(-1), torch.ones(1, 1), atol=1e-5)

    with torch.no_grad():
        head.tails[2].weight.mul_(-1.5)
        got_mut = head(x1, targets=None)
        ref_mut = _ref_hierarchical_head(head, x1, targets=None)
    assert torch.allclose(got_mut, ref_mut, atol=1e-5, rtol=1e-5)

    x5 = torch.randn(2, 5, 19)
    h1, h2 = x5.clone().requires_grad_(True), x5.clone().requires_grad_(True)
    go = torch.randn(2, 5, 65) * 0.05
    head_ref = copy.deepcopy(head)
    head.zero_grad(set_to_none=True)
    head_ref.zero_grad(set_to_none=True)
    lp1 = _ref_hierarchical_head(head_ref, h1, targets=None)
    lp2 = head(h2, targets=None)
    lp1.backward(go)
    lp2.backward(go)
    assert torch.allclose(lp2, lp1, atol=1e-5)
    assert torch.allclose(h2.grad, h1.grad, atol=1e-5)
    for (n, p1), (_, p2) in zip(head_ref.named_parameters(), head.named_parameters()):
        assert torch.allclose(p2.grad, p1.grad, atol=1e-5), n

    if not slope and not places:
        big = HierarchicalHead(width=11, vocab_size=600, group_size=2, slope=True, places=False)
        with torch.no_grad():
            big.router.weight.normal_(0, 0.2)
            for tail in big.tails:
                tail.weight.normal_(0, 0.2)
            big.log_slope.fill_(-0.2)
            xb = torch.randn(1, 1, 11)
            assert torch.allclose(big(xb), _ref_hierarchical_head(big, xb), atol=1e-5)

        huge = HierarchicalHead(width=1, vocab_size=16, group_size=8)
        with torch.no_grad():
            huge.router.weight.fill_(1e8)
            for tail in huge.tails:
                tail.weight.fill_(1e8)
            assert huge(torch.ones(1, 1)).exp().sum().item() == pytest.approx(1.0, abs=1e-5)
            huge.router.weight.zero_()
            for tail in huge.tails:
                tail.weight.zero_()
            handle = huge.router.register_forward_hook(lambda _m, _i, out: out + torch.tensor([[2.0, 0.0]]))
            try:
                got_hook = huge(torch.ones(1, 1))
                ref_hook = _ref_hierarchical_head(huge, torch.ones(1, 1))
                assert torch.allclose(got_hook, ref_hook, atol=1e-5)
            finally:
                handle.remove()
            huge.tails[0].weight[0, 0] = 1.00390625
            with torch.autocast("cpu", dtype=torch.bfloat16):
                assert torch.allclose(huge(torch.ones(1, 1)), _ref_hierarchical_head(huge, torch.ones(1, 1)), atol=1e-5)


def test_spelling_embed_sparse_lookup_matches_full_embedding_bag():
    torch.manual_seed(28)
    cfg = GPTConfig(sequence_len=32, vocab_size=64, n_layer=1, n_embd=24, head_group=16, spelling_trigrams=128)
    model = GPT(cfg)
    model.init_weights()
    rows_list = []
    offsets = [0]
    for tok in range(64):
        n_tri = 0 if tok == 63 else (tok % 4) + 1
        rows_list.extend([(tok * 7 + k * 13) % 128 for k in range(n_tri)])
        offsets.append(len(rows_list))
    model.spelling_rows = torch.tensor(rows_list, dtype=torch.long)
    model.spelling_offsets.copy_(torch.tensor(offsets, dtype=torch.long))
    with torch.no_grad():
        model.spelling.weight.normal_(0, 0.5)

    for idx in (
        torch.empty((1, 0), dtype=torch.long),
        torch.tensor([[63]]),
        torch.tensor([[5]]),
        torch.tensor([[63, 63, 63]]),
        torch.tensor([[0, 5, 5, 12, 63, 5]]),
        torch.arange(48).view(2, 24),
    ):
        model.spelling.zero_grad(set_to_none=True)
        got = model._spelling_embed(idx)
        go = torch.randn_like(got)
        if got.numel():
            got.backward(go)
        g_got = None if model.spelling.weight.grad is None else model.spelling.weight.grad.clone()

        model.spelling.zero_grad(set_to_none=True)
        ref = F.embedding(idx, model.spelling(model.spelling_rows, model.spelling_offsets))
        if ref.numel():
            ref.backward(go)
        g_ref = None if model.spelling.weight.grad is None else model.spelling.weight.grad.clone()

        assert torch.allclose(got, ref, atol=1e-6)
        if g_ref is not None:
            assert g_got is not None
            assert torch.allclose(g_got, g_ref, atol=1e-5)

    model_bf = copy.deepcopy(model).to(torch.bfloat16)
    with torch.no_grad():
        tok_bf = torch.tensor([[2]])
        assert torch.equal(
            model_bf._spelling_embed(tok_bf),
            F.embedding(tok_bf, model_bf.spelling(model_bf.spelling_rows, model_bf.spelling_offsets)),
        )

    model_meta = copy.deepcopy(model).to("meta")
    for shape in ((1, 1), (1, 2)):
        assert model_meta._spelling_embed(torch.empty(shape, dtype=torch.long, device="meta")).shape == (*shape, 24)


def test_native_ops_v2_are_thread_safe_under_concurrent_openmp_teams():
    torch.manual_seed(29)
    prev_threads = torch.get_num_threads()
    try:
        B, T, H, D = 2, 136, 1, 256
        assert B * T * H * D >= 65_536
        theta = torch.randn(1, T, 1, D // 2)
        cos, sin = theta.cos(), theta.sin()
        head = HierarchicalHead(width=128, vocab_size=1024, group_size=64, slope=True)
        with torch.no_grad():
            head.router.weight.normal_(0, 0.1)
            for tail in head.tails:
                tail.weight.normal_(0, 0.1)
            head.log_slope.fill_(-0.3)

        inputs = [
            (
                torch.randn(B, T, H, D) * 0.5,
                torch.randn(B, T, H, D) * 0.5,
                torch.randn(B, T, 2 * D) * 0.5,
                torch.randn(B, T, H, D) * 0.05,
                torch.randn(1, 1, 128),
            )
            for _ in range(4)
        ]

        def run_all(item, nt):
            torch.set_num_threads(nt)
            x0, k0, fc0, go, hx = item
            x = x0.clone().requires_grad_(True)
            k = k0.clone().requires_grad_(True)
            fc = fc0.clone().requires_grad_(True)
            a = torch.tensor(1.05, requires_grad=True)
            b = torch.tensor(0.15, requires_grad=True)
            m = residual_mix(x, k, a, b)
            q = rope_rms_norm(m, cos, sin)
            kv = rope_rms_norm(k, cos, sin)
            y = _tiled_attention(q, kv, kv, window=64)
            y = norm(y)
            sw = swiglu_rms_norm(fc)
            loss = (y * go).sum() + sw.sum() * 0.01
            grads = torch.autograd.grad(loss, (x, k, fc, a, b))
            with torch.no_grad():
                lp = head(hx)
            return y.detach(), sw.detach(), lp, grads

        refs = [run_all(item, 1) for item in inputs]
        with ThreadPoolExecutor(max_workers=4) as pool:
            got = list(pool.map(lambda item: run_all(item, 2), inputs))

        for (yr, swr, lpr, gsr), (yg, swg, lpg, gsg) in zip(refs, got):
            assert torch.allclose(yg, yr, atol=1e-5)
            assert torch.allclose(swg, swr, atol=1e-5)
            assert torch.allclose(lpg, lpr, atol=1e-5)
            for gr, gg in zip(gsr, gsg):
                assert torch.allclose(gg, gr, atol=1e-4, rtol=1e-4)
    finally:
        torch.set_num_threads(prev_threads)


def _ref_attention_doc(q, k, v, window, min_key):
    B, T, H, D = q.shape
    H_kv = k.size(2)
    g = H // H_kv
    qt = q.transpose(1, 2)
    kt = k.transpose(1, 2)
    vt = v.transpose(1, 2)
    if g > 1:
        kt = kt.repeat_interleave(g, dim=1)
        vt = vt.repeat_interleave(g, dim=1)
    qi = torch.arange(T, device=q.device)
    kj = torch.arange(T, device=q.device)
    left = torch.maximum(qi[None, :] - window, min_key.to(q.device))
    mask = (kj[None, None, :] <= qi[None, :, None]) & (kj[None, None, :] >= left[:, :, None])
    scores = torch.matmul(qt, kt.transpose(-2, -1)) * (D ** -0.5)
    scores = scores.masked_fill(~mask[:, None, :, :], float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, vt).transpose(1, 2)


def _make_doc_min_key(B, T):
    idx = torch.full((B, T), 5, dtype=torch.long)
    row0_bos = [0, 5, 6, 37, 127, 128, 129, 200]
    row1_bos = [11, 70, 130, 255]
    for b in range(B):
        positions = row0_bos if b % 2 == 0 else row1_bos
        for p in positions:
            if p < T:
                idx[b, p] = 0
    return doc_starts(idx, bos=0)


@pytest.mark.parametrize(
    "B,T,H,H_kv,D,window",
    [
        (1, 1, 1, 1, 16, 0),
        (2, 7, 2, 2, 19, 3),
        (2, 128, 2, 2, 32, 64),
        (2, 129, 2, 1, 32, 0),
        (2, 140, 4, 2, 32, 40),
        (2, 260, 2, 1, 48, 512),
    ],
)
def test_tiled_attention_and_attention_with_min_key_match_reference(B, T, H, H_kv, D, window):
    torch.manual_seed(30)
    q = torch.randn(B, T, H, D) * 0.5
    k = torch.randn(B, T, H_kv, D) * 0.5
    v = torch.randn(B, T, H_kv, D) * 0.5
    go = torch.randn(B, T, H, D) * 0.1
    min_key = _make_doc_min_key(B, T)

    q1, k1, v1 = q.clone().requires_grad_(True), k.clone().requires_grad_(True), v.clone().requires_grad_(True)
    o1 = _ref_attention_doc(q1, k1, v1, window, min_key)
    o1.backward(go)

    q2, k2, v2 = q.clone().requires_grad_(True), k.clone().requires_grad_(True), v.clone().requires_grad_(True)
    o2 = _tiled_attention(q2, k2, v2, window, min_key=min_key)
    o2.backward(go)
    assert torch.allclose(o2, o1, atol=1e-5, rtol=1e-5)
    assert torch.allclose(q2.grad, q1.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(k2.grad, k1.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(v2.grad, v1.grad, atol=1e-5, rtol=1e-5)

    with torch.no_grad():
        o_eval = _tiled_attention(q, k, v, window, min_key=min_key)
    assert torch.allclose(o_eval, o1.detach(), atol=1e-5, rtol=1e-5)

    q3, k3, v3 = q.clone().requires_grad_(True), k.clone().requires_grad_(True), v.clone().requires_grad_(True)
    o3 = attention(q3, k3, v3, window, chunk_above=128, min_key=min_key)
    o3.backward(go)
    assert torch.allclose(o3, o1, atol=1e-5, rtol=1e-5)
    assert torch.allclose(q3.grad, q1.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(k3.grad, k1.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(v3.grad, v1.grad, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("T", [32, 140])
def test_attention_with_min_key_noncontiguous_lazy_neg_and_partial_grads(T):
    torch.manual_seed(31)
    B, H, H_kv, D, window = 2, 4, 2, 24, 40
    q_base = torch.randn(B, H, T, D).transpose(1, 2) * 0.5
    k_base = torch.randn(B, H_kv, T, D).transpose(1, 2) * 0.5
    v_base = torch.randn(B, H_kv, T, D).transpose(1, 2) * 0.5
    go = torch.randn(B, H, T, D).transpose(1, 2) * 0.1
    assert not q_base.is_contiguous() and not go.is_contiguous()

    mk_full = _make_doc_min_key(B, T)
    mk_pad = torch.zeros(B, 2 * T, dtype=torch.int64)
    mk_pad[:, ::2] = mk_full
    min_key_nc = mk_pad[:, ::2]
    assert not min_key_nc.is_contiguous()

    # Lazy negative views (is_neg() == True) on inputs (forward + backward)
    def lazy_neg(t):
        out = torch.complex(torch.zeros_like(t), t).conj().imag
        assert out.is_neg()
        return out

    qn_src = q_base.detach().contiguous().clone().requires_grad_(True)
    kn_src = k_base.detach().contiguous().clone().requires_grad_(True)
    vn_src = v_base.detach().contiguous().clone().requires_grad_(True)
    o_ref_neg = _ref_attention_doc(-qn_src, -kn_src, -vn_src, window, mk_full)
    o_ref_neg.backward(go)

    qn_got = q_base.detach().contiguous().clone().requires_grad_(True)
    kn_got = k_base.detach().contiguous().clone().requires_grad_(True)
    vn_got = v_base.detach().contiguous().clone().requires_grad_(True)
    o_neg = attention(lazy_neg(qn_got), lazy_neg(kn_got), lazy_neg(vn_got),
                      window, chunk_above=128, min_key=min_key_nc)
    o_neg.backward(go)
    assert torch.allclose(o_neg, o_ref_neg, atol=1e-5, rtol=1e-5)
    assert torch.allclose(qn_got.grad, qn_src.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(kn_got.grad, kn_src.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(vn_got.grad, vn_src.grad, atol=1e-5, rtol=1e-5)

    for req_q in (False, True):
        for req_k in (False, True):
            for req_v in (False, True):
                q1 = q_base.detach().clone().requires_grad_(req_q)
                k1 = k_base.detach().clone().requires_grad_(req_k)
                v1 = v_base.detach().clone().requires_grad_(req_v)
                o1 = _ref_attention_doc(q1, k1, v1, window, mk_full)

                q2 = q_base.detach().clone().requires_grad_(req_q)
                k2 = k_base.detach().clone().requires_grad_(req_k)
                v2 = v_base.detach().clone().requires_grad_(req_v)
                o2 = attention(q2, k2, v2, window, chunk_above=128, min_key=min_key_nc)
                assert torch.allclose(o2, o1, atol=1e-5, rtol=1e-5)

                if req_q or req_k or req_v:
                    o1.backward(go)
                    o2.backward(go)
                    for g2, g1, req in ((q2.grad, q1.grad, req_q), (k2.grad, k1.grad, req_k),
                                        (v2.grad, v1.grad, req_v)):
                        assert (g2 is not None) == req
                        if req:
                            assert torch.allclose(g2, g1, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("H,H_kv", [(2, 2), (4, 2)])
def test_tiled_attention_with_min_key_double_backward_matches_reference(H, H_kv):
    torch.manual_seed(32)
    B, T, D, window = 2, 132, 16, 40
    q = torch.randn(B, T, H, D) * 0.4
    k = torch.randn(B, T, H_kv, D) * 0.4
    v = torch.randn(B, T, H_kv, D) * 0.4
    go = torch.randn(B, T, H, D) * 0.1
    min_key = _make_doc_min_key(B, T)

    q1, k1, v1 = q.clone().requires_grad_(True), k.clone().requires_grad_(True), v.clone().requires_grad_(True)
    o1 = _ref_attention_doc(q1, k1, v1, window, min_key)
    dq1, dk1, dv1 = torch.autograd.grad((o1 * go).sum(), (q1, k1, v1), create_graph=True)
    h1 = torch.autograd.grad((dq1.square().sum() + dk1.square().sum() + dv1.square().sum()), (q1, k1, v1))

    q2, k2, v2 = q.clone().requires_grad_(True), k.clone().requires_grad_(True), v.clone().requires_grad_(True)
    o2 = _tiled_attention(q2, k2, v2, window, min_key=min_key)
    dq2, dk2, dv2 = torch.autograd.grad((o2 * go).sum(), (q2, k2, v2), create_graph=True)
    h2 = torch.autograd.grad((dq2.square().sum() + dk2.square().sum() + dv2.square().sum()), (q2, k2, v2))

    assert torch.allclose(o2, o1, atol=1e-5, rtol=1e-5)
    for g2, g1 in zip((dq2, dk2, dv2), (dq1, dk1, dv1)):
        assert torch.allclose(g2, g1, atol=1e-5, rtol=1e-5)
    for g2, g1 in zip(h2, h1):
        assert torch.allclose(g2, g1, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("chunk_above", [4, 32])
def test_attention_with_min_key_float64_gradcheck(chunk_above):
    torch.manual_seed(33)
    B, T, H, H_kv, D, window = 2, 10, 2, 1, 6, 5
    q = (torch.randn(B, T, H, D, dtype=torch.float64) * 0.4).requires_grad_(True)
    k = (torch.randn(B, T, H_kv, D, dtype=torch.float64) * 0.4).requires_grad_(True)
    v = (torch.randn(B, T, H_kv, D, dtype=torch.float64) * 0.4).requires_grad_(True)
    min_key = _make_doc_min_key(B, T)
    assert torch.autograd.gradcheck(
        lambda q_, k_, v_: attention(q_, k_, v_, window, chunk_above=chunk_above, min_key=min_key),
        (q, k, v),
        eps=1e-6,
        atol=1e-4,
    )


def test_attention_with_min_key_supports_vmap_bf16_and_saved_floats_fallback(monkeypatch):
    torch.manual_seed(34)
    # 1. torch.vmap with T >= 128 (both all-batched and min_key-only batched)
    V, B, T, H, H_kv, D, window = 2, 1, 132, 2, 1, 16, 40
    qv = (torch.randn(V, B, T, H, D) * 0.4).requires_grad_(True)
    kv = (torch.randn(V, B, T, H_kv, D) * 0.4).requires_grad_(True)
    vv = (torch.randn(V, B, T, H_kv, D) * 0.4).requires_grad_(True)
    mkv = torch.stack([_make_doc_min_key(B, T), _make_doc_min_key(2, T)[1:2]], dim=0)
    go = torch.randn(V, B, T, H, D) * 0.1

    out_vmap = torch.vmap(lambda q_, k_, v_, m_: attention(q_, k_, v_, window, chunk_above=128, min_key=m_))(
        qv, kv, vv, mkv
    )
    out_vmap.backward(go)
    for i in range(V):
        qi = qv[i].detach().clone().requires_grad_(True)
        ki = kv[i].detach().clone().requires_grad_(True)
        vi = vv[i].detach().clone().requires_grad_(True)
        ref = _ref_attention_doc(qi, ki, vi, window, mkv[i])
        ref.backward(go[i])
        assert torch.allclose(out_vmap[i], ref, atol=1e-5, rtol=1e-5)
        assert torch.allclose(qv.grad[i], qi.grad, atol=1e-5, rtol=1e-5)
        assert torch.allclose(kv.grad[i], ki.grad, atol=1e-5, rtol=1e-5)
        assert torch.allclose(vv.grad[i], vi.grad, atol=1e-5, rtol=1e-5)

    # min_key alone vmapped while q/k/v are plain tensors
    out_mk_only = torch.vmap(
        lambda m_: attention(qv[0].detach(), kv[0].detach(), vv[0].detach(), window, chunk_above=128, min_key=m_)
    )(mkv)
    for i in range(V):
        ref = _ref_attention_doc(qv[0].detach(), kv[0].detach(), vv[0].detach(), window, mkv[i])
        assert torch.allclose(out_mk_only[i], ref, atol=1e-5, rtol=1e-5)

    # 2. BF16 autocast with T >= 128 and min_key
    qb = (torch.randn(2, 136, 2, 1, 16)[:, :, :, 0, :] * 0.4).requires_grad_(True)
    kb = (torch.randn(2, 136, 1, 16) * 0.4).requires_grad_(True)
    vb = (torch.randn(2, 136, 1, 16) * 0.4).requires_grad_(True)
    mkb = _make_doc_min_key(2, 136)
    gob = torch.randn_like(qb) * 0.1
    with torch.autocast("cpu", dtype=torch.bfloat16):
        ob = attention(qb, kb, vb, 40, chunk_above=128, min_key=mkb)
    ob.backward(gob)
    assert torch.isfinite(ob).all()
    assert torch.isfinite(qb.grad).all() and torch.isfinite(kb.grad).all() and torch.isfinite(vb.grad).all()
    ref_b = _ref_attention_doc(qb.detach().bfloat16(), kb.detach().bfloat16(), vb.detach().bfloat16(), 40, mkb)
    assert torch.allclose(ob.float(), ref_b.float(), atol=5e-2, rtol=5e-2)

    # 3. Saved-floats cap forces fallback to both chunked and unchunked SDPA with min_key
    monkeypatch.setattr(gpt, "_ATTN_MAX_SAVED_FLOATS", 1)
    T_fb = 140
    qf = torch.randn(2, T_fb, 4, 24) * 0.5
    kf = torch.randn(2, T_fb, 2, 24) * 0.5
    vf = torch.randn(2, T_fb, 2, 24) * 0.5
    gof = torch.randn_like(qf) * 0.1
    mkf = _make_doc_min_key(2, T_fb)

    q_ref, k_ref, v_ref = qf.clone().requires_grad_(True), kf.clone().requires_grad_(True), vf.clone().requires_grad_(True)
    o_ref = _ref_attention_doc(q_ref, k_ref, v_ref, 40, mkf)
    o_ref.backward(gof)

    for chunk_above in (64, 256):
        q2, k2, v2 = qf.clone().requires_grad_(True), kf.clone().requires_grad_(True), vf.clone().requires_grad_(True)
        o2 = attention(q2, k2, v2, 40, chunk_above=chunk_above, min_key=mkf)
        o2.backward(gof)
        assert torch.allclose(o2, o_ref, atol=1e-5, rtol=1e-5)
        assert torch.allclose(q2.grad, q_ref.grad, atol=1e-5, rtol=1e-5)
        assert torch.allclose(k2.grad, k_ref.grad, atol=1e-5, rtol=1e-5)
        assert torch.allclose(v2.grad, v_ref.grad, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("T,split,H,H_kv", [(32, 17, 2, 2), (140, 65, 2, 2), (140, 128, 4, 2)])
def test_attention_with_min_key_has_zero_cross_document_output_and_gradient_leakage(T, split, H, H_kv):
    torch.manual_seed(35)
    B, D, window = 2, 24, 512
    idx = torch.ones((B, T), dtype=torch.long)
    idx[:, 0] = 0
    idx[:, split] = 0
    min_key = doc_starts(idx, bos=0)

    q = torch.randn(B, T, H, D) * 0.5
    k = torch.randn(B, T, H_kv, D) * 0.5
    v = torch.randn(B, T, H_kv, D) * 0.5

    q_mod, k_mod, v_mod = q.clone(), k.clone(), v.clone()
    q_mod[:, :split] += 10.0
    k_mod[:, :split] -= 7.0
    v_mod[:, :split] += 13.0

    with torch.no_grad():
        o1 = attention(q, k, v, window, chunk_above=128, min_key=min_key)
        o2 = attention(q_mod, k_mod, v_mod, window, chunk_above=128, min_key=min_key)
        assert torch.equal(o2[:, split:], o1[:, split:])

    qg = q.clone().requires_grad_(True)
    kg = k.clone().requires_grad_(True)
    vg = v.clone().requires_grad_(True)
    og = attention(qg, kg, vg, window, chunk_above=128, min_key=min_key)
    og[:, split:].square().sum().backward()
    assert qg.grad[:, :split].abs().max().item() == 0.0
    assert kg.grad[:, :split].abs().max().item() == 0.0
    assert vg.grad[:, :split].abs().max().item() == 0.0
    assert qg.grad[:, split:].abs().max().item() > 0.0


def test_native_softmax_min_key_rejects_invalid_inputs():
    scores = torch.randn(4, 8, 8)
    probs = torch.softmax(scores, dim=-1)
    d_buf = torch.randn_like(scores)
    for bad in (
        torch.zeros((2, 16), dtype=torch.int32),
        torch.zeros((2, 16), dtype=torch.float32),
        torch.zeros((16,), dtype=torch.int64),
        torch.zeros((2, 1, 16), dtype=torch.int64),
        torch.zeros((3, 16), dtype=torch.int64),
        torch.zeros((2, 4), dtype=torch.int64),
    ):
        with pytest.raises(ValueError):
            native.attn_masked_softmax_inplace(scores.clone(), 0, 0, 8, 0.25, min_key=bad)
        with pytest.raises(ValueError):
            native.attn_softmax_bwd_inplace(probs, d_buf.clone(), 0, 0, 8, 0.25, min_key=bad)
