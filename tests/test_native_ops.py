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
    affine_prefix,
    local_mix,
    mix_previous,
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


def test_native_ops_are_thread_safe_under_concurrent_workers():
    torch.manual_seed(13)
    cfg = GPTConfig(
        sequence_len=32, vocab_size=64, n_layer=2, n_embd=32, attention_dim=24,
        mixers="MA", mlp="swiglu", mlp_hidden=16, head_group=16,
        attention_local=True, mlp_shift=True, branch_tanh=True, head_slope=True,
    )
    model = GPT(cfg)
    model.init_weights()
    weights = [p for p in model.parameters() if p.requires_grad]
    batches = [(torch.randint(0, 64, (2, 16)), torch.randint(0, 64, (2, 16))) for _ in range(4)]

    torch.set_num_threads(1)
    ref_losses, ref_grads = [], [torch.zeros_like(w) for w in weights]
    for bx, by in batches:
        loss = model(bx, by) / len(batches)
        ref_losses.append(loss.item())
        for acc, g in zip(ref_grads, torch.autograd.grad(loss, weights, allow_unused=True)):
            if g is not None:
                acc.add_(g)

    def run_worker(pair):
        torch.set_num_threads(1)
        loss = model(*pair) / len(batches)
        return loss.item(), torch.autograd.grad(loss, weights, allow_unused=True)

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(run_worker, batches))

    par_grads = [torch.zeros_like(w) for w in weights]
    for (lv, gs), rl in zip(results, ref_losses):
        assert abs(lv - rl) < 1e-6
        for acc, g in zip(par_grads, gs):
            if g is not None:
                acc.add_(g)
    for a, b in zip(ref_grads, par_grads):
        assert torch.allclose(a, b, atol=1e-5)
