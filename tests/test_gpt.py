import pytest
import torch
import torch.nn.functional as F

from gpt import (GPT, MLP, CausalGatedConv, CausalSelfAttention, GatedState, GPTConfig, HashedMLP, ProductKeyMemory,
                 SIGN_ROWS, current_names, doc_starts, has_stem, has_ve, muon_step_fused, norm, pair_rows,
                 pair_sign_rows, sign_table)

HYBRID = dict(n_layer=4, attention_dim=24, mixers="CACA", mlp="swiglu")
PAIRS = dict(HYBRID, mlp_hidden=16, conv_hidden=16, shared_decays=True, pair_buckets=(61, 67))
# hybrid-pairs with every finding of cpu-language-model-autoresearch that changes the layers (learn.py's "layers")
LAYERS = dict(PAIRS, attention_local=True, attention_norm=True, mlp_norm=True, mlp_shift=True, branch_tanh=True,
              head_slope=True)
# hybrid-pairs with input-gated recurrent states in place of the convolutions (learn.py's "memory")
MEMORY = dict(PAIRS, mixers="MAMA")
# hybrid-pairs with its layer findings and hashed MLPs of 16 blocks, two of which each token uses (learn.py's
# --mlp-blocks 16 --mlp-active 2)
HASHED = dict(LAYERS, mlp_blocks=16, mlp_active=2)
# hybrid-pairs as learn.py builds it (its layer findings and gated states), whose tokens may leave after two of its
# four blocks, the others reading the last two twice (learn.py's --exit-layer 2 --deep-loops 2)
EXITS = dict(LAYERS, mixers="MAMA", exit_layer=2, deep_loops=2)
XSA = dict(LAYERS, exclusive_attention=True)
PAIR_SIGNS = dict(LAYERS, pair_signs=True)
STEM = dict(LAYERS, stem=True)
ALL_NEW = dict(LAYERS, exclusive_attention=True, pair_signs=True, stem=True)
EXITS_NEW = dict(EXITS, exclusive_attention=True, pair_signs=True, stem=True)


def tiny(**changes):
    torch.manual_seed(0)
    model = GPT(GPTConfig(**{**dict(sequence_len=64, vocab_size=64, n_layer=2, n_embd=32, short_window=8,
                                    train_length=16, head_group=16), **changes}))
    model.init_weights()
    with torch.no_grad():  # weights that make every layer matter, as after training
        for block in model.transformer.h:
            block.attn.c_proj.weight.normal_(0, 0.1)
            block.mlp.c_proj.weight.normal_(0, 0.1)
            if hasattr(block.attn, "average_weights"):
                block.attn.average_weights.normal_(0, 0.5)
                block.attn.temporal.normal_(0, 0.5)
        if model.pairs is not None:
            model.pairs.weight.normal_(0, 0.5)
        for table in model.stem_embeds.values():
            table.weight.normal_(0, 0.5)
        for name, parameter in model.named_parameters():  # the findings' small weights away from where they start
            if (name.endswith(("qkv_temporal", "time_mix", "log_slope", "forget_bias", "exclusive_shares"))
                    or "_norm." in name):
                parameter.add_(torch.randn_like(parameter) * 0.3)
    return model


@pytest.mark.parametrize("changes", [{}, HYBRID, PAIRS, LAYERS, MEMORY, HASHED, EXITS,
                                     XSA, PAIR_SIGNS, STEM, ALL_NEW, EXITS_NEW],
                         ids=["attention", "hybrid", "hybrid-pairs", "hybrid-pairs-with-layer-findings",
                              "gated-memory", "hashed-mlps", "exits-and-loops",
                              "xsa", "pair-signs", "stem", "xsa-pair-signs-stem", "exits-and-loops-with-new"])
def test_the_head_gives_a_distribution_whose_loss_matches_the_training_loss(changes):
    model = tiny(**changes)
    x = torch.randint(0, 64, (2, 40))
    y = torch.randint(0, 64, (2, 40))
    logp = model(x)
    assert torch.allclose(logp.exp().sum(-1), torch.ones(2, 40), atol=1e-5)
    picked = -logp.gather(-1, y[..., None])[..., 0]
    assert torch.allclose(model(x, y, reduction="none").view(2, 40), picked, atol=1e-5)


@pytest.mark.parametrize("changes", [{}, HYBRID, PAIRS, LAYERS, MEMORY, HASHED, EXITS,
                                     XSA, PAIR_SIGNS, STEM, ALL_NEW, EXITS_NEW],
                         ids=["attention", "hybrid", "hybrid-pairs", "hybrid-pairs-with-layer-findings",
                              "gated-memory", "hashed-mlps", "exits-and-loops",
                              "xsa", "pair-signs", "stem", "xsa-pair-signs-stem", "exits-and-loops-with-new"])
def test_long_inputs_read_in_chunks_give_the_same_predictions_as_short_ones(changes):
    model = tiny(**changes)
    x = torch.randint(0, 64, (1, 40))
    assert torch.allclose(model(x)[:, :16], model(x[:, :16]), atol=1e-5)


@pytest.mark.parametrize("changes", [{}, HYBRID, PAIRS, LAYERS, MEMORY, HASHED, EXITS,
                                     XSA, PAIR_SIGNS, STEM, ALL_NEW, EXITS_NEW],
                         ids=["attention", "hybrid", "hybrid-pairs", "hybrid-pairs-with-layer-findings",
                              "gated-memory", "hashed-mlps", "exits-and-loops",
                              "xsa", "pair-signs", "stem", "xsa-pair-signs-stem", "exits-and-loops-with-new"])
def test_each_prediction_reads_only_the_tokens_before_it(changes):
    model = tiny(**changes)
    x = torch.randint(0, 64, (2, 40))
    changed = x.clone()
    changed[:, 25:] = (changed[:, 25:] + 1) % 64
    assert torch.allclose(model(x)[:, :25], model(changed)[:, :25], atol=1e-5)
    assert not torch.allclose(model(x)[:, 25:], model(changed)[:, 25:], atol=1e-5)


def test_a_long_window_reads_no_further_back_than_its_length():
    model = tiny(n_layer=1, window_pattern="L", long_window=8, train_length=64)
    x = torch.randint(0, 64, (1, 40))
    far, near = x.clone(), x.clone()
    far[0, 30], near[0, 33] = (x[0, 30] + 1) % 64, (x[0, 33] + 1) % 64
    assert torch.allclose(model(far)[0, 39], model(x)[0, 39], atol=1e-6)  # 9 tokens back
    assert not torch.allclose(model(near)[0, 39], model(x)[0, 39], atol=1e-6)  # 6 tokens back


def test_the_hybrid_learns_with_its_optimizer():
    model = tiny(**HYBRID)
    optimizer = model.setup_optimizer(unembedding_lr=0.004, embedding_lr=0.3, matrix_lr=0.02, weight_decay=0.0,
                                      adam_betas=(0.8, 0.95), scalar_lr=0.5, router_lr_scale=2.0)
    x = torch.randint(0, 64, (4, 32))
    first = model(x[:, :-1], x[:, 1:]).item()
    for _ in range(30):
        model(x[:, :-1], x[:, 1:]).backward()
        optimizer.step()
        model.zero_grad(set_to_none=True)
    assert model(x[:, :-1], x[:, 1:]).item() < first - 0.5


def test_weights_saved_under_a_parameters_earlier_name_load_under_its_name_now():
    model = tiny(**HYBRID)
    saved = {name.replace("average_weights", "memory_weights"): value for name, value in model.state_dict().items()}
    assert any(name.endswith("memory_weights") for name in saved)
    loaded = GPT(model.config)
    loaded.load_state_dict(current_names(saved))
    x = torch.randint(0, 64, (2, 40))
    assert torch.equal(loaded(x), model(x))


def test_a_pair_of_tokens_gets_the_same_rows_wherever_it_occurs_one_in_each_table():
    tokens = torch.tensor([[5, 7, 9, 5, 7, 9]])
    rows = pair_rows(tokens, (61, 67), 64)
    assert rows.shape == (1, 6, 2)
    assert torch.equal(rows[0, 1], rows[0, 4]) and torch.equal(rows[0, 2], rows[0, 5])
    assert not torch.equal(rows[0, 0], rows[0, 3])  # (pad, 5) against (9, 5)
    assert rows[..., 0].max() < 61 and 61 <= rows[..., 1].min() and rows[..., 1].max() < 61 + 67


def test_tables_of_token_pairs_start_silent_and_learn_in_the_rows_that_a_batch_used():
    torch.manual_seed(0)
    model = GPT(GPTConfig(sequence_len=64, vocab_size=64, n_embd=32, short_window=8, train_length=16, head_group=16,
                          **PAIRS))
    model.init_weights()
    assert tuple(model.pairs.weight.shape) == (61 + 67, 16) and not model.pairs.weight.any()
    optimizer = model.setup_optimizer(unembedding_lr=0.004, embedding_lr=0.3, matrix_lr=0.02, weight_decay=0.0,
                                      adam_betas=(0.8, 0.95), scalar_lr=0.5, router_lr_scale=2.0, equilibrate=True)
    x = torch.tensor([[1, 2, 3, 1, 2, 3, 4, 5]])
    first = model(x[:, :-1], x[:, 1:]).item()
    for _ in range(30):
        model(x[:, :-1], x[:, 1:]).backward()
        optimizer.step()
        model.zero_grad(set_to_none=True)
    assert model(x[:, :-1], x[:, 1:]).item() < first - 0.5
    used = pair_rows(x[:, :-1], (61, 67), 64).unique()
    changed = model.pairs.weight.detach().abs().sum(1).nonzero()[:, 0]
    assert torch.equal(changed, used)


def test_a_convolution_whose_channels_share_their_decay_rates_mixes_as_one_with_those_rates_in_every_channel():
    torch.manual_seed(0)
    settings = dict(sequence_len=64, vocab_size=64, n_embd=32, conv_hidden=16)
    shared = CausalGatedConv(GPTConfig(**settings, shared_decays=True), 0)
    each = CausalGatedConv(GPTConfig(**settings), 0)
    assert tuple(shared.decay_logits.shape) == (8, 1) and tuple(each.decay_logits.shape) == (8, 16)
    with torch.no_grad():
        for parameter in shared.parameters():
            parameter.normal_(0, 0.5)
        each.load_state_dict({name: value.expand(8, 16) if name == "decay_logits" else value
                              for name, value in shared.state_dict().items()})
    x = torch.randn(2, 40, 32)
    assert torch.allclose(shared(x, None), each(x, None), atol=1e-5)


@pytest.mark.parametrize("equilibrate", [True, False], ids=["rows at one norm", "rows as they are"])
def test_muon_with_its_momentums_rows_at_one_norm_steps_the_same_whatever_the_size_of_each_row(equilibrate):
    torch.manual_seed(0)
    gradient = torch.randn(1, 6, 4)
    scaled = gradient * torch.tensor([1.0, 100.0, 0.01, 1.0, 10.0, 1.0])[None, :, None]

    def stepped(gradients):
        weights = torch.zeros(1, 6, 4)
        muon_step_fused(gradients.clone(), weights, torch.zeros(1, 6, 4), torch.zeros(1, 6, 1), momentum=0.85,
                        lr=0.1, wd=0.0, beta2=0.8, ns_steps=5, red_dim=-1, equilibrate=equilibrate)
        return weights

    assert torch.allclose(stepped(gradient), stepped(scaled), atol=1e-5) == equilibrate



def test_a_product_key_memory_reads_the_rows_whose_paired_sub_keys_score_best():
    torch.manual_seed(0)
    memory = ProductKeyMemory(16, sub_keys=8, key_dim=8, topk=3)
    torch.nn.init.normal_(memory.keys_first)
    torch.nn.init.normal_(memory.keys_second)
    x = torch.randn(2, 5, 16)
    rows, weights = memory.rows(x)
    query = torch.nn.functional.rms_norm(memory.query(x.reshape(-1, 16)), (8,))
    every = (query[:, :4] @ memory.keys_first.T)[:, :, None] + (query[:, 4:] @ memory.keys_second.T)[:, None, :]
    best, expected = every.flatten(1).topk(3, -1)   # the best of all 64 rows, which the halves' best 3 each hold
    assert torch.equal(rows, expected) and torch.allclose(weights, best.softmax(-1))


def test_a_model_with_a_memory_at_zero_predicts_as_without_and_learns_only_the_rows_it_read():
    settings = dict(n_layer=2, n_embd=32, pair_buckets=(61, 67), mixers="CA", mlp="swiglu", mlp_hidden=16,
                    conv_hidden=16, attention_dim=24, shared_decays=True)
    plain, remembering = tiny(**settings), tiny(**settings, memory_sub_keys=8, memory_key_dim=8, memory_topk=2,
                                                memory_layer=0)
    remembering.load_state_dict(plain.state_dict(), strict=False)
    x = torch.randint(0, 64, (2, 12))
    assert torch.allclose(plain(x), remembering(x), atol=1e-6)   # its rows start at zero
    optimizer = remembering.setup_optimizer(unembedding_lr=0.004, embedding_lr=0.3, matrix_lr=0.02, weight_decay=0.0,
                                            adam_betas=(0.8, 0.95), scalar_lr=0.5)
    remembering(x[:, :-1], x[:, 1:]).backward()
    read = remembering.memory.values.weight.grad.coalesce().indices()[0].unique()
    assert 0 < len(read) < 64   # a few of its 64 rows
    optimizer.step()
    changed = (remembering.memory.values.weight != 0).any(-1).nonzero()[:, 0]
    assert set(changed.tolist()) == set(read.tolist())   # only the rows that were read have learned
    assert remembering.estimate_flops(12) < plain.estimate_flops(12) + 6 * 1000   # its rows cost no compute


@pytest.mark.parametrize("changes", [{}, HYBRID, PAIRS, MEMORY, dict(PAIRS, mlp_blocks=16, mlp_active=2, mlp_norm=True),
                                     dict(MEMORY, exit_layer=2, deep_loops=2), EXITS,
                                     dict(PAIRS, exit_layer=1, exit_share=1.0, deep_loops=3),
                                     XSA, PAIR_SIGNS, STEM, ALL_NEW, EXITS_NEW],
                         ids=["attention", "hybrid", "hybrid-pairs", "gated-memory", "hashed-mlps", "exits-and-loops",
                              "exits-and-loops-with-layer-findings", "loops-alone",
                              "xsa", "pair-signs", "stem", "xsa-pair-signs-stem", "exits-and-loops-with-new"])
def test_a_model_reading_one_token_at_a_time_predicts_as_it_does_reading_the_row_whole(changes):
    model = tiny(**changes).eval()
    assert model.steps()
    x = torch.randint(0, 64, (1, 60))  # longer than the windows (8) and the lags of the second layer (56)
    with torch.no_grad():
        whole, hidden = model(x, hidden=True)
    cache = {}
    for t in range(60):
        log_probs, state = model.step(int(x[0, t]), cache)
        assert torch.allclose(log_probs, whole[0, t], atol=1e-4), t
        assert torch.allclose(state, hidden[0, t], atol=1e-4), t


def test_a_gated_state_moves_toward_each_value_by_its_share_and_learns_as_the_step_by_step_recurrence():
    torch.manual_seed(0)
    values = torch.randn(2, 13, 5, dtype=torch.float64, requires_grad=True)
    decay = torch.rand(2, 13, 5, dtype=torch.float64, requires_grad=True)
    states = GatedState.apply(values, decay)
    state, expected = torch.zeros(2, 5, dtype=torch.float64), []
    for t in range(13):
        state = decay[:, t] * state + (1 - decay[:, t]) * values[:, t]
        expected.append(state)
    expected = torch.stack(expected, 1)
    assert torch.allclose(states, expected)
    weights = torch.randn_like(states)
    got = torch.autograd.grad((states * weights).sum(), (values, decay))
    want = torch.autograd.grad((expected * weights).sum(), (values, decay))
    assert all(torch.allclose(g, w) for g, w in zip(got, want))


def test_a_token_uses_one_block_of_each_group_the_same_wherever_it_occurs_and_other_blocks_in_another_layer():
    config = GPTConfig(n_embd=8, mlp="swiglu", mlp_hidden=8, mlp_blocks=8, mlp_active=2)
    idx = torch.arange(64).repeat(2, 1)
    blocks = HashedMLP(config, 0).route(idx)
    assert blocks.shape == (2, 64, 2) and torch.equal(blocks[0], blocks[1])
    assert torch.equal(blocks, HashedMLP(config, 0).route(idx.to(torch.int32)))
    assert set(blocks[..., 0].unique().tolist()) == {0, 1, 2, 3} and set(blocks[..., 1].unique().tolist()) == {4, 5, 6, 7}
    assert not torch.equal(blocks, HashedMLP(config, 1).route(idx))


@pytest.mark.parametrize("mlp_norm", [False, True])
def test_hashed_mlp_runs_under_cpu_bfloat16_autocast(mlp_norm):
    torch.manual_seed(0)
    config = GPTConfig(n_embd=16, mlp="swiglu", mlp_hidden=12, mlp_blocks=8, mlp_active=2, mlp_norm=mlp_norm)
    mlp = HashedMLP(config, 0)
    with torch.no_grad():
        for parameter in mlp.parameters():
            parameter.normal_(0, 0.1)
    x = torch.randn(2, 5, 16, requires_grad=True)
    idx = torch.tensor([[0, 1, 2, 0, 1], [3, 4, 5, 3, 4]], dtype=torch.int32)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = mlp(x, idx)
        out.sum().backward()
    assert out.shape == x.shape and torch.isfinite(out).all() and x.grad is not None and torch.isfinite(x.grad).all()


def test_a_hashed_mlp_of_one_block_computes_the_dense_mlp():
    torch.manual_seed(0)
    config = GPTConfig(n_embd=16, mlp="swiglu", mlp_hidden=12, mlp_norm=True, mlp_shift=True)
    dense, hashed = MLP(config), HashedMLP(GPTConfig(**{**config.__dict__, "mlp_blocks": 1}), 0)
    with torch.no_grad():
        for parameter in dense.parameters():
            parameter.normal_()
    hashed.load_state_dict({name: value.unsqueeze(0) if name.endswith("weight") else value
                            for name, value in dense.state_dict().items()})
    x = torch.randn(2, 9, 16)
    assert torch.allclose(hashed(x, torch.randint(0, 50, (2, 9))), dense(x), atol=1e-5)


def test_a_hashed_mlp_gives_each_token_and_learns_as_a_dense_mlp_of_its_blocks_hidden_units():
    torch.manual_seed(0)
    config = GPTConfig(n_embd=8, mlp="swiglu", mlp_hidden=6, mlp_blocks=6, mlp_active=3, mlp_norm=True,
                       mlp_shift=True)
    mlp = HashedMLP(config, 1).double()
    with torch.no_grad():
        for parameter in mlp.parameters():
            parameter.normal_()
    x = torch.randn(2, 7, 8, dtype=torch.float64, requires_grad=True)
    idx = torch.randint(0, 50, (2, 7))
    blocks = mlp.route(idx)
    shifted = torch.lerp(x, F.pad(x[:, :-1], (0, 0, 1, 0)), mlp.time_mix)

    def token(read, chosen):  # the dense MLP whose hidden units are the chosen blocks'
        hidden = torch.cat([F.silu(gate) * value for gate, value in
                            ((mlp.c_fc.weight[block] @ read).chunk(2) for block in chosen.tolist())])
        return torch.cat([mlp.c_proj.weight[block] for block in chosen.tolist()], 1) @ F.rms_norm(hidden, (6,))

    expected = torch.stack([torch.stack([token(shifted[b, t], blocks[b, t]) for t in range(7)]) for b in range(2)])
    got = mlp(x, idx)
    assert torch.allclose(got, expected)
    weights = torch.randn_like(got)
    inputs = (x, mlp.c_fc.weight, mlp.c_proj.weight, mlp.time_mix)
    assert all(torch.allclose(g, w) for g, w in zip(torch.autograd.grad((got * weights).sum(), inputs),
                                                    torch.autograd.grad((expected * weights).sum(), inputs)))


def test_hashed_mlps_learn_and_their_blocks_that_a_batch_did_not_use_keep_their_weights_and_optimizer_state():
    model = tiny(**HASHED)
    optimizer = model.setup_optimizer(unembedding_lr=0.004, embedding_lr=0.3, matrix_lr=0.02, weight_decay=0.2,
                                      adam_betas=(0.8, 0.95), scalar_lr=0.5, router_lr_scale=2.0, equilibrate=True)

    def update(x):
        model(x[:, :-1], x[:, 1:]).backward()
        optimizer.step()
        model.zero_grad(set_to_none=True)

    x = torch.tensor([[1, 2, 3, 1, 2, 3, 4, 5]])
    first = model(x[:, :-1], x[:, 1:]).item()
    for _ in range(30):
        update(x)
    assert model(x[:, :-1], x[:, 1:]).item() < first - 0.5
    blocks = [(block.mlp.c_fc.weight, block.mlp.c_proj.weight) for block in model.transformer.h]
    before = [[(weight.detach().clone(), optimizer.state[weight]["exp_avg"].clone(),
                optimizer.state[weight]["step"].clone()) for weight in pair]
              for pair in blocks]
    other = torch.tensor([[9, 10, 11, 9, 10, 11, 12, 13]])
    update(other)
    for block, pair, was in zip(model.transformer.h, blocks, before):
        used = block.mlp.route(other[:, :-1]).unique()
        unused = torch.tensor([b for b in range(16) if b not in used])
        for weight, (weight_was, momentum_was, step_was) in zip(pair, was):
            assert momentum_was[unused].flatten(1).any(1).sum() >= 2   # blocks that the first batch used
            assert torch.equal(weight[unused], weight_was[unused])
            assert torch.equal(optimizer.state[weight]["exp_avg"][unused], momentum_was[unused])
            assert torch.equal(optimizer.state[weight]["step"][unused], step_was[unused])
            assert torch.equal(optimizer.state[weight]["step"][used], step_was[used] + 1)
            assert all(not torch.equal(weight[b], weight_was[b]) for b in used)


def test_block_adamw_skips_zero_gradients_and_tracks_per_block_step_counts():
    from gpt import MuonAdamW

    p = torch.nn.Parameter(torch.zeros(4, 3, 2))
    opt = MuonAdamW([dict(kind="block_adamw", params=[p], lr=0.1, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.0)])
    # A batch with all-zero gradients (such as c_fc on step 1 when c_proj starts at zero) leaves state untouched.
    p.grad = torch.zeros_like(p)
    opt.step()
    assert opt.state[p] == {}

    # Updating block 1 many times does not skew bias correction for block 0's first update.
    for _ in range(25):
        p.grad = torch.zeros_like(p)
        p.grad[1].fill_(1.0)
        opt.step()
    assert opt.state[p]["step"].tolist() == [0.0, 25.0, 0.0, 0.0]

    p.grad = torch.zeros_like(p)
    p.grad[0].fill_(1.0)
    opt.step()
    assert opt.state[p]["step"].tolist() == [1.0, 25.0, 0.0, 0.0]
    assert torch.allclose(p.detach()[0], torch.full((3, 2), -0.1), atol=1e-6)


def test_a_model_with_hashed_mlps_and_its_optimizer_go_on_from_a_checkpoint_as_they_would_have(tmp_path):
    settings = dict(unembedding_lr=0.004, embedding_lr=0.3, matrix_lr=0.02, weight_decay=0.2,
                    adam_betas=(0.8, 0.95), scalar_lr=0.5, router_lr_scale=2.0, equilibrate=True)
    model = tiny(**HASHED)
    optimizer = model.setup_optimizer(**settings)
    x = torch.randint(0, 64, (2, 17))

    def update(model, optimizer):
        model(x[:, :-1], x[:, 1:]).backward()
        optimizer.step()
        model.zero_grad(set_to_none=True)

    # Two updates ensure both c_proj (step 1) and c_fc (step 2) have populated per-block Adam state.
    update(model, optimizer)
    update(model, optimizer)
    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict()), tmp_path / "checkpoint.pt")
    saved = torch.load(tmp_path / "checkpoint.pt", weights_only=False)
    resumed = GPT(model.config)
    resumed.load_state_dict(saved["model"])
    resumed_optimizer = resumed.setup_optimizer(**settings)
    resumed_optimizer.load_state_dict(saved["optimizer"])
    update(model, optimizer)
    update(resumed, resumed_optimizer)
    assert torch.equal(resumed(x), model(x))




def test_tokens_that_leave_keep_what_the_first_blocks_made_and_the_rest_read_only_the_tokens_that_go_on():
    model = tiny(**EXITS).eval()
    x = torch.randint(0, 64, (2, 40))
    widths = []
    model.transformer.h[2].register_forward_hook(lambda module, args, out: widths.append(args[0].size(1)))
    with torch.no_grad():
        before = model(x)
        for block in model.transformer.h[2:]:
            for parameter in block.parameters():
                parameter.add_(torch.randn_like(parameter) * 0.3)
        moved = (model(x) - before).abs().amax(-1) > 1e-6
    assert len(widths) == 4 and len(set(widths)) == 1   # each of the two times through, for both forwards
    assert 0 < moved.sum() and max(moved.sum(1)) == widths[0] < 40   # the most that went on in a row, and no more


def test_the_router_lets_on_the_share_asked_for_once_balanced_and_scoring_moves_nothing():
    model = tiny(**dict(EXITS, exit_share=0.25)).train()
    x = torch.randint(0, 64, (4, 64))
    with torch.no_grad():
        model.exit_bias.fill_(1.5)   # most tokens go on at first
        model(x[:, :-1], x[:, 1:])
        assert model.balance_exits() > 0.6
        model(x[:, :-1], x[:, 1:])
        assert model.balance_exits() == pytest.approx(0.25, abs=1 / 252)
        model.eval()
        model(x)
        assert model.balance_exits() is None


def test_an_update_in_which_no_token_goes_on_runs_and_teaches_the_last_blocks_nothing():
    model = tiny(**EXITS)
    optimizer = model.setup_optimizer(unembedding_lr=0.004, embedding_lr=0.3, matrix_lr=0.02, weight_decay=0.0,
                                      adam_betas=(0.8, 0.95), scalar_lr=0.5, router_lr_scale=2.0, equilibrate=True)
    with torch.no_grad():
        model.exit_bias.fill_(-100.0)
    deep = [parameter.detach().clone() for parameter in model.transformer.h[2:].parameters()]
    x = torch.randint(0, 64, (2, 17))
    model(x[:, :-1], x[:, 1:]).backward()
    optimizer.step()
    assert model.balance_exits() == 0.0
    assert all(torch.equal(p, q) for p, q in zip(model.transformer.h[2:].parameters(), deep))


def test_a_model_whose_tokens_leave_and_its_optimizer_go_on_from_a_checkpoint_as_they_would_have(tmp_path):
    settings = dict(unembedding_lr=0.004, embedding_lr=0.3, matrix_lr=0.02, weight_decay=0.2,
                    adam_betas=(0.8, 0.95), scalar_lr=0.5, router_lr_scale=2.0, equilibrate=True)
    model = tiny(**EXITS)
    optimizer = model.setup_optimizer(**settings)
    x = torch.randint(0, 64, (2, 17))

    def update(model, optimizer):
        model(x[:, :-1], x[:, 1:]).backward()
        optimizer.step()
        model.zero_grad(set_to_none=True)
        model.balance_exits()

    update(model, optimizer)
    assert model.exit_router.weight.grad is None and float(model.exit_bias) != 0.0   # it learned and was balanced
    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict()), tmp_path / "checkpoint.pt")
    saved = torch.load(tmp_path / "checkpoint.pt", weights_only=False)
    resumed = GPT(model.config)
    resumed.load_state_dict(saved["model"])
    resumed_optimizer = resumed.setup_optimizer(**settings)
    resumed_optimizer.load_state_dict(saved["optimizer"])
    update(model, optimizer)
    update(resumed, resumed_optimizer)
    assert torch.equal(resumed(x), model(x))


def deep_reads(model, x):
    """What the first block after the exit reads at its first pass, the state that the last block gives at its last
    pass, which tokens went on, and the model's final hidden states, for the rows x."""
    seen = {}
    shallow, deep = model.transformer.h[model.config.exit_layer - 1], model.transformer.h[model.config.exit_layer]
    hooks = [shallow.register_forward_hook(lambda module, args, out: seen.update(shallow=out)),
             deep.register_forward_pre_hook(lambda module, args: seen.setdefault("read", args)),
             model.transformer.h[-1].register_forward_hook(lambda module, args, out: seen.update(last=out))]
    with torch.no_grad():
        _, hidden = model(x, hidden=True)
        on = model.exit_scores(seen["shallow"]) + model.exit_bias > 0
    for hook in hooks:
        hook.remove()
    return seen["read"], seen["last"], on, hidden


def test_the_blocks_after_the_exit_read_zeros_after_the_tokens_that_went_on_and_nothing_of_those_that_left():
    model = tiny(**dict(EXITS, mixers="MCMC")).eval()   # convolutions after the exit, which read the whole row at once
    (read, ve, _, _, idx), _, on, _ = deep_reads(model, torch.randint(1, 64, (4, 40)))
    counts = on.sum(1)
    assert counts.min() < counts.max() == read.size(1)   # rows of their own padded to the longest
    for row, count in enumerate(counts.tolist()):
        assert (read[row, count:] == 0).all() and (idx[row, count:] == 0).all()
        assert ve is None or (ve[row, count:] == 0).all()
        assert (read[row, :count] != 0).any(-1).all()


def test_the_tokens_that_go_on_leave_the_last_block_with_the_state_it_gave_them_and_the_others_keep_theirs():
    model = tiny(**dict(EXITS, attention_norm=False, mlp_norm=False)).eval()
    with torch.no_grad():   # states far larger than what the last blocks add to them
        model.x0_lambdas[2:].fill_(40.0)
    x = torch.randint(0, 64, (2, 40))
    _, last, on, hidden = deep_reads(model, x)
    for row in range(2):
        went = on[row].nonzero()[:, 0]
        assert torch.equal(hidden[row, went], norm(last[row, :len(went)]))


@pytest.mark.parametrize("share, nearest", [(0.75, 1.0), (0.25, 0.0)])
def test_balancing_lets_on_the_share_nearest_the_one_asked_for_when_every_token_scores_alike(share, nearest):
    model = tiny(**dict(EXITS, exit_share=share)).train()
    x = torch.randint(0, 64, (2, 33))
    with torch.no_grad():
        model.exit_router.weight.zero_()
        model(x[:, :-1], x[:, 1:])
        model.balance_exits()
        model(x[:, :-1], x[:, 1:])
        assert model.balance_exits() == nearest


def test_balancing_without_an_update_gives_the_share_and_leaves_the_bias_where_it_was():
    model = tiny(**EXITS).train()
    x = torch.randint(0, 64, (2, 33))
    with torch.no_grad():
        model.exit_bias.fill_(9.0)
        model(x[:, :-1], x[:, 1:])
        assert model.balance_exits(update=False) == 1.0 and float(model.exit_bias) == 9.0
        assert model.balance_exits(update=False) is None   # nothing read since


@pytest.mark.parametrize("changes", [dict(exit_share=0.0), dict(exit_share=1.5), dict(deep_loops=0), dict(deep_loops=2),
                                     dict(exit_layer=4), dict(exit_layer=2, exit_share=0.0)])
def test_a_model_refuses_exit_settings_that_do_nothing_or_cannot_be(changes):
    with pytest.raises(ValueError):
        GPT(GPTConfig(sequence_len=64, vocab_size=64, n_layer=4, n_embd=32, short_window=8, train_length=16,
                      head_group=16, **changes))


@pytest.mark.parametrize("changes", [
    dict(n_head=0, n_kv_head=1),
    dict(n_head=2, n_kv_head=0),
    dict(n_head=4, n_kv_head=3),
    dict(n_head=3, n_kv_head=3),
    dict(n_head=32, n_kv_head=32),
    dict(attention_dim=18, n_head=2, n_kv_head=2),
    dict(attention_dim=24, n_head=5, n_kv_head=5),
])
def test_gpt_rejects_invalid_head_configurations(changes):
    with pytest.raises(ValueError):
        GPT(GPTConfig(sequence_len=64, vocab_size=64, n_layer=2, n_embd=32, short_window=8, train_length=16,
                      head_group=16, **changes))


def test_gated_xsa_starts_as_identity_and_preserves_default_rng():
    base = dict(sequence_len=64, vocab_size=64, n_layer=2, n_embd=32, n_head=4, n_kv_head=4,
                short_window=8, train_length=16, head_group=16)
    torch.manual_seed(7)
    plain = GPT(GPTConfig(**base, exclusive_attention=False))
    plain.init_weights()
    rng_plain = torch.get_rng_state()

    torch.manual_seed(7)
    xsa = GPT(GPTConfig(**base, exclusive_attention=True))
    xsa.init_weights()
    rng_xsa = torch.get_rng_state()

    assert not any(name.endswith("exclusive_shares") for name, _ in plain.named_parameters())
    assert torch.equal(rng_plain, rng_xsa)
    assert all(torch.equal(block.attn.exclusive_shares, torch.zeros(4)) for block in xsa.transformer.h)
    with torch.no_grad():
        for block in plain.transformer.h:
            block.attn.c_proj.weight.normal_(0, 0.1)
            block.mlp.c_proj.weight.normal_(0, 0.1)
    xsa.load_state_dict(plain.state_dict(), strict=False)
    x = torch.randint(0, 64, (2, 16))
    assert torch.allclose(plain(x), xsa(x), atol=1e-6)


@pytest.mark.parametrize("n_head, n_kv_head", [(4, 4), (4, 2)], ids=["mha", "gqa"])
def test_gated_xsa_removes_own_value_projection_and_matches_step(n_head, n_kv_head):
    torch.manual_seed(0)
    config = GPTConfig(sequence_len=32, vocab_size=64, n_layer=2, n_embd=32, n_head=n_head, n_kv_head=n_kv_head,
                       short_window=8, train_length=16, head_group=16, exclusive_attention=True)
    attn = CausalSelfAttention(config)
    with torch.no_grad():
        attn.exclusive_shares.fill_(20.0)  # tanh(20) == 1.0: full projection removal
    y = torch.randn(2, 8, n_head, 8)
    v = torch.randn(2, 8, n_kv_head, 8)
    out = attn._apply_exclusive(y, v)
    own = v.repeat_interleave(n_head // n_kv_head, dim=2) if n_kv_head != n_head else v
    dot_along_own = (out * own).sum(-1)
    assert torch.allclose(dot_along_own, torch.zeros_like(dot_along_own), atol=1e-5)
    proj = ((y * own).sum(-1, keepdim=True) / own.square().sum(-1, keepdim=True)) * own
    assert torch.allclose(out, y - proj, atol=1e-5)

    model = tiny(n_head=n_head, n_kv_head=n_kv_head, exclusive_attention=True).eval()
    x = torch.randint(0, 64, (1, 24))
    with torch.no_grad():
        whole, hidden = model(x, hidden=True)
    cache = {}
    for t in range(24):
        log_probs, state = model.step(int(x[0, t]), cache)
        assert torch.allclose(log_probs, whole[0, t], atol=1e-4), t
        assert torch.allclose(state, hidden[0, t], atol=1e-4), t


def test_gated_xsa_trains_with_muon_adamw_and_moves_exclusive_shares():
    torch.manual_seed(0)
    model = GPT(GPTConfig(sequence_len=64, vocab_size=64, n_layer=2, n_embd=32, n_head=4, n_kv_head=4,
                          short_window=8, train_length=16, head_group=16, exclusive_attention=True))
    model.init_weights()
    scalar_lr = 0.5
    optimizer = model.setup_optimizer(unembedding_lr=0.004, embedding_lr=0.3, matrix_lr=0.02, weight_decay=0.0,
                                      adam_betas=(0.8, 0.95), scalar_lr=scalar_lr)
    share_params = [block.attn.exclusive_shares for block in model.transformer.h]
    share_groups = [group for group in optimizer.param_groups
                    if any(any(p is s for s in share_params) for p in group["params"])]
    assert len(share_groups) == 1 and share_groups[0]["kind"] == "adamw"
    assert share_groups[0]["lr"] == pytest.approx(scalar_lr * 0.01)

    x = torch.randint(0, 64, (4, 24))
    first = model(x[:, :-1], x[:, 1:]).item()
    for _ in range(20):
        model(x[:, :-1], x[:, 1:]).backward()
        optimizer.step()
        model.zero_grad(set_to_none=True)
    assert model(x[:, :-1], x[:, 1:]).item() < first - 0.3
    assert all(p.detach().abs().max().item() > 0 for p in share_params)


def test_pair_sign_table_is_deterministic_rng_free_and_not_saved_in_state_dict():
    torch.manual_seed(123)
    rng_before = torch.get_rng_state()
    table1 = sign_table(32)
    assert torch.equal(torch.get_rng_state(), rng_before)
    assert table1.shape == (SIGN_ROWS, 32) and table1.dtype == torch.float32
    assert set(table1.unique().tolist()) == {-1.0, 1.0}

    torch.manual_seed(999)
    table2 = sign_table(32)
    assert torch.equal(table1, table2)

    base = dict(sequence_len=64, vocab_size=64, n_embd=32, short_window=8, train_length=16, head_group=16, **PAIRS)
    torch.manual_seed(42)
    plain = GPT(GPTConfig(**base, pair_signs=False))
    rng_plain = torch.get_rng_state()
    torch.manual_seed(42)
    signed = GPT(GPTConfig(**base, pair_signs=True))
    rng_signed = torch.get_rng_state()
    assert torch.equal(rng_plain, rng_signed)
    assert signed.pair_sign_table is not None
    assert "pair_sign_table" not in signed.state_dict()


def test_pair_sign_rows_hashes_independently_of_pair_rows_and_respects_spelling_groups():
    # Collect pairs that collide in pair_rows with a tiny bucket count and confirm sign rows separate them.
    seq = torch.arange(1, 40).unsqueeze(0)
    buckets = pair_rows(seq, (7,), 64)[0, :, 0]
    signs = pair_sign_rows(seq, 64)[0]
    colliding = [signs[buckets == b].unique().numel() for b in range(7) if (buckets == b).sum() >= 3]
    assert colliding and all(count > 1 for count in colliding)

    # With spelling_groups=True, tokens sharing pair_ids read identical pair_sign_rows in both forward() and step().
    model = tiny(**PAIRS, pair_signs=True, spelling_groups=True).eval()
    with torch.no_grad():
        model.pair_ids[2] = model.pair_ids[1]
    x = torch.randint(0, 64, (1, 24))
    with torch.no_grad():
        whole, hidden = model(x, hidden=True)
    cache = {}
    for t in range(24):
        log_probs, state = model.step(int(x[0, t]), cache)
        assert torch.allclose(log_probs, whole[0, t], atol=1e-4), t
        assert torch.allclose(state, hidden[0, t], atol=1e-4), t


def test_pair_signs_requires_pair_buckets_and_learns_with_muon_adamw():
    with pytest.raises(ValueError, match="pair_buckets"):
        GPT(GPTConfig(sequence_len=64, vocab_size=64, n_layer=2, n_embd=32, short_window=8, train_length=16,
                      head_group=16, pair_signs=True))

    torch.manual_seed(0)
    model = GPT(GPTConfig(sequence_len=64, vocab_size=64, n_embd=32, short_window=8, train_length=16, head_group=16,
                          **PAIRS, pair_signs=True))
    model.init_weights()
    optimizer = model.setup_optimizer(unembedding_lr=0.004, embedding_lr=0.3, matrix_lr=0.02, weight_decay=0.0,
                                      adam_betas=(0.8, 0.95), scalar_lr=0.5, router_lr_scale=2.0, equilibrate=True)
    x = torch.tensor([[1, 2, 3, 1, 2, 3, 4, 5]])
    first = model(x[:, :-1], x[:, 1:]).item()
    for _ in range(30):
        model(x[:, :-1], x[:, 1:]).backward()
        optimizer.step()
        model.zero_grad(set_to_none=True)
    assert model(x[:, :-1], x[:, 1:]).item() < first - 0.5
    used = pair_rows(x[:, :-1], (61, 67), 64).unique()
    changed = model.pairs.weight.detach().abs().sum(1).nonzero()[:, 0]
    assert torch.equal(changed, used)


@pytest.mark.parametrize("n_layer", [2, 3, 4, 5])
def test_stem_places_tables_complementary_to_value_embeds_and_halves_c_fc(n_layer):
    model = GPT(GPTConfig(sequence_len=64, vocab_size=64, n_layer=n_layer, n_embd=32, attention_dim=24,
                          mixers="CACA", mlp="swiglu", mlp_hidden=16, short_window=8, train_length=16,
                          head_group=16, stem=True))
    stem_keys = set(model.stem_embeds.keys())
    ve_keys = set(model.value_embeds.keys())
    assert stem_keys.isdisjoint(ve_keys)
    assert stem_keys | ve_keys == {str(i) for i in range(n_layer)}
    for i, block in enumerate(model.transformer.h):
        assert has_stem(i, n_layer) == (not has_ve(i, n_layer))
        if has_stem(i, n_layer):
            assert str(i) in model.stem_embeds
            assert tuple(model.stem_embeds[str(i)].weight.shape) == (64, 16)
            assert block.mlp.c_fc.out_features == 16
        else:
            assert str(i) not in model.stem_embeds
            assert block.mlp.c_fc.out_features == 32


def test_stem_zero_init_gradient_flow_and_sparse_adam_row_updates():
    torch.manual_seed(0)
    model = GPT(GPTConfig(sequence_len=64, vocab_size=64, n_embd=32, short_window=8, train_length=16, head_group=16,
                          **PAIRS, stem=True))
    model.init_weights()
    assert all(not table.weight.any() for table in model.stem_embeds.values())
    optimizer = model.setup_optimizer(unembedding_lr=0.004, embedding_lr=0.3, matrix_lr=0.02, weight_decay=0.0,
                                      adam_betas=(0.8, 0.95), scalar_lr=0.5, router_lr_scale=2.0, equilibrate=True)
    x = torch.tensor([[1, 2, 3, 4, 1, 2, 3, 5]])

    # Step 1: c_proj starts at zero, so 1 + stem == 1 gives c_proj non-zero grad while stem_embeds stays at zero.
    first = model(x[:, :-1], x[:, 1:]).item()
    model(x[:, :-1], x[:, 1:]).backward()
    for key, table in model.stem_embeds.items():
        block = model.transformer.h[int(key)]
        assert block.mlp.c_proj.weight.grad.abs().max().item() > 0
        assert table.weight.grad.is_sparse
        assert table.weight.grad.coalesce().values().abs().max().item() == 0.0
    optimizer.step()
    model.zero_grad(set_to_none=True)
    assert all(not table.weight.any() for table in model.stem_embeds.values())

    # Step 2: after c_proj moves, stem_embeds gets non-zero sparse grad and only touched token rows update.
    model(x[:, :-1], x[:, 1:]).backward()
    touched = x[:, :-1].unique()
    for table in model.stem_embeds.values():
        assert table.weight.grad.is_sparse
        assert table.weight.grad.coalesce().values().abs().max().item() > 0.0
    optimizer.step()
    model.zero_grad(set_to_none=True)
    for table in model.stem_embeds.values():
        changed = table.weight.detach().abs().sum(1).nonzero()[:, 0]
        assert torch.equal(changed, touched)

    for _ in range(25):
        model(x[:, :-1], x[:, 1:]).backward()
        optimizer.step()
        model.zero_grad(set_to_none=True)
    assert model(x[:, :-1], x[:, 1:]).item() < first - 0.5


def test_stem_estimate_flops_excludes_tables_and_reflects_halved_c_fc():
    base = dict(sequence_len=64, vocab_size=64, n_embd=32, short_window=8, train_length=16, head_group=16, **PAIRS)
    plain = GPT(GPTConfig(**base, stem=False))
    stemmed = GPT(GPTConfig(**base, stem=True))
    stem_layers = sum(has_stem(i, PAIRS["n_layer"]) for i in range(PAIRS["n_layer"]))
    assert plain.estimate_flops(16) - stemmed.estimate_flops(16) == 6 * stem_layers * 32 * PAIRS["mlp_hidden"]


@pytest.mark.parametrize("changes", [
    dict(n_layer=4, mlp="relu2", stem=True),
    dict(n_layer=4, mlp="swiglu", mlp_hidden=16, mlp_blocks=4, stem=True),
    dict(n_layer=1, mlp="swiglu", mlp_hidden=16, stem=True),
])
def test_stem_rejects_invalid_configurations(changes):
    with pytest.raises(ValueError, match="stem"):
        GPT(GPTConfig(sequence_len=64, vocab_size=64, n_embd=32, short_window=8, train_length=16,
                      head_group=16, **changes))


def test_stem_mlp_requires_stem_embeddings():
    mlp = MLP(GPTConfig(n_embd=16, mlp="swiglu", mlp_hidden=8), stem=True)
    with pytest.raises(ValueError, match="stem"):
        mlp(torch.randn(1, 4, 16))


def test_doc_mask_rejects_invalid_doc_bos():
    for bad in (-1, 64, 100, True):
        with pytest.raises(ValueError, match="doc_bos"):
            GPT(GPTConfig(sequence_len=64, vocab_size=64, n_layer=2, n_embd=32, short_window=8, train_length=16,
                          head_group=16, doc_mask=True, doc_bos=bad))


def test_doc_starts_computes_last_document_boundary():
    empty = doc_starts(torch.empty((2, 0), dtype=torch.long), bos=0)
    assert empty.shape == (2, 0) and empty.dtype == torch.int64

    idx = torch.tensor([
        [0, 5, 6, 0, 7, 0, 0, 8],
        [4, 5, 6, 7, 8, 9, 10, 0],
    ], dtype=torch.long)
    expected = torch.tensor([
        [0, 0, 0, 3, 3, 5, 6, 6],
        [0, 0, 0, 0, 0, 0, 0, 7],
    ], dtype=torch.int64)
    got = doc_starts(idx, bos=0)
    assert got.dtype == torch.int64 and torch.equal(got, expected)


@pytest.mark.parametrize("T,split", [(32, 15), (144, 73)])
def test_doc_mask_prevents_cross_document_leakage_in_forward_and_backward(T, split):
    base_cfg = dict(sequence_len=256, vocab_size=64, n_layer=3, n_head=2, n_kv_head=1, n_embd=32,
                    mixers="AAA", window_pattern="L", long_window=256, short_window=256, train_length=256,
                    head_group=16, attention_local=False, mlp_shift=False, pair_buckets=())
    masked = tiny(**base_cfg, doc_mask=True, doc_bos=0)
    unmasked = tiny(**base_cfg, doc_mask=False, doc_bos=0)
    unmasked.load_state_dict(masked.state_dict())

    torch.manual_seed(11)
    idx1 = torch.randint(1, 64, (2, T))
    idx1[:, 0] = 0
    idx1[:, split] = 0
    if T > 130:
        idx1[:, 129] = 0
    idx2 = idx1.clone()
    idx2[:, 1:split] = (idx2[:, 1:split] % 62) + 1  # mutate strictly pre-BOS tokens without adding BOS

    with torch.no_grad():
        out1 = masked(idx1)
        out2 = masked(idx2)
        assert torch.allclose(out2[:, split:], out1[:, split:], atol=1e-6)
        assert torch.equal(out2[:, split:], out1[:, split:])

        # Sensitivity check: without doc_mask, mutating tokens before split changes post-split logits
        u1 = unmasked(idx1)
        u2 = unmasked(idx2)
        assert (u2[:, split:] - u1[:, split:]).abs().max().item() > 1e-4

    # Backward: loss purely on post-BOS positions sends exact zero gradient to pre-BOS embedding outputs
    for model, expect_zero in ((masked, True), (unmasked, False)):
        captured = []

        def capture(_module, _inp, out):
            out.retain_grad()
            captured.append(out)

        handle = model.transformer.wte.register_forward_hook(capture)
        try:
            logits = model(idx1)
            logits[:, split:].square().sum().backward()
        finally:
            handle.remove()
        pre_grad = captured[0].grad[:, :split].abs().max().item()
        post_grad = captured[0].grad[:, split:].abs().max().item()
        assert post_grad > 0.0
        if expect_zero:
            assert pre_grad == 0.0
        else:
            assert pre_grad > 1e-5
        model.zero_grad(set_to_none=True)


@pytest.mark.parametrize("changes", [
    dict(n_layer=4, n_head=2, n_kv_head=1, mixers="AAAA", mlp="swiglu", mlp_hidden=16,
         attention_local=True, attention_norm=True, mlp_norm=True, mlp_shift=True, branch_tanh=True,
         head_slope=True, exclusive_attention=True, stem=True, doc_mask=True, doc_bos=0),
    dict(ALL_NEW, mixers="MAMA", doc_mask=True, doc_bos=0),
    dict(EXITS_NEW, mixers="AAAA", doc_mask=True, doc_bos=0),
    dict(EXITS_NEW, mixers="MAMA", doc_mask=True, doc_bos=0),
], ids=["rich-attention", "hybrid-memory", "routed-attention", "routed-memory"])
def test_doc_mask_step_matches_forward_across_multiple_documents(changes):
    model = tiny(**changes)
    model.eval()
    sequences = [
        torch.tensor([[0, 3, 5, 0, 8, 9, 10, 0, 0, 12, 13, 14]]),
        torch.tensor([[5, 7, 9, 0, 11, 13, 0, 0, 17, 19, 21, 0, 23, 25]]),
    ]
    for seq in sequences:
        with torch.no_grad():
            full = model(seq)
            cache = {}
            stepped = torch.stack([model.step(token, cache)[0] for token in seq[0].tolist()], dim=0)[None]
        assert torch.allclose(stepped, full, atol=1e-4, rtol=1e-4)


def test_doc_mask_routed_deep_isolation_and_step_parity_when_bos_exits_shallow():
    # Pure-attention routed model with 2 deep loops so deep cross-doc leakage is directly observable.
    cfg = dict(sequence_len=64, vocab_size=64, n_layer=4, n_head=2, n_kv_head=1, n_embd=32,
               mixers="AAAA", window_pattern="L", long_window=64, short_window=64, train_length=64,
               head_group=16, exit_layer=2, exit_share=0.5, deep_loops=2,
               attention_local=False, mlp_shift=False, pair_buckets=(), doc_mask=True, doc_bos=0)
    model = tiny(**cfg)
    model.eval()

    seq = torch.tensor([[0, 5, 6, 7, 0, 9, 10, 11, 0, 13, 14]])
    # Craft exit_router/exit_bias so that BOS (index 4 and 8) exits shallow (score + bias <= 0),
    # while tokens before and after it enter deep (score + bias > 0).
    with torch.no_grad():
        def shallow_hidden(tokens):
            x = model.embed(tokens, tokens)
            x0 = x
            cos_sin = (model.cos[:, :tokens.size(1)], model.sin[:, :tokens.size(1)])
            mk = doc_starts(tokens, 0)
            for i in range(model.config.exit_layer):
                x = model.resid_lambdas[i] * x + model.x0_lambdas[i] * x0
                ve = model.value_embeds[str(i)](tokens) if str(i) in model.value_embeds else None
                x = model.transformer.h[i](x, ve, cos_sin, model._effective_window(i), tokens, min_key=mk)
            return x

        h_shallow = shallow_hidden(seq)
        bos_dir = norm(h_shallow)[0, 4]
        bos_dir = bos_dir / (bos_dir.norm() + 1e-8)
        model.exit_router.weight.copy_((-bos_dir)[None, :])
        scores = model.exit_scores(h_shallow)[0]
        bos_max = max(scores[4].item(), scores[8].item())
        non_bos_vals = [scores[p].item() for p in (1, 2, 3, 5, 6, 7, 9, 10)]
        if bos_max >= min(non_bos_vals) - 0.1:
            model.transformer.wte.weight[0].add_(bos_dir * 8.0)
            h_shallow = shallow_hidden(seq)
            bos_dir = norm(h_shallow)[0, 4]
            bos_dir = bos_dir / (bos_dir.norm() + 1e-8)
            model.exit_router.weight.copy_((-bos_dir)[None, :])
            scores = model.exit_scores(h_shallow)[0]
            bos_max = max(scores[4].item(), scores[8].item())
            non_bos_vals = [scores[p].item() for p in (1, 2, 3, 5, 6, 7, 9, 10)]
        model.exit_bias.fill_(-0.5 * (bos_max + min(non_bos_vals)))
        entered = (scores + model.exit_bias) > 0
        assert not entered[4].item() and not entered[8].item()
        assert entered[3].item() and entered[5].item() and entered[6].item() and entered[9].item()

        # 1. Exact step() == forward() parity when BOS skips deep
        full = model(seq)
        cache = {}
        stepped = torch.stack([model.step(token, cache)[0] for token in seq[0].tolist()], dim=0)[None]
        assert torch.allclose(stepped, full, atol=1e-4, rtol=1e-4)

        # 2. Zero cross-document leakage into deep doc-2 tokens even though BOS at index 4 skipped deep
        seq_mut = seq.clone()
        seq_mut[0, 1:4] = torch.tensor([21, 22, 23])
        full_mut = model(seq_mut)
        assert torch.allclose(full_mut[:, 4:], full[:, 4:], atol=1e-6)


def test_skyladder_attention_window_caps_training_and_uses_full_window_in_eval():
    model = tiny(sequence_len=64, vocab_size=64, n_layer=2, n_head=2, n_kv_head=1, n_embd=32,
                 mixers="AA", window_pattern="L", long_window=32, short_window=8, train_length=64,
                 head_group=16, attention_local=False, mlp_shift=False, pair_buckets=())

    torch.manual_seed(17)
    x = torch.randint(1, 64, (1, 24))
    x_far = x.clone()
    x_far[0, 2] = (x_far[0, 2] % 62) + 1  # distance 10 from position 12 (> 4, <= 32)
    x_near = x.clone()
    x_near[0, 10] = (x_near[0, 10] % 62) + 1  # distance 2 from position 12 (<= 4)

    model.attention_window = 4
    model.train()
    with torch.no_grad():
        out = model(x)
        out_far = model(x_far)
        out_near = model(x_near)
        assert torch.equal(out_far[:, 12], out[:, 12])
        assert (out_near[:, 12] - out[:, 12]).abs().max().item() > 1e-4

        # step() also honors attention_window while training
        cache1, cache2 = {}, {}
        step1 = torch.stack([model.step(tok, cache1)[0] for tok in x[0].tolist()], dim=0)[None]
        step2 = torch.stack([model.step(tok, cache2)[0] for tok in x_far[0].tolist()], dim=0)[None]
        assert torch.allclose(step1, out, atol=1e-4)
        assert torch.allclose(step2[:, 12], step1[:, 12], atol=1e-6)

    # eval() MUST ignore attention_window and use full self.windows
    model.eval()
    with torch.no_grad():
        eval_capped = model(x)
        eval_far = model(x_far)
        model.attention_window = None
        eval_full = model(x)
        assert torch.equal(eval_capped, eval_full)
        assert (eval_far[:, 12] - eval_capped[:, 12]).abs().max().item() > 1e-4

    # Mixed short/long window pattern: cap never widens short layers
    mixed = tiny(sequence_len=64, vocab_size=64, n_layer=2, n_head=2, n_kv_head=1, n_embd=32,
                 mixers="AA", window_pattern="SL", long_window=32, short_window=4, train_length=64,
                 head_group=16, attention_local=False, mlp_shift=False, pair_buckets=())
    mixed.attention_window = 10
    mixed.train()
    assert [mixed._effective_window(i) for i in range(2)] == [4, 10]
    mixed.eval()
    assert [mixed._effective_window(i) for i in range(2)] == [4, 32]
