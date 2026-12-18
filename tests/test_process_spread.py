import types

import numpy as np
import pytest
import torch

from count_table import CountTable, build_from_tokens
from gpt import GPT, GPTConfig
from learn import held_weights
from process_spread import ProcessSpread, partition_microbatches


def _make_hybrid_pairs(vocab=64, count_table=False, count_output=False, pair_buckets=(61, 67), pair_dim=0):
    cfg = GPTConfig(
        sequence_len=64,
        vocab_size=vocab,
        n_layer=2,
        n_head=1,
        n_kv_head=1,
        n_embd=32,
        short_window=16,
        train_length=16,
        attention_dim=24,
        mixers="MA",
        mlp="swiglu",
        mlp_hidden=16,
        head_group=16,
        pair_buckets=pair_buckets,
        pair_dim=pair_dim,
        attention_local=True,
        attention_norm=True,
        mlp_norm=True,
        mlp_shift=True,
        branch_tanh=True,
        head_slope=True,
        spelling_groups=True,
        spelling_trigrams=32,
        count_table=count_table,
        count_output=count_output,
    )
    model = GPT(cfg)
    model.init_weights()
    pieces = [b"<|bos|>"] + [f"Tok{i // 2}".encode() if i % 2 else f" tok{i // 2}".encode() for i in range(1, vocab)]
    encoding = types.SimpleNamespace(
        decode_single_token_bytes=lambda tok: pieces[tok],
        encode_single_token=lambda name: 0,
        special_tokens_set={"<|bos|>"},
    )
    model.configure(types.SimpleNamespace(vocab=vocab, bos=0, encoding=encoding))
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.02)
    return model


def _sequential_grads(model, microbatches):
    model.zero_grad(set_to_none=True)
    total = 0.0
    for x, y in microbatches:
        loss = model(x, y) / len(microbatches)
        loss.backward()
        total += float(loss.item())
    grads = {
        name: (p.grad.to_dense().clone() if p.grad.is_sparse else p.grad.clone())
        for name, p in model.named_parameters()
        if p.grad is not None
    }
    model.zero_grad(set_to_none=True)
    return total, grads


def _collect_grads(model):
    return {
        name: (p.grad.to_dense().clone() if p.grad.is_sparse else p.grad.clone())
        for name, p in model.named_parameters()
        if p.grad is not None
    }


@pytest.mark.parametrize("processes", [2, 4, 8])
def test_process_spread_matches_sequential_dense_and_sparse_gradients(processes):
    torch.manual_seed(7)
    model = _make_hybrid_pairs()
    microbatches = [(torch.randint(0, 64, (2, 16)), torch.randint(0, 64, (2, 16))) for _ in range(4)]

    expected_loss, expected_grads = _sequential_grads(model, microbatches)

    with ProcessSpread(model, processes, accumulation=4, batch=2, length=16, threads_per_process=1) as pool:
        got_loss = pool(microbatches)
        got_grads = _collect_grads(model)

    assert got_loss == pytest.approx(expected_loss, abs=1e-6)
    assert got_grads.keys() == expected_grads.keys()
    assert "pairs.weight" in got_grads
    for name in expected_grads:
        assert torch.allclose(got_grads[name], expected_grads[name], atol=1e-6), f"mismatch on {name}"


def test_process_spread_preserves_none_gradients_on_unused_head_tails():
    torch.manual_seed(11)
    model = _make_hybrid_pairs()
    # Targets strictly in group 0 (tokens 0..15) leave lm_head.tails.1/2/3 unused.
    microbatches = [(torch.randint(0, 64, (2, 16)), torch.randint(0, 16, (2, 16))) for _ in range(4)]

    expected_loss, expected_grads = _sequential_grads(model, microbatches)

    with ProcessSpread(model, 4, accumulation=4, batch=2, length=16, threads_per_process=1) as pool:
        got_loss = pool(microbatches)
        got_grads = _collect_grads(model)

    assert got_loss == pytest.approx(expected_loss, abs=1e-6)
    assert got_grads.keys() == expected_grads.keys()
    for tail_idx in (1, 2, 3):
        assert f"lm_head.tails.{tail_idx}.weight" not in got_grads
    for name in expected_grads:
        assert torch.allclose(got_grads[name], expected_grads[name], atol=1e-6), f"mismatch on {name}"


def test_process_spread_matches_sequential_with_count_table_and_count_output(tmp_path):
    rng = np.random.default_rng(42)
    corpus = rng.integers(0, 64, size=4096, dtype=np.uint16)
    table_dir = tmp_path / "count-tiny"
    build_from_tokens(corpus, table_dir, vocab=64, bos=0, floor=2, parts=2, workers=1)

    torch.manual_seed(13)
    model = _make_hybrid_pairs(count_table=True, count_output=True)
    model.count = CountTable(table_dir, mmap=True)
    microbatches = [(torch.randint(0, 64, (2, 16)), torch.randint(0, 64, (2, 16))) for _ in range(4)]

    expected_loss, expected_grads = _sequential_grads(model, microbatches)

    for processes in (2, 4):
        model.zero_grad(set_to_none=True)
        with ProcessSpread(
            model, processes, accumulation=4, batch=2, length=16, count_table_dir=table_dir, threads_per_process=1
        ) as pool:
            got_loss = pool(microbatches)
            got_grads = _collect_grads(model)
        assert got_loss == pytest.approx(expected_loss, abs=1e-6)
        assert got_grads.keys() == expected_grads.keys()
        for name in expected_grads:
            assert torch.allclose(got_grads[name], expected_grads[name], atol=1e-6), f"mismatch on {name}"


def test_process_spread_matches_sequential_with_padding_targets_on_split_batches():
    torch.manual_seed(19)
    model = _make_hybrid_pairs()
    microbatches = []
    for i in range(2):
        x = torch.randint(0, 64, (4, 16))
        y = torch.randint(0, 64, (4, 16))
        if i == 0:
            y[0, 8:] = -1
            y[1, :] = -1  # entire sub-batch masked out when split across 4 workers
        else:
            y[2, :4] = -1
        microbatches.append((x, y))

    expected_loss, expected_grads = _sequential_grads(model, microbatches)

    with ProcessSpread(model, 4, accumulation=2, batch=4, length=16, threads_per_process=1) as pool:
        got_loss = pool(microbatches)
        got_grads = _collect_grads(model)

    assert got_loss == pytest.approx(expected_loss, abs=1e-6)
    assert got_grads.keys() == expected_grads.keys()
    for name in expected_grads:
        assert torch.allclose(got_grads[name], expected_grads[name], atol=1e-6), f"mismatch on {name}"


def test_process_spread_multistep_optimizer_held_weights_and_checkpoint_reload(tmp_path):
    torch.manual_seed(23)
    seq_model = _make_hybrid_pairs()
    torch.manual_seed(23)
    mp_model = _make_hybrid_pairs()

    opt_kwargs = dict(
        embedding_lr=0.3, unembedding_lr=0.004, matrix_lr=0.08, scalar_lr=0.5,
        weight_decay=0.2, adam_betas=(0.8, 0.95), router_lr_scale=2.0, equilibrate=True, muon_beta2=0.95,
    )
    seq_opt = seq_model.setup_optimizer(**opt_kwargs)
    mp_opt = mp_model.setup_optimizer(**opt_kwargs)
    seq_held = held_weights(seq_model, ["lm_head."])
    mp_held = held_weights(mp_model, ["lm_head."])

    steps = [
        [(torch.randint(0, 64, (2, 16)), torch.randint(0, 64, (2, 16))) for _ in range(4)]
        for _ in range(3)
    ]

    for microbatches in steps:
        for x, y in microbatches:
            loss = seq_model(x, y) / len(microbatches)
            loss.backward()
        seq_opt.step()
        with torch.no_grad():
            for p, v in seq_held:
                p.copy_(v)
        seq_model.zero_grad(set_to_none=True)

    with ProcessSpread(mp_model, 4, accumulation=4, batch=2, length=16, threads_per_process=1) as pool:
        procs = list(pool._procs)
        for microbatches in steps:
            pool(microbatches)
            mp_opt.step()
            with torch.no_grad():
                for p, v in mp_held:
                    p.copy_(v)
            mp_model.zero_grad(set_to_none=True)

        for (name, p_mp), (_, p_seq) in zip(mp_model.named_parameters(), seq_model.named_parameters()):
            assert torch.allclose(p_mp, p_seq, atol=1e-5), f"weight diverged on {name}"

        # Save and reload state_dict in-place: shared parameter storage pointers must remain intact.
        ckpt_path = tmp_path / "ckpt.pt"
        ptrs_before = {name: p.data_ptr() for name, p in mp_model.named_parameters()}
        torch.save(mp_model.state_dict(), ckpt_path)
        mp_model.load_state_dict(torch.load(ckpt_path, weights_only=False))
        for name, p in mp_model.named_parameters():
            assert p.is_shared() and p.data_ptr() == ptrs_before[name]

        next_batch = [(torch.randint(0, 64, (2, 16)), torch.randint(0, 64, (2, 16))) for _ in range(4)]
        exp_loss, exp_grads = _sequential_grads(seq_model, next_batch)
        got_loss = pool(next_batch)
        got_grads = _collect_grads(mp_model)
        assert got_loss == pytest.approx(exp_loss, abs=1e-5)
        for name in exp_grads:
            assert torch.allclose(got_grads[name], exp_grads[name], atol=1e-5), f"post-reload mismatch on {name}"

    assert all(not p.is_alive() for p in procs)


def test_partition_and_constructor_validation():
    assert partition_microbatches(4, 4, 2) == (1, 4, 2)
    assert partition_microbatches(4, 4, 4) == (1, 4, 1)
    assert partition_microbatches(4, 4, 8) == (2, 2, 1)
    assert partition_microbatches(4, 4, 16) == (4, 1, 1)

    with pytest.raises(ValueError):
        partition_microbatches(4, 4, 1)
    with pytest.raises(ValueError):
        partition_microbatches(4, 4, 3)
    with pytest.raises(ValueError):
        partition_microbatches(4, 4, 32)

    model = _make_hybrid_pairs(count_table=True)
    with pytest.raises(ValueError, match="count_table_dir"):
        ProcessSpread(model, 2, accumulation=4, batch=2, length=16)


def test_process_spread_matches_sequential_with_projected_narrow_pair_tables():
    torch.manual_seed(29)
    model = _make_hybrid_pairs(pair_buckets=(241, 251), pair_dim=4)
    microbatches = [(torch.randint(0, 64, (2, 16)), torch.randint(0, 64, (2, 16))) for _ in range(4)]

    expected_loss, expected_grads = _sequential_grads(model, microbatches)

    with ProcessSpread(model, 4, accumulation=4, batch=2, length=16, threads_per_process=1) as pool:
        assert len(pool._sparse_val) == 1 and pool._sparse_val[0].size(-1) == 4
        got_loss = pool(microbatches)
        got_grads = _collect_grads(model)

    assert got_loss == pytest.approx(expected_loss, abs=1e-6)
    assert got_grads.keys() == expected_grads.keys()
    assert "pairs.weight" in got_grads and "pairs_proj.weight" in got_grads
    for name in expected_grads:
        assert torch.allclose(got_grads[name], expected_grads[name], atol=1e-6), f"mismatch on {name}"
