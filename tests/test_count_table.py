import argparse
from concurrent.futures import ThreadPoolExecutor
import types

import numpy as np
import pytest
import torch

import score
from count_table import CountTable, ORDERS, build_from_tokens
from gpt import GPT, GPTConfig
from learn import build, save_scored, spread
from parts import Gate


def _synthetic_stream(vocab, bos, seed=0):
    rng = np.random.default_rng(seed)
    hi = vocab - 1
    mid = vocab // 2
    phrases = [
        np.array([bos, 5, 17, mid, hi - 3, hi, 42, 9], dtype=np.uint16),
        np.array([bos, 5, 17, mid, hi - 3, hi - 1, 11, 13], dtype=np.uint16),
        np.array([bos, mid + 7, hi - 2, 3, 19, 23, 29, 31], dtype=np.uint16),
        np.array([bos, bos, 7, 8, 9, 10, 11, 12], dtype=np.uint16),
    ]
    blocks = []
    for _ in range(12):
        blocks.extend(phrases)
        blocks.append(rng.integers(0, vocab, size=64, dtype=np.uint16))
    return np.concatenate(blocks)


def test_native_and_reference_lookup_match_bit_for_bit_across_shapes_bos_and_16k_vocab(tmp_path):
    vocab, bos = 16384, 16380
    stream = _synthetic_stream(vocab, bos, seed=7)
    dir_single = tmp_path / "count_w1"
    dir_multi = tmp_path / "count_w2"
    m1 = build_from_tokens(stream, dir_single, vocab=vocab, bos=bos, floor=4, parts=4, workers=1)
    m2 = build_from_tokens(stream, dir_multi, vocab=vocab, bos=bos, floor=4, parts=4, workers=2)
    assert m1["rows"] == m2["rows"]
    assert all(m1["rows"][length] > 0 for length in (1, 2, 3, 4, 5))

    table = CountTable(dir_single)
    table_multi = CountTable(dir_multi)
    for length in (1, 2, 3, 4, 5):
        assert torch.equal(table.keys[length], table_multi.keys[length])
        assert torch.equal(table.tokens[length], table_multi.tokens[length])
        assert torch.equal(table.scores[length], table_multi.scores[length])

    # Explicit check on a 5-gram history with tokens > 8192 up to 16383 and BOS boundary behavior.
    # History [bos, 5, 17, 8192, 16380?] -> avoid bos inside; hi = 16383, hi - 3 = 16380 == bos!
    # Wait: let's build explicit query rows with known hits, misses, and internal BOS.
    rng = np.random.default_rng(99)
    for B in (1, 2, 4):
        for T in (1, 3, 5, 32, 128):
            rows = []
            for b in range(B):
                if T >= 8 and b == 0:
                    prefix = [bos, 5, 17, vocab // 2, vocab - 4, vocab - 1, 42, 9]
                    row = (prefix * ((T // len(prefix)) + 1))[:T]
                else:
                    row = rng.integers(0, vocab, size=T).tolist()
                    if T >= 3:
                        row[0] = bos
                        row[T // 2] = bos
                    if T >= 5:
                        row[T // 2 - 1] = bos  # consecutive BOS
                rows.append(row)
            idx = torch.tensor(rows, dtype=torch.int64)
            t_nat, w_nat = table.candidates(idx)
            t_ref, w_ref = table.candidates_ref(idx)
            assert t_nat.shape == (B, T, ORDERS * table.k)
            assert w_nat.shape == (B, T, ORDERS * table.k)
            assert t_nat.dtype == torch.int64 and w_nat.dtype == torch.float32
            assert torch.equal(t_nat, t_ref), f"token mismatch for B={B}, T={T}"
            assert torch.allclose(w_nat, w_ref, atol=1e-7), f"weight mismatch for B={B}, T={T}"
            assert torch.equal(w_nat, w_ref), f"non-exact float weight diff for B={B}, T={T}"

    # Verify explicit use_native=False path matches candidates_ref.
    idx_check = torch.tensor([[bos, 5, 17, vocab // 2, 12345, vocab - 1]], dtype=torch.int64)
    t_off, w_off = table.candidates(idx_check, use_native=False)
    t_ref, w_ref = table.candidates_ref(idx_check)
    assert torch.equal(t_off, t_ref) and torch.equal(w_off, w_ref)
    table_ref_only = CountTable(dir_single, use_native=False)
    t_off2, w_off2 = table_ref_only.candidates(idx_check)
    assert torch.equal(t_off2, t_ref) and torch.equal(w_off2, w_ref)


def test_bos_boundary_blocks_orders_crossing_bos_while_allowing_bos_at_start(tmp_path):
    vocab, bos = 16384, 16380
    phrase = np.array([bos, 10001, 10002, 10003, 10004, 16383], dtype=np.uint16)
    stream = np.tile(phrase, 8)
    out = tmp_path / "bos_tbl"
    build_from_tokens(stream, out, vocab=vocab, bos=bos, floor=4, parts=2, workers=1)
    table = CountTable(out)

    # At pos 4 (token 10004), history [bos, 10001, 10002, 10003, 10004] starts with BOS: all orders 1..5 hit 16383.
    idx_ok = torch.tensor([[bos, 10001, 10002, 10003, 10004]], dtype=torch.int64)
    t_nat, w_nat = table.candidates(idx_ok)
    t_ref, w_ref = table.candidates_ref(idx_ok)
    assert torch.equal(t_nat, t_ref) and torch.equal(w_nat, w_ref)
    for order in range(1, ORDERS):
        slot = order * table.k
        assert int(t_nat[0, 4, slot]) == 16383
        assert float(w_nat[0, 4, slot]) == pytest.approx(1.0 / ORDERS, abs=1e-6)

    # Putting BOS at pos 2 makes histories of length 4..5 cross BOS, so orders 4..5 must be zeroed.
    idx_cut = torch.tensor([[10001, 10002, bos, 10003, 10004]], dtype=torch.int64)
    t_cut, w_cut = table.candidates(idx_cut)
    t_cut_ref, w_cut_ref = table.candidates_ref(idx_cut)
    assert torch.equal(t_cut, t_cut_ref) and torch.equal(w_cut, w_cut_ref)
    # Orders 1, 2 still valid ([10004], [10003, 10004]); order 3 ([bos, 10003, 10004]) unseen -> miss; orders 4, 5 invalid.
    assert int(t_cut[0, 4, 1 * table.k]) == 16383 and float(w_cut[0, 4, 1 * table.k]) > 0
    assert int(t_cut[0, 4, 2 * table.k]) == 16383 and float(w_cut[0, 4, 2 * table.k]) > 0
    assert torch.equal(t_cut[0, 4, 4 * table.k :], torch.zeros(2 * table.k, dtype=torch.int64))
    assert torch.equal(w_cut[0, 4, 4 * table.k :], torch.zeros(2 * table.k, dtype=torch.float32))


def test_uint16_vocab_up_to_65535_has_no_signed_int16_corruption(tmp_path):
    vocab, bos = 65536, 65532
    phrase = np.array([bos, 32767, 32768, 40000, 65534, 65535], dtype=np.uint16)
    stream = np.tile(phrase, 6)
    out = tmp_path / "vocab64k"
    build_from_tokens(stream, out, vocab=vocab, bos=bos, floor=4, parts=2, workers=1)
    table = CountTable(out)

    idx = torch.tensor([[bos, 32767, 32768, 40000, 65534]], dtype=torch.int64)
    t_nat, w_nat = table.candidates(idx)
    t_ref, w_ref = table.candidates_ref(idx)
    assert torch.equal(t_nat, t_ref) and torch.equal(w_nat, w_ref)
    assert int(t_nat[0, 1, table.k]) == 32768
    assert int(t_nat[0, 4, 5 * table.k]) == 65535
    assert int(t_nat.min()) >= 0


def test_empty_orders_match_between_native_and_reference(tmp_path):
    vocab, bos = 64, 0
    # Floor higher than any history count leaves orders 1..5 empty; order 0 still populated.
    stream = np.array([0, 1, 2, 3, 4, 5, 6, 7], dtype=np.uint16)
    out = tmp_path / "empty_orders"
    manifest = build_from_tokens(stream, out, vocab=vocab, bos=bos, floor=10, parts=2, workers=1)
    assert all(manifest["rows"][length] == 0 for length in (1, 2, 3, 4, 5))
    table = CountTable(out)
    idx = torch.tensor([[0, 1, 2, 3, 4, 5]], dtype=torch.int64)
    t_nat, w_nat = table.candidates(idx)
    t_ref, w_ref = table.candidates_ref(idx)
    assert torch.equal(t_nat, t_ref) and torch.equal(w_nat, w_ref)
    assert (w_nat[..., : table.k] > 0).all()
    assert (w_nat[..., table.k :] == 0).all()
    rt_nat, rp_nat = table.candidates(idx, raw=True)
    rt_ref, rp_ref = table.candidates_ref(idx, raw=True)
    assert torch.equal(rt_nat, rt_ref) and torch.equal(rp_nat, rp_ref)
    assert (rp_nat[:, :, 0, :] > 0).all()
    assert (rp_nat[:, :, 1:, :] == 0).all()


def test_gpt_with_count_table_trains_updates_gates_and_requires_attached_table(tmp_path):
    vocab, bos = 64, 0
    stream = _synthetic_stream(vocab, bos, seed=3)
    table_dir = tmp_path / "small_count"
    build_from_tokens(stream, table_dir, vocab=vocab, bos=bos, floor=4, parts=2, workers=1)
    table = CountTable(table_dir)

    torch.manual_seed(0)
    plain = GPT(GPTConfig(sequence_len=64, vocab_size=vocab, n_layer=4, n_embd=32, short_window=8,
                          train_length=16, head_group=16))
    model = GPT(GPTConfig(sequence_len=64, vocab_size=vocab, n_layer=4, n_embd=32, short_window=8,
                          train_length=16, head_group=16, count_table=True))
    model.init_weights()

    assert torch.allclose(model.count_gates.detach(), torch.tensor([0.1, 0.1, 0.1]))
    assert "count_embed.weight" in model.state_dict() and "count_gates" in model.state_dict()
    assert all("count." not in name for name in model.state_dict())
    assert model.estimate_flops(32) == plain.estimate_flops(32)

    x = torch.tensor(stream[:64].astype(np.int64)).view(2, 32)
    with pytest.raises(RuntimeError):
        model(x)

    model.count = table
    optimizer = model.setup_optimizer(unembedding_lr=0.008, embedding_lr=0.3, matrix_lr=0.05,
                                      weight_decay=0.0, adam_betas=(0.8, 0.95), scalar_lr=0.5)
    scale = (32 / 768) ** -0.5
    embed_group = [g for g in optimizer.param_groups if any(p is model.count_embed.weight for p in g["params"])]
    gate_group = [g for g in optimizer.param_groups if any(p is model.count_gates for p in g["params"])]
    assert len(embed_group) == 1 and embed_group[0]["lr"] == pytest.approx(0.3 * scale)
    assert len(gate_group) == 1 and gate_group[0]["lr"] == pytest.approx(0.5)

    # Causality check: changing tokens at positions >= 16 leaves logits before 16 unchanged.
    model.eval()
    with torch.no_grad():
        changed = x.clone()
        changed[:, 16:] = (changed[:, 16:] + 1) % vocab
        assert torch.allclose(model(x)[:, :16], model(changed)[:, :16], atol=1e-5)
    model.train()

    # Forward + backward + optimizer steps reduce loss and update count_embed and all 3 count_gates.
    gates_before = model.count_gates.detach().clone()
    embed_before = model.count_embed.weight.detach().clone()
    first_loss = model(x[:, :-1], x[:, 1:]).item()
    for step in range(12):
        loss = model(x[:, :-1], x[:, 1:])
        assert torch.isfinite(loss)
        loss.backward()
        if step == 0:
            assert model.count_embed.weight.grad is not None and model.count_embed.weight.grad.abs().sum() > 0
            assert model.count_gates.grad is not None and (model.count_gates.grad.abs() > 0).all()
        optimizer.step()
        model.zero_grad(set_to_none=True)
    assert model(x[:, :-1], x[:, 1:]).item() < first_loss - 0.3
    assert not torch.equal(model.count_gates.detach(), gates_before)
    assert not torch.equal(model.count_embed.weight.detach(), embed_before)

    model.eval()
    with torch.no_grad():
        whole = model(x)
        for row, expected in zip(x, whole):
            cache = {}
            cached = torch.stack([model.step(token, cache)[0] for token in row.tolist()])
            torch.testing.assert_close(cached, expected, atol=1e-5, rtol=0)


@pytest.mark.parametrize("shared", [False, True], ids=["cooled", "averaged"])
def test_count_table_save_scored_and_load_point_roundtrip_and_override(tmp_path, monkeypatch, shared):
    vocab, bos = 512, 0
    stream = _synthetic_stream(vocab, bos, seed=11)
    table_dir = tmp_path / "tbl_a"
    alt_dir = tmp_path / "tbl_b"
    build_from_tokens(stream, table_dir, vocab=vocab, bos=bos, floor=4, parts=2, workers=1)
    build_from_tokens(_synthetic_stream(vocab, bos, seed=29), alt_dir, vocab=vocab, bos=bos, floor=4, parts=2, workers=1)

    settings = dict(width=32, layers=2, window_pattern=None, long_window=0, ngram_orders=[], ngram_rows=0,
                    ngram_width=0, match_table=0, state_heads=0, state_keys=256, state_dims=16,
                    count_table=str(table_dir))
    torch.manual_seed(0)
    model = build("ours", vocab, argparse.Namespace(**settings), bos=bos)
    model.init_weights()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    model.count = CountTable(table_dir)
    model.eval()

    point = tmp_path / "point"
    point.mkdir()
    if shared:
        torch.save(dict(model=model.state_dict(), part_states={}), point / "checkpoint.pt")
    save_scored(point, model, [], Gate(32, []), shared=shared, kind="ours", hours=1.0, cooldown=0.0,
                count_table=str(table_dir))

    monkeypatch.setattr(score.Tokenizer, "load", lambda path: types.SimpleNamespace(vocab=vocab, bos=bos))
    _, loaded, _, _, _ = score.load_point(point)
    x = torch.tensor(stream[:32].astype(np.int64)).view(1, 32)
    with torch.no_grad():
        assert torch.allclose(loaded(x), model(x), atol=1e-6)

    # Override via count_table parameter switches to the alternate table.
    _, overridden, _, _, _ = score.load_point(point, count_table=str(alt_dir))
    with torch.no_grad():
        assert not torch.allclose(overridden(x), model(x), atol=1e-5)

    # Tokenizer mismatch is rejected cleanly.
    monkeypatch.setattr(score.Tokenizer, "load", lambda path: types.SimpleNamespace(vocab=vocab, bos=bos + 1))
    with pytest.raises(ValueError):
        score.load_point(point)

    # Missing manifest/directory raises FileNotFoundError.
    monkeypatch.setattr(score.Tokenizer, "load", lambda path: types.SimpleNamespace(vocab=vocab, bos=bos))
    with pytest.raises(FileNotFoundError):
        score.load_point(point, count_table=str(tmp_path / "missing"))


def test_build_from_sources_applies_mix_weights_and_skip_tokens(tmp_path, monkeypatch):
    import count_table
    import stream as stream_mod
    import tokenizer as tok_mod

    docs_a = ["a"] * 10 + ["b"] * 20
    docs_b = ["c"] * 10 + ["d"] * 20
    mapping = {"a": [10, 11, 12, 13], "b": [20, 21, 22, 23], "c": [30, 31, 32, 33], "d": [40, 41, 42, 43]}

    class FakeTokenizer:
        vocab = 64
        bos = 0
        threads = 1

        def encode(self, texts, bos=False):
            return [[self.bos, *mapping[t]] if bos else list(mapping[t]) for t in texts]

    class FakeDocs:
        def __init__(self, items):
            self._items = items

        def once(self):
            yield from self._items

    monkeypatch.setattr(tok_mod.Tokenizer, "load", classmethod(lambda cls, path: FakeTokenizer()))
    monkeypatch.setattr(stream_mod, "source",
                        lambda data, name, skip=0, whole=False, workers=0: FakeDocs(docs_a if name == "src_a" else docs_b))

    out = tmp_path / "built_from_mix"
    # Repeated source entries in an interleaved mix merge weights instead of reading the same source twice.
    assert count_table.parse_mix(["src_a:1", "src_b:1", "src_a:2", "src_b:2"]) == [("src_a", 3, 0), ("src_b", 3, 0)]
    assert count_table.parse_mix(["src_a:2:10", "src_b:1:5"]) == [("src_a", 2, 10), ("src_b", 1, 5)]
    # Each encoded doc with BOS has 5 tokens; skipping 100 total (50 per source = 10 docs each) skips all "a"/"c" docs.
    manifest = count_table.build(out, data=str(tmp_path), mix=["src_a:1", "src_b:1", "src_a:1", "src_b:1"],
                                 tokens=100, skip_tokens=100, floor=4, parts=2, workers=1, encode_batch=4)
    assert manifest["tokens"] == 100
    assert manifest["sources"]["src_a"]["skipped_documents"] == 10
    assert manifest["sources"]["src_b"]["skipped_documents"] == 10
    assert manifest["sources"]["src_a"]["tokens"] == 50
    assert manifest["sources"]["src_b"]["tokens"] == 50

    table = CountTable(out)
    # "a" ([0, 10, 11]) was skipped, while "b" ([0, 20, 21]) and "d" ([0, 40, 41]) were counted.
    t_a, w_a = table.candidates(torch.tensor([[0, 10, 11]], dtype=torch.int64))
    t_b, w_b = table.candidates(torch.tensor([[0, 20, 21]], dtype=torch.int64))
    assert (w_a[0, 2, table.k :] == 0).all()
    assert int(t_b[0, 2, 3 * table.k]) == 22 and float(w_b[0, 2, 3 * table.k]) > 0

    # Per-source document skip (source:weight:skip_docs) skips exact documents before tokenization.
    encoded_calls = []
    orig_encode = FakeTokenizer.encode
    monkeypatch.setattr(FakeTokenizer, "encode", lambda self, texts, bos=False: (encoded_calls.extend(texts), orig_encode(self, texts, bos=bos))[1])
    out_doc_skip = tmp_path / "built_from_doc_skip"
    m_doc = count_table.build(out_doc_skip, data=str(tmp_path), mix=["src_a:1:10", "src_b:1:10"],
                              tokens=100, skip_tokens=0, floor=4, parts=2, workers=1, encode_batch=4)
    assert m_doc["sources"]["src_a"]["skipped_documents"] == 10
    assert m_doc["sources"]["src_b"]["skipped_documents"] == 10
    assert m_doc["sources"]["src_a"]["skipped_tokens"] == 0
    assert "a" not in encoded_calls and "c" not in encoded_calls
    with pytest.raises(ValueError, match="exhausted"):
        count_table.build(tmp_path / "too_far", data=str(tmp_path), mix=["src_a:1:25"], tokens=100, floor=4, parts=2, workers=1)

    # Only 25 tokens remain in A. B supplies the shortfall without wrapping or counting its unused tail.
    opts = dict(data=str(tmp_path), mix=["src_a:1:25", "src_b:1:10"], floor=4, parts=2,
                workers=1, encode_batch=4, inventory=True, fill_from_last=True, format="compact-v2")
    result = count_table.build(tmp_path / "filled", tokens=97, **opts)
    a, b = result["sources"].values()
    assert (a["available_tokens"], a["tokens"], a["documents"]) == (25, 25, 5)
    assert (b["available_tokens"], b["tokens"], b["documents"]) == (100, 72, 15)
    assert result["tokens"] == 97
    with pytest.raises(ValueError, match="src_b.*exhausted"):
        count_table.build(tmp_path / "insufficient", tokens=126, **opts)



def test_count_table_spread_across_worker_threads_matches_sequential(tmp_path):
    vocab, bos = 64, 0
    stream = _synthetic_stream(vocab, bos, seed=5)
    table_dir = tmp_path / "thread_tbl"
    build_from_tokens(stream, table_dir, vocab=vocab, bos=bos, floor=4, parts=2, workers=1)

    torch.manual_seed(0)
    model = GPT(GPTConfig(sequence_len=64, vocab_size=vocab, n_layer=2, n_embd=32, short_window=8,
                          train_length=16, head_group=16, count_table=True))
    model.init_weights()
    model.count = CountTable(table_dir)

    microbatches = [(torch.randint(vocab, (2, 24)), torch.randint(vocab, (2, 24))) for _ in range(3)]
    seq_loss = 0.0
    for x, y in microbatches:
        loss = model(x, y) / len(microbatches)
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
    assert "count_embed.weight" in got and "count_gates" in got
    assert all(torch.allclose(got[name], expected[name], atol=1e-6) for name in expected)


def test_tokens_that_go_on_take_the_middle_hint_in_the_blocks_after_the_exit_alike_by_row_and_by_step(tmp_path):
    vocab, bos = 64, 0
    stream = _synthetic_stream(vocab, bos, seed=5)
    build_from_tokens(stream, tmp_path / "count", vocab=vocab, bos=bos, floor=4, parts=2, workers=1)
    torch.manual_seed(0)
    # four blocks: tokens leave after the first, so the hint of the middle (the third) is the deep blocks' to add
    model = GPT(GPTConfig(sequence_len=64, vocab_size=vocab, n_layer=4, n_embd=32, short_window=8, train_length=16,
                          head_group=16, count_table=True, exit_layer=1, deep_loops=2))
    model.init_weights()
    model.count = CountTable(tmp_path / "count")
    with torch.no_grad():
        model.count_gates.fill_(1.0)
        for block in model.transformer.h:
            block.attn.c_proj.weight.normal_(0, 0.1)
            block.mlp.c_proj.weight.normal_(0, 0.1)
    model.eval()
    x = torch.tensor(stream[:96].astype(np.int64)).view(2, 48)
    with torch.no_grad():
        whole = model(x)
        for row, expected in zip(x, whole):
            cache = {}
            cached = torch.stack([model.step(token, cache)[0] for token in row.tolist()])
            torch.testing.assert_close(cached, expected, atol=1e-5, rtol=0)
        without = model.count_gates.clone()
        model.count_gates[1] = 0.0
        assert not torch.allclose(model(x), whole, atol=1e-4)   # the middle hint reached the tokens that went on
        model.count_gates.copy_(without)


def test_count_table_mmap_parity_raw_lookup_non_contiguous_and_shape_validation(tmp_path):
    vocab, bos = 1024, 1020
    stream = _synthetic_stream(vocab, bos, seed=17)
    table_dir = tmp_path / "mmap_tbl"
    build_from_tokens(stream, table_dir, vocab=vocab, bos=bos, floor=4, parts=4, workers=2)

    t_mmap = CountTable(table_dir, mmap=True)
    t_ram = CountTable(table_dir, mmap=False)
    assert t_mmap.mmap is True
    assert t_ram.mmap is False

    idx = torch.tensor(
        [
            [bos, 5, 17, vocab // 2, vocab - 4, vocab - 1, 42, 9, bos, 7, 8, 9],
            [bos, bos, 5, 17, vocab // 2, 12, 13, 14, 15, 16, 17, 18],
        ],
        dtype=torch.int64,
    )
    # Default (scaled) parity: mmap vs RAM, native vs ref
    tok_m, wt_m = t_mmap.candidates(idx)
    tok_r, wt_r = t_ram.candidates(idx)
    tok_ref, wt_ref = t_mmap.candidates(idx, use_native=False)
    assert torch.equal(tok_m, tok_r) and torch.equal(wt_m, wt_r)
    assert torch.equal(tok_m, tok_ref) and torch.equal(wt_m, wt_ref)

    # Raw per-order probability parity: mmap vs RAM, native vs ref, and exact / ORDERS relation
    rtok_m, rprob_m = t_mmap.candidates(idx, raw=True)
    rtok_r, rprob_r = t_ram.candidates(idx, raw=True)
    rtok_ref, rprob_ref = t_mmap.candidates(idx, use_native=False, raw=True)
    assert rtok_m.shape == (2, 12, ORDERS, t_mmap.k)
    assert rprob_m.shape == (2, 12, ORDERS, t_mmap.k)
    assert torch.equal(rtok_m, rtok_r) and torch.equal(rprob_m, rprob_r)
    assert torch.equal(rtok_m, rtok_ref) and torch.equal(rprob_m, rprob_ref)
    assert torch.equal(rtok_m.reshape(2, 12, -1), tok_m)
    assert torch.equal((rprob_m / ORDERS).reshape(2, 12, -1), wt_m)

    # Non-contiguous (Fortran-order) .npy array loads cleanly and produces identical lookups under mmap=True.
    f_dir = tmp_path / "fortran_tbl"
    f_dir.mkdir()
    for p in table_dir.iterdir():
        if p.name == "tokens1.npy":
            arr = np.load(p)
            np.save(f_dir / p.name, np.asfortranarray(arr))
        else:
            (f_dir / p.name).write_bytes(p.read_bytes())
    t_fortran = CountTable(f_dir, mmap=True)
    ftok, fprob = t_fortran.candidates(idx, raw=True)
    assert torch.equal(ftok, rtok_m) and torch.equal(fprob, rprob_m)

    # Corrupted array shapes are rejected at load time before any C lookup.
    bad_dir = tmp_path / "bad_shape_tbl"
    bad_dir.mkdir()
    for p in table_dir.iterdir():
        (bad_dir / p.name).write_bytes(p.read_bytes())
    np.save(bad_dir / "tokens1.npy", np.zeros((1, t_mmap.k - 1), dtype=np.uint16))
    with pytest.raises(ValueError, match="shape"):
        CountTable(bad_dir, mmap=True)


def test_count_table_last_only_matches_full_lookup_tail_bit_for_bit(tmp_path):
    vocab, bos = 16384, 16380
    stream = _synthetic_stream(vocab, bos, seed=11)
    out = tmp_path / "count_last"
    build_from_tokens(stream, out, vocab=vocab, bos=bos, floor=4, parts=4, workers=1)
    table = CountTable(out)

    cases = [
        torch.tensor([[bos]], dtype=torch.int64),
        torch.tensor([[bos, 5, 17]], dtype=torch.int64),
        torch.tensor([[bos, 5, 17, vocab // 2, vocab - 4]], dtype=torch.int64),
        torch.tensor([[5, 17, bos, 5, 17]], dtype=torch.int64),
        torch.tensor([[5, 17, 42, 9, bos]], dtype=torch.int64),
        torch.tensor([
            [bos, 5, 17, vocab // 2, vocab - 4, vocab - 1],
            [5, bos, 5, 17, vocab // 2, vocab - 4],
            [bos, bos, 7, 8, 9, 10],
            [7, 8, 9, 10, 11, bos],
        ], dtype=torch.int64),
    ]
    for idx in cases:
        for raw in (False, True):
            t_full, w_full = table.candidates(idx, raw=raw)
            t_last, w_last = table.candidates(idx, raw=raw, last=True)
            t_ref, w_ref = table.candidates(idx, raw=raw, last=True, use_native=False)
            assert torch.equal(t_last, t_full[:, -1:])
            assert torch.equal(w_last, w_full[:, -1:])
            assert torch.equal(t_last, t_ref)
            assert torch.equal(w_last, w_ref)

    neg_idx = torch._neg_view(torch.tensor([[-5, -17]], dtype=torch.int64))
    pos_idx = torch.tensor([[5, 17]], dtype=torch.int64)
    for raw in (False, True):
        tn, wn = table.candidates(neg_idx, raw=raw, last=True)
        tp, wp = table.candidates(pos_idx, raw=raw, last=True)
        assert torch.equal(tn, tp) and torch.equal(wn, wp)


def _write_synthetic_flat_table(directory, *, vocab, bos, k, order_data, tokens0=None, scores0=None):
    import json
    from count_table import EMPTY, LENGTHS

    directory.mkdir(parents=True, exist_ok=True)
    if tokens0 is None:
        tokens0 = np.zeros(k, dtype=np.uint16)
    if scores0 is None:
        scores0 = np.full(k, EMPTY, dtype=np.uint8)
    np.save(directory / "tokens0.npy", np.asarray(tokens0, dtype=np.uint16))
    np.save(directory / "scores0.npy", np.asarray(scores0, dtype=np.uint8))

    rows = {}
    for length in LENGTHS:
        if length in order_data:
            keys, toks, scs = order_data[length]
            keys = np.asarray(keys, dtype=np.int64)
            toks = np.asarray(toks, dtype=np.uint16)
            scs = np.asarray(scs, dtype=np.uint8)
        else:
            keys = np.zeros(0, dtype=np.int64)
            toks = np.zeros((0, k), dtype=np.uint16)
            scs = np.zeros((0, k), dtype=np.uint8)
        np.save(directory / f"keys{length}.npy", keys)
        np.save(directory / f"tokens{length}.npy", toks)
        np.save(directory / f"scores{length}.npy", scs)
        rows[length] = int(len(keys))

    manifest = {
        "tokens": 1000,
        "vocab": int(vocab),
        "bos": int(bos),
        "floor": 4,
        "k": int(k),
        "orders": ORDERS,
        "lengths": list(LENGTHS),
        "rows": rows,
        "bytes": sum(f.stat().st_size for f in directory.iterdir()),
    }
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def test_compact_v2_bit_exact_parity_with_flat_v1_packed_and_direct_and_gpt_roundtrip(tmp_path, monkeypatch):
    import json
    import sys
    import count_table
    from count_table import COMPACT_FORMAT, FLAT_FORMAT, pack_count_table

    vocab, bos = 16384, 16380
    stream = _synthetic_stream(vocab, bos, seed=7)
    flat_dir = tmp_path / "flat_tbl"
    packed_dir = tmp_path / "packed_tbl"
    direct_dir = tmp_path / "direct_tbl"
    cli_packed_dir = tmp_path / "cli_packed_tbl"

    m_flat = build_from_tokens(stream, flat_dir, vocab=vocab, bos=bos, floor=4, parts=4, workers=1)
    m_packed = pack_count_table(flat_dir, packed_dir, chunk=10)
    m_direct = build_from_tokens(
        stream, direct_dir, vocab=vocab, bos=bos, floor=4, parts=4, workers=2, format=COMPACT_FORMAT,
    )
    assert m_packed["format"] == COMPACT_FORMAT
    assert m_direct["format"] == COMPACT_FORMAT
    assert m_packed["rows"] == m_flat["rows"] == m_direct["rows"]
    assert (direct_dir / "buckets1.npy").exists()
    assert (direct_dir / "blocks1.npy").exists()
    assert (direct_dir / "entries1.npy").exists()

    monkeypatch.setattr(sys, "argv", ["count_table.py", str(cli_packed_dir), "--pack", str(flat_dir)])
    count_table.main()
    assert json.loads((cli_packed_dir / "manifest.json").read_text())["format"] == COMPACT_FORMAT

    t_flat = CountTable(flat_dir, mmap=True)
    assert t_flat.format == FLAT_FORMAT
    assert hasattr(t_flat, "keys") and hasattr(t_flat, "tokens") and hasattr(t_flat, "scores")

    compact_tables = [
        CountTable(packed_dir, mmap=True),
        CountTable(packed_dir, mmap=False),
        CountTable(direct_dir, mmap=True),
        CountTable(direct_dir, mmap=False),
        CountTable(cli_packed_dir, mmap=True),
    ]
    for tbl in compact_tables:
        assert tbl.format == COMPACT_FORMAT

    rng = np.random.default_rng(123)
    for B in (1, 2, 4):
        for T in (1, 3, 5, 32, 128):
            rows = []
            for b in range(B):
                if T >= 8 and b == 0:
                    prefix = [bos, 5, 17, vocab // 2, vocab - 4, vocab - 1, 42, 9]
                    row = (prefix * ((T // len(prefix)) + 1))[:T]
                else:
                    row = rng.integers(0, vocab, size=T).tolist()
                    if T >= 3:
                        row[0] = bos
                        row[T // 2] = bos
                    if T >= 5:
                        row[T // 2 - 1] = bos
                rows.append(row)
            idx = torch.tensor(rows, dtype=torch.int64)
            for raw in (False, True):
                for last in (False, True):
                    exp_tok, exp_wt = t_flat.candidates(idx, raw=raw, last=last)
                    for tbl in compact_tables:
                        for use_native in (True, False):
                            got_tok, got_wt = tbl.candidates(idx, use_native=use_native, raw=raw, last=last)
                            assert torch.equal(got_tok, exp_tok), (
                                f"token mismatch B={B} T={T} raw={raw} last={last} native={use_native}"
                            )
                            assert torch.equal(got_wt, exp_wt), (
                                f"weight mismatch B={B} T={T} raw={raw} last={last} native={use_native}"
                            )

    base_idx = torch.tensor(
        [[bos, 5, 17, vocab // 2, vocab - 4, vocab - 1, 42, 9],
         [9, 42, vocab - 1, vocab - 4, vocab // 2, 17, 5, bos]],
        dtype=torch.int64,
    )
    flipped_idx = base_idx.flip(1)
    neg_idx = torch._neg_view(-base_idx)
    for query in (flipped_idx, neg_idx):
        for raw in (False, True):
            for last in (False, True):
                exp_tok, exp_wt = t_flat.candidates(query, raw=raw, last=last)
                for use_native in (True, False):
                    got_tok, got_wt = compact_tables[0].candidates(query, use_native=use_native, raw=raw, last=last)
                    assert torch.equal(got_tok, exp_tok) and torch.equal(got_wt, exp_wt)

    f_dir = tmp_path / "compact_fortran"
    f_dir.mkdir()
    for p in packed_dir.iterdir():
        if p.name == "blocks1.npy":
            np.save(f_dir / p.name, np.asfortranarray(np.load(p)))
        else:
            (f_dir / p.name).write_bytes(p.read_bytes())
    t_fortran = CountTable(f_dir, mmap=True)
    ftok, fwt = t_fortran.candidates(base_idx, raw=True)
    etok, ewt = t_flat.candidates(base_idx, raw=True)
    assert torch.equal(ftok, etok) and torch.equal(fwt, ewt)

    small_vocab, small_bos = 512, 0
    small_stream = _synthetic_stream(small_vocab, small_bos, seed=19)
    small_flat = tmp_path / "small_flat"
    small_compact = tmp_path / "small_compact"
    build_from_tokens(small_stream, small_flat, vocab=small_vocab, bos=small_bos, floor=4, parts=2, workers=1)
    pack_count_table(small_flat, small_compact)

    settings = dict(
        width=32, layers=2, window_pattern=None, long_window=0, ngram_orders=[], ngram_rows=0,
        ngram_width=0, match_table=0, state_heads=0, state_keys=256, state_dims=16,
        count_table=str(small_compact),
    )
    torch.manual_seed(0)
    model = build("ours", small_vocab, argparse.Namespace(**settings), bos=small_bos)
    model.init_weights()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    model.eval()

    x = torch.tensor(small_stream[:32].astype(np.int64)).view(1, 32)
    model.count = CountTable(small_flat)
    with torch.no_grad():
        logits_flat = model(x)
    model.count = CountTable(small_compact)
    with torch.no_grad():
        logits_compact = model(x)
        assert torch.equal(logits_compact, logits_flat)

    point = tmp_path / "compact_point"
    point.mkdir()
    save_scored(
        point, model, [], Gate(32, []), shared=False, kind="ours", hours=1.0, cooldown=0.0,
        count_table=str(small_compact),
    )
    monkeypatch.setattr(score.Tokenizer, "load", lambda path: types.SimpleNamespace(vocab=small_vocab, bos=small_bos))
    _, loaded, _, _, _ = score.load_point(point)
    assert loaded.count.format == COMPACT_FORMAT
    with torch.no_grad():
        assert torch.equal(loaded(x), logits_flat)


def test_compact_v2_escape_65536_vocab_hot_and_non_hot_same_and_new_scores(tmp_path):
    from count_table import EMPTY, history_keys, pack_count_table

    vocab, bos, k = 65536, 65532, 8
    hist_tokens = np.arange(1, 80, dtype=np.int64)
    keys = history_keys((hist_tokens + 1)[:, None], 1).reshape(-1)
    order = np.argsort(keys, kind="stable")
    keys = keys[order]
    hist_tokens = hist_tokens[order]

    n_rows = len(keys)
    toks = np.zeros((n_rows, k), dtype=np.uint16)
    scs = np.full((n_rows, k), EMPTY, dtype=np.uint8)
    fillers = np.repeat(np.arange(100, 162, dtype=np.uint16), 5)
    f_pos = 0
    for i in range(4, n_rows):
        toks[i, 0] = 50000
        scs[i, 0] = 16
        for slot in range(1, k):
            if f_pos < len(fillers):
                toks[i, slot] = fillers[f_pos]
                scs[i, slot] = 20
                f_pos += 1
    toks[0] = np.array([50000, 16384, 65535, 40000, 16383, 50000, 50000, 0], dtype=np.uint16)
    scs[0] = np.array([0, 0, 7, 7, 7, 12, 12, EMPTY], dtype=np.uint8)
    toks[1] = np.array([65535, 32768, 16383, 16384, 0, 0, 0, 0], dtype=np.uint16)
    scs[1] = np.array([0, 1, 254, 254, EMPTY, EMPTY, EMPTY, EMPTY], dtype=np.uint8)
    toks[2] = np.array([65535, 20000, 50000, 0, 0, 0, 0, 0], dtype=np.uint16)
    scs[2] = np.array([5, 5, 5, EMPTY, EMPTY, EMPTY, EMPTY, EMPTY], dtype=np.uint8)
    toks[3] = 0
    scs[3] = EMPTY

    flat_dir = tmp_path / "flat64k"
    compact_dir = tmp_path / "compact64k"
    _write_synthetic_flat_table(flat_dir, vocab=vocab, bos=bos, k=k, order_data={1: (keys, toks, scs)})
    pack_count_table(flat_dir, compact_dir)

    hot = np.load(compact_dir / "hot_tokens.npy")
    assert int(hot[0]) == 50000
    assert all(tok not in hot for tok in (16383, 16384, 20000, 32768, 40000, 65535))
    blk1 = np.load(compact_dir / "blocks1.npy")
    assert blk1[0, 8:12].tolist() == [16, 13, 8, 0]

    t_flat = CountTable(flat_dir)
    t_compact = CountTable(compact_dir)
    idx = torch.tensor(hist_tokens[:10], dtype=torch.int64).unsqueeze(0)
    for raw in (False, True):
        et, ew = t_flat.candidates(idx, raw=raw)
        for use_native in (True, False):
            gt, gw = t_compact.candidates(idx, use_native=use_native, raw=raw)
            assert torch.equal(gt, et) and torch.equal(gw, ew)
    rt, rp = t_compact.candidates(idx, raw=True)
    assert int(rt[0, 0, 1, 0]) == 50000 and float(rp[0, 0, 1, 0]) == 1.0
    assert int(rt[0, 0, 1, 1]) == 16384 and float(rp[0, 0, 1, 1]) == 1.0
    assert int(rt[0, 0, 1, 2]) == 65535
    assert int(rt[0, 1, 1, 0]) == 65535 and float(rp[0, 1, 1, 0]) == 1.0
    assert int(rt[0, 3, 1, 0]) == 0 and (rp[0, 3, 1] == 0).all()


def test_compact_v2_small_vocab_k_variants_and_score_zero_vs_nonzero(tmp_path):
    from count_table import COMPACT_FORMAT, COMPACT_HOT_TOKENS, pack_count_table

    vocab, bos = 16, 0
    stream = np.concatenate([
        np.tile(np.array([0, 1, 2, 3, 4, 5], dtype=np.uint16), 20),
        np.tile(np.array([0, 4, 6, 7, 8, 9], dtype=np.uint16), 12),
        np.tile(np.array([0, 4, 10, 11, 12, 13], dtype=np.uint16), 8),
        np.tile(np.array([0, 4, 14, 15], dtype=np.uint16), 6),
    ])
    idx = torch.tensor([[0, 1, 2, 3, 4, 5, 0, 4, 6, 7]], dtype=torch.int64)

    for k in (1, 16, 63):
        flat_dir = tmp_path / f"flat_k{k}"
        packed_dir = tmp_path / f"packed_k{k}"
        direct_dir = tmp_path / f"direct_k{k}"
        build_from_tokens(stream, flat_dir, vocab=vocab, bos=bos, floor=4, k=k, parts=2, workers=1)
        pack_count_table(flat_dir, packed_dir)
        build_from_tokens(
            stream, direct_dir, vocab=vocab, bos=bos, floor=4, k=k, parts=2, workers=1, format=COMPACT_FORMAT,
        )

        for d in (packed_dir, direct_dir):
            hot = np.load(d / "hot_tokens.npy")
            assert hot.shape == (COMPACT_HOT_TOKENS,) and hot.dtype == np.uint16
            assert int(hot.max()) < vocab
            assert (hot[vocab:] == 0).all()

        t_flat = CountTable(flat_dir)
        for d in (packed_dir, direct_dir):
            t_cmp = CountTable(d)
            for raw in (False, True):
                for last in (False, True):
                    et, ew = t_flat.candidates(idx, raw=raw, last=last)
                    for use_native in (True, False):
                        gt, gw = t_cmp.candidates(idx, use_native=use_native, raw=raw, last=last)
                        assert torch.equal(gt, et) and torch.equal(gw, ew)

        rt, rp = CountTable(packed_dir).candidates(idx, raw=True)
        assert int(rt[0, 2, 3, 0]) == 3 and float(rp[0, 2, 3, 0]) == 1.0
        assert 0.0 < float(rp[0, 7, 2, 0]) < 1.0


def test_compact_v2_empty_single_row_and_block_boundaries(tmp_path):
    from count_table import COMPACT_BLOCK_BYTES, COMPACT_FORMAT, EMPTY, history_keys, pack_count_table

    vocab, bos, k = 1024, 0, 8

    empty_stream = np.array([0, 1, 2, 3, 4, 5], dtype=np.uint16)
    flat_empty = tmp_path / "flat_empty"
    packed_empty = tmp_path / "packed_empty"
    direct_empty = tmp_path / "direct_empty"
    build_from_tokens(empty_stream, flat_empty, vocab=vocab, bos=bos, floor=10, parts=2, workers=1)
    m_pe = pack_count_table(flat_empty, packed_empty)
    m_de = build_from_tokens(
        empty_stream, direct_empty, vocab=vocab, bos=bos, floor=10, parts=2, workers=1, format=COMPACT_FORMAT,
    )
    for m, d in ((m_pe, packed_empty), (m_de, direct_empty)):
        assert all(m["rows"][l] == 0 and m["bucket_bits"][l] == 0 and m["entry_bytes"][l] == 0 for l in (1, 2, 3, 4, 5))
        assert np.load(d / "buckets1.npy").shape == (0,)
        assert np.load(d / "blocks1.npy").shape == (0, COMPACT_BLOCK_BYTES)
        assert np.load(d / "entries1.npy").shape == (0,)
    idx_e = torch.tensor([[0, 1, 2, 3, 4, 5]], dtype=torch.int64)
    et, ew = CountTable(flat_empty).candidates(idx_e, raw=True)
    for d in (packed_empty, direct_empty):
        tc = CountTable(d)
        for use_native in (True, False):
            gt, gw = tc.candidates(idx_e, use_native=use_native, raw=True)
            assert torch.equal(gt, et) and torch.equal(gw, ew)

    rng = np.random.default_rng(42)
    for n_rows in (1, 55, 56, 57, 112, 113):
        hist = np.arange(1, n_rows + 1, dtype=np.int64)
        keys = history_keys((hist + 1)[:, None], 1).reshape(-1)
        order = np.argsort(keys, kind="stable")
        keys = keys[order]
        hist = hist[order]

        toks = np.zeros((n_rows, k), dtype=np.uint16)
        scs = np.full((n_rows, k), EMPTY, dtype=np.uint8)
        for i in range(n_rows):
            n_valid = (i % k) + 1
            toks[i, :n_valid] = rng.integers(1, vocab, size=n_valid, dtype=np.uint16)
            scs[i, :n_valid] = np.sort(rng.integers(0, 64, size=n_valid, dtype=np.uint8))

        f_dir = tmp_path / f"flat_n{n_rows}"
        c_dir = tmp_path / f"compact_n{n_rows}"
        _write_synthetic_flat_table(f_dir, vocab=vocab, bos=bos, k=k, order_data={1: (keys, toks, scs)})
        pack_count_table(f_dir, c_dir, chunk=13)

        expected_blocks = (n_rows + 55) // 56
        assert np.load(c_dir / "blocks1.npy").shape == (expected_blocks, COMPACT_BLOCK_BYTES)

        t_flat = CountTable(f_dir)
        t_cmp = CountTable(c_dir)
        query = torch.tensor(np.append(hist, vocab - 1), dtype=torch.int64).unsqueeze(0)
        for raw in (False, True):
            et, ew = t_flat.candidates(query, raw=raw)
            for use_native in (True, False):
                gt, gw = t_cmp.candidates(query, use_native=use_native, raw=raw)
                assert torch.equal(gt, et), f"token mismatch for n_rows={n_rows}, native={use_native}"
                assert torch.equal(gw, ew), f"weight mismatch for n_rows={n_rows}, native={use_native}"


def test_compact_v2_duplicate_keys_preserve_first_row_lower_bound_parity(tmp_path):
    from count_table import EMPTY, history_keys, pack_count_table

    vocab, bos, k = 1024, 0, 8
    unique_hist = np.arange(1, 56, dtype=np.int64)
    unique_keys = history_keys((unique_hist + 1)[:, None], 1).reshape(-1)
    order = np.argsort(unique_keys, kind="stable")
    unique_keys = unique_keys[order]
    unique_hist = unique_hist[order]

    dup_idx_a = 5
    dup_idx_b = 53
    key_list = []
    tok_rows = []
    sc_rows = []
    for i, key in enumerate(unique_keys):
        repeats = 3 if i in (dup_idx_a, dup_idx_b) else 1
        for rep in range(repeats):
            key_list.append(int(key))
            t_row = np.zeros(k, dtype=np.uint16)
            s_row = np.full(k, EMPTY, dtype=np.uint8)
            t_row[0] = 100 + i * 4 + rep
            s_row[0] = 4 + rep * 8
            tok_rows.append(t_row)
            sc_rows.append(s_row)

    flat_dir = tmp_path / "flat_dup"
    compact_dir = tmp_path / "compact_dup"
    _write_synthetic_flat_table(
        flat_dir, vocab=vocab, bos=bos, k=k,
        order_data={1: (np.array(key_list, dtype=np.int64), np.stack(tok_rows), np.stack(sc_rows))},
    )
    pack_count_table(flat_dir, compact_dir)

    t_flat = CountTable(flat_dir)
    t_cmp = CountTable(compact_dir)
    idx = torch.tensor([[int(unique_hist[dup_idx_a]), int(unique_hist[dup_idx_b]), int(unique_hist[0]), 999]],
                       dtype=torch.int64)
    for raw in (False, True):
        et, ew = t_flat.candidates(idx, raw=raw)
        et_ref, ew_ref = t_flat.candidates_ref(idx, raw=raw)
        assert torch.equal(et, et_ref) and torch.equal(ew, ew_ref)
        for use_native in (True, False):
            gt, gw = t_cmp.candidates(idx, use_native=use_native, raw=raw)
            assert torch.equal(gt, et) and torch.equal(gw, ew)

    rt, _ = t_cmp.candidates(idx, raw=True)
    assert int(rt[0, 0, 1, 0]) == 100 + dup_idx_a * 4
    assert int(rt[0, 1, 1, 0]) == 100 + dup_idx_b * 4


def _minimal_order1_flat_arrays(vocab=256, k=8):
    from count_table import EMPTY, history_keys

    good_keys = np.sort(history_keys((np.arange(1, 11, dtype=np.int64) + 1)[:, None], 1).reshape(-1))
    good_toks = np.zeros((10, k), dtype=np.uint16)
    good_scs = np.full((10, k), EMPTY, dtype=np.uint8)
    good_toks[:, 0] = 5
    good_scs[:, 0] = 8
    return vocab, 0, k, good_keys, good_toks, good_scs


def test_compact_v2_packer_rejects_invalid_flat_inputs(tmp_path):
    from count_table import COMPACT_FORMAT, EMPTY, pack_count_table

    vocab, bos, k, good_keys, good_toks, good_scs = _minimal_order1_flat_arrays()

    d_bad_empty = tmp_path / "bad_empty_tok"
    t_bad = good_toks.copy()
    t_bad[3, 2] = 7
    _write_synthetic_flat_table(d_bad_empty, vocab=vocab, bos=bos, k=k, order_data={1: (good_keys, t_bad, good_scs)})
    with pytest.raises(ValueError, match="EMPTY"):
        pack_count_table(d_bad_empty, tmp_path / "out_bad_empty")

    d_gap = tmp_path / "bad_gap"
    t_gap, s_gap = good_toks.copy(), good_scs.copy()
    t_gap[2, 2] = 9
    s_gap[2, 2] = 12
    _write_synthetic_flat_table(d_gap, vocab=vocab, bos=bos, k=k, order_data={1: (good_keys, t_gap, s_gap)})
    with pytest.raises(ValueError, match="EMPTY"):
        pack_count_table(d_gap, tmp_path / "out_bad_gap")

    d_k64 = tmp_path / "bad_k64"
    _write_synthetic_flat_table(
        d_k64, vocab=vocab, bos=bos, k=64,
        order_data={1: (good_keys, np.zeros((10, 64), dtype=np.uint16), np.full((10, 64), EMPTY, dtype=np.uint8))},
    )
    with pytest.raises(ValueError, match="63"):
        pack_count_table(d_k64, tmp_path / "out_k64")
    with pytest.raises(ValueError, match="63"):
        build_from_tokens(
            np.array([0, 1, 2, 3], dtype=np.uint16), tmp_path / "direct_k64",
            vocab=vocab, bos=bos, floor=1, k=64, format=COMPACT_FORMAT,
        )

    d_unsorted = tmp_path / "bad_unsorted"
    k_unsorted = good_keys.copy()
    k_unsorted[4], k_unsorted[5] = k_unsorted[5], k_unsorted[4]
    _write_synthetic_flat_table(d_unsorted, vocab=vocab, bos=bos, k=k, order_data={1: (k_unsorted, good_toks, good_scs)})
    with pytest.raises(ValueError, match="sorted"):
        pack_count_table(d_unsorted, tmp_path / "out_unsorted_in_chunk")
    with pytest.raises(ValueError, match="sorted"):
        pack_count_table(d_unsorted, tmp_path / "out_unsorted_cross_chunk", chunk=5)

    d_low16 = tmp_path / "bad_low16"
    k_low16 = good_keys.copy()
    k_low16[0] = k_low16[0] | np.int64(1)
    _write_synthetic_flat_table(d_low16, vocab=vocab, bos=bos, k=k, order_data={1: (k_low16, good_toks, good_scs)})
    with pytest.raises(ValueError, match="low 16"):
        pack_count_table(d_low16, tmp_path / "out_low16")

    d_good_flat = tmp_path / "good_flat"
    d_good_cmp = tmp_path / "good_cmp"
    _write_synthetic_flat_table(d_good_flat, vocab=vocab, bos=bos, k=k, order_data={1: (good_keys, good_toks, good_scs)})
    pack_count_table(d_good_flat, d_good_cmp)

    with pytest.raises(ValueError, match="already exists"):
        pack_count_table(d_good_flat, d_good_cmp)
    with pytest.raises(ValueError, match="flat-v1"):
        pack_count_table(d_good_cmp, tmp_path / "repack_cmp")


def test_compact_v2_loader_rejects_corrupt_tables(tmp_path):
    import json
    import struct
    from count_table import COMPACT_BLOCK_BASE_BYTES, COMPACT_BLOCK_BYTES, history_keys, pack_count_table

    vocab, bos, k, good_keys, good_toks, good_scs = _minimal_order1_flat_arrays()
    d_good_flat = tmp_path / "good_flat"
    d_good_cmp = tmp_path / "good_cmp"
    _write_synthetic_flat_table(d_good_flat, vocab=vocab, bos=bos, k=k, order_data={1: (good_keys, good_toks, good_scs)})
    pack_count_table(d_good_flat, d_good_cmp)

    def clone_cmp(name):
        dst = tmp_path / name
        dst.mkdir()
        for p in d_good_cmp.iterdir():
            (dst / p.name).write_bytes(p.read_bytes())
        return dst

    c_nm = clone_cmp("corrupt_bkt_nonmono")
    bkt = np.load(c_nm / "buckets1.npy").copy()
    bkt[1] = 2
    bkt[2] = 1
    np.save(c_nm / "buckets1.npy", bkt)
    with pytest.raises(ValueError, match="monotone"):
        CountTable(c_nm)

    c_start = clone_cmp("corrupt_bkt_start")
    bkt = np.load(c_start / "buckets1.npy").copy()
    bkt[0] = 1
    np.save(c_start / "buckets1.npy", bkt)
    with pytest.raises(ValueError, match="endpoints"):
        CountTable(c_start)

    c_end = clone_cmp("corrupt_bkt_end")
    bkt = np.load(c_end / "buckets1.npy").copy()
    bkt[-1] = bkt[-1] + 1
    np.save(c_end / "buckets1.npy", bkt)
    with pytest.raises(ValueError, match="endpoints"):
        CountTable(c_end)

    c_bb = clone_cmp("corrupt_bbits")
    m_bb = json.loads((c_bb / "manifest.json").read_text())
    m_bb["bucket_bits"]["1"] = 15
    (c_bb / "manifest.json").write_text(json.dumps(m_bb))
    with pytest.raises(ValueError, match="bucket_bits"):
        CountTable(c_bb)
    m_bb["bucket_bits"]["1"] = 16
    m_bb["bucket_bits"]["2"] = 16
    (c_bb / "manifest.json").write_text(json.dumps(m_bb))
    with pytest.raises(ValueError, match="bucket_bits"):
        CountTable(c_bb)
    m_bb["bucket_bits"]["2"] = 0
    m_bb["k"] = 64
    (c_bb / "manifest.json").write_text(json.dumps(m_bb))
    with pytest.raises(ValueError, match="63"):
        CountTable(c_bb)
    m_bb["k"] = k
    m_bb["format"] = "compact-v99"
    (c_bb / "manifest.json").write_text(json.dumps(m_bb))
    with pytest.raises(ValueError, match="unsupported"):
        CountTable(c_bb)

    c_blk_shape = clone_cmp("corrupt_blk_shape")
    np.save(c_blk_shape / "blocks1.npy", np.zeros((2, COMPACT_BLOCK_BYTES), dtype=np.uint8))
    with pytest.raises(ValueError, match="shape"):
        CountTable(c_blk_shape)

    c_blk_off = clone_cmp("corrupt_blk_off")
    blk = np.load(c_blk_off / "blocks1.npy").copy()
    blk[0, COMPACT_BLOCK_BASE_BYTES] = blk[0, COMPACT_BLOCK_BASE_BYTES] + 1
    np.save(c_blk_off / "blocks1.npy", blk)
    with pytest.raises(ValueError, match="final offset"):
        CountTable(c_blk_off)

    c_hot = clone_cmp("corrupt_hot")
    hot = np.load(c_hot / "hot_tokens.npy").copy()
    hot[0] = vocab
    np.save(c_hot / "hot_tokens.npy", hot)
    with pytest.raises(ValueError, match="vocab"):
        CountTable(c_hot)

    c_trunc = clone_cmp("corrupt_trunc_entries")
    ent = np.load(c_trunc / "entries1.npy")
    np.save(c_trunc / "entries1.npy", ent[:-1])
    with pytest.raises(ValueError, match="entry_bytes"):
        CountTable(c_trunc)

    m = json.loads((c_trunc / "manifest.json").read_text())
    m["entry_bytes"]["1"] = len(ent) - 1
    (c_trunc / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(ValueError, match="final offset"):
        CountTable(c_trunc)

    n_rows_3blk = 113
    hist3 = np.arange(1, n_rows_3blk + 1, dtype=np.int64)
    keys3 = np.sort(history_keys((hist3 + 1)[:, None], 1).reshape(-1))
    toks3 = np.zeros((n_rows_3blk, k), dtype=np.uint16)
    scs3 = np.full((n_rows_3blk, k), 255, dtype=np.uint8)
    toks3[:, 0] = 7
    scs3[:, 0] = 16
    toks3[:, 1] = 11
    scs3[:, 1] = 32
    d_3flat = tmp_path / "flat_3blk"
    d_3cmp = tmp_path / "cmp_3blk"
    _write_synthetic_flat_table(d_3flat, vocab=vocab, bos=bos, k=k, order_data={1: (keys3, toks3, scs3)})
    pack_count_table(d_3flat, d_3cmp)
    blk3 = np.load(d_3cmp / "blocks1.npy").copy()
    mid_base = int(struct.unpack_from("<Q", blk3[1].tobytes(), 0)[0])
    blk3[1, :COMPACT_BLOCK_BASE_BYTES] = np.frombuffer(struct.pack("<Q", mid_base + 1), dtype=np.uint8)
    np.save(d_3cmp / "blocks1.npy", blk3)
    with pytest.raises(ValueError, match="block offsets"):
        CountTable(d_3cmp)


def test_compact_v2_bucket_bits_and_wide_bucket_parity(tmp_path, monkeypatch):
    import count_table
    from count_table import COMPACT_FORMAT, EMPTY, _compact_bucket_bits, history_keys, pack_count_table

    expected = {
        0: 0,
        1: 16,
        15: 16,
        16: 16,
        (1 << 20) - 1: 16,
        1 << 20: 16,
        (1 << 21) - 1: 16,
        1 << 21: 17,
        (1 << 22) - 1: 17,
        1 << 22: 18,
        (1 << 26) - 1: 21,
        1 << 26: 22,
        1 << 27: 22,
        (1 << 32) - 1: 22,
    }
    for n_rows, exp_bits in expected.items():
        assert _compact_bucket_bits(n_rows) == exp_bits, f"rows={n_rows}"
    for bad in (-1, 1 << 32):
        with pytest.raises(ValueError):
            _compact_bucket_bits(bad)

    vocab, bos, k = 16384, 16380, 8
    stream = _synthetic_stream(vocab, bos, seed=31)
    for bbits in (17, 22):
        monkeypatch.setattr(count_table, "_compact_bucket_bits", lambda rows, b=bbits: b if rows else 0)
        flat_dir = tmp_path / f"flat_b{bbits}"
        packed_dir = tmp_path / f"packed_b{bbits}"
        direct_dir = tmp_path / f"direct_b{bbits}"
        build_from_tokens(stream, flat_dir, vocab=vocab, bos=bos, floor=4, parts=2, workers=1)
        m_packed = pack_count_table(flat_dir, packed_dir)
        m_direct = build_from_tokens(
            stream, direct_dir, vocab=vocab, bos=bos, floor=4, parts=2, workers=1, format=COMPACT_FORMAT,
        )
        assert m_packed["bucket_bits"][1] == bbits
        assert m_direct["bucket_bits"][1] == bbits

        t_flat = CountTable(flat_dir)
        idx = torch.tensor(stream[:128].astype(np.int64)).view(2, 64)
        for d in (packed_dir, direct_dir):
            t_cmp = CountTable(d)
            for raw in (False, True):
                for last in (False, True):
                    et, ew = t_flat.candidates(idx, raw=raw, last=last)
                    for use_native in (True, False):
                        gt, gw = t_cmp.candidates(idx, use_native=use_native, raw=raw, last=last)
                        assert torch.equal(gt, et) and torch.equal(gw, ew)

        shift = np.uint64(48 - bbits)
        a_grid = np.repeat(np.arange(1, 501, dtype=np.int64), 500)
        b_grid = np.tile(np.arange(1, 501, dtype=np.int64), 500)
        pair_keys = history_keys(np.stack([a_grid + 1, b_grid + 1], axis=1), 2).reshape(-1)
        k48 = (pair_keys.view(np.uint64) ^ np.uint64(1 << 63)) >> np.uint64(16)
        bkts = (k48 >> shift).astype(np.intp)
        bkt_counts = np.bincount(bkts)
        hot_bkt = int(np.argmax(bkt_counts))
        assert int(bkt_counts[hot_bkt]) >= 3
        chosen = np.flatnonzero(bkts == hot_bkt)[:3]
        shared_hits = sorted(
            [(int(pair_keys[i]), int(a_grid[i]), int(b_grid[i])) for i in chosen[:2]],
            key=lambda item: item[0],
        )
        miss_i = int(chosen[2])
        shared_miss = (int(pair_keys[miss_i]), int(a_grid[miss_i]), int(b_grid[miss_i]))

        syn_keys = np.array([item[0] for item in shared_hits], dtype=np.int64)
        syn_toks = np.zeros((len(shared_hits), k), dtype=np.uint16)
        syn_scs = np.full((len(shared_hits), k), EMPTY, dtype=np.uint8)
        for i in range(len(shared_hits)):
            syn_toks[i, 0] = 10 + i
            syn_scs[i, 0] = 8 + i * 4
        syn_flat = tmp_path / f"syn_flat_b{bbits}"
        syn_cmp = tmp_path / f"syn_cmp_b{bbits}"
        _write_synthetic_flat_table(syn_flat, vocab=vocab, bos=bos, k=k, order_data={2: (syn_keys, syn_toks, syn_scs)})
        pack_count_table(syn_flat, syn_cmp)
        q_rows = [[a, b_tok] for _, a, b_tok in shared_hits] + [[shared_miss[1], shared_miss[2]]]
        q_idx = torch.tensor(q_rows, dtype=torch.int64)
        et, ew = CountTable(syn_flat).candidates(q_idx, raw=True, last=True)
        t_syn = CountTable(syn_cmp)
        for use_native in (True, False):
            gt, gw = t_syn.candidates(q_idx, use_native=use_native, raw=True, last=True)
            assert torch.equal(gt, et) and torch.equal(gw, ew)


def test_compact_v2_metadata_cannot_clobber_structural_fields(tmp_path):
    from count_table import COMPACT_FORMAT, FLAT_FORMAT

    vocab, bos = 256, 0
    stream = _synthetic_stream(vocab, bos, seed=37)
    cmp_dir = tmp_path / "meta_cmp"
    m_cmp = build_from_tokens(
        stream, cmp_dir, vocab=vocab, bos=bos, floor=4, parts=2, workers=1,
        format=COMPACT_FORMAT,
        metadata={"format": FLAT_FORMAT, "bucket_bits": {}, "entry_bytes": {}, "rows": {}, "note": "kept"},
    )
    assert m_cmp["format"] == COMPACT_FORMAT
    assert m_cmp["note"] == "kept"
    t_cmp = CountTable(cmp_dir)
    assert t_cmp.format == COMPACT_FORMAT

    flat_dir = tmp_path / "meta_flat"
    m_flat = build_from_tokens(
        stream, flat_dir, vocab=vocab, bos=bos, floor=4, parts=2, workers=1,
        format=FLAT_FORMAT,
        metadata={"format": COMPACT_FORMAT, "bucket_bits": {1: 16}, "note": "kept_flat"},
    )
    assert m_flat["note"] == "kept_flat"
    t_flat = CountTable(flat_dir)
    assert t_flat.format == FLAT_FORMAT


def test_compact_v2_ffi_validates_buffers():
    import native
    from count_table import COMPACT_BLOCK_BYTES, EMPTY, score_levels

    toks = np.array([[1, 2, 0, 0]], dtype=np.uint16)
    scs = np.array([[8, 16, EMPTY, EMPTY]], dtype=np.uint8)
    hot_rank = np.full(64, -1, dtype=np.int8)
    hot_rank[1] = 0

    ro_lens = np.zeros(1, dtype=np.uint8)
    ro_lens.setflags(write=False)
    ro_out = np.zeros(32, dtype=np.uint8)
    ro_out.setflags(write=False)
    with pytest.raises(ValueError, match="writeable"):
        native.count_encode_chunk(toks, scs, 64, hot_rank, row_lens=ro_lens)
    with pytest.raises(ValueError, match="writeable"):
        native.count_encode_chunk(toks, scs, 64, hot_rank, out_buf=ro_out)

    raw_bytes = bytearray(1 + toks.nbytes)
    raw_bytes[1:] = toks.tobytes()
    unaligned_toks = np.frombuffer(raw_bytes, dtype=np.uint16, offset=1).reshape(toks.shape)
    assert unaligned_toks.ctypes.data % 2 == 1
    rl_a, enc_a = native.count_encode_chunk(toks, scs, 64, hot_rank)
    rl_u, enc_u = native.count_encode_chunk(unaligned_toks, scs, 64, hot_rank)
    assert np.array_equal(rl_a, rl_u) and np.array_equal(enc_a, enc_u)

    idx = torch.tensor([[1, 2]], dtype=torch.int64)
    keys = np.zeros(1, dtype=np.uint32)
    valid_bkt = np.zeros((1 << 16) + 1, dtype=np.uint32)
    valid_blk = np.zeros((1, COMPACT_BLOCK_BYTES), dtype=np.uint8)
    ent = np.zeros(0, dtype=np.uint8)
    hot = np.arange(63, dtype=np.uint16)
    tok0 = np.zeros(4, dtype=np.uint16)
    sc0 = np.full(4, EMPTY, dtype=np.uint8)
    levels = np.ascontiguousarray(score_levels())

    with pytest.raises(ValueError, match="shape"):
        native.count_lookup_compact(
            idx, 0, 4, [np.empty(0, dtype=np.uint32)], [16], [keys], [valid_blk], [ent], hot, tok0, sc0, levels,
        )
    with pytest.raises(ValueError, match="shape"):
        native.count_lookup_compact(
            idx, 0, 4, [valid_bkt], [16], [keys], [np.empty((0, COMPACT_BLOCK_BYTES), dtype=np.uint8)], [ent],
            hot, tok0, sc0, levels,
        )
    with pytest.raises(ValueError, match="equal length"):
        native.count_lookup_compact(
            idx, 0, 4, [valid_bkt], [16], [keys, keys], [valid_blk], [ent], hot, tok0, sc0, levels,
        )
    key_raw = bytearray(1 + 4)
    unaligned_keys = np.frombuffer(key_raw, dtype=np.uint32, offset=1)
    assert unaligned_keys.ctypes.data % 4 == 1
    with pytest.raises(ValueError, match="aligned"):
        native.count_lookup_compact(
            idx, 0, 4, [valid_bkt], [16], [unaligned_keys], [valid_blk], [ent], hot, tok0, sc0, levels,
        )


def test_compact_v2_c_lookup_bounds_safety_on_corrupt_buffers():
    import struct
    import native
    from count_table import COMPACT_BLOCK_BASE_BYTES, COMPACT_BLOCK_BYTES, EMPTY, history_keys, score_levels

    bos, k = 0, 8
    hist_ids = np.array([1, 2, 3, 4, 5], dtype=np.int64)
    keys_i64 = history_keys((hist_ids + 1)[:, None], 1).reshape(-1)
    ord_c = np.argsort(keys_i64, kind="stable")
    keys_i64 = keys_i64[ord_c]
    hist_ids = hist_ids[ord_c]

    bbits = 16
    k48 = (keys_i64.view(np.uint64) ^ np.uint64(1 << 63)) >> np.uint64(16)
    bkt_idx = (k48 >> np.uint64(48 - bbits)).astype(np.intp)
    keys_u32 = (k48 & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    buckets_u32 = np.zeros((1 << bbits) + 1, dtype=np.uint32)
    for b_i in bkt_idx:
        buckets_u32[b_i + 1] += 1
    np.cumsum(buckets_u32, dtype=np.uint32, out=buckets_u32)

    hot_u16 = np.arange(63, dtype=np.uint16)
    tok0 = np.zeros(k, dtype=np.uint16)
    sc0 = np.full(k, EMPTY, dtype=np.uint8)
    levels = np.ascontiguousarray(score_levels())
    idx_q = torch.tensor(hist_ids, dtype=torch.int64).unsqueeze(0)

    def run_raw_c(blocks_u8, entries_u8):
        return native.count_lookup_compact_raw(
            idx_q, bos, k,
            [buckets_u32], [bbits], [keys_u32], [blocks_u8], [entries_u8],
            hot_u16, tok0, sc0, levels, last=False,
        )

    blk_a = np.zeros((1, COMPACT_BLOCK_BYTES), dtype=np.uint8)
    blk_a[0, :COMPACT_BLOCK_BASE_BYTES] = np.frombuffer(struct.pack("<Q", 1000), dtype=np.uint8)
    blk_a[0, COMPACT_BLOCK_BASE_BYTES : COMPACT_BLOCK_BASE_BYTES + 5] = 2
    rt_a, rp_a = run_raw_c(blk_a, np.zeros(4, dtype=np.uint8))
    assert (rt_a[:, :, 1, :] == 0).all() and (rp_a[:, :, 1, :] == 0).all()

    blk_b = np.zeros((1, COMPACT_BLOCK_BYTES), dtype=np.uint8)
    blk_b[0, :COMPACT_BLOCK_BASE_BYTES] = np.frombuffer(struct.pack("<Q", (1 << 64) - 2), dtype=np.uint8)
    blk_b[0, COMPACT_BLOCK_BASE_BYTES : COMPACT_BLOCK_BASE_BYTES + 5] = 4
    rt_b, rp_b = run_raw_c(blk_b, np.zeros(16, dtype=np.uint8))
    assert (rt_b[:, :, 1, :] == 0).all() and (rp_b[:, :, 1, :] == 0).all()

    stream_rows = [
        bytes([0x80]),
        bytes([0x7F, 0x01]),
        bytes([0x45]),
        bytes([0x01, 0x80]),
        bytes(range(1, k + 4)),
    ]
    ent_c = np.frombuffer(b"".join(stream_rows), dtype=np.uint8).copy()
    blk_c = np.zeros((1, COMPACT_BLOCK_BYTES), dtype=np.uint8)
    for i, sr in enumerate(stream_rows):
        blk_c[0, COMPACT_BLOCK_BASE_BYTES + i] = len(sr)
    rt_c, rp_c = run_raw_c(blk_c, ent_c)
    assert (rt_c[0, 0, 1, :] == 0).all() and (rp_c[0, 0, 1, :] == 0).all()
    assert (rt_c[0, 1, 1, :] == 0).all() and (rp_c[0, 1, 1, :] == 0).all()
    assert (rt_c[0, 2, 1, :] == 0).all() and (rp_c[0, 2, 1, :] == 0).all()
    assert int(rt_c[0, 3, 1, 0]) == 1 and float(rp_c[0, 3, 1, 0]) == 1.0
    assert (rt_c[0, 3, 1, 1:] == 0).all() and (rp_c[0, 3, 1, 1:] == 0).all()
    assert rt_c[0, 4, 1, :].tolist() == list(range(1, k + 1))
    assert (rp_c[0, 4, 1, :] == 1.0).all()



