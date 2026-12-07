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


