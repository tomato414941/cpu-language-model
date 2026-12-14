import math
import types

import pytest
import torch

import score
from gpt import GPT, GPTConfig
from learn import save_scored
from parts import Gate, Mixture, OnlineMixture
from corpus_index import CorpusIndex
from in_context_cache import GateTable, InContextCachePredictor
from write import Reader, write, write_steps


def small_model():
    torch.manual_seed(0)
    model = GPT(GPTConfig(sequence_len=64, vocab_size=64, n_layer=2, n_embd=32, short_window=8, train_length=16,
                          head_group=16))
    model.init_weights()
    with torch.no_grad():  # a model as after training, whose predictions differ from token to token
        for block in model.transformer.h:
            block.attn.c_proj.weight.normal_(0, 0.1)
            block.mlp.c_proj.weight.normal_(0, 0.1)
    return model.eval()


def fixed(log_probs, seen=None):
    """A predictor that gives every position the same log-probabilities, and keeps how many tokens it was given."""

    def predictor(x):
        if seen is not None:
            seen.append(x.shape[1])
        return log_probs.expand(*x.shape, -1)

    return predictor


def test_writing_at_temperature_zero_continues_with_the_likeliest_token_each_time():
    model = small_model()
    prompt = [0, 5, 9]
    written = list(write(model, prompt, 6, temperature=0))
    read = list(prompt)
    for token in written:
        with torch.no_grad():
            assert token == int(model(torch.tensor([read]))[0, -1].argmax())
        read.append(token)


def test_writing_draws_only_among_the_top_k_likeliest_tokens():
    probs = torch.full((64,), 0.5 / 62)
    probs[3], probs[7] = 0.3, 0.2
    written = list(write(fixed(probs.log()), [0], 200, top_k=2, generator=torch.Generator().manual_seed(0)))
    assert set(written) == {3, 7}


def test_writing_reads_at_most_the_context_before_each_token():
    seen = []
    list(write(fixed(torch.zeros(64).log_softmax(-1), seen), [0, 1], 6, context=4))
    assert seen == [2, 3, 4, 4, 4, 4]


def test_the_predictor_that_score_and_write_share_mixes_in_the_continuous_caches_asked_for(tmp_path, monkeypatch):
    model = small_model()
    gate = Gate(32, [])
    (tmp_path / "point").mkdir()
    save_scored(tmp_path / "point", model, [], gate, shared=False, kind="ours", hours=1.0, cooldown=0.0)
    monkeypatch.setattr(score.Tokenizer, "load", lambda path: types.SimpleNamespace(vocab=64, bos=0))
    x = torch.tensor([[0, 4, 9, 4, 9, 4, 2, 7]])
    _, plain, _, _, _ = score.predictor_of(tmp_path / "point")
    _, mixed, _, _, _ = score.predictor_of(tmp_path / "point", online=0.3, continuous_caches=[5.0])
    expected = OnlineMixture(Mixture(model, [], gate), 0.3, [5.0], 0.1)
    with torch.no_grad():
        assert torch.allclose(plain(x), model(x), atol=1e-6)
        assert torch.allclose(mixed(x), expected(x), atol=1e-6)
        assert not torch.allclose(mixed(x), model(x), atol=1e-3)


def test_writing_with_the_mixing_that_learns_learns_and_remembers_nothing_that_it_wrote():
    mixture = Mixture(small_model(), [], Gate(32, []))
    online = OnlineMixture(mixture, 0.3, sharpness=(20.0,), prior=0.45)  # a cache that would repeat what it saw
    # after a BOS alone nothing is known: the cache spreads its weight evenly, and the model's choice is kept
    assert list(write(online, [0], 30, temperature=0)) == list(write(mixture.model, [0], 30, temperature=0))


def test_scoring_a_text_counts_every_token_of_each_document_once_and_its_bytes_with_one_for_its_end(tmp_path):
    model = small_model()
    stories = ["a cat sat", "the dog ran far away"]
    path = tmp_path / "stories.txt"
    path.write_text("<|endoftext|>".join(stories) + "<|endoftext|>\n", encoding="utf-8")
    tokenizer = types.SimpleNamespace(bos=0, encode=lambda texts: [[b % 63 + 1 for b in t.encode()] for t in texts])
    expected_nats, expected_bytes = 0.0, 0
    for story in stories:
        ids = [0, *tokenizer.encode([story])[0], 0]
        with torch.no_grad():
            expected_nats += model(torch.tensor([ids[:-1]]), torch.tensor([ids[1:]]), reduction="sum").item()
        expected_bytes += len(story) + 1
    expected = expected_nats / (math.log(2) * expected_bytes)
    assert score.text_bits_per_byte(model, tokenizer, path) == pytest.approx(expected, rel=1e-5)
    # with a short context each document is read in windows, and every token is still scored once
    one_nat = lambda x, y, reduction: torch.ones(y.numel())
    tokens = sum(len(tokenizer.encode([story])[0]) + 1 for story in stories)
    assert score.text_bits_per_byte(one_nat, tokenizer, path, context=4) == pytest.approx(
        tokens / (math.log(2) * expected_bytes))


def hybrid_model(**changes):
    torch.manual_seed(0)
    model = GPT(GPTConfig(**{**dict(sequence_len=64, vocab_size=64, n_layer=4, n_embd=32, short_window=8,
                                    train_length=16, head_group=16, attention_dim=24, mixers="CACA", mlp="swiglu",
                                    mlp_hidden=16, conv_hidden=16, shared_decays=True, pair_buckets=(61, 67)),
                             **changes}))
    model.init_weights()
    with torch.no_grad():  # weights that make every layer and table matter, as after training
        for block in model.transformer.h:
            block.attn.c_proj.weight.normal_(0, 0.1)
            block.mlp.c_proj.weight.normal_(0, 0.1)
            if getattr(block.attn, "qkv_temporal", None) is not None:
                block.attn.qkv_temporal[1:].normal_(0, 0.3)
            if block.mlp.time_mix is not None:
                block.mlp.time_mix.uniform_(0.15, 0.35)
            if hasattr(block.attn, "average_weights"):
                block.attn.average_weights.normal_(0, 0.5)
                block.attn.temporal.normal_(0, 0.5)
        model.pairs.weight.normal_(0, 0.5)
    return model.eval()


def corpus(length=4000):
    """Tokens with phrases that repeat, so that a corpus index finds long matches."""
    torch.manual_seed(1)
    phrases = [torch.randint(1, 64, (int(n),)).tolist() for n in torch.randint(3, 12, (40,))]
    tokens = [0]
    while len(tokens) < length:
        tokens += phrases[int(torch.randint(0, 40, ()))] + ([0] if torch.rand(()) < 0.1 else [])
    return tokens


def test_writing_with_each_positions_computation_kept_draws_what_reading_the_row_again_draws():
    model = hybrid_model()
    index = CorpusIndex.of(corpus(), 64, 0)
    online = OnlineMixture(Mixture(model, [], Gate(32, [])), 0.3, corpus_indexes=[index], corpus_index_prior=0.1)
    prompt = corpus()[5:25]
    for predictor in (model, online):
        assert Reader.of(predictor) is not None
        assert list(write(predictor, prompt, 30, temperature=0)) == \
            list(write(predictor, prompt, 30, temperature=0, cached=False))


def test_a_reader_gives_what_the_mixing_gives_at_the_last_position_of_the_row_read_whole():
    online = OnlineMixture(Mixture(hybrid_model(), [], Gate(32, [])), 0.3,
                           corpus_indexes=[CorpusIndex.of(corpus(), 64, 0)], corpus_index_prior=0.1)
    row = corpus()[40:70]
    given = 20  # a prompt of 20 tokens, then 10 that it wrote, which it neither learns from nor remembers
    reader = Reader.of(online)
    for at, token in enumerate(row):
        log_probs = reader.next(token, row[at + 1] if at + 1 < given else -1)
        x = torch.tensor([row[:at + 1]])
        following = torch.full_like(x, -1)
        known = min(at, given - 1)
        following[0, :known] = x[0, 1:known + 1]
        with torch.no_grad():
            assert torch.allclose(log_probs, online(x, following=following)[0, -1], atol=1e-4), at


def test_a_predictor_that_cannot_read_a_token_at_a_time_reads_the_row_again():
    model = hybrid_model()
    assert Reader.of(fixed(torch.zeros(64))) is None
    assert Reader.of(OnlineMixture(Mixture(model, [], Gate(32, [])), 0.3, sharpness=(5.0,))) is None


def test_hybrid_pairs_with_temporal_layers_predicts_the_same_with_cached_generation():
    model = hybrid_model(mixers="MAMA", attention_local=True, mlp_shift=True, mlp_norm=True)
    row = corpus()[40:70]
    reader = Reader.of(model)
    assert reader is not None
    with torch.no_grad():
        whole = model(torch.tensor([row]))[0]
    cached = torch.stack([reader.next(token) for token in row])
    torch.testing.assert_close(cached, whole, atol=1e-5, rtol=0)


@pytest.mark.parametrize("changes", [dict(mlp_blocks=8, mlp_active=2),
                                     dict(mlp_blocks=8, mlp_active=2, mlp_shift=True, mlp_norm=True)],
                         ids=["plain", "shifted"])
def test_a_model_with_hashed_mlps_writes_what_reading_the_row_whole_predicts(changes):
    model = hybrid_model(**changes)
    prompt = corpus()[5:25]
    reader = Reader.of(model)
    assert reader is not None
    with torch.no_grad():
        whole = model(torch.tensor([prompt]))[0]
    torch.testing.assert_close(torch.stack([reader.next(token) for token in prompt]), whole, atol=1e-5, rtol=0)
    written = list(write(model, prompt, 20, temperature=0))
    read = list(prompt)
    for token in written:
        with torch.no_grad():
            assert token == int(model(torch.tensor([read]))[0, -1].argmax())
        read.append(token)


@pytest.mark.parametrize("changes", [dict(mixers="MAMA", exit_layer=2, deep_loops=2),
                                     dict(mixers="MAMA", exit_layer=2, deep_loops=2, mlp_shift=True,
                                          attention_local=True)],
                         ids=["exits-and-loops", "exits-and-loops-with-shifted-channels"])
def test_a_model_whose_tokens_leave_writes_alike_keeping_each_positions_computation_or_reading_the_row_again(changes):
    model = hybrid_model(**changes)
    assert Reader.of(model) is not None
    prompt = corpus()[5:25]
    written = list(write(model, prompt, 20, temperature=0))
    assert written == list(write(model, prompt, 20, temperature=0, cached=False))
    read = list(prompt)
    for token in written:
        with torch.no_grad():
            assert token == int(model(torch.tensor([read]))[0, -1].argmax())
        read.append(token)


def test_step_prefill_skip_logits_matches_full_step_and_recompute_with_in_context_cache():
    model = hybrid_model(mixers="MAMA", attention_local=True, mlp_shift=True, mlp_norm=True,
                         branch_tanh=True, head_slope=True)
    prompt = corpus()[5:25]

    cache_full, cache_skip = {}, {}
    for tok in prompt[:-1]:
        _, h_full = model.step(tok, cache_full, logits=True)
        lp_skip, h_skip = model.step(tok, cache_skip, logits=False)
        assert lp_skip is None
        torch.testing.assert_close(h_skip, h_full, atol=1e-6, rtol=0)
    lp_a, h_a = model.step(prompt[-1], cache_full, logits=True)
    lp_b, h_b = model.step(prompt[-1], cache_skip, logits=True)
    torch.testing.assert_close(lp_b, lp_a, atol=1e-6, rtol=0)
    torch.testing.assert_close(h_b, h_a, atol=1e-6, rtol=0)

    ic = InContextCachePredictor(model, bos=0, gate_table=GateTable(max_order=8, max_weight=0.5), max_context=64).eval()
    for predictor in (model, ic):
        cached = list(write_steps(predictor, prompt, 25, temperature=0.0, cached=True))
        recomp = list(write_steps(predictor, prompt, 25, temperature=0.0, cached=False))
        assert [t for t, _ in cached] == [t for t, _ in recomp]
        for (_, lpc), (_, lpr) in zip(cached, recomp):
            torch.testing.assert_close(lpc, lpr, atol=1e-4, rtol=0)

    for cfg_kwargs, seq_len, check_pos in [
        (dict(sequence_len=160, short_window=80, train_length=80), 140, (0, 63, 64, 80, 128, 139)),
        (dict(sequence_len=32, short_window=0, train_length=16), 12, (0, 1, 2, 5, 11)),
    ]:
        m = hybrid_model(mixers="MAMA", attention_local=True, mlp_shift=True, mlp_norm=True, **cfg_kwargs)
        seq = corpus()[10:10 + seq_len]
        with torch.no_grad():
            whole = m(torch.tensor([seq]))[0]
        cache = {}
        for pos, tok in enumerate(seq):
            lp, _ = m.step(tok, cache, logits=(pos in check_pos))
            if lp is not None:
                torch.testing.assert_close(lp, whole[pos], atol=1e-4, rtol=0)

    cache_mixed = {}
    with torch.autocast("cpu", dtype=torch.bfloat16):
        model.step(prompt[0], cache_mixed, logits=False)
    lp_mixed, _ = model.step(prompt[1], cache_mixed, logits=True)
    assert lp_mixed.dtype == torch.float32 and torch.isfinite(lp_mixed).all()


def test_step_target_logprob_matches_full_step_across_head_and_builtin_mixtures(tmp_path):
    import numpy as np
    from count_table import CountTable, build_from_tokens

    row = corpus()[5:25]
    ct_dir = tmp_path / "ct"
    build_from_tokens(
        np.array(corpus()[:400], dtype=np.uint16), ct_dir, vocab=64, bos=0, floor=2, parts=1, workers=1
    )
    ct = CountTable(ct_dir)

    configs = [
        ("plain-slope", dict(mixers="MAMA", head_slope=True)),
        ("output-places", dict(mixers="MAMA", output_spelling=True, head_slope=True)),
        ("count-output", dict(mixers="MAMA", count_table=True, count_output=True, head_slope=True)),
        ("builtin-ic", dict(mixers="MAMA", in_context_cache=True, in_context_order=8, in_context_bos=0)),
        ("count-and-ic", dict(mixers="MAMA", count_table=True, count_output=True,
                              in_context_cache=True, in_context_order=8, in_context_bos=0)),
    ]
    for name, changes in configs:
        m = hybrid_model(**changes)
        with torch.no_grad():
            m.lm_head.router.weight.normal_(0, 0.25)
            for tail in m.lm_head.tails:
                tail.weight.normal_(0, 0.25)
            if m.lm_head.places is not None:
                m.lm_head.places.copy_(torch.randperm(m.config.vocab_size))
            if m.count_out_gate is not None:
                m.count_out_gate.weight.normal_(0, 0.25)
            if m.in_context_gate is not None:
                m.in_context_gate.weight.normal_(0, 0.25)
        if m.count_embed is not None:
            m.count = ct

        cache_full, cache_tgt = {}, {}
        for pos in range(len(row) - 1):
            tok, nxt = row[pos], row[pos + 1]
            lp_full, h_full = m.step(tok, cache_full, logits=True)
            lp_tgt, h_tgt = m.step(tok, cache_tgt, logits=False, target=nxt)
            assert isinstance(lp_tgt, float), name
            assert math.isclose(lp_tgt, float(lp_full[nxt].item()), abs_tol=1e-5), (name, pos)
            torch.testing.assert_close(h_tgt, h_full, atol=1e-6, rtol=0)
        final_full, _ = m.step(row[-1], cache_full, logits=True)
        final_tgt, _ = m.step(row[-1], cache_tgt, logits=True)
        torch.testing.assert_close(final_tgt, final_full, atol=1e-6, rtol=0)

    # Autocast bf16 check and error validation
    m = hybrid_model(mixers="MAMA", head_slope=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        lp_f, _ = m.step(row[0], {}, logits=True)
        lp_t, _ = m.step(row[0], {}, logits=False, target=row[1])
    assert math.isclose(lp_t, float(lp_f[row[1]].item()), abs_tol=1e-4)

    with pytest.raises(ValueError):
        m.step(row[0], {}, logits=True, target=row[1])
    with pytest.raises(ValueError):
        m.step(row[0], {}, logits=False, target=-1)
    with pytest.raises(ValueError):
        m.step(row[0], {}, logits=False, target=m.config.vocab_size)
    with pytest.raises(ValueError):
        m.step(row[0], {}, logits=False, target=True)


def test_write_prefill_target_only_path_for_online_ic_and_stacked_alpha(tmp_path):
    import types
    import numpy as np
    from alpha_table import AlphaGateConfig, AlphaMemoryPredictor
    from alpha_table import build_from_tokens as build_alpha

    vocab = 64
    tok_pieces = [b""] + [f"v{i}".encode("ascii") if i % 2 else f" v{i}".encode("ascii") for i in range(1, vocab)]
    piece_map = {p: i for i, p in enumerate(tok_pieces) if p}
    fake_tok = types.SimpleNamespace(
        vocab=vocab,
        bos=0,
        encoding=types.SimpleNamespace(
            _special_tokens={"<bos>": 0},
            decode_single_token_bytes=lambda tid: tok_pieces[tid],
            encode_ordinary=lambda s: [piece_map[s.encode("ascii")]] if s.encode("ascii") in piece_map else [],
        ),
    )
    alpha_dir = tmp_path / "alpha"
    alpha_tbl = build_alpha(alpha_dir, np.array(corpus()[:800], dtype=np.int64), fake_tok, budget_mib=1.0, min_count=2)

    # Prompt with repeated suffixes AND a mid-prompt BOS so both adaptation and BOS reset are exercised.
    prompt = [0, 5, 6, 7, 5, 6, 7, 8, 5, 6, 0, 11, 12, 13, 11, 12, 13, 11, 12]
    given = len(prompt)

    base = hybrid_model(mixers="MAMA", head_slope=True)
    ic_online = InContextCachePredictor(
        base, bos=0, gate_table=GateTable(max_order=8, max_weight=0.45, rate=2.0, init_bias=-1.0), max_context=64
    ).eval()
    ic_alpha_online = AlphaMemoryPredictor(
        ic_online, alpha_tbl, fake_tok, gate=AlphaGateConfig(prior=0.12, rate=2.0)
    ).eval()
    ic_alpha_static = AlphaMemoryPredictor(
        ic_online, alpha_tbl, fake_tok, gate=AlphaGateConfig(prior=0.12, rate=0.0)
    ).eval()
    online_corpus = OnlineMixture(
        Mixture(base, [], Gate(32, [])), 0.3,
        corpus_indexes=[CorpusIndex.of(corpus(), vocab, 0)], corpus_index_prior=0.1,
    )
    ic_with_corpus = InContextCachePredictor(
        online_corpus, bos=0, gate_table=GateTable(max_order=8, max_weight=0.45, rate=2.0, init_bias=-1.0), max_context=64
    ).eval()

    for name, predictor, expect_target_only_prefill in [
        ("online-ic", ic_online, True),
        ("online-ic+online-alpha", ic_alpha_online, True),
        ("online-ic+static-alpha", ic_alpha_static, True),
        ("online-ic+corpus", ic_with_corpus, False),
    ]:
        calls = []
        orig_step = base.step

        def spy_step(token, cache, logits=True, target=None):
            calls.append((logits, target))
            return orig_step(token, cache, logits=logits, target=target)

        base.step = spy_step
        try:
            cached = list(write_steps(predictor, prompt, 12, context=64, temperature=0.0, cached=True))
        finally:
            base.step = orig_step
        recomp = list(write_steps(predictor, prompt, 12, context=64, temperature=0.0, cached=False))

        assert [t for t, _ in cached] == [t for t, _ in recomp], name
        for step_idx, ((_, lpc), (_, lpr)) in enumerate(zip(cached, recomp)):
            torch.testing.assert_close(lpc, lpr, atol=1e-4, rtol=0, msg=f"{name} step {step_idx}")

        if expect_target_only_prefill:
            prefill_calls = calls[: given - 1]
            assert len(prefill_calls) == given - 1, name
            assert all(logits is False and target is not None for logits, target in prefill_calls), (name, prefill_calls)
            assert calls[given - 1] == (True, None), (name, calls[given - 1])


