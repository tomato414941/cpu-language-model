import os
import pickle
from statistics import median
from time import perf_counter, thread_time
from types import SimpleNamespace

import numpy as np
import pytest
import tiktoken
import torch

from count_table import CountTable, build_from_tokens
from gpt import GPT, GPTConfig
from learn import RECIPES, build, save_scored
from parts import Gate
from score import predictor_of
from syntax_features import SyntaxVocabulary
from tokenizer import SPECIAL, SPLIT_PATTERN, Tokenizer
from write import Reader, write


@pytest.fixture
def tokenizer():
    pieces = [bytes([byte]) for byte in range(256)]
    pieces += [b"//", b"/*", b"*/", b"\r\n", b"```"] + [b"v" + bytes([byte]) for byte in range(247)]
    return Tokenizer(tiktoken.Encoding(
        name="syntax-test", pat_str=SPLIT_PATTERN,
        mergeable_ranks={piece: token for token, piece in enumerate(pieces)},
        special_tokens={name: len(pieces) + offset for offset, name in enumerate(SPECIAL)},
    ))


def byte_ids(tokenizer, data):
    return [tokenizer.encoding.encode_single_token(bytes([byte])) for byte in data]


def test_brackets_quotes_comments_and_indentation_change_the_syntax_state(tokenizer):
    syntax = SyntaxVocabulary(tokenizer)

    def last(data):
        return tuple(syntax.rows(torch.tensor([byte_ids(tokenizer, data)]))[0, -1].tolist())

    assert len({last(b"x ("), last(b"x ["), last(b"x {"), last(b"x")}) == 4
    assert last(b"x ([[{}]])") == last(b"x")
    assert last(b'x "(])"') == last(b"x")
    assert last(b"x '(])'") == last(b"x")
    assert last(b"x `(])`") == last(b"x")
    assert last(b'x "escaped\\"(') == last(b'x "plain')
    assert last(b'x """{\n}"') == last(b'x """plain\nx"')
    assert last(b'x """{\n}"""') == last(b"x")
    assert last(b"x /* ( */") == last(b"x")
    assert last(b"x // [") == last(b"x // z")
    assert last(b"x # {\r\n") == last(b"\n")
    assert last(b"x # {") != last(b"x")
    assert last(b"# {") == last(b"# z")
    assert last(b"x;#{") == last(b"x;#z")
    assert last(b"\n\t") == last(b"\n        ")
    assert len({last(b"x\n"), last(b"\n  "), last(b"\n  x")}) == 3


def test_syntax_fields_have_disjoint_embedding_rows(tokenizer):
    syntax = SyntaxVocabulary(tokenizer)
    samples = [
        b"(((((((([[[[[[[[{{{{{{{{",
        b" " * 33 + b"x",
        b"/ // line\n/* block */",
        b"x '''triple''' " + b'"""triple"""',
        b'x "escaped\\"quote" ' + b"'single' `inline`",
    ]
    rows = torch.cat([syntax.rows(torch.tensor([byte_ids(tokenizer, data)]))[0] for data in samples])
    fields = [set(ids.tolist()) for ids in rows.unbind(dim=-1)]
    assert [len(ids) for ids in fields] == [8, 8, 8, 32, 2, 9, 4]
    assert set.union(*fields) == set(range(71))


@pytest.mark.parametrize("line", [b"range(n // 2)\n", b"{ color: #fff; }\n"], ids=["python-division", "css-color"])
def test_unindented_code_recovers_bracket_depth_after_an_ambiguous_comment(tokenizer, line):
    syntax = SyntaxVocabulary(tokenizer)
    suffix = byte_ids(tokenizer, b"next({[")
    prior = byte_ids(tokenizer, line * 3)
    combined = syntax.rows(torch.tensor([prior + suffix]))
    assert torch.equal(combined[:, len(prior):], syntax.rows(torch.tensor([suffix])))


@pytest.mark.parametrize("line, reference", [
    (b"(don't)", b"(word)"),
    (b"(1'000)", b"(1000)"),
    (b"${#arr[@]}", b"${arr[@]}"),
    (b"  print(f'{x}')", b"  print('{x}')"),
    (b"  (rb'[')", b"  ('[')"),
    (b"  (r'''[)''')", b"  ('''[)''')"),
], ids=["prose-apostrophe", "cpp-digit-sep", "bash-array-length", "python-fstring", "python-rbstring",
        "python-raw-triple"])
def test_apostrophe_and_hash_inside_words_preserve_bracket_closers(tokenizer, line, reference):
    syntax = SyntaxVocabulary(tokenizer)
    rows = [syntax.rows(torch.tensor([byte_ids(tokenizer, data)]))[:, -1] for data in (line, reference)]
    assert torch.equal(*rows)


def test_brackets_carry_across_indented_lines_and_unindented_closers(tokenizer):
    syntax = SyntaxVocabulary(tokenizer)

    def last(data):
        return syntax.rows(torch.tensor([byte_ids(tokenizer, data)]))[:, -1]

    assert not torch.equal(last(b"(\n  x"), last(b"\n  x"))
    assert torch.equal(last(b"([\n]"), last(b"("))


def test_markdown_fences_leave_the_code_inside_and_after_them_lexically_active(tokenizer):
    syntax = SyntaxVocabulary(tokenizer)

    def last(data):
        return syntax.rows(torch.tensor([byte_ids(tokenizer, data)]))[:, -1]

    ticks = b"```"
    assert torch.equal(last(ticks), last(b"x"))
    merged = torch.tensor([[tokenizer.encoding.encode_single_token(ticks), ord("[")]])
    assert torch.equal(syntax.rows(merged), syntax.rows(torch.tensor([byte_ids(tokenizer, ticks + b"[")]))[:, 2:])

    fence = ticks + b"python\n"
    for code in (b"[", b'["[', b"{ /* [", b"( # ]"):
        assert torch.equal(last(fence + code), last(code))
    assert torch.equal(last(fence + b"[x]\n```\n{"), last(b"{"))


def test_syntax_uses_only_the_bytes_already_read_and_resets_at_bos_and_row_starts(tokenizer):
    syntax = SyntaxVocabulary(tokenizer)
    data = '  x = ["é\\\"(", /* [ */ {"λ": x}]\r\n\t// )\r\n'.encode()
    data += b"```python\n[1, 2]\n```\n"
    prefix = [tokenizer.bos, *byte_ids(tokenizer, data)]
    a = torch.tensor([prefix + byte_ids(tokenizer, b' "(')])
    b = torch.tensor([prefix + byte_ids(tokenizer, b"{}\n")])
    expected = syntax.rows(a)
    assert torch.equal(expected[:, :len(prefix)], syntax.rows(b)[:, :len(prefix)])
    for length in range(1, a.size(1) + 1):
        assert torch.equal(expected[:, :length], syntax.rows(a[:, :length]))
    state = None
    for position in range(a.size(1)):
        row, state = syntax.step(a[:, position:position + 1], state)
        assert torch.equal(row, expected[:, position:position + 1])
    _, state = syntax.step(torch.tensor([[tokenizer.bos]]), state)
    special = tokenizer.encoding.encode_single_token(SPECIAL[1])
    _, state = syntax.step(torch.tensor([[special]]), state)
    row, _ = syntax.step(torch.tensor([[ord("(")]]), state)
    assert torch.equal(row, syntax.rows(torch.tensor([[ord("(")]])))
    independent = torch.cat([a, b], dim=0)
    assert torch.equal(syntax.rows(independent)[1:], syntax.rows(b))

    split = torch.tensor([byte_ids(tokenizer, b"/* [ */\r\n// (")])
    merged = torch.tensor([[tokenizer.encoding.encode_single_token(piece)
                           for piece in (b"/*", b" ", b"[", b" ", b"*/", b"\r\n", b"//", b" ", b"(")]])
    assert torch.equal(syntax.rows(merged), syntax.rows(split)[:, [1, 2, 3, 4, 6, 8, 10, 11, 12]])


def recipe_model(monkeypatch, tokenizer, *, code_syntax, count_path=None):
    recipe = RECIPES["hybrid-pairs"]
    architecture = recipe["architecture"]

    def smaller(width):
        return dict(architecture(width), pair_buckets=(101, 103, 107, 109), short_window=8, head_group=64)

    with monkeypatch.context() as patch:
        patch.setitem(RECIPES, "hybrid-pairs", dict(recipe, architecture=smaller))
        args = SimpleNamespace(width=32, layers=4, window_pattern=None, code_syntax=code_syntax,
                               count_table=count_path, ngram_orders=[], match_table=0, state_heads=0,
                               state_keys=256, state_dims=16)
        torch.manual_seed(17)
        model = build("hybrid-pairs", tokenizer.vocab, args, tokenizer.bos)
    model.init_weights()
    model.configure(tokenizer)
    return model


def learning_step(model, optimizer, x, y):
    loss = model(x, y)
    loss.backward()
    optimizer.step()
    model.zero_grad(set_to_none=True)
    return loss


@pytest.mark.parametrize("count", [False, True], ids=["hybrid-pairs", "hybrid-pairs-and-count"])
def test_syntax_learns_causally_and_writes_from_a_saved_point(tmp_path, monkeypatch, tokenizer, count):
    text = 'def f(é):\n\treturn {"λ": ["\\\"(", é]} # ]\n'
    row = tokenizer.encode([text], bos=True)[0]
    assert tokenizer.decode(row[1:]) == text
    assert b"".join(tokenizer.encoding.decode_single_token_bytes(token) for token in row[1:]) == text.encode()
    row = row + row[:12]
    x, y = torch.tensor([row[:-1]]), torch.tensor([row[1:]])
    count_path = None
    if count:
        count_path = tmp_path / "counts"
        build_from_tokens(np.array(row * 8, dtype=np.uint16), count_path, vocab=tokenizer.vocab,
                          bos=tokenizer.bos, floor=2, parts=2, workers=1)
    base = recipe_model(monkeypatch, tokenizer, code_syntax=False, count_path=count_path)
    model = recipe_model(monkeypatch, tokenizer, code_syntax=True, count_path=count_path)
    if count:
        base.count = model.count = CountTable(count_path)
    rates = dict(RECIPES["hybrid-pairs"]["learning"])
    base_opt, model_opt = base.setup_optimizer(**rates), model.setup_optimizer(**rates)
    with torch.no_grad():
        torch.testing.assert_close(base(x), model(x), rtol=0, atol=0)
    for _ in range(3):
        learning_step(base, base_opt, x, y)
        assert torch.isfinite(learning_step(model, model_opt, x, y))
    base.eval()
    model.eval()

    with torch.no_grad():
        logp = model(x)
        assert not torch.allclose(logp, base(x))
        assert logp.device.type == "cpu"
        torch.testing.assert_close(logp.logsumexp(-1), torch.zeros_like(x, dtype=logp.dtype), atol=1e-6, rtol=0)
        torch.testing.assert_close(model(x, y, reduction="none"), -logp.gather(-1, y[..., None]).flatten())
        changed = x.clone()
        changed[:, 13:] = torch.flip(changed[:, 13:], dims=[1])
        torch.testing.assert_close(model(changed)[:, :13], logp[:, :13], rtol=0, atol=0)

    data = tmp_path / "tokenizer"
    data.mkdir()
    (data / "tokenizer.pkl").write_bytes(pickle.dumps(tokenizer.encoding))
    point = tmp_path / "point"
    point.mkdir()
    save_scored(point, model, [], Gate(32, []), shared=False, kind="hybrid-pairs", hours=0.0,
                count_table=str(count_path) if count else None)
    _, loaded, _, loaded_tokenizer, _ = predictor_of(point, data=tmp_path)
    with torch.no_grad():
        torch.testing.assert_close(loaded(x), logp, atol=0, rtol=0)
    reader = Reader.of(loaded)
    assert reader is not None
    incremental = torch.stack([reader.next(token) for token in x[0].tolist()])[None]
    torch.testing.assert_close(incremental, logp, atol=1e-5, rtol=0)
    prompt = loaded_tokenizer.encode(["def f(é):\n\treturn "], bos=True)[0]
    assert list(write(loaded, prompt, 6, context=len(prompt) + 2, temperature=0)) == list(
        write(loaded, prompt, 6, context=len(prompt) + 2, temperature=0, cached=False))


@pytest.mark.skipif(os.environ.get("CPU_LM_BENCH_SYNTAX") != "1", reason="opt-in CPU microbenchmark")
def test_syntax_adds_less_than_three_percent_to_a_training_step(tokenizer):
    assert torch.get_num_threads() == 1
    models, optimizers = {}, {}
    for enabled in (False, True):
        torch.manual_seed(19)
        cfg = GPTConfig(sequence_len=128, vocab_size=tokenizer.vocab, n_layer=4, n_embd=128,
                        mixers="MAMA", attention_dim=96, attention_local=True, mlp="swiglu", mlp_hidden=64,
                        mlp_shift=True, mlp_norm=True, spelling_groups=True, spelling_trigrams=4096,
                        pair_buckets=(1009, 1013, 1019, 1021), code_syntax=enabled)
        models[enabled] = GPT(cfg)
        models[enabled].init_weights()
        models[enabled].configure(tokenizer)
        optimizers[enabled] = models[enabled].setup_optimizer(**RECIPES["hybrid-pairs"]["learning"])
    snippets = [
        'def f(λ, x):\n    return (x, ["é", λ])  # ]\n',
        'function f(x) {\n  return ["\\"(", x[0]]; /* ( */\n}\n',
        'fn f(x: u8) {\n\tlet s = "a[λ]"; // {\n\tprintln!("{}", s);\n}\n',
        'x = {"a": [f(x)]}\r\nye = `x({λ})`\r\n',
    ]
    tokens = tokenizer.encode(snippets, bos=True)
    rows = torch.tensor([(row * (129 // len(row) + 1))[:129] for row in tokens])
    x, y = rows[:, :-1].contiguous(), rows[:, 1:].contiguous()
    wall, cpu = {False: [], True: []}, {False: [], True: []}
    started = perf_counter()

    def time_steps(enabled, repetitions):
        start, cpu_start = perf_counter(), thread_time()
        for _ in range(repetitions):
            loss = learning_step(models[enabled], optimizers[enabled], x, y)
        wall_time, cpu_time = perf_counter() - start, thread_time() - cpu_start
        assert torch.isfinite(loss)
        return wall_time / repetitions, cpu_time / repetitions

    for enabled in (False, True):
        time_steps(enabled, 2)
    for sample in range(9):
        first = bool(sample % 2)
        for enabled in (first, not first):
            wall_time, cpu_time = time_steps(enabled, 1)
            wall[enabled].append(wall_time)
            cpu[enabled].append(cpu_time)
    elapsed = perf_counter() - started
    overheads = {}
    for clock, times in (("wall", wall), ("CPU", cpu)):
        for enabled in (False, True):
            samples = times[enabled]
            print(f"{clock} {'syntax' if enabled else 'baseline'}: {1000 * median(samples):.3f} ms/step "
                  f"[{1000 * min(samples):.3f}, {1000 * max(samples):.3f}]")
        paired = [after / before - 1 for before, after in zip(times[False], times[True])]
        overheads[clock] = median(paired)
        print(f"{clock} paired median overhead: {overheads[clock]:+.2%}")
    print(f"{len(paired)} paired steps ({elapsed:.2f} s with warm-up)")
    assert overheads["wall"] < 0.03
    assert elapsed <= 10
