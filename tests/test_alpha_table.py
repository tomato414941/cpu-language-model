from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import math
import pickle

import numpy as np
import pytest
import tiktoken
import torch
import torch.nn as nn

import alpha_table
from alpha_table import (
    ALPHA_ORDERS,
    BYTES_PER_ROW,
    DEFAULT_ALPHA_WEIGHTS,
    EMPTY_SCORE,
    TABLE_K,
    TOK_PURE_ID,
    TOK_SPACE_ID,
    AlphaGateConfig,
    AlphaMemoryPredictor,
    AlphaTable,
    AlphaVocab,
    IncrementalAlphaState,
    build_from_tokens,
    build_table,
)
from gpt import GPT, GPTConfig
from in_context_cache import GateTable, InContextCachePredictor
from learn import save_scored
import native
from parts import Gate, Mixture, OnlineMixture
import score
from tokenizer import SPECIAL, SPLIT_PATTERN, Tokenizer
from write import Reader, write_steps
from tests.helpers import told


def make_test_tokenizer() -> Tokenizer:
    ranks: dict[bytes, int] = {bytes([b]): b for b in range(256)}
    extra_pieces = [
        b"    ", b" == ", b" += ", b" -> ", b" = ", b" + ", b":\n", b";\n", b"{\n", b"}\n",
        b" def", b" return", b" for", b" in", b" if", b" mut", b" int", b" const",
        b" alpha", b" beta", b" gamma", b" delta", b" count", b" total", b" value", b" index",
        b" foo", b" bar", b" baz", b" qux", b" item", b" items", b" result", b" sum",
        b" my_", b" work", b" buf", b" ctx", b" num", b" acc",
        b" zebra_id",
        b"def", b"return", b"for", b"if", b"len", b"fn", b"let", b"mut", b"int", b"const",
        b"alpha", b"beta", b"gamma", b"delta", b"count", b"total", b"value", b"index",
        b"foo", b"bar", b"baz", b"qux", b"item", b"items", b"result", b"sum",
        b"my_", b"var", b"iable", b"work", b"er_", b"node",
        b"buf", b"fer_", b"size", b"ctx", b"_val", b"num", b"bers", b"acc", b"um",
        b"prefix_", b"suffix",
        b"quark_x",
        b" The", b" the", b" quick", b" brown", b" fox", b" jumps", b" over",
        b" lazy", b" dog", b" today", b" story", b" city", b" river", b" weather",
        b"The",
    ]
    # Add progressive prefixes so tiktoken's pairwise BPE merges can build every piece inside longer chunks.
    for piece in extra_pieces:
        for end in range(2, len(piece) + 1):
            sub = piece[:end]
            if sub not in ranks:
                ranks[sub] = len(ranks)
    pad_idx = 0
    while (len(ranks) + len(SPECIAL)) % 16 != 0:
        pad_piece = bytes([0xFE, pad_idx])
        if pad_piece not in ranks:
            ranks[pad_piece] = len(ranks)
        pad_idx += 1
    special = {name: len(ranks) + i for i, name in enumerate(SPECIAL)}
    enc = tiktoken.Encoding(
        name="test_alpha_bpe",
        pat_str=SPLIT_PATTERN,
        mergeable_ranks=ranks,
        special_tokens=special,
    )
    return Tokenizer(enc)


def make_code_corpus_tokens(tok: Tokenizer) -> np.ndarray:
    docs = [
        (
            "def compute(alpha, beta):\n"
            "    total = alpha + beta\n"
            "    for item in items:\n"
            "        total += item\n"
            "    return total\n"
        ),
        (
            "def process(my_variable, worker_node):\n"
            "    buffer_size = my_variable + worker_node\n"
            "    if my_variable == worker_node:\n"
            "        return my_variable\n"
            "    return buffer_size + my_variable\n"
        ),
        (
            "int combine(int alpha, int beta) {\n"
            "    int total = alpha + beta;\n"
            "    total += alpha;\n"
            "    return total;\n"
            "}\n"
        ),
        (
            "fn merge(alpha: int, beta: int) -> int {\n"
            "    let mut total = alpha + beta;\n"
            "    total += beta;\n"
            "    return total;\n"
            "}\n"
        ),
    ] * 12
    encoded = tok.encode(docs, bos=True)
    flat = [tid for row in encoded for tid in row]
    return np.asarray(flat, dtype=np.int64)


def make_small_gpt(vocab_size: int, seq_len: int = 96) -> GPT:
    torch.manual_seed(7)
    model = GPT(GPTConfig(
        sequence_len=seq_len,
        vocab_size=vocab_size,
        n_layer=2,
        n_embd=32,
        short_window=8,
        train_length=16,
        head_group=16,
        mixers="CA",
        mlp="swiglu",
        mlp_hidden=16,
        conv_hidden=16,
        shared_decays=True,
    ))
    model.init_weights()
    with torch.no_grad():
        for block in model.transformer.h:
            block.attn.c_proj.weight.normal_(0, 0.12)
            block.mlp.c_proj.weight.normal_(0, 0.12)
    return model.eval()


class _FixedLogProbBase(nn.Module):
    def __init__(self, logp: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("_logp", logp.float())

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None, reduction: str = "mean"):
        B, T = idx.shape
        lp = self._logp[:B, :T]
        if targets is None:
            return lp
        tgt = targets.view(B, T)
        valid = tgt >= 0
        gathered = lp.gather(-1, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1)
        losses = torch.where(valid, -gathered, torch.zeros_like(gathered)).reshape(-1)
        if reduction == "none":
            return losses
        if reduction == "sum":
            return losses.sum()
        return losses.sum() / valid.sum()


def _random_base_logp(B: int, T: int, V: int, seed: int = 123) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    logits = torch.randn((B, T, V), generator=gen, dtype=torch.float32) * 1.5
    return torch.log_softmax(logits, dim=-1)


@pytest.fixture(scope="module")
def tok() -> Tokenizer:
    return make_test_tokenizer()


@pytest.fixture(scope="module")
def alpha_vocab(tok: Tokenizer) -> AlphaVocab:
    return AlphaVocab.from_tokenizer(tok)


@pytest.fixture(scope="module")
def code_table(tmp_path_factory, tok: Tokenizer) -> AlphaTable:
    out_dir = tmp_path_factory.mktemp("alpha_code_table")
    raw = make_code_corpus_tokens(tok)
    return build_from_tokens(out_dir, raw, tok, budget_mib=2.0, min_count=2)


def test_strict_causality(tok: Tokenizer, alpha_vocab: AlphaVocab, code_table: AlphaTable):
    doc1 = (
        "def f(my_variable, worker_node):\n"
        "    buffer_size = my_variable + worker_node\n"
        "    return buffer_size\n"
    )
    doc2 = (
        "def g(gamma, delta):\n"
        "    result = gamma + delta\n"
        "    return result\n"
    )
    seq0 = tok.encode([doc1], bos=True)[0] + tok.encode([doc2], bos=True)[0]
    seq1 = tok.encode([doc2], bos=True)[0] + tok.encode([doc1], bos=True)[0]
    T = min(len(seq0), len(seq1))
    idx_orig = torch.tensor([seq0[:T], seq1[:T]], dtype=torch.long)
    base_orig = _random_base_logp(2, T, tok.vocab, seed=11)

    p_ref, s_ref = native.alpha_scan_targets(idx_orig, alpha_vocab, code_table)
    flw_orig = torch.full_like(idx_orig, -1)
    flw_orig[:, :-1] = idx_orig[:, 1:]

    for rate, prior in [(0.0, 0.5), (2.0, 0.10)]:
        mix_ref = native.alpha_mix_logprobs(
            idx_orig, base_orig, alpha_vocab, code_table,
            DEFAULT_ALPHA_WEIGHTS, prior, rate, following=flw_orig,
        )
        pred_ref = AlphaMemoryPredictor(
            _FixedLogProbBase(base_orig), code_table, tok,
            gate=AlphaGateConfig(prior=prior, rate=rate),
        ).eval()
        out_ref = pred_ref(idx_orig)

        for cut in (0, 3, 12, T // 2, T - 2):
            idx_mut = idx_orig.clone()
            idx_mut[:, cut + 1 :] = (idx_mut[:, cut + 1 :] + 7) % (tok.vocab - len(SPECIAL))
            base_mut = base_orig.clone()
            base_mut[:, cut + 1 :, :] = _random_base_logp(2, T - cut - 1, tok.vocab, seed=99 + cut)
            flw_mut = torch.full_like(idx_mut, -1)
            flw_mut[:, :-1] = idx_mut[:, 1:]

            p_mut, s_mut = native.alpha_scan_targets(idx_mut, alpha_vocab, code_table)
            assert torch.equal(p_mut[:, : cut + 1], p_ref[:, : cut + 1])
            assert torch.equal(s_mut[:, : cut + 1], s_ref[:, : cut + 1])

            mix_mut = native.alpha_mix_logprobs(
                idx_mut, base_mut, alpha_vocab, code_table,
                DEFAULT_ALPHA_WEIGHTS, prior, rate, following=flw_mut,
            )
            assert (mix_mut[:, : cut + 1] - mix_ref[:, : cut + 1]).abs().max().item() == 0.0

            pred_mut = AlphaMemoryPredictor(
                _FixedLogProbBase(base_mut), code_table, tok,
                gate=AlphaGateConfig(prior=prior, rate=rate),
            ).eval()
            out_mut = pred_mut(idx_mut)
            assert (out_mut[:, : cut + 1] - out_ref[:, : cut + 1]).abs().max().item() == 0.0


def test_full_vocab_normalization(tok: Tokenizer, alpha_vocab: AlphaVocab, code_table: AlphaTable):
    doc = (
        "def run(my_variable, worker_node, zebra_id, quark_x):\n"
        "    buffer_size = my_variable + worker_node\n"
        "    return my_variable + buffer_size + worker_node\n"
    )
    row = tok.encode([doc], bos=True)[0]
    idx = torch.tensor([row, row], dtype=torch.long)
    base_logp = _random_base_logp(2, len(row), tok.vocab, seed=21)

    empty_tbl = AlphaTable.empty(vocab=tok.vocab, bos=tok.bos)
    weights_p1_only = DEFAULT_ALPHA_WEIGHTS[:5] + (0.0, 0.0)
    out_empty_p1 = native.alpha_mix_logprobs(
        idx, base_logp, alpha_vocab, empty_tbl, weights_p1_only, 0.10, 2.0
    )
    assert torch.allclose(out_empty_p1, base_logp, atol=1e-6)
    out_empty_p2 = native.alpha_mix_logprobs(
        idx, base_logp, alpha_vocab, empty_tbl, DEFAULT_ALPHA_WEIGHTS, 0.10, 2.0
    )
    assert not torch.allclose(out_empty_p2, base_logp, atol=1e-4)
    assert (out_empty_p2.exp().sum(dim=-1) - 1.0).abs().max().item() < 1e-5

    flw = torch.full_like(idx, -1)
    flw[:, :-1] = idx[:, 1:]
    p_ch, s_ch = native.alpha_scan_targets(idx, alpha_vocab, code_table, y=flw)
    assert s_ch[:, :, :5].max().item() > 0.0
    assert s_ch[:, :, 5:].max().item() > 0.0
    assert p_ch[:, :, :5].max().item() > 0.0
    assert p_ch[:, :, 5:].max().item() > 0.0

    for rate, prior in [(0.0, 1.0), (0.0, 0.35), (2.0, 0.10), (3.5, 0.50)]:
        out = native.alpha_mix_logprobs(
            idx, base_logp, alpha_vocab, code_table,
            DEFAULT_ALPHA_WEIGHTS, prior, rate, following=flw,
        )
        assert torch.isfinite(out).all()
        mass_err = (out.exp().sum(dim=-1) - 1.0).abs().max().item()
        assert mass_err < 1e-5, f"normalization error {mass_err} for rate={rate}, prior={prior}"


@pytest.mark.parametrize("rate,prior", [(0.0, 0.4), (2.0, 0.10)])
def test_target_path_matches_full_vocab_parity(
    tok: Tokenizer, code_table: AlphaTable, rate: float, prior: float
):
    doc_a = (
        "def calc(gamma, delta):\n"
        "    result = gamma + delta\n"
        "    return result\n"
    )
    doc_b = (
        "def proc(my_variable, worker_node):\n"
        "    buffer_size = my_variable + worker_node\n"
        "    return my_variable + buffer_size\n"
    )
    full0 = tok.encode([doc_a], bos=True)[0] + tok.encode([doc_b], bos=True)[0]
    full1 = tok.encode([doc_b], bos=True)[0] + tok.encode([doc_a], bos=True)[0]
    T = min(len(full0), len(full1)) - 1
    idx = torch.tensor([full0[:T], full1[:T]], dtype=torch.long)
    y_full = torch.tensor([full0[1 : T + 1], full1[1 : T + 1]], dtype=torch.long)
    y_masked = y_full.clone()
    y_masked[:, : T // 2] = -1

    gpt = make_small_gpt(tok.vocab, seq_len=max(96, T + 8))
    ic_base = InContextCachePredictor(
        gpt, bos=tok.bos, gate_table=GateTable(max_order=8, max_weight=0.45), max_context=96
    ).eval()
    online_base = OnlineMixture(Mixture(gpt, [], Gate(32, [])), rate=0.3).eval()
    gate = AlphaGateConfig(prior=prior, rate=rate)

    for base in (gpt, ic_base, online_base):
        pred = AlphaMemoryPredictor(base, code_table, tok, gate=gate, max_context=96).eval()
        with torch.no_grad():
            full_lp = pred(idx)
            for y in (y_full, y_masked):
                valid = y >= 0
                expected_nll = torch.where(
                    valid,
                    -full_lp.gather(-1, y.clamp(min=0).unsqueeze(-1)).squeeze(-1),
                    torch.zeros_like(y, dtype=torch.float32),
                )
                got_none = pred(idx, targets=y, reduction="none").view_as(y)
                assert torch.equal(got_none[~valid], torch.zeros_like(got_none[~valid]))
                diff = (got_none[valid] - expected_nll[valid]).abs().max().item()
                assert diff < 1e-5, f"parity diff {diff} for base={type(base).__name__}, rate={rate}"

                got_sum = pred(idx, targets=y, reduction="sum")
                got_mean = pred(idx, targets=y, reduction="mean")
                assert abs(got_sum.item() - expected_nll.sum().item()) < 1e-4
                assert abs(got_mean.item() - (expected_nll.sum() / valid.sum()).item()) < 1e-5

            flw = torch.full_like(idx, -1)
            flw[:, : T // 2] = idx[:, 1 : T // 2 + 1]
            full_lp_flw = pred(idx, following=flw)
            got_flw = pred(idx, targets=y_masked, reduction="none", following=flw).view_as(y_masked)
            valid_m = y_masked >= 0
            exp_flw = -full_lp_flw.gather(-1, y_masked.clamp(min=0).unsqueeze(-1)).squeeze(-1)
            assert (got_flw[valid_m] - exp_flw[valid_m]).abs().max().item() < 1e-5


def _order1_context_key(sym: int, bos: int) -> int:
    pairs = native.alpha_extract_ngram_pairs(np.array([sym, 0], dtype=np.uint16), bos, 1)
    assert len(pairs) == 1
    return int(pairs[0]) & ~0xFFFF


def test_pathway_disjointness_and_scatter_add_collision(tok: Tokenizer, alpha_vocab: AlphaVocab):
    t_my = tok.encoding.encode_single_token("my_")
    t_var = tok.encoding.encode_single_token("var")
    t_iable = tok.encoding.encode_single_token("iable")
    t_eq = tok.encoding.encode_single_token(" = ")
    assert alpha_vocab.tok_starts_id[t_var] == 1
    assert alpha_vocab.tok_starts_id[t_iable] == 1
    assert alpha_vocab.tok_starts_id[t_eq] == 0

    bare_new = tok.vocab + 16
    k_bare_new = np.array([_order1_context_key(bare_new, tok.bos)], dtype=np.uint64)
    toks_row = np.zeros((1, TABLE_K), dtype=np.uint16)
    scores_row = np.full((1, TABLE_K), EMPTY_SCORE, dtype=np.uint8)
    toks_row[0, 0] = t_var
    scores_row[0, 0] = 0
    toks_row[0, 1] = t_eq
    scores_row[0, 1] = 16

    tbl = AlphaTable.from_arrays(
        [k_bare_new] + [np.zeros(0, dtype=np.uint64) for _ in range(ALPHA_ORDERS - 1)],
        [toks_row] + [np.zeros((0, TABLE_K), dtype=np.uint16) for _ in range(ALPHA_ORDERS - 1)],
        [scores_row] + [np.zeros((0, TABLE_K), dtype=np.uint8) for _ in range(ALPHA_ORDERS - 1)],
        vocab=tok.vocab,
        bos=tok.bos,
    )

    seq = [tok.bos, t_my, t_var, t_iable, t_eq, t_my]
    idx = torch.tensor([seq], dtype=torch.long)

    y_var = torch.full_like(idx, -1)
    y_var[0, -1] = t_var
    p_var, s_var = native.alpha_scan_targets(idx, alpha_vocab, tbl, y=y_var)
    assert p_var[0, -1, 0].item() == 0.0
    assert p_var[0, -1, 5].item() > 0.0 or p_var[0, -1, 6].item() > 0.0
    assert s_var[0, -1, 0].item() == pytest.approx(1.0 / 3.0, abs=1e-6)

    y_eq = torch.full_like(idx, -1)
    y_eq[0, -1] = t_eq
    p_eq, _ = native.alpha_scan_targets(idx, alpha_vocab, tbl, y=y_eq)
    assert p_eq[0, -1, 0].item() == pytest.approx(1.0 / 3.0, abs=1e-6)
    assert p_eq[0, -1, 5].item() == 0.0
    assert p_eq[0, -1, 6].item() == 0.0

    t_alpha = tok.encoding.encode_single_token("alpha")
    t_sp_alpha = tok.encoding.encode_single_token(" alpha")
    assert alpha_vocab.tok_class[t_alpha] == TOK_PURE_ID
    assert alpha_vocab.tok_class[t_sp_alpha] == TOK_SPACE_ID
    k_eq = np.array([_order1_context_key(t_eq, tok.bos)], dtype=np.uint64)
    c_toks = np.zeros((1, TABLE_K), dtype=np.uint16)
    c_scores = np.full((1, TABLE_K), EMPTY_SCORE, dtype=np.uint8)
    c_toks[0, 0] = t_alpha
    c_scores[0, 0] = 0
    c_toks[0, 1] = tok.vocab + 0
    c_scores[0, 1] = 16
    col_tbl = AlphaTable.from_arrays(
        [k_eq] + [np.zeros(0, dtype=np.uint64) for _ in range(ALPHA_ORDERS - 1)],
        [c_toks] + [np.zeros((0, TABLE_K), dtype=np.uint16) for _ in range(ALPHA_ORDERS - 1)],
        [c_scores] + [np.zeros((0, TABLE_K), dtype=np.uint8) for _ in range(ALPHA_ORDERS - 1)],
        vocab=tok.vocab,
        bos=tok.bos,
    )
    t_let = tok.encoding.encode_single_token("let")
    seq_col = [tok.bos, t_let, t_sp_alpha, t_eq]
    idx_col = torch.tensor([seq_col], dtype=torch.long)
    y_col = torch.tensor([[-1, -1, -1, t_alpha]], dtype=torch.long)
    p_col, s_col = native.alpha_scan_targets(idx_col, alpha_vocab, col_tbl, y=y_col)
    assert p_col[0, -1, 0].item() == pytest.approx(1.0, abs=1e-6)
    assert s_col[0, -1, 0].item() == pytest.approx(1.0, abs=1e-6)

    weights = (0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    base_lp = _random_base_logp(1, len(seq_col), tok.vocab, seed=31)
    out_lp = native.alpha_mix_logprobs(idx_col, base_lp, alpha_vocab, col_tbl, weights, 0.5, 0.0)
    expected_p = (1.0 - 0.2) * math.exp(base_lp[0, -1, t_alpha].item()) + 0.2 * 1.0
    assert math.exp(out_lp[0, -1, t_alpha].item()) == pytest.approx(expected_p, abs=1e-5)
    assert (out_lp.exp().sum(dim=-1) - 1.0).abs().max().item() < 1e-5


def test_rename_invariance_python_c_rust(tmp_path, tok: Tokenizer, alpha_vocab: AlphaVocab):
    pairs = [
        (
            "def f(alpha, beta):\n    total = alpha + beta\n    return total + alpha\n",
            "def f(gamma, delta):\n    result = gamma + delta\n    return result + gamma\n",
        ),
        (
            "int combine(int alpha, int beta) {\n    int total = alpha + beta;\n    return total;\n}\n",
            "int combine(int count, int value) {\n    int index = count + value;\n    return index;\n}\n",
        ),
        (
            "fn merge(foo: int, bar: int) -> int {\n    let mut baz = foo + bar;\n    return baz;\n}\n",
            "fn merge(my_variable: int, worker_node: int) -> int {\n    let mut buffer_size = my_variable + worker_node;\n    return buffer_size;\n}\n",
        ),
    ]

    for snippet_a, snippet_b in pairs:
        ids_a = np.asarray(tok.encode([snippet_a], bos=True)[0], dtype=np.int64)
        ids_b = np.asarray(tok.encode([snippet_b], bos=True)[0], dtype=np.int64)
        can_a = native.alpha_canonicalize(ids_a, alpha_vocab)
        can_b = native.alpha_canonicalize(ids_b, alpha_vocab)
        assert np.array_equal(can_a, can_b), f"canonical stream diverged for:\n{snippet_a}\nvs\n{snippet_b}"
        assert int((can_a >= tok.vocab).sum()) >= 3

    train_a = [pair[0] for pair in pairs] * 6
    raw_a = np.asarray([t for row in tok.encode(train_a, bos=True) for t in row], dtype=np.int64)
    tbl_a = build_from_tokens(tmp_path / "tbl_a", raw_a, tok, budget_mib=1.0, min_count=2)

    py_a = tok.encode([pairs[0][0]], bos=True)[0]
    py_b = tok.encode([pairs[0][1]], bos=True)[0]
    assert len(py_a) == len(py_b)
    xa = torch.tensor([py_a[:-1]], dtype=torch.long)
    ya = torch.tensor([py_a[1:]], dtype=torch.long)
    xb = torch.tensor([py_b[:-1]], dtype=torch.long)
    yb = torch.tensor([py_b[1:]], dtype=torch.long)

    pa, sa = native.alpha_scan_targets(xa, alpha_vocab, tbl_a, y=ya)
    pb, sb = native.alpha_scan_targets(xb, alpha_vocab, tbl_a, y=yb)
    assert torch.allclose(pa[:, :, :5], pb[:, :, :5], atol=1e-12)
    assert torch.allclose(sa[:, :, :5], sb[:, :, :5], atol=1e-12)
    t_gamma = tok.encoding.encode_single_token(" gamma")
    t_result = tok.encoding.encode_single_token(" result")
    renamed_positions = [i for i, tid in enumerate(py_b[1:]) if tid in (t_gamma, t_result)]
    assert len(renamed_positions) >= 2
    assert pb[0, renamed_positions, :5].max().item() > 0.2


def test_online_hedge_protects_non_code_and_boosts_code(tok: Tokenizer, code_table: AlphaTable):
    prose_doc = (
        "In the city, if the weather is calm for a day:\n"
        "The quick brown fox jumps over the lazy dog, and waits for rain in silence.\n"
        "Even if people return by boat (near the river, under clouds):\n"
        "Each story changes for travelers in autumn, when wind blows past hills.\n"
        "Wait for dawn (early, quiet): if mist clears in time, boats return home.\n"
        "Across bridges, for miles in bright sun, hikers rest and watch birds fly.\n"
        "If storms arrive before noon, lanterns glow inside cabins until evening.\n"
        "People gather for music in halls (warm, lively): songs echo through alleys.\n"
    )
    prose_ids = tok.encode([prose_doc], bos=True)[0]
    x_prose = torch.tensor([prose_ids[:-1]], dtype=torch.long)
    y_prose = torch.tensor([prose_ids[1:]], dtype=torch.long)

    V = tok.vocab
    T_p = x_prose.shape[1]
    base_prose_lp = torch.full((1, T_p, V), math.log(0.15 / (V - 1)), dtype=torch.float32)
    for t in range(T_p):
        base_prose_lp[0, t, int(y_prose[0, t])] = math.log(0.85)
    base_prose = _FixedLogProbBase(base_prose_lp)

    static_pred = AlphaMemoryPredictor(base_prose, code_table, tok, gate=AlphaGateConfig(prior=1.0, rate=0.0))
    online_pred = AlphaMemoryPredictor(base_prose, code_table, tok, gate=AlphaGateConfig(prior=0.10, rate=2.0))

    with torch.no_grad():
        nll_base_prose = base_prose(x_prose, y_prose, reduction="mean").item()
        nll_static_prose = static_pred(x_prose, y_prose, reduction="mean").item()
        nll_online_prose = online_pred(x_prose, y_prose, reduction="mean").item()

    assert nll_static_prose > nll_base_prose + 0.01
    assert nll_online_prose < nll_static_prose - 0.01
    assert (nll_online_prose - nll_base_prose) < 0.25 * (nll_static_prose - nll_base_prose)

    code_doc = (
        "def compute(gamma, delta):\n"
        "    result = gamma + delta\n"
        "    for item in items:\n"
        "        result += item\n"
        "    return result\n"
    ) * 4
    code_ids = tok.encode([code_doc], bos=True)[0]
    x_code = torch.tensor([code_ids[:-1]], dtype=torch.long)
    y_code = torch.tensor([code_ids[1:]], dtype=torch.long)
    T_c = x_code.shape[1]
    base_code_lp = torch.full((1, T_c, V), -math.log(V), dtype=torch.float32)
    base_code = _FixedLogProbBase(base_code_lp)
    online_code_pred = AlphaMemoryPredictor(base_code, code_table, tok, gate=AlphaGateConfig(prior=0.10, rate=2.0))

    with torch.no_grad():
        nll_base_code = base_code(x_code, y_code, reduction="mean").item()
        nll_online_code = online_code_pred(x_code, y_code, reduction="mean").item()

    assert nll_online_code < nll_base_code - 0.15

    cat_ids = code_ids + prose_ids
    x_cat = torch.tensor([cat_ids[:-1]], dtype=torch.long)
    y_cat = torch.tensor([cat_ids[1:]], dtype=torch.long)
    cat_lp = torch.cat([base_code_lp, torch.full((1, 1, V), -math.log(V)), base_prose_lp], dim=1)
    pred_cat = AlphaMemoryPredictor(
        _FixedLogProbBase(cat_lp), code_table, tok, gate=AlphaGateConfig(prior=0.10, rate=2.0)
    )
    with torch.no_grad():
        nll_cat = pred_cat(x_cat, y_cat, reduction="none")
        nll_second_doc = nll_cat[len(code_ids) :]
        nll_alone = online_pred(x_prose, y_prose, reduction="none")
    assert (nll_second_doc - nll_alone).abs().max().item() < 1e-5


def test_write_reader_cached_vs_recompute_parity(tok: Tokenizer, code_table: AlphaTable):
    gpt = make_small_gpt(tok.vocab, seq_len=128)
    prompt = (
        tok.encode(["def compute(alpha, beta):\n    return alpha + beta\n"], bos=True)[0]
        + tok.encode(["def process(my_variable, worker_node):\n    return my_"], bos=True)[0]
    )

    ic = InContextCachePredictor(
        gpt, bos=tok.bos, gate_table=GateTable(max_order=8, max_weight=0.45), max_context=128
    ).eval()

    predictors = [
        AlphaMemoryPredictor(gpt, code_table, tok, gate=AlphaGateConfig(prior=0.5, rate=0.0), max_context=128).eval(),
        AlphaMemoryPredictor(gpt, code_table, tok, gate=AlphaGateConfig(prior=0.10, rate=2.0), max_context=128).eval(),
        AlphaMemoryPredictor(ic, code_table, tok, gate=AlphaGateConfig(prior=0.10, rate=2.0), max_context=128).eval(),
    ]

    for pred in predictors:
        assert Reader.of(pred) is not None
        cached = list(write_steps(pred, prompt, 18, context=128, temperature=0.0, cached=True))
        recomp = list(write_steps(pred, prompt, 18, context=128, temperature=0.0, cached=False))
        assert [t for t, _ in cached] == [t for t, _ in recomp]
        for step_idx, ((_, lp_c), (_, lp_r)) in enumerate(zip(cached, recomp)):
            diff = (lp_c - lp_r).abs().max().item()
            assert diff < 1e-5, f"cached vs recompute diff {diff} at step {step_idx}"

    online_pred = AlphaMemoryPredictor(
        gpt, code_table, tok, gate=AlphaGateConfig(prior=0.10, rate=2.0), max_context=128
    ).eval()
    steps_cached = list(write_steps(online_pred, prompt, 10, context=128, temperature=0.0, cached=True))
    read = list(prompt)
    given = len(prompt)
    for step_idx, (drawn, lp_step) in enumerate(steps_cached):
        x = torch.tensor([read], dtype=torch.long)
        flw = torch.full_like(x, -1)
        flw[0, : given - 1] = x[0, 1:given]
        with torch.no_grad():
            expected_no_self_learn = online_pred(x, following=flw)[0, -1]
        assert (lp_step - expected_no_self_learn).abs().max().item() < 1e-5, f"step {step_idx}"
        read.append(drawn)

    code_gen_seq = tok.encode([
        "def compute(alpha, beta):\n    total = alpha + beta\n    return total\n"
    ], bos=True)[0]
    short_prompt = code_gen_seq[:4]
    x_full = torch.tensor([code_gen_seq], dtype=torch.long)
    flw_prompt_only = torch.full_like(x_full, -1)
    flw_prompt_only[0, : len(short_prompt) - 1] = x_full[0, 1 : len(short_prompt)]
    with torch.no_grad():
        lp_prompt_only = online_pred(x_full, following=flw_prompt_only)[0, -1]
        lp_learn_all = online_pred(x_full)[0, -1]
    assert (lp_prompt_only - lp_learn_all).abs().max().item() > 1e-4


def test_builder_manifest_roundtrip_and_validation(tmp_path, tok: Tokenizer, alpha_vocab: AlphaVocab, monkeypatch):
    raw = make_code_corpus_tokens(tok)
    tbl_big_chunk = build_from_tokens(tmp_path / "big_chunk", raw, tok, budget_mib=0.5, min_count=2, chunk_tokens=10_000_000)
    tbl_small_chunk = build_from_tokens(tmp_path / "small_chunk", raw, tok, budget_mib=0.5, min_count=2, chunk_tokens=120)

    assert tbl_big_chunk.rows == tbl_small_chunk.rows
    assert tbl_big_chunk.total_rows > 0
    assert tbl_big_chunk.total_bytes == tbl_big_chunk.total_rows * BYTES_PER_ROW
    assert tbl_big_chunk.vocab == tok.vocab
    assert tbl_big_chunk.bos == tok.bos
    for o in range(ALPHA_ORDERS):
        assert np.array_equal(tbl_big_chunk.keys[o], tbl_small_chunk.keys[o])
        assert np.array_equal(tbl_big_chunk.toks[o], tbl_small_chunk.toks[o])
        assert np.array_equal(tbl_big_chunk.scores[o], tbl_small_chunk.scores[o])

    reloaded = AlphaTable(tmp_path / "big_chunk")
    assert reloaded.total_rows == tbl_big_chunk.total_rows
    assert reloaded.directory == tmp_path / "big_chunk"

    e2_dir = tmp_path / "e2_compat"
    e2_dir.mkdir()
    for o in range(ALPHA_ORDERS):
        np.save(e2_dir / f"keys{o + 1}.npy", tbl_big_chunk.keys[o])
        np.save(e2_dir / f"toks{o + 1}.npy", tbl_big_chunk.toks[o])
        np.save(e2_dir / f"scores{o + 1}.npy", tbl_big_chunk.scores[o])
    (e2_dir / "manifest.json").write_text(json.dumps({
        "kind": "alpha",
        "rows": list(tbl_big_chunk.rows),
        "total_rows": tbl_big_chunk.total_rows,
        "bytes": tbl_big_chunk.total_bytes,
        "orders": [{"order": i + 1, "rows": tbl_big_chunk.rows[i]} for i in range(ALPHA_ORDERS)],
    }), encoding="utf-8")
    e2_tbl = AlphaTable.load(e2_dir)
    assert e2_tbl.vocab is None and e2_tbl.bos is None
    gpt = make_small_gpt(tok.vocab)
    pred_e2 = AlphaMemoryPredictor(gpt, e2_tbl, tok).eval()
    sample_x = torch.tensor([tok.encode(["def f(alpha): return alpha"], bos=True)[0]], dtype=torch.long)
    with torch.no_grad():
        assert torch.isfinite(pred_e2(sample_x)).all()

    data_dir = tmp_path / "data"
    (data_dir / "tokenizer").mkdir(parents=True)
    with open(data_dir / "tokenizer" / "tokenizer.pkl", "wb") as handle:
        pickle.dump(tok.encoding, handle)
    cp_dir = data_dir / "common-pile"
    cp_dir.mkdir(parents=True)
    code_docs = [
        "def compute(alpha, beta):\n    total = alpha + beta\n    return total\n"
    ] * 8
    with gzip.open(cp_dir / "stack-edu-000.json.gz", "wt", encoding="utf-8") as handle:
        for text in code_docs:
            handle.write(json.dumps({"text": text}) + "\n")
    told(data_dir, monkeypatch)

    cli_out = tmp_path / "cli_tbl"
    rc_build = alpha_table.main([
        "build", str(cli_out), "--data", str(data_dir), "--sources", "common-pile",
        "--tokens", "500", "--budget-mib", "0.5", "--min-count", "2", "--chunk-tokens", "100",
    ])
    assert rc_build == 0
    assert alpha_table.main(["info", str(cli_out)]) == 0
    cli_tbl = AlphaTable.load(cli_out)
    assert cli_tbl.total_rows > 0

    bad_kind = tmp_path / "bad_kind"
    bad_kind.mkdir()
    (bad_kind / "manifest.json").write_text(json.dumps({"kind": "surface"}), encoding="utf-8")
    with pytest.raises(ValueError):
        AlphaTable.load(bad_kind)

    bad_rows = tmp_path / "bad_rows"
    bad_rows.mkdir()
    for o in range(ALPHA_ORDERS):
        np.save(bad_rows / f"keys{o + 1}.npy", tbl_big_chunk.keys[o])
        np.save(bad_rows / f"toks{o + 1}.npy", tbl_big_chunk.toks[o])
        np.save(bad_rows / f"scores{o + 1}.npy", tbl_big_chunk.scores[o])
    wrong_rows = list(tbl_big_chunk.rows)
    wrong_rows[0] += 1
    (bad_rows / "manifest.json").write_text(json.dumps({
        "format": "alpha-v1",
        "rows": wrong_rows,
    }), encoding="utf-8")
    with pytest.raises(ValueError):
        AlphaTable.load(bad_rows)

    bad_shape = tmp_path / "bad_shape"
    bad_shape.mkdir()
    for o in range(ALPHA_ORDERS):
        np.save(bad_shape / f"keys{o + 1}.npy", tbl_big_chunk.keys[o])
        np.save(
            bad_shape / f"toks{o + 1}.npy",
            np.zeros((len(tbl_big_chunk.keys[o]), TABLE_K - 1), dtype=np.uint16) if o == 0 else tbl_big_chunk.toks[o],
        )
        np.save(bad_shape / f"scores{o + 1}.npy", tbl_big_chunk.scores[o])
    (bad_shape / "manifest.json").write_text(json.dumps({"format": "alpha-v1"}), encoding="utf-8")
    with pytest.raises(ValueError):
        AlphaTable.load(bad_shape)

    with pytest.raises(ValueError):
        AlphaGateConfig(weights=(0.1, 0.1, 0.1))
    with pytest.raises(ValueError):
        AlphaGateConfig(weights=(0.2, 0.2, 0.2, 0.2, 0.2, 0.0, 0.0))
    with pytest.raises(ValueError):
        AlphaGateConfig(weights=(-0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1))
    with pytest.raises(ValueError):
        AlphaGateConfig(prior=1.0, rate=2.0)
    with pytest.raises(ValueError):
        AlphaGateConfig(prior=0.0, rate=0.0)
    with pytest.raises(ValueError):
        AlphaGateConfig(rate=-0.5)
    with pytest.raises(ValueError):
        AlphaGateConfig(logit_bound=0.0)

    with pytest.raises(ValueError):
        native.alpha_canonicalize(np.array([tok.vocab], dtype=np.int64), alpha_vocab)
    with pytest.raises(ValueError):
        native.alpha_scan_targets(torch.tensor([[-1]], dtype=torch.long), alpha_vocab, tbl_big_chunk)

    mismatch_tbl = AlphaTable.empty(vocab=tok.vocab + 1, bos=tok.bos)
    with pytest.raises(ValueError):
        AlphaMemoryPredictor(gpt, mismatch_tbl, tok)

    point_dir = tmp_path / "point"
    point_dir.mkdir()
    save_scored(point_dir, gpt, [], Gate(32, []), shared=False, kind="ours", hours=1.0, cooldown=0.0)
    with pytest.raises(ValueError):
        score.predictor_of(point_dir, data=str(data_dir), alpha_prior=0.2)
    with pytest.raises(ValueError):
        score.predictor_of(point_dir, data=str(data_dir), alpha_rate=1.0)
    with pytest.raises(ValueError):
        score.predictor_of(point_dir, data=str(data_dir), alpha_weights=DEFAULT_ALPHA_WEIGHTS)

    _, wrapped, _, _, _ = score.predictor_of(
        point_dir, data=str(data_dir),
        in_context_cache=True,
        alpha_table=str(cli_out),
        alpha_prior=0.15,
        alpha_rate=1.5,
    )
    assert isinstance(wrapped, AlphaMemoryPredictor)
    assert isinstance(wrapped.base, InContextCachePredictor)
    assert wrapped.gate.prior == pytest.approx(0.15)
    assert wrapped.gate.rate == pytest.approx(1.5)
    assert Reader.of(wrapped) is not None


def test_thread_safety_concurrent_calls(tok: Tokenizer, alpha_vocab: AlphaVocab, code_table: AlphaTable):
    doc = (
        "def process(my_variable, worker_node):\n"
        "    buffer_size = my_variable + worker_node\n"
        "    return my_variable + buffer_size\n"
    )
    ids = tok.encode([doc], bos=True)[0]
    idx = torch.tensor([ids[:-1], ids[:-1]], dtype=torch.long)
    y = torch.tensor([ids[1:], ids[1:]], dtype=torch.long)
    base_lp = _random_base_logp(2, len(ids) - 1, tok.vocab, seed=55)
    base_nll = -base_lp.gather(-1, y.unsqueeze(-1)).squeeze(-1)
    gate = AlphaGateConfig(prior=0.10, rate=2.0)

    ref_p, ref_s = native.alpha_scan_targets(idx, alpha_vocab, code_table, y=y)
    ref_mix = native.alpha_mix_logprobs(
        idx, base_lp, alpha_vocab, code_table, gate.weights, gate.prior, gate.rate, following=y
    )
    ref_nll = native.alpha_mix_target_nll(
        idx, y, base_nll, alpha_vocab, code_table, gate.weights, gate.prior, gate.rate, following=y
    )

    def worker(_: int):
        p, s = native.alpha_scan_targets(idx, alpha_vocab, code_table, y=y)
        m = native.alpha_mix_logprobs(
            idx, base_lp, alpha_vocab, code_table, gate.weights, gate.prior, gate.rate, following=y
        )
        n = native.alpha_mix_target_nll(
            idx, y, base_nll, alpha_vocab, code_table, gate.weights, gate.prior, gate.rate, following=y
        )
        st = IncrementalAlphaState(alpha_vocab, code_table, gate)
        row_steps = []
        for t in range(idx.shape[1]):
            row_steps.append(st.step_mix(int(idx[0, t]), int(y[0, t]), base_lp[0, t], need_logits=True))
        stream_out = torch.stack(row_steps, dim=0)
        return p, s, m, n, stream_out

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(worker, range(16)))

    for p, s, m, n, stream_out in results:
        assert torch.equal(p, ref_p)
        assert torch.equal(s, ref_s)
        assert torch.equal(m, ref_mix)
        assert torch.equal(n, ref_nll)
        assert (stream_out - ref_mix[0]).abs().max().item() == 0.0


def test_alpha_stream_step_target_matches_full_and_skips_full_head_during_prefill(
    tok: Tokenizer, alpha_vocab: AlphaVocab, code_table: AlphaTable, tmp_path
):
    from count_table import CountTable, build_from_tokens as build_count_table

    doc = (
        "def process(my_variable, worker_node):\n"
        "    buffer_size = my_variable + worker_node\n"
        "    return my_variable + buffer_size\n"
    )
    ids = tok.encode([doc], bos=True)[0]
    row = ids[:-1] + [tok.bos] + ids[:12]
    flw = ids[1:] + [-1] + ids[1:13]
    base_lp = _random_base_logp(1, len(row), tok.vocab, seed=91)[0]

    for gate in (AlphaGateConfig(prior=0.10, rate=2.0), AlphaGateConfig(prior=0.25, rate=0.0)):
        st_full = IncrementalAlphaState(alpha_vocab, code_table, gate)
        st_tgt = IncrementalAlphaState(alpha_vocab, code_table, gate)
        for t in range(len(row) - 1):
            st_full.step_mix(row[t], flw[t], base_lp[t], need_logits=False)
            lp_f = float(base_lp[t, flw[t]].item()) if flw[t] >= 0 else 0.0
            st_tgt.step_target(row[t], flw[t], lp_f)
        out_full = st_full.step_mix(row[-1], -1, base_lp[-1], need_logits=True)
        out_tgt = st_tgt.step_mix(row[-1], -1, base_lp[-1], need_logits=True)
        torch.testing.assert_close(out_tgt, out_full, atol=1e-6, rtol=0)

    # Validation checks on step_target
    st_err = IncrementalAlphaState(alpha_vocab, code_table, AlphaGateConfig(prior=0.10, rate=2.0))
    st_err.step_target(row[0], flw[0], -math.inf)
    for bad_lp in (math.nan, math.inf, True):
        with pytest.raises(ValueError):
            st_err.step_target(row[0], flw[0], bad_lp)
    with pytest.raises(ValueError):
        st_err.step_target(-1, 0, -1.0)
    with pytest.raises(ValueError):
        st_err.step_target(0, tok.vocab, -1.0)

    # End-to-end cached vs recompute parity with online alpha hedge across plain, count-output,
    # built-in in-context cache, and post-hoc InContextCachePredictor, plus proof that prefill
    # evaluates only 1 tail group per token instead of all groups.
    prompt = ids[:22]
    ct_dir = tmp_path / "ct"
    build_count_table(
        np.array((ids * 6)[:1200], dtype=np.uint16), ct_dir,
        vocab=tok.vocab, bos=tok.bos, floor=2, parts=1, workers=1,
    )
    ct = CountTable(ct_dir)
    gate_online = AlphaGateConfig(prior=0.10, rate=2.0)

    def make_gpt(**extra):
        torch.manual_seed(7)
        m = GPT(GPTConfig(
            sequence_len=128, vocab_size=tok.vocab, n_layer=2, n_embd=32,
            short_window=16, train_length=32, head_group=16, head_slope=True, **extra,
        ))
        m.init_weights()
        with torch.no_grad():
            for blk in m.transformer.h:
                blk.attn.c_proj.weight.normal_(0, 0.1)
                blk.mlp.c_proj.weight.normal_(0, 0.1)
            m.lm_head.router.weight.normal_(0, 0.2)
            for tail in m.lm_head.tails:
                tail.weight.normal_(0, 0.2)
            if m.count_out_gate is not None:
                m.count_out_gate.weight.normal_(0, 0.2)
            if m.in_context_gate is not None:
                m.in_context_gate.weight.normal_(0, 0.2)
        if m.count_embed is not None:
            m.count = ct
        return m.eval()

    plain = make_gpt()
    with_count = make_gpt(count_table=True, count_output=True)
    with_builtin_ic = make_gpt(in_context_cache=True, in_context_bos=tok.bos, in_context_order=8)
    with_posthoc_ic = InContextCachePredictor(
        make_gpt(), bos=tok.bos, gate_table=GateTable(max_order=8, max_weight=0.45), max_context=128
    ).eval()

    for name, base in [
        ("plain", plain),
        ("count_out", with_count),
        ("builtin_ic", with_builtin_ic),
        ("posthoc_ic", with_posthoc_ic),
    ]:
        pred = AlphaMemoryPredictor(base, code_table, tok, gate=gate_online, max_context=128).eval()
        cached = list(write_steps(pred, prompt, 12, context=128, temperature=0.0, cached=True))
        recomp = list(write_steps(pred, prompt, 12, context=128, temperature=0.0, cached=False))
        assert [t for t, _ in cached] == [t for t, _ in recomp], name
        for step_i, ((_, lpc), (_, lpr)) in enumerate(zip(cached, recomp)):
            torch.testing.assert_close(lpc, lpr, atol=1e-4, rtol=0, msg=f"{name} step {step_i}")

    # Verify target-only prefill invokes only 1 tail per prefill token (not all G tails).
    model_hook = make_gpt(count_table=True, count_output=True)
    tail_calls = [0]
    handles = [t.register_forward_hook(lambda _m, _i, _o: tail_calls.__setitem__(0, tail_calls[0] + 1))
               for t in model_hook.lm_head.tails]
    try:
        pred_hook = AlphaMemoryPredictor(model_hook, code_table, tok, gate=gate_online, max_context=128).eval()
        reader = Reader.of(pred_hook)
        assert reader is not None
        for i in range(len(prompt) - 1):
            out = reader.next(prompt[i], prompt[i + 1], need_logits=False)
            assert out is None
        assert tail_calls[0] == len(prompt) - 1
    finally:
        for h in handles:
            h.remove()
