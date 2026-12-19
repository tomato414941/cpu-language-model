import gzip
import json
import math
import sys
import types

import pytest
import torch

import evaluation
import generation_check
from generation_check import (
    Prompt,
    deflate_bpb,
    evaluate_prompts,
    select_paloma_prompts,
    select_text_prompts,
)
from corpus_index import CorpusIndex
from gpt import GPT, GPTConfig
from in_context_cache import GateTable, InContextCachePredictor, mix_logprobs, scan_targets
from learn import save_scored
from parts import DocumentCache, Gate, Mixture, OnlineMixture
import score
from write import Reader, write, write_steps


class ByteTokenizer:
    def __init__(self):
        self.bos = 0
        self.special = 1
        self.vocab = 128
        self.token_bytes = [0, 0] + [1] * 126

    def encode(self, texts, bos=False):
        rows = []
        for text in texts:
            ids = [b + 2 for b in text.encode("ascii")]
            rows.append([self.bos, *ids] if bos else ids)
        return rows

    def decode(self, ids):
        return bytes(tid - 2 for tid in ids if tid >= 2).decode("ascii")


def make_prompt(prompt_id, category, prefix_text, human_text, tokenizer, rest_extra=""):
    p_ids = tuple(tokenizer.encode([prefix_text], bos=True)[0])
    h_ids = tuple(tokenizer.encode([human_text])[0])
    rest_bytes = (human_text + rest_extra).encode("ascii")
    return Prompt(
        prompt_id=prompt_id,
        category=category,
        source=f"{category}/src",
        prefix_ids=p_ids,
        human_ids=h_ids,
        human_rest_bytes=rest_bytes,
    )


def small_model(vocab=64, seq_len=64):
    torch.manual_seed(0)
    model = GPT(GPTConfig(
        sequence_len=seq_len,
        vocab_size=vocab,
        n_layer=2,
        n_embd=32,
        short_window=8,
        train_length=16,
        head_group=16,
    ))
    model.init_weights()
    with torch.no_grad():
        for block in model.transformer.h:
            block.attn.c_proj.weight.normal_(0, 0.1)
            block.mlp.c_proj.weight.normal_(0, 0.1)
    return model.eval()


PROSE_A = (
    "In the autumn of 1894, a survey team crossed the northern ridge carrying barometers, copper wire, and "
    "notebooks filled with elevation readings. Each evening they compared their notes beside a smoky cedar fire "
    "and marked the river bends that diverged from earlier colonial maps. By November the pass had frozen solid, "
    "forcing the expedition to descend toward the timber valley where supply wagons waited beside the railway depot. "
    "The chief cartographer observed that limestone outcrops along the eastern slope shifted compass needles enough "
    "to explain decades of conflicting parish boundaries, while the botanist catalogued mosses thriving near hot springs."
)

PROSE_B = (
    "Modern municipal water systems rely on layered filtration beds, pressure regulators, and automated flow sensors "
    "to deliver clean drinking water across steep elevation changes. Whenever a main pipe loses pressure during winter "
    "thaws, dispatch engineers isolate the affected district using remote butterfly valves before sediment can enter "
    "residential lines. Routine acoustic inspections detect hairline fractures weeks before surface leaks appear, "
    "saving millions of liters annually and preventing pavement collapse under heavy commercial freight traffic."
)


def test_write_steps_matches_write_and_returns_exact_pre_sampling_log_probs():
    model = small_model()
    prompt = [0, 5, 9, 12]
    steps_cached = list(write_steps(model, prompt, 10, temperature=0.8, top_k=5,
                                    generator=torch.Generator().manual_seed(7), cached=True))
    steps_recomp = list(write_steps(model, prompt, 10, temperature=0.8, top_k=5,
                                    generator=torch.Generator().manual_seed(7), cached=False))
    written = list(write(model, prompt, 10, temperature=0.8, top_k=5,
                         generator=torch.Generator().manual_seed(7), cached=True))
    assert [t for t, _ in steps_cached] == written
    assert [t for t, _ in steps_recomp] == written
    read = list(prompt)
    for (tok_c, lp_c), (_, lp_r) in zip(steps_cached, steps_recomp):
        with torch.no_grad():
            expected = model(torch.tensor([read]))[0, -1].float()
        torch.testing.assert_close(lp_c, expected, atol=1e-5, rtol=0)
        torch.testing.assert_close(lp_r, expected, atol=1e-5, rtol=0)
        read.append(tok_c)


def test_deflate_bpb_separates_repetition_loops_from_prose_and_random_noise():
    assert deflate_bpb(b"") == 0.0
    prose = (PROSE_A + " " + PROSE_B).encode("ascii")[:800]
    prose_bpb = deflate_bpb(prose)

    char_loop = b"a" * len(prose)
    phrase_loop = (b"the quick brown fox " * 60)[: len(prose)]
    long_period_loop = (prose[:40] * 25)[: len(prose)]
    counter_loop = "".join(f"item {i}: value {i}\n" for i in range(100)).encode("ascii")[: len(prose)]
    rng = torch.Generator().manual_seed(0)
    random_bytes = bytes(torch.randint(32, 127, (len(prose),), generator=rng).tolist())

    assert deflate_bpb(char_loop) < prose_bpb * 0.1
    assert deflate_bpb(phrase_loop) < prose_bpb * 0.2
    assert deflate_bpb(long_period_loop) < prose_bpb * 0.3
    assert deflate_bpb(counter_loop) < prose_bpb * 0.7
    assert deflate_bpb(random_bytes) > prose_bpb * 1.3


def test_self_reinforcing_loop_predictor_looks_healthy_open_loop_but_collapses_closed_loop():
    tok = ByteTokenizer()
    prompts = [
        make_prompt("p1", "web", PROSE_A[:120], PROSE_A[120:376], tok, PROSE_A[376:]),
        make_prompt("p2", "papers", PROSE_B[:120], PROSE_B[120:376], tok, PROSE_B[376:]),
    ]
    vocab = tok.vocab
    corpus_ids = tok.encode([PROSE_A + " " + PROSE_B])[0]
    counts = torch.full((vocab, vocab), 0.05, dtype=torch.float64)
    for a, b in zip(corpus_ids[:-1], corpus_ids[1:]):
        counts[a, b] += 5.0
    counts[:, tok.bos] = 1e-6
    counts[:, tok.special] = 1e-6
    base_logp = torch.log(counts / counts.sum(dim=-1, keepdim=True)).float()

    class BigramModule(torch.nn.Module):
        def forward(self, idx):
            return base_logp[idx]

    gates = {
        f"{ob},{cb},{pb}": (0.0 if ob < 3 else (0.70 if ob == 3 else 0.98))
        for ob in range(1, 9) for cb in range(4) for pb in range(3)
    }
    gate_table = GateTable(max_order=8, max_weight=0.98, gates=gates, rate=0.0, init_bias=0.0)
    guarded = InContextCachePredictor(BigramModule(), bos=tok.bos, gate_table=gate_table, max_context=512).eval()

    def unguarded(idx):
        own = base_logp[idx]
        order, total, top, _, _, _, _ = scan_targets(idx, tok.bos, gate_table.max_order)
        lam = gate_table.weights_tensor(order, total, top)
        return mix_logprobs(idx, lam, own, tok.bos, gate_table.max_order)

    healthy = evaluate_prompts(guarded, tok, prompts, tokens=256, temperature=1.0, seed=0)
    looping = evaluate_prompts(unguarded, tok, prompts, tokens=256, temperature=1.0, seed=0)

    assert looping["summary"]["human_bpb"] == pytest.approx(healthy["summary"]["human_bpb"], rel=1e-5)
    assert healthy["summary"]["zlib_ratio"] > 0.85
    assert looping["summary"]["zlib_ratio"] < 0.60
    assert looping["summary"]["zlib_ratio_min"] < 0.50
    assert looping["summary"]["self_vs_human_bpb"] < healthy["summary"]["self_vs_human_bpb"] * 0.40
    assert looping["summary"]["max_logprob_norm_err"] < 1e-4


def test_late_onset_collapse_drops_self_bpb_late_ratio():
    tok = ByteTokenizer()
    prompt = make_prompt("p1", "web", PROSE_A[:64], PROSE_A[64:192], tok, PROSE_A[192:])
    vocab = tok.vocab
    letters = torch.zeros(vocab, dtype=torch.float64)
    letters[ord("a") + 2 : ord("z") + 3] = 1.0 / 26.0
    letters_lp = torch.log(letters.clamp_min(1e-30)).float()
    letters_lp = letters_lp - torch.logsumexp(letters_lp.double(), dim=-1).float()

    collapsed = torch.full((vocab,), 1e-4 / (vocab - 1), dtype=torch.float64)
    collapsed[ord("a") + 2] = 1.0 - 1e-4
    collapsed_lp = torch.log(collapsed).float()

    switch_pos = len(prompt.prefix_ids) - 1 + 64

    def late_collapsing_predictor(idx):
        T = idx.shape[1]
        rows = [letters_lp if t < switch_pos else collapsed_lp for t in range(T)]
        return torch.stack(rows, dim=0).unsqueeze(0)

    report = evaluate_prompts(late_collapsing_predictor, tok, [prompt], tokens=128, temperature=1.0, seed=0)
    s = report["summary"]
    assert s["self_bpb_first_half"] == pytest.approx(math.log2(26.0), rel=1e-2)
    assert s["self_bpb_second_half"] < 0.01
    assert s["self_bpb_late_ratio"] < 0.01
    assert s["zlib_ratio"] < 0.80


def test_off_manifold_noise_predictor_produces_high_zlib_ratio():
    tok = ByteTokenizer()
    prompt = make_prompt("p1", "web", PROSE_A[:120], PROSE_A[120:376], tok, PROSE_A[376:])
    printable_ids = tok.encode(["".join(chr(c) for c in range(32, 126))])[0]
    probs = torch.zeros(tok.vocab, dtype=torch.float64)
    probs[printable_ids] = 1.0 / len(printable_ids)
    lp = torch.log(probs.clamp_min(1e-30)).float()
    lp = lp - torch.logsumexp(lp.double(), dim=-1).float()

    report = evaluate_prompts(lambda x: lp.expand(*x.shape, -1), tok, [prompt], tokens=256, seed=0)
    assert report["summary"]["zlib_ratio"] > 1.35
    assert report["summary"]["self_bpb"] == pytest.approx(math.log2(len(printable_ids)), rel=1e-2)
    assert report["summary"]["max_logprob_norm_err"] < 1e-4


def test_early_eos_predictor_reports_eos_rate_without_dividing_by_zero():
    tok = ByteTokenizer()
    prompt = make_prompt("p1", "web", PROSE_A[:64], PROSE_A[64:128], tok, PROSE_A[128:])

    bos_probs = torch.full((tok.vocab,), 1e-6, dtype=torch.float64)
    bos_probs[tok.bos] = 1.0 - 1e-6 * (tok.vocab - 1)
    bos_lp = torch.log(bos_probs).float()

    report = evaluate_prompts(lambda x: bos_lp.expand(*x.shape, -1), tok, [prompt], tokens=64, temperature=0.0)
    s = report["summary"]
    assert s["eos_rate"] == 1.0
    assert s["mean_tokens_ratio"] == 0.0
    assert s["gen_tokens"] == 0
    assert s["gen_bytes"] == 0
    assert s["zlib_ratio"] is None
    assert s["self_bpb"] is None
    assert s["self_vs_human_bpb"] is None
    assert s["max_logprob_norm_err"] < 1e-4


def test_unnormalized_logits_are_flagged_by_max_logprob_norm_err():
    tok = ByteTokenizer()
    prompt = make_prompt("p1", "web", PROSE_A[:40], PROSE_A[40:72], tok, PROSE_A[72:])

    probs = torch.full((tok.vocab,), 1.0 / (tok.vocab - 2), dtype=torch.float64)
    probs[tok.bos] = 0.0
    probs[tok.special] = 0.0
    shifted_logits = (torch.log(probs.clamp_min(1e-30)) + 5.0).float()

    report = evaluate_prompts(lambda x: shifted_logits.expand(*x.shape, -1), tok, [prompt], tokens=32, seed=0)
    assert report["summary"]["max_logprob_norm_err"] == pytest.approx(5.0, rel=1e-4)
    assert report["summary"]["self_bpb"] == pytest.approx(math.log2(tok.vocab - 2), rel=1e-3)


def test_zero_byte_special_tokens_cannot_inflate_byte_denominator():
    tok = ByteTokenizer()
    prompt = make_prompt("p1", "web", PROSE_A[:40], PROSE_A[40:72], tok, PROSE_A[72:])
    probs = torch.full((tok.vocab,), 1e-6, dtype=torch.float64)
    probs[tok.special] = 1.0 - 1e-6 * (tok.vocab - 1)
    lp = torch.log(probs).float()

    report = evaluate_prompts(lambda x: lp.expand(*x.shape, -1), tok, [prompt], tokens=32, temperature=0.0)
    s = report["summary"]
    assert s["gen_tokens"] == 32
    assert s["gen_bytes"] == 0
    assert s["self_bpb"] is None
    assert s["gen_deflate_bpb"] is None
    assert s["zlib_ratio"] is None


def test_cached_recompute_and_sliding_window_parity_on_real_gpt_and_wrappers(monkeypatch):
    tok = ByteTokenizer()
    model = small_model(vocab=tok.vocab, seq_len=64)
    prompt = make_prompt("p1", "web", PROSE_A[:20], PROSE_A[20:44], tok, PROSE_A[44:120])
    corpus = tok.encode([PROSE_A + " " + PROSE_B])[0]
    c_index = CorpusIndex.of(corpus, tok.vocab, tok.bos, lowest=1, orders=4, discount=0.75)

    for predictor in (
        model,
        InContextCachePredictor(model, bos=tok.bos, gate_table=GateTable(max_order=4, max_weight=0.3), max_context=64),
        OnlineMixture(Mixture(model, [], Gate(32, [])), 0.3, corpus_indexes=[c_index], corpus_index_prior=0.2),
    ):
        assert Reader.of(predictor) is not None
        step_calls = 0
        orig_step = model.step

        def counting_step(*args, **kwargs):
            nonlocal step_calls
            step_calls += 1
            return orig_step(*args, **kwargs)

        monkeypatch.setattr(model, "step", counting_step)
        cached = evaluate_prompts(predictor, tok, [prompt], tokens=24, context=64, temperature=1.0, seed=3, cached=True)
        monkeypatch.setattr(model, "step", orig_step)
        assert step_calls > 0
        recomp = evaluate_prompts(predictor, tok, [prompt], tokens=24, context=64, temperature=1.0, seed=3, cached=False)
        assert cached["summary"]["gen_tokens"] == recomp["summary"]["gen_tokens"]
        assert cached["summary"]["human_bpb"] == pytest.approx(recomp["summary"]["human_bpb"], rel=1e-4)
        assert cached["summary"]["human_prompt_only_bpb"] == pytest.approx(
            recomp["summary"]["human_prompt_only_bpb"], rel=1e-4
        )
        assert cached["summary"]["self_bpb"] == pytest.approx(recomp["summary"]["self_bpb"], rel=1e-4)
        assert cached["summary"]["zlib_ratio"] == pytest.approx(recomp["summary"]["zlib_ratio"], rel=1e-4)
        assert cached["summary"]["max_logprob_norm_err"] < 1e-3

    online_multi = OnlineMixture(
        Mixture(model, [DocumentCache(tok.vocab, tok.bos)], Gate(32, [DocumentCache(tok.vocab, tok.bos)])),
        0.3,
        sharpness=(5.0,),
        prior=0.2,
    )
    for predictor in (model, online_multi):
        slid = evaluate_prompts(predictor, tok, [prompt], tokens=24, context=24, temperature=0.0, seed=0, cached=True)
        slid_recomp = evaluate_prompts(
            predictor, tok, [prompt], tokens=24, context=24, temperature=0.0, seed=0, cached=False
        )
        assert slid["summary"]["human_bpb"] == pytest.approx(slid_recomp["summary"]["human_bpb"], rel=1e-5)
        assert slid["summary"]["human_prompt_only_bpb"] == pytest.approx(
            slid_recomp["summary"]["human_prompt_only_bpb"], rel=1e-5
        )
        assert slid["summary"]["self_bpb"] == pytest.approx(slid_recomp["summary"]["self_bpb"], rel=1e-5)


def test_open_loop_scoring_matches_hand_computed_target_nlls():
    tok = ByteTokenizer()
    prompt = make_prompt("p1", "web", "abc", "defg", tok)
    target_ids = list(prompt.human_ids)
    chosen_probs = [0.5, 0.25, 0.125, 0.2]

    def position_specific_predictor(x):
        T = x.shape[1]
        out = []
        for t in range(T):
            p = torch.full((tok.vocab,), 1.0, dtype=torch.float64)
            step = t - (len(prompt.prefix_ids) - 1)
            if 0 <= step < len(target_ids):
                prob = chosen_probs[step]
                p.fill_((1.0 - prob) / (tok.vocab - 1))
                p[target_ids[step]] = prob
            else:
                p.fill_(1.0 / tok.vocab)
            out.append(torch.log(p).float())
        return torch.stack(out, dim=0).unsqueeze(0)

    report = evaluate_prompts(position_specific_predictor, tok, [prompt], tokens=4, temperature=0.0, seed=0)
    expected_human_bpb = sum(-math.log2(p) for p in chosen_probs) / 4.0
    assert report["summary"]["human_bpb"] == pytest.approx(expected_human_bpb, rel=1e-5)
    assert report["summary"]["human_prompt_only_bpb"] == pytest.approx(expected_human_bpb, rel=1e-5)


def test_zlib_ratio_matches_strict_common_byte_length_when_gen_exceeds_human():
    tok = ByteTokenizer()
    prompt = make_prompt("p1", "web", PROSE_A[:32], "a" * 16, tok)
    probs = torch.full((tok.vocab,), 1e-6, dtype=torch.float64)
    probs[ord("a") + 2] = 1.0 - 1e-6 * (tok.vocab - 1)
    lp = torch.log(probs).float()

    report = evaluate_prompts(lambda x: lp.expand(*x.shape, -1), tok, [prompt], tokens=128, temperature=0.0)
    s = report["summary"]
    assert s["gen_bytes"] == 128
    assert s["zlib_paired_prompts"] == 1
    assert s["zlib_truncated_prompts"] == 1
    assert s["zlib_ratio"] == pytest.approx(1.0, rel=1e-6)
    assert s["gen_deflate_bpb"] < s["gen_matched_deflate_bpb"]


def test_adaptive_predictor_self_vs_human_bpb_uses_matching_prompt_only_policy():
    tok = ByteTokenizer()
    prompt = make_prompt("p1", "web", "ab", "aaaa", tok)
    a_id = ord("a") + 2

    class BaseConst(torch.nn.Module):
        def forward(self, idx):
            p = torch.full((tok.vocab,), 0.4 / (tok.vocab - 1), dtype=torch.float64)
            p[a_id] = 0.6
            lp = torch.log(p).float()
            return lp.expand(*idx.shape, -1)

    ic = InContextCachePredictor(BaseConst(), bos=tok.bos, gate_table=GateTable(max_order=4, max_weight=0.55)).eval()
    report = evaluate_prompts(ic, tok, [prompt], tokens=4, temperature=0.0)
    s = report["summary"]
    assert s["self_bpb"] == pytest.approx(s["human_prompt_only_bpb"], rel=1e-5)
    assert s["self_vs_human_bpb"] == pytest.approx(1.0, rel=1e-5)
    assert s["human_bpb"] < s["human_prompt_only_bpb"]


def test_paired_bpb_and_equal_weight_late_ratio_resist_eos_and_length_skew():
    tok = ByteTokenizer()
    p_short = make_prompt("p1", "web", "xyz", "aaa", tok)
    p_long = make_prompt("p2", "web", "uvw", "bbbb", tok)
    p_eos = make_prompt("p3", "web", "rst", "cccc", tok)

    a_id, b_id = ord("a") + 2, ord("b") + 2
    p_easy = torch.full((tok.vocab,), 0.5 / (tok.vocab - 1), dtype=torch.float64)
    p_easy[a_id] = 0.5
    lp_easy = torch.log(p_easy).float()

    p_hard = torch.full((tok.vocab,), 0.875 / (tok.vocab - 1), dtype=torch.float64)
    p_hard[b_id] = 0.125
    lp_hard = torch.log(p_hard).float()

    p_stop = torch.full((tok.vocab,), 1e-6, dtype=torch.float64)
    p_stop[tok.bos] = 1.0 - 1e-6 * (tok.vocab - 1)
    lp_stop = torch.log(p_stop).float()

    x_first, u_first = ord("x") + 2, ord("u") + 2

    def router_predictor(idx):
        first = int(idx[0, 1].item())
        T = idx.shape[1]
        if first == x_first:
            rows = [lp_easy if t < len(p_short.prefix_ids) + 2 else lp_stop for t in range(T)]
            return torch.stack(rows, dim=0).unsqueeze(0)
        if first == u_first:
            return lp_hard.expand(*idx.shape, -1)
        return lp_stop.expand(*idx.shape, -1)

    two = evaluate_prompts(router_predictor, tok, [p_short, p_long], tokens=4, temperature=0.0)
    assert two["per_prompt"][0]["gen_tokens"] == 3
    assert two["per_prompt"][1]["gen_tokens"] == 4
    assert two["summary"]["self_bpb_late_ratio"] == pytest.approx(1.0, rel=1e-5)

    three = evaluate_prompts(router_predictor, tok, [p_short, p_long, p_eos], tokens=4, temperature=0.0)
    assert three["summary"]["self_vs_human_bpb"] == pytest.approx(1.0, rel=1e-5)
    assert three["summary"]["zero_byte_rate"] == pytest.approx(1.0 / 3.0, rel=1e-5)


def test_zero_prob_targets_and_non_finite_distributions_produce_strict_json():
    tok = ByteTokenizer()
    prompt = make_prompt("p1", "web", "ab", "cd", tok)
    a_id = ord("a") + 2

    zero_target_lp = torch.full((tok.vocab,), float("-inf"))
    zero_target_lp[a_id] = 0.0
    rep = evaluate_prompts(lambda x: zero_target_lp.expand(*x.shape, -1), tok, [prompt], tokens=4, temperature=0.0)
    s = rep["summary"]
    assert s["zero_prob_targets"] == 2
    assert s["non_finite_steps"] == 0
    assert s["human_bpb"] is None
    assert s["self_vs_human_bpb"] is None
    json.dumps(rep, allow_nan=False)

    nan_lp = torch.full((tok.vocab,), float("nan"))
    rep_nan = evaluate_prompts(lambda x: nan_lp.expand(*x.shape, -1), tok, [prompt], tokens=4, temperature=1.0)
    assert rep_nan["summary"]["non_finite_steps"] >= 1
    assert rep_nan["summary"]["max_logprob_norm_err"] is None
    json.dumps(rep_nan, allow_nan=False)


def test_top_k_respects_exact_k_under_ties_and_rejects_out_of_range_top_k():
    tok = ByteTokenizer()
    tied_lp = torch.full((tok.vocab,), -math.log(tok.vocab))
    drawn = list(write(lambda x: tied_lp.expand(*x.shape, -1), [0], 40, top_k=1,
                       generator=torch.Generator().manual_seed(0)))
    assert len(set(drawn)) == 1

    prompt = make_prompt("p1", "web", "ab", "cd", tok)
    with pytest.raises(ValueError, match="exceeds vocabulary size"):
        evaluate_prompts(lambda x: tied_lp.expand(*x.shape, -1), tok, [prompt], tokens=4, top_k=tok.vocab + 1)


def test_duplicate_documents_are_skipped_in_paloma_and_text_selection(tmp_path):
    tok = ByteTokenizer()
    stories = tmp_path / "dup.txt"
    stories.write_text("<|endoftext|>".join([PROSE_A, PROSE_A, PROSE_B]) + "<|endoftext|>", encoding="utf-8")
    selected = select_text_prompts(stories, tok, prompts=2, prefix_tokens=24, tokens=32)
    assert len(selected) == 2
    assert selected[0].prefix_ids != selected[1].prefix_ids
    with pytest.raises(ValueError, match="found only 2 unique"):
        select_text_prompts(stories, tok, prompts=3, prefix_tokens=24, tokens=32)


def test_cli_rejects_same_out_paths_remote_corpus_index_and_zero_discount(tmp_path, monkeypatch):
    same = str(tmp_path / "same.json")
    for bad_argv in (
        ["generation_check.py", "pt", "--out", same, "--samples-out", same],
        ["generation_check.py", "pt", "--corpus-indexes", "web@127.0.0.1:9000"],
        ["generation_check.py", "pt", "--corpus-indexes", "runs/web", "--corpus-index-discount", "0"],
        ["generation_check.py", "pt", "--in-context-cache-rate", "1.0"],
        ["generation_check.py", "pt", "--in-context-cache-bias", "-0.5"],
    ):
        monkeypatch.setattr(sys, "argv", bad_argv)
        with pytest.raises(SystemExit) as exc:
            generation_check.main()
        assert exc.value.code == 2


def test_select_paloma_prompts_stratifies_across_categories_and_skips_short_domains(tmp_path):
    tok = ByteTokenizer()
    texts_dir = tmp_path / "paloma" / "texts"

    def write_gz(rel_path, docs):
        path = texts_dir / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(path, "wt", encoding="utf-8") as f:
            for d in docs:
                f.write(json.dumps({"text": d}) + "\n")

    long_doc = lambda tag: f"[{tag}] " + (PROSE_A + " " + PROSE_B)
    write_gz("c4_en/val.jsonl.gz", [long_doc("c4-1"), long_doc("c4-2")])
    write_gz("wikitext_103/val.jsonl.gz", [long_doc("wiki-1")])
    write_gz("redpajama/val_arxiv.jsonl.gz", [long_doc("arxiv-1")])
    write_gz("twitterAAE_HELM_fixed/val_AA.jsonl.gz", ["short tweet"] * 50)
    write_gz("redpajama/val_stackexchange.jsonl.gz", [long_doc("se-1")])
    write_gz("dolma-v1_5/val_books.jsonl.gz", [long_doc("book-1")])
    write_gz("ptb/val.jsonl.gz", [long_doc("ptb-1")])

    selected = select_paloma_prompts(tmp_path / "paloma", tok, prompts=6, prefix_tokens=32, tokens=64)
    assert len(selected) == 6
    assert [p.category for p in selected] == ["web", "encyclopedia", "papers", "posts", "books", "news"]
    assert all(len(p.prefix_ids) == 33 and p.prefix_ids[0] == tok.bos for p in selected)
    assert all(len(p.human_ids) == 64 for p in selected)
    assert select_paloma_prompts(tmp_path / "paloma", tok, prompts=6, prefix_tokens=32, tokens=64) == selected

    with pytest.raises(ValueError, match="found only"):
        select_paloma_prompts(tmp_path / "paloma", tok, prompts=20, prefix_tokens=32, tokens=64)


def test_select_text_prompts_skips_short_documents_and_validates_count(tmp_path):
    tok = ByteTokenizer()
    path = tmp_path / "stories.txt"
    docs = ["too short", PROSE_A, "also short", PROSE_B]
    path.write_text("<|endoftext|>".join(docs) + "<|endoftext|>", encoding="utf-8")

    selected = select_text_prompts(path, tok, prompts=2, prefix_tokens=32, tokens=64)
    assert len(selected) == 2
    assert all(p.category == "text" for p in selected)
    assert tok.decode(selected[0].prefix_ids[1:]) == PROSE_A[:32]
    assert tok.decode(selected[0].human_ids) == PROSE_A[32:96]

    with pytest.raises(ValueError, match="found only"):
        select_text_prompts(path, tok, prompts=3, prefix_tokens=32, tokens=64)


def test_cli_outputs_valid_json_summary_report_and_samples(tmp_path, monkeypatch, capsys):
    tok = ByteTokenizer()
    model = small_model(vocab=tok.vocab, seq_len=128)
    gate = Gate(32, [])
    point = tmp_path / "point"
    point.mkdir()
    save_scored(point, model, [], gate, shared=False, kind="ours", hours=1.0, cooldown=0.0)
    monkeypatch.setattr(score.Tokenizer, "load", lambda path: tok)

    stories = tmp_path / "stories.txt"
    stories.write_text(PROSE_A + "<|endoftext|>" + PROSE_B + "<|endoftext|>", encoding="utf-8")
    out_json = tmp_path / "report.json"
    samples_jsonl = tmp_path / "samples.jsonl"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generation_check.py",
            str(point),
            "--text",
            str(stories),
            "--prompts",
            "2",
            "--prefix-tokens",
            "24",
            "--tokens",
            "32",
            "--context",
            "128",
            "--out",
            str(out_json),
            "--samples-out",
            str(samples_jsonl),
        ],
    )
    generation_check.main()

    stdout_data = json.loads(capsys.readouterr().out)
    assert stdout_data["summary"]["prompts"] == 2
    assert stdout_data["meta"]["model"] == "ours"
    assert "zlib_ratio" in stdout_data["summary"]

    saved_report = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(saved_report["per_prompt"]) == 2
    assert "prefix_text" in saved_report["per_prompt"][0]

    sample_lines = [json.loads(line) for line in samples_jsonl.read_text(encoding="utf-8").splitlines()]
    assert len(sample_lines) == 2
    assert sample_lines[0]["prefix_text"] == PROSE_A[:24]
    assert sample_lines[0]["human_text"] == PROSE_A[24:56]


def test_cli_supports_online_ic(tmp_path, monkeypatch, capsys):
    tok = ByteTokenizer()
    model = small_model(vocab=tok.vocab, seq_len=128)
    point = tmp_path / "point"
    point.mkdir()
    save_scored(point, model, [], Gate(32, []), shared=False, kind="ours", hours=1.0, cooldown=0.0)
    monkeypatch.setattr(score.Tokenizer, "load", lambda path: tok)

    stories = tmp_path / "stories.txt"
    stories.write_text(PROSE_A + "<|endoftext|>" + PROSE_B + "<|endoftext|>", encoding="utf-8")

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generation_check.py",
            str(point),
            "--text",
            str(stories),
            "--prompts",
            "2",
            "--prefix-tokens",
            "24",
            "--tokens",
            "32",
            "--context",
            "128",
            "--in-context-cache",
            "--in-context-cache-rate",
            "2.0",
            "--in-context-cache-bias",
            "-1.0",
        ],
    )
    generation_check.main()
    stdout_data = json.loads(capsys.readouterr().out)
    assert stdout_data["summary"]["prompts"] == 2
    assert stdout_data["summary"]["max_logprob_norm_err"] < 1e-4
    assert stdout_data["summary"]["non_finite_steps"] == 0
    meta = stdout_data["meta"]
    assert meta["in_context_cache"] is True
    assert meta["in_context_cache_rate"] == 2.0
    assert meta["in_context_cache_bias"] == -1.0
    assert "in_context_cache_cal" not in meta


def test_cli_supports_online_ic_with_residual_calibration(tmp_path, monkeypatch, capsys):
    tok = ByteTokenizer()
    model = small_model(vocab=tok.vocab, seq_len=128)
    point = tmp_path / "point"
    point.mkdir()
    save_scored(point, model, [], Gate(32, []), shared=False, kind="ours", hours=1.0, cooldown=0.0)
    monkeypatch.setattr(score.Tokenizer, "load", lambda path: tok)

    stories = tmp_path / "stories.txt"
    stories.write_text(PROSE_A + "<|endoftext|>" + PROSE_B + "<|endoftext|>", encoding="utf-8")

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generation_check.py",
            str(point),
            "--text",
            str(stories),
            "--prompts",
            "2",
            "--prefix-tokens",
            "24",
            "--tokens",
            "32",
            "--context",
            "128",
            "--in-context-cache",
            "--in-context-cache-cal",
        ],
    )
    generation_check.main()
    cached_out = json.loads(capsys.readouterr().out)
    assert cached_out["summary"]["prompts"] == 2
    assert cached_out["summary"]["max_logprob_norm_err"] < 1e-4
    assert cached_out["summary"]["non_finite_steps"] == 0
    assert cached_out["meta"]["in_context_cache"] is True
    assert cached_out["meta"]["in_context_cache_cal"] == 0.25

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generation_check.py",
            str(point),
            "--text",
            str(stories),
            "--prompts",
            "2",
            "--prefix-tokens",
            "24",
            "--tokens",
            "32",
            "--context",
            "128",
            "--in-context-cache",
            "--in-context-cache-cal",
            "0.25",
            "--recompute",
        ],
    )
    generation_check.main()
    recomp_out = json.loads(capsys.readouterr().out)
    assert cached_out["summary"]["human_bpb"] == recomp_out["summary"]["human_bpb"]
    assert cached_out["summary"]["self_bpb"] == recomp_out["summary"]["self_bpb"]
    assert cached_out["summary"]["zlib_ratio"] == recomp_out["summary"]["zlib_ratio"]
