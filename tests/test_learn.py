import argparse
import copy
import dataclasses
import gc
import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import torch.nn.functional as F

from corpus_index import CorpusIndex
from gpt import GPT, GPTConfig
from helpers import told
from learn import (FINDING_GROUPS, MODEL_FINDINGS, Lookahead, RowAdagrad, SourceProjection, batch_losses, build,
                   chosen_findings, cooling_scale, keep, load_scored, next_point, parse_mix, planned_scale, save_scored,
                   set_rates, skyladder_window, spread)
from original import OriginalConfig, OriginalGPT
from parts import PARTS, Gate, mix, part_outputs
from score import point_parts
from test_mixing import small_mixture


def test_measurements_come_at_the_listed_hours_then_at_a_fixed_interval():
    hours = lambda after: next_point([0.5, 1, 2], 4, after * 3600) / 3600
    assert [hours(-1), hours(0.5), hours(1.5), hours(2), hours(6)] == [0.5, 1, 2, 6, 10]


def test_a_cooling_copys_rates_fall_in_a_straight_line_or_as_one_minus_the_square_root():
    assert [cooling_scale(done) for done in (0.0, 0.25, 1.0, 1.5)] == [1.0, 0.75, 0.0, 0.0]
    assert [cooling_scale(done, "sqrt") for done in (0.0, 0.25, 1.0)] == [1.0, 0.5, 0.0]
    assert cooling_scale(0.5, "sqrt") < cooling_scale(0.5)   # the square root falls faster at first


def test_a_planned_runs_rates_fall_to_zero_over_its_hours_and_an_unplanned_runs_stay():
    assert [planned_scale(seconds, None) for seconds in (0.0, 7200.0)] == [1.0, 1.0]
    assert [planned_scale(seconds, 2.0) for seconds in (0.0, 1800.0, 3600.0, 7200.0, 9000.0)] == [
        1.0, 0.75, 0.5, 0.0, 0.0]
    assert planned_scale(1800.0, 2.0, "sqrt") == 0.5


def test_the_optimizers_learn_at_a_share_of_their_peak_rates_and_muon_decays_its_weights_as_told():
    model = GPT(GPTConfig(sequence_len=64, vocab_size=64, n_layer=2, n_embd=32, short_window=8, train_length=16,
                          head_group=16))
    optimizer = model.setup_optimizer(unembedding_lr=0.004, embedding_lr=0.3, matrix_lr=0.02, weight_decay=0.2,
                                      adam_betas=(0.8, 0.95), scalar_lr=0.5)
    table = RowAdagrad(torch.zeros(4, 2), 0.1)
    gate = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=1e-3)
    set_rates(optimizer, {"table": table}, gate, 1e-3, 0.5, 0.05)
    assert all(group["lr"] == group["initial_lr"] * 0.5 for group in optimizer.param_groups)
    assert {group["weight_decay"] for group in optimizer.param_groups if group["kind"] == "muon"} == {0.05}
    assert table.lr == 0.05 and table.peak == 0.1 and gate.param_groups[0]["lr"] == 5e-4
    set_rates(optimizer, {"table": table}, None, 1e-3, 1.0, 0.2)   # and back at the peak, without a gate
    assert all(group["lr"] == group["initial_lr"] for group in optimizer.param_groups) and table.lr == 0.1


def test_a_hashed_mlps_blocks_decay_by_as_much_a_step_as_muons_matrices_at_any_rate():
    model = GPT(GPTConfig(sequence_len=64, vocab_size=64, n_layer=2, n_embd=32, short_window=8, train_length=16,
                          head_group=16, mlp="swiglu", mlp_blocks=4))
    optimizer = model.setup_optimizer(unembedding_lr=0.004, embedding_lr=0.3, matrix_lr=0.02, weight_decay=0.2,
                                      adam_betas=(0.8, 0.95), scalar_lr=0.5)
    for rate, weight_decay in ((1.0, 0.2), (0.5, 0.05)):
        set_rates(optimizer, {}, None, 1e-3, rate, weight_decay)
        decays = {group["kind"]: group["lr"] * group["weight_decay"] for group in optimizer.param_groups
                  if group["kind"] in ("muon", "block_adamw")}
        assert decays["block_adamw"] == pytest.approx(decays["muon"]) == pytest.approx(0.02 * rate * weight_decay)


def test_a_mix_lists_sources_with_their_weights():
    assert parse_mix(["fineweb-edu:2", "common-pile"]) == [("fineweb-edu", 2), ("common-pile", 1)]


def test_the_gate_learns_from_the_mixture_and_the_model_from_its_own_loss_or_for_a_share_from_the_mixtures():
    torch.manual_seed(1)
    x, y = torch.randint(1, 64, (2, 16)), torch.randint(1, 64, (2, 16))

    def fresh():  # the same model, parts and gate every time (the match part counts what it reads)
        mixture = small_mixture()
        return mixture.model.train(), mixture.gate, mixture.parts

    def learned(mixture_loss):
        model, gate, parts = fresh()
        own, mixed, log_weights, objective = batch_losses(model, gate, parts, x, y, mixture_loss)
        objective.backward()
        return [p.grad for p in model.parameters()], [p.grad for p in gate.parameters()]

    def expected(loss_of):
        model, gate, parts = fresh()
        losses, hidden = model(x, y, reduction="none", hidden=True)
        outputs = part_outputs(parts, x, y)
        log_weights = gate(hidden.detach(), [feature for _, feature in outputs])
        loss = loss_of(losses, log_weights, [log_probs for log_probs, _ in outputs])
        return torch.autograd.grad(loss, [*model.parameters(), *gate.parameters()], allow_unused=True)

    log_probs = lambda losses: -losses.view(y.shape)
    own = expected(lambda losses, log_weights, theirs: losses.mean())[:-len(learned(0.0)[1])]
    shared = expected(lambda losses, log_weights, theirs: -mix(log_weights.detach(), [log_probs(losses)] + theirs)
                      .mean())[:len(own)]
    gates = expected(lambda losses, log_weights, theirs: -mix(log_weights, [log_probs(losses).detach()] + theirs)
                     .mean())[len(own):]
    for share in (0.0, 0.25, 1.0):
        model_gradients, gate_gradients = learned(share)
        for got, alone, mixture in zip(model_gradients, own, shared):
            assert torch.allclose(got, (1 - share) * alone + share * mixture, atol=1e-6)
        for got, wanted in zip(gate_gradients, gates):  # whatever the model learns from
            assert torch.allclose(got, wanted, atol=1e-6)
    assert any(not torch.allclose(alone, mixture, atol=1e-4) for alone, mixture in zip(own, shared))


def test_a_corpus_index_predicts_beside_the_model_as_a_part_that_the_gate_weighs_under_its_name():
    torch.manual_seed(1)
    x = torch.randint(1, 64, (2, 16))
    x[:, 0] = 0
    y = torch.cat([x[:, 1:], torch.randint(1, 64, (2, 1))], 1)
    mixture = small_mixture()
    corpus_index = CorpusIndex.of(x.flatten().tolist(), 64, 0)   # a corpus that holds the rows themselves
    corpus_index.name = "rows"
    parts = [*mixture.parts, corpus_index]
    gate = Gate(32, parts)
    with torch.no_grad():
        gate.logits["rows"].bias.fill_(2.0)   # a gate that has come to trust the corpus index
    without = batch_losses(mixture.model.train(), mixture.gate, mixture.parts, x, y)[1]
    own, mixed, log_weights, objective = batch_losses(mixture.model, gate, parts, x, y)
    assert log_weights.shape == (2, 16, 1 + len(parts)) and torch.isfinite(objective)
    assert mixed < without - 0.5   # the corpus index knows what follows in its own corpus
    objective.backward()
    assert gate.logits["rows"].weight.grad.abs().sum() > 0


def test_a_points_parts_are_built_by_name_and_its_corpus_indexes_are_those_given():
    corpus_index = CorpusIndex.of([0, 1, 2, 3], 64, 0)
    corpus_index.name = "web"
    parts = point_parts(["cache", "web", "match"], 64, 0, [corpus_index])
    assert [part.name for part in parts] == ["cache", "web", "match"] and parts[1] is corpus_index
    assert [part.name for part in point_parts(["cache", "web", "match"], 64, 0)] == ["cache", "match"]


@pytest.mark.parametrize("shared", [True, False], ids=["averaged", "cooled"])
def test_a_point_gives_back_the_weights_it_scored(tmp_path, shared):
    torch.manual_seed(0)
    model = GPT(GPTConfig(sequence_len=64, vocab_size=64, n_layer=2, n_embd=32, short_window=8, train_length=16,
                          head_group=16, ngram_orders=(2,), ngram_rows=128, pair_buckets=(61, 67)))
    model.init_weights()
    part = PARTS["match"](64, 0)
    with torch.no_grad():
        model.ngrams[0].weight.normal_()  # tables and counts that the run has learned
        model.pairs.weight.normal_()
    part.hits += 2
    part.trials += 3
    torch.save(dict(model=model.state_dict(), part_states={part.name: part.state_dict()}), tmp_path / "checkpoint.pt")
    with torch.no_grad():  # the scored dense weights differ from the checkpoint's
        for parameter in model.dense_parameters():
            parameter.add_(1.0)
        if not shared:  # and a cooldown trains the tables and counts on as well
            model.ngrams[0].weight.add_(1.0)
            model.pairs.weight.add_(1.0)
            part.hits += 1
    save_scored(tmp_path, model, [part], Gate(32, [part]), shared=shared, kind="ours", hours=1.0, cooldown=0.0)
    saved = load_scored(tmp_path)
    assert (saved["kind"], saved["parts"], saved["hours"]) == ("ours", ["match"], 1.0)
    assert saved["model"].keys() == model.state_dict().keys()
    assert all(torch.equal(saved["model"][name], value) for name, value in model.state_dict().items())
    assert torch.equal(saved["part_states"]["match"]["hits"], part.hits)


def test_a_point_that_reads_suggestions_opens_the_corpus_index_it_learned_with(tmp_path, monkeypatch):
    import types

    import numpy as np

    import score
    from corpus_index import suffix_array
    torch.manual_seed(0)
    text = np.ascontiguousarray(np.asarray([0] + list(range(1, 30)) * 3, dtype=np.uint16)[::-1])
    (tmp_path / "index").mkdir()
    text.tofile(tmp_path / "index" / "text.bin")
    suffix_array(text).tofile(tmp_path / "index" / "suffixes.bin")
    model = GPT(GPTConfig(sequence_len=64, vocab_size=64, n_layer=2, n_embd=32, short_window=8, train_length=16,
                          head_group=16, index_suggestions=True))
    model.init_weights()
    with torch.no_grad():
        model.suggested.weight.normal_()   # a table that has learned
    model.suggest = CorpusIndex.load(tmp_path / "index", 64, 0).suggest
    (tmp_path / "point").mkdir()
    save_scored(tmp_path / "point", model, [], Gate(32, []), shared=False, kind="ours", hours=1.0, cooldown=0.0,
                index_suggestions=str(tmp_path / "index"))
    monkeypatch.setattr(score.Tokenizer, "load", lambda path: types.SimpleNamespace(vocab=64, bos=0))
    _, loaded, _, _, _ = score.load_point(tmp_path / "point")
    x = torch.tensor([[0] + list(range(1, 30))])
    assert torch.allclose(loaded(x), model(x), atol=1e-6)
    (tmp_path / "index" / "suffixes.bin").unlink()
    with pytest.raises(FileNotFoundError):
        score.load_point(tmp_path / "point")   # the corpus index it learned with is gone


def test_the_later_hybrids_recipe_builds_the_loops_model_with_the_changes_within_its_layers_inputs_and_mixers():
    settings = dict(width=256, layers=4, window_pattern=None, long_window=0, ngram_orders=[], ngram_rows=0,
                    ngram_width=0, match_table=0, state_heads=0, state_keys=256, state_dims=16)
    model = build("hybrid-pairs", 8192, argparse.Namespace(**settings))
    fields = [MODEL_FINDINGS[name][0] for name in FINDING_GROUPS["layers"] + FINDING_GROUPS["inputs"]]
    assert all(getattr(model.config, field) for field in fields) and model.config.mixers == "MAMA"
    loop = GPT(dataclasses.replace(model.config, mixers="CACA", **dict.fromkeys(fields, False)))
    weights = list(loop.parameters())
    assert (sum(weight.numel() for weight in weights), len(weights)) == (75_792_408, 51)  # as dfc078c reports
    assert model.config.n_head == 1 and model.windows == [1024] * 4


def test_the_original_model_caps_its_logits_and_its_two_outputs_agree():
    torch.manual_seed(0)
    model = OriginalGPT(OriginalConfig(sequence_len=32, vocab_size=64, n_layer=4, n_head=2, n_kv_head=2, n_embd=64,
                                       chunk_above=8))
    model.init_weights()
    with torch.no_grad():
        model.lm_head.weight.normal_(0, 10.0)  # logits far beyond the cap
        for block in model.transformer.h:
            block.attn.c_proj.weight.normal_(0, 0.1)
            block.mlp.c_proj.weight.normal_(0, 0.1)
    x, y = torch.randint(0, 64, (2, 20)), torch.randint(0, 64, (2, 20))
    logp = model(x)
    assert torch.allclose(logp.exp().sum(-1), torch.ones(2, 20), atol=1e-5)
    assert (logp.max(-1).values - logp.min(-1).values).max() <= 30 + 1e-4  # logits within [-15, 15]
    assert math.isclose(model(x, y).item(), F.nll_loss(logp.view(-1, 64), y.view(-1)).item(), rel_tol=1e-5)


def test_the_original_windows_halve_the_context_except_every_fourth_and_last_layer():
    model = OriginalGPT(OriginalConfig(sequence_len=2048, vocab_size=64, n_layer=8, n_head=1, n_kv_head=1, n_embd=128))
    assert model.windows == [1024, 1024, 1024, 2048, 1024, 1024, 1024, 2048]


def test_the_original_models_depth_sets_its_width_as_the_original_does():
    from argparse import Namespace
    from learn import build
    sizes = {depth: build("original", 8192, Namespace(depth=depth)) for depth in (2, 8)}
    assert (sizes[2].config.n_embd, sizes[2].config.n_head) == (128, 1)
    assert (sizes[8].config.n_embd, sizes[8].config.n_head) == (512, 4)
    assert sum(p.numel() for p in sizes[2].parameters()) == 3_538_980
    assert sum(p.numel() for p in sizes[8].parameters()) == 50_332_176


def test_a_kept_checkpoint_stays_as_it_was_when_a_later_one_replaces_the_file_and_takes_no_second_copys_room(tmp_path):
    checkpoint, kept = tmp_path / "checkpoint.pt", tmp_path / "point" / "checkpoint.pt"
    kept.parent.mkdir()
    checkpoint.write_text("as measured")
    keep(str(checkpoint), str(kept))
    assert kept.stat().st_ino == checkpoint.stat().st_ino   # one file under two names
    (tmp_path / "checkpoint.pt.part").write_text("later")   # as the run saves on: a new file takes the name
    (tmp_path / "checkpoint.pt.part").replace(checkpoint)
    assert kept.read_text() == "as measured" and checkpoint.read_text() == "later"
    keep(str(checkpoint), str(kept))   # the point measured again
    assert kept.read_text() == "later"


def test_findings_are_chosen_by_name_or_by_group_in_one_order():
    assert chosen_findings(["lookahead", "optimizer"]) == ["muon-beta2", "source-projection", "lookahead"]
    assert chosen_findings([]) == []
    with pytest.raises(ValueError):
        chosen_findings(["no-such-finding"])


def test_muon_learns_from_the_sum_of_the_microbatches_gradients_with_their_conflicts_projected_apart():
    model = GPT(GPTConfig(sequence_len=64, vocab_size=64, n_layer=2, n_embd=32, short_window=8, train_length=16,
                          head_group=16))
    optimizer = model.setup_optimizer(unembedding_lr=0.004, embedding_lr=0.3, matrix_lr=0.02, weight_decay=0.0,
                                      adam_betas=(0.8, 0.95), scalar_lr=0.5)
    projection = SourceProjection(model, optimizer, 2)
    weight = model.transformer.h[0].mlp.c_fc.weight
    other = model.lm_head.router.weight  # learns by Adam: its gradients add up as before
    agreeing = torch.randn_like(weight)
    for micro, (direction, sign) in enumerate([(agreeing, 1.0), (agreeing, 1.0)]):
        for p in projection.params:
            p.grad = torch.zeros_like(p)
        weight.grad = direction.clone()
        other.grad = sign * torch.ones_like(other) if micro == 0 else other.grad + sign * torch.ones_like(other)
        projection.capture(micro)
    projection.finish()
    assert torch.allclose(weight.grad, 2 * agreeing) and torch.equal(other.grad, 2 * torch.ones_like(other))
    for micro, direction in enumerate([agreeing, -agreeing]):  # opposed: each loses the part against the other
        for p in projection.params:
            p.grad = torch.zeros_like(p)
        weight.grad = direction.clone()
        projection.capture(micro)
    projection.finish()
    assert torch.allclose(weight.grad, torch.zeros_like(weight), atol=1e-5)


def test_microbatches_spread_over_threads_give_the_loss_and_gradients_of_one_thread_learning_them_in_turn():
    torch.manual_seed(0)
    model = GPT(GPTConfig(sequence_len=64, vocab_size=64, n_layer=2, n_embd=32, short_window=8, train_length=16,
                          head_group=16, pair_buckets=(64,)))
    model.init_weights()
    microbatches = [(torch.randint(64, (2, 16)), torch.randint(64, (2, 16))) for _ in range(3)]
    in_turn = 0.0
    for x, y in microbatches:
        loss = model(x, y) / len(microbatches)
        loss.backward()
        in_turn += loss.item()
    expected = {name: weight.grad.to_dense().clone() for name, weight in model.named_parameters()
                if weight.grad is not None}
    model.zero_grad(set_to_none=True)
    threads = torch.get_num_threads()
    with ThreadPoolExecutor(3) as pool:
        total = spread(model, microbatches, pool, 1)
    torch.set_num_threads(threads)
    gradients = {name: weight.grad.to_dense() for name, weight in model.named_parameters() if weight.grad is not None}
    assert total == pytest.approx(in_turn) and gradients.keys() == expected.keys() and "pairs.weight" in gradients
    assert all(torch.allclose(gradients[name], expected[name], atol=1e-7) for name in expected)


def test_lookahead_brings_the_weights_halfway_back_every_five_updates_and_keeps_its_place_in_a_checkpoint():
    weight = torch.nn.Parameter(torch.zeros(3))
    lookahead = Lookahead([weight])
    for _ in range(4):
        with torch.no_grad():
            weight.add_(1.0)
        lookahead.step()
    saved = copy.deepcopy(lookahead.state_dict())   # as a checkpoint keeps it
    with torch.no_grad():
        weight.add_(1.0)
    lookahead.step()   # the fifth: halfway between where it was (0) and where it went (5)
    assert torch.equal(weight.detach(), torch.full((3,), 2.5))
    resumed = Lookahead([torch.nn.Parameter(torch.full((3,), 4.0))])
    resumed.load_state_dict(saved)
    resumed.synchronize()   # four updates since the last step: halfway from 0 to 4
    assert torch.equal(resumed.parameters[0].detach(), torch.full((3,), 2.0))


def test_the_layer_findings_build_into_the_model_and_a_point_gives_them_back(tmp_path, monkeypatch):
    import types

    import score
    settings = dict(width=64, layers=2, window_pattern=None, long_window=0, ngram_orders=[], ngram_rows=0,
                    ngram_width=0, match_table=0, state_heads=0, state_keys=256, state_dims=16, findings=["layers"])
    torch.manual_seed(0)
    model = build("hybrid-pairs", 512, argparse.Namespace(**settings))
    model.init_weights()
    assert model.config.attention_local and model.config.branch_tanh and model.config.head_slope
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(torch.randn_like(parameter) * 0.01)
    save_scored(tmp_path, model, [], Gate(64, []), shared=False, kind="hybrid-pairs", hours=1.0, cooldown=0.0)
    monkeypatch.setattr(score.Tokenizer, "load", lambda path: types.SimpleNamespace(vocab=512, bos=0))
    _, loaded, _, _, _ = score.load_point(tmp_path)
    x = torch.randint(0, 512, (1, 30))
    assert torch.allclose(loaded(x), model(x), atol=1e-6)


def test_hashed_mlps_build_in_place_of_the_dense_ones_and_a_point_gives_them_back(tmp_path, monkeypatch):
    import types

    import score
    from gpt import HashedMLP
    settings = dict(width=64, layers=2, window_pattern=None, long_window=0, ngram_orders=[], ngram_rows=0,
                    ngram_width=0, match_table=0, state_heads=0, state_keys=256, state_dims=16, mlp_blocks=8,
                    mlp_active=2)
    torch.manual_seed(0)
    model = build("hybrid-pairs", 512, argparse.Namespace(**settings))
    model.init_weights()
    assert all(isinstance(block.mlp, HashedMLP) for block in model.transformer.h)
    assert tuple(model.transformer.h[0].mlp.c_fc.weight.shape) == (8, 32, 64)   # blocks of 16 of the 32 units
    dense = build("hybrid-pairs", 512, argparse.Namespace(**{**settings, "mlp_blocks": 0, "mlp_active": 1}))
    assert model.estimate_flops(1024) == dense.estimate_flops(1024)   # a token computes as much as with one MLP
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(torch.randn_like(parameter) * 0.01)
    save_scored(tmp_path, model, [], Gate(64, []), shared=True, kind="hybrid-pairs", hours=1.0, cooldown=0.0)
    torch.save(dict(model=model.state_dict()), tmp_path / "checkpoint.pt")   # what a shared point reads its tables from
    monkeypatch.setattr(score.Tokenizer, "load", lambda path: types.SimpleNamespace(vocab=512, bos=0))
    _, loaded, _, _, _ = score.load_point(tmp_path)
    x = torch.randint(0, 512, (1, 30))
    assert loaded.config.mlp_blocks == 8 and torch.allclose(loaded(x), model(x), atol=1e-6)


def test_original_recipe_rejects_mlp_blocks():
    with pytest.raises(ValueError, match="mlp-blocks"):
        build("original", 512, argparse.Namespace(depth=4, mlp_blocks=8, mlp_active=1))
    with pytest.raises(ValueError, match="mlp-blocks"):
        build("original", 512, argparse.Namespace(depth=4, mlp_blocks=0, mlp_active=2))


def test_exits_and_loops_build_into_the_model_cost_their_share_and_a_point_gives_them_back(tmp_path, monkeypatch):
    import types

    import score
    settings = dict(width=64, layers=4, window_pattern=None, long_window=0, ngram_orders=[], ngram_rows=0,
                    ngram_width=0, match_table=0, state_heads=0, state_keys=256, state_dims=16)
    torch.manual_seed(0)
    plain = build("hybrid-pairs", 512, argparse.Namespace(**settings))
    model = build("hybrid-pairs", 512, argparse.Namespace(**settings, exit_layer=2, exit_share=0.5, deep_loops=2))
    model.init_weights()
    halved = build("hybrid-pairs", 512, argparse.Namespace(**settings, exit_layer=2, exit_share=0.5, deep_loops=1))
    router = 6 * (model.config.n_embd + 1)   # its weights and its bias
    # half the tokens through the last two blocks twice: as much as every token through them once
    assert model.estimate_flops(1024) == pytest.approx(plain.estimate_flops(1024) + router)
    assert halved.estimate_flops(1024) < plain.estimate_flops(1024)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(torch.randn_like(parameter) * 0.01)
        model.exit_bias.fill_(0.3)
    save_scored(tmp_path, model, [], Gate(64, []), shared=True, kind="hybrid-pairs", hours=1.0, cooldown=0.0)
    torch.save(dict(model=model.state_dict()), tmp_path / "checkpoint.pt")   # what a shared point reads its tables from
    monkeypatch.setattr(score.Tokenizer, "load", lambda path: types.SimpleNamespace(vocab=512, bos=0))
    _, loaded, _, _, _ = score.load_point(tmp_path)
    x = torch.randint(0, 512, (1, 30))
    assert float(loaded.exit_bias) == pytest.approx(0.3) and torch.allclose(loaded(x), model(x), atol=1e-6)


def test_current_commit_prefers_git_over_stamp(tmp_path):
    import subprocess
    from learn import current_commit

    assert current_commit(tmp_path) is None

    (tmp_path / "COMMIT").write_text("stale123\n")
    assert current_commit(tmp_path) == "stale123"

    subprocess.run(["git", "init", str(tmp_path)], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(tmp_path), "config", "user.email", "test@example.com"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "config", "user.name", "Test"], check=True)
    (tmp_path / "code.py").write_text("x = 1\n")
    subprocess.run(["git", "-C", str(tmp_path), "add", "code.py"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "commit", "-m", "init"], check=True, capture_output=True)
    sha = subprocess.run(["git", "-C", str(tmp_path), "rev-parse", "--short", "HEAD"],
                         check=True, capture_output=True, text=True).stdout.strip()
    assert current_commit(tmp_path) == sha

    (tmp_path / "code.py").write_text("x = 2\n")
    assert current_commit(tmp_path) == f"{sha}-dirty"


@pytest.mark.parametrize("learn, only, moves", [("all", None, True), ("all", ["exit_"], True),
                                                ("tables", None, False), ("all", ["transformer.h.3."], False)],
                         ids=["every-layer", "only-the-router", "tables-alone", "only-another-block"])
def test_an_update_logs_the_share_that_went_on_and_moves_the_bias_only_where_it_learns(learn, only, moves):
    from learn import balance_exits, held_weights
    settings = dict(width=64, layers=4, window_pattern=None, long_window=0, ngram_orders=[], ngram_rows=0,
                    ngram_width=0, match_table=0, state_heads=0, state_keys=256, state_dims=16)
    model = build("hybrid-pairs", 512, argparse.Namespace(**settings, exit_layer=2))
    model.init_weights()
    model.train()
    x = torch.randint(0, 512, (2, 33))
    with torch.no_grad():
        model.exit_bias.fill_(9.0)   # every token goes on
        model(x[:, :-1], x[:, 1:])
    assert balance_exits(model, learn, held_weights(model, only)) == 1.0
    assert (float(model.exit_bias) != 9.0) == moves


@pytest.mark.parametrize("flags", [["--exit-layer", "2"], ["--exit-share", "0.3"], ["--deep-loops", "2"]])
def test_the_original_model_refuses_exits_and_loops(flags, monkeypatch):
    import learn
    with pytest.raises(ValueError, match="exit"):
        build("original", 512, argparse.Namespace(depth=4, **{flag[2:].replace("-", "_"): float(value)
                                                             for flag, value in [flags]}))
    monkeypatch.setattr(sys, "argv", ["learn.py", "--model", "original", *flags])
    monkeypatch.setattr(learn.os, "makedirs", refuse_to_run)
    with pytest.raises(SystemExit):
        learn.main()


@pytest.mark.parametrize("flags", [["--exit-share", "0"], ["--exit-share", "1.5"], ["--deep-loops", "0"],
                                   ["--deep-loops", "2"], ["--exit-layer", "-1"]])
def test_learning_refuses_exit_settings_that_do_nothing_or_cannot_be(flags, monkeypatch):
    import learn
    monkeypatch.setattr(sys, "argv", ["learn.py", *flags])
    monkeypatch.setattr(learn.os, "makedirs", refuse_to_run)
    with pytest.raises(SystemExit):
        learn.main()


def refuse_to_run(*args, **kwargs):
    raise AssertionError("learn.py accepted the flags and began the run")


def test_build_supports_heads_mlp_hidden_xsa_pair_signs_and_stem_on_hybrid_pairs():
    settings = dict(width=64, layers=4, heads=3, mlp_hidden=48, exclusive_attention=True, pair_signs=True, stem=True,
                    window_pattern=None, long_window=0, ngram_orders=[], ngram_rows=0, ngram_width=0, match_table=0,
                    state_heads=0, state_keys=256, state_dims=16)
    model = build("hybrid-pairs", 512, argparse.Namespace(**settings))
    assert (model.config.n_head, model.config.n_kv_head, model.config.mlp_hidden) == (3, 3, 48)
    assert model.config.exclusive_attention and model.config.pair_signs and model.config.stem
    assert set(model.stem_embeds.keys()) == {"0", "2"}
    assert tuple(model.stem_embeds["0"].weight.shape) == (512, 48)
    assert model.transformer.h[0].mlp.c_fc.out_features == 48
    assert model.transformer.h[1].mlp.c_fc.out_features == 96
    assert tuple(model.transformer.h[1].attn.exclusive_shares.shape) == (3,)


@pytest.mark.parametrize("flags, attr", [
    (["--heads", "2"], dict(heads=2)),
    (["--mlp-hidden", "64"], dict(mlp_hidden=64)),
    (["--exclusive-attention"], dict(exclusive_attention=True)),
    (["--pair-signs"], dict(pair_signs=True)),
    (["--stem"], dict(stem=True)),
])
def test_original_model_refuses_new_architecture_flags(flags, attr, monkeypatch):
    import learn
    with pytest.raises(ValueError, match="GPT recipe"):
        build("original", 512, argparse.Namespace(depth=4, **attr))
    monkeypatch.setattr(sys, "argv", ["learn.py", "--model", "original", *flags])
    monkeypatch.setattr(learn.os, "makedirs", refuse_to_run)
    with pytest.raises(SystemExit):
        learn.main()


@pytest.mark.parametrize("recipe, attr, flags", [
    ("ours", dict(mlp_hidden=64), ["--model", "ours", "--width", "64", "--mlp-hidden", "64"]),
    ("ours", dict(mlp_hidden=0), ["--model", "ours", "--width", "64", "--mlp-hidden", "0"]),
    ("ours", dict(heads=0), ["--model", "ours", "--width", "64", "--heads", "0"]),
    ("ours", dict(heads=3), ["--model", "ours", "--width", "64", "--heads", "3"]),
    ("ours", dict(heads=64), ["--model", "ours", "--width", "64", "--heads", "64"]),
    ("ours", dict(pair_signs=True), ["--model", "ours", "--width", "64", "--pair-signs"]),
    ("ours", dict(stem=True), ["--model", "ours", "--width", "64", "--stem"]),
    ("hybrid-pairs", dict(mlp_hidden=0), ["--model", "hybrid-pairs", "--width", "64", "--mlp-hidden", "0"]),
    ("hybrid-pairs", dict(heads=0), ["--model", "hybrid-pairs", "--width", "64", "--heads", "0"]),
    ("hybrid-pairs", dict(heads=5), ["--model", "hybrid-pairs", "--width", "64", "--heads", "5"]),
    ("hybrid-pairs", dict(heads=16), ["--model", "hybrid-pairs", "--width", "64", "--heads", "16"]),
    ("hybrid-pairs", dict(stem=True, mlp_blocks=4),
     ["--model", "hybrid-pairs", "--width", "64", "--stem", "--mlp-blocks", "4"]),
    ("hybrid-pairs", dict(stem=True, layers=1),
     ["--model", "hybrid-pairs", "--width", "64", "--layers", "1", "--stem"]),
])
def test_invalid_architecture_flags_are_rejected_by_build_and_main(recipe, attr, flags, monkeypatch):
    import learn
    base = dict(width=64, layers=4, window_pattern=None, long_window=0, ngram_orders=[], ngram_rows=0, ngram_width=0,
                match_table=0, state_heads=0, state_keys=256, state_dims=16)
    with pytest.raises(ValueError):
        build(recipe, 512, argparse.Namespace(**{**base, **attr}))
    monkeypatch.setattr(sys, "argv", ["learn.py", *flags])
    monkeypatch.setattr(learn.os, "makedirs", refuse_to_run)
    with pytest.raises(SystemExit):
        learn.main()


@pytest.mark.parametrize("shared", [True, False], ids=["averaged", "cooled"])
def test_save_and_load_scored_round_trip_with_stem_pair_signs_and_xsa(tmp_path, shared, monkeypatch):
    import types

    import score
    torch.manual_seed(0)
    model = GPT(GPTConfig(sequence_len=64, vocab_size=64, n_layer=4, n_embd=32, attention_dim=24, mixers="MAMA",
                          mlp="swiglu", mlp_hidden=16, conv_hidden=16, shared_decays=True, pair_buckets=(61, 67),
                          short_window=8, train_length=16, head_group=16,
                          exclusive_attention=True, pair_signs=True, stem=True))
    model.init_weights()
    with torch.no_grad():
        model.pairs.weight.normal_()
        for table in model.stem_embeds.values():
            table.weight.normal_()
        for block in model.transformer.h:
            block.attn.c_proj.weight.normal_(0, 0.1)
            block.mlp.c_proj.weight.normal_(0, 0.1)
            if getattr(block.attn, "exclusive_shares", None) is not None:
                block.attn.exclusive_shares.normal_(0, 0.3)
    torch.save(dict(model=model.state_dict(), part_states={}), tmp_path / "checkpoint.pt")
    with torch.no_grad():
        for parameter in model.dense_parameters():
            parameter.add_(0.25)
        if not shared:
            model.pairs.weight.add_(0.5)
            for table in model.stem_embeds.values():
                table.weight.add_(0.5)
    save_scored(tmp_path, model, [], Gate(32, []), shared=shared, kind="hybrid-pairs", hours=1.0, cooldown=0.0)
    raw = torch.load(tmp_path / "scored.pt", weights_only=False)
    assert "pair_sign_table" not in raw["model"]
    if shared:
        assert not any(name.startswith(("stem_embeds.", "pairs.")) for name in raw["model"])
    else:
        assert "stem_embeds.0.weight" in raw["model"] and "pairs.weight" in raw["model"]

    saved = load_scored(tmp_path)
    assert saved["model"].keys() == model.state_dict().keys()
    assert all(torch.equal(saved["model"][name], value) for name, value in model.state_dict().items())

    monkeypatch.setattr(score.Tokenizer, "load", lambda path: types.SimpleNamespace(vocab=64, bos=0))
    _, loaded, _, _, _ = score.load_point(tmp_path)
    x = torch.randint(0, 64, (1, 24))
    assert torch.allclose(loaded(x), model(x), atol=1e-6)


def test_spread_matches_sequential_gradients_with_stem_pair_signs_and_xsa():
    torch.manual_seed(0)
    model = GPT(GPTConfig(sequence_len=64, vocab_size=64, n_layer=4, n_embd=32, attention_dim=24, mixers="MAMA",
                          mlp="swiglu", mlp_hidden=16, conv_hidden=16, shared_decays=True, pair_buckets=(61, 67),
                          short_window=8, train_length=16, head_group=16,
                          exclusive_attention=True, pair_signs=True, stem=True))
    model.init_weights()
    with torch.no_grad():
        # Move zero-initialized projections away from zero so stem_embeds and exclusive_shares get non-zero gradients.
        for block in model.transformer.h:
            block.attn.c_proj.weight.normal_(0, 0.1)
            block.mlp.c_proj.weight.normal_(0, 0.1)
            if getattr(block.attn, "exclusive_shares", None) is not None:
                block.attn.exclusive_shares.normal_(0, 0.3)
        for table in model.stem_embeds.values():
            table.weight.normal_(0, 0.2)
    microbatches = [(torch.randint(64, (2, 16)), torch.randint(64, (2, 16))) for _ in range(3)]
    in_turn = 0.0
    for x, y in microbatches:
        loss = model(x, y) / len(microbatches)
        loss.backward()
        in_turn += loss.item()
    expected = {name: weight.grad.to_dense().clone() for name, weight in model.named_parameters()
                if weight.grad is not None}
    model.zero_grad(set_to_none=True)
    threads = torch.get_num_threads()
    with ThreadPoolExecutor(3) as pool:
        total = spread(model, microbatches, pool, 1)
    torch.set_num_threads(threads)
    gradients = {name: weight.grad.to_dense() for name, weight in model.named_parameters() if weight.grad is not None}
    assert total == pytest.approx(in_turn) and gradients.keys() == expected.keys()
    for required in ("pairs.weight", "stem_embeds.0.weight", "stem_embeds.2.weight",
                     "transformer.h.1.attn.exclusive_shares", "transformer.h.3.attn.exclusive_shares"):
        assert required in gradients and gradients[required].abs().max().item() > 0
    assert all(torch.allclose(gradients[name], expected[name], atol=1e-6) for name in expected)


def test_skyladder_window_schedule_and_validation():
    assert skyladder_window(0.0, 64, 256, 0.6) == 64
    assert skyladder_window(0.3, 64, 256, 0.6) == 160
    assert skyladder_window(0.6, 64, 256, 0.6) == 256
    assert skyladder_window(1.0, 64, 256, 0.6) == 256
    assert skyladder_window(-0.5, 64, 256, 0.6) == 64
    assert skyladder_window(2.0, 64, 256, 0.6) == 256
    assert skyladder_window(0.2, 0, 256, 0.6) == 256
    assert skyladder_window(0.2, 256, 256, 0.6) == 256
    assert skyladder_window(0.2, 512, 256, 0.6) == 256
    for bad in (0.0, -0.1, 1.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="full_fraction"):
            skyladder_window(0.2, 64, 256, bad)


@pytest.mark.parametrize("flags", [
    ["--model", "original", "--doc-mask"],
    ["--model", "original", "--skyladder-start", "64", "--decay-over", "1.0"],
    ["--skyladder-start", "-1", "--decay-over", "1.0"],
    ["--skyladder-start", "64", "--skyladder-full", "0.0", "--decay-over", "1.0"],
    ["--skyladder-start", "64", "--skyladder-full", "-0.2", "--decay-over", "1.0"],
    ["--skyladder-start", "64", "--skyladder-full", "1.5", "--decay-over", "1.0"],
    ["--skyladder-start", "64", "--skyladder-full", "nan", "--decay-over", "1.0"],
    ["--skyladder-start", "64", "--skyladder-full", "inf", "--decay-over", "1.0"],
    ["--skyladder-start", "64"],
    ["--model", "ours", "--skyladder-start", "257", "--decay-over", "1.0"],
    ["--model", "ours", "--length", "64", "--skyladder-start", "65", "--decay-over", "1.0"],
])
def test_doc_mask_and_skyladder_cli_validation(flags, monkeypatch):
    import learn
    monkeypatch.setattr(sys, "argv", ["learn.py", *flags])
    monkeypatch.setattr(learn.os, "makedirs", refuse_to_run)
    with pytest.raises(SystemExit):
        learn.main()


def test_build_wires_doc_mask_and_rejects_original():
    with pytest.raises(ValueError, match="GPT recipe"):
        build("original", 512, argparse.Namespace(depth=4, doc_mask=True))
    settings = dict(width=64, layers=2, window_pattern=None, long_window=0, ngram_orders=[], ngram_rows=0,
                    ngram_width=0, match_table=0, state_heads=0, state_keys=256, state_dims=16, doc_mask=True)
    model = build("ours", 512, argparse.Namespace(**settings), bos=7)
    assert model.config.doc_mask is True and model.config.doc_bos == 7


class _SimpleByteTokenizer:
    vocab = 512
    bos = 0
    token_bytes = [0] + [1] * 511

    def encode(self, texts, bos=False):
        return [([0] if bos else []) + [(b % 511) + 1 for b in text.encode("utf-8")] for text in texts]


def test_learn_end_to_end_doc_mask_pack_tails_skyladder_and_resume(tmp_path, monkeypatch):
    import learn

    data_dir = tmp_path / "data"
    out_dir = tmp_path / "run"
    source_dir = data_dir / "fineweb-edu"
    source_dir.mkdir(parents=True)
    docs = [
        "short doc one",
        "a much longer training document " * 8,
        "another short doc",
        "second long document with plenty of tokens " * 6,
    ]
    pq.write_table(pa.table({"text": docs}), source_dir / "train-0.parquet")
    told(data_dir, monkeypatch)

    tiny_recipe = {
        **learn.RECIPES["ours"],
        "batch": 1,
        "length": 16,
        "accumulation": 2,
    }
    monkeypatch.setitem(learn.RECIPES, "ours", tiny_recipe)
    monkeypatch.setattr(learn.Tokenizer, "load", lambda path: _SimpleByteTokenizer())
    monkeypatch.setattr(learn.olmes_measure, "check", lambda selection: None)

    step_seconds = 0.25 * 3600
    clock = {"now": 1_000.0}
    real_set_rates = learn.set_rates

    def step_advancing_set_rates(*args, **kwargs):
        real_set_rates(*args, **kwargs)
        clock["now"] += step_seconds

    monkeypatch.setattr(learn.time, "time", lambda: clock["now"])
    monkeypatch.setattr(learn, "set_rates", step_advancing_set_rates)

    packers_used = []
    real_pack_tails = learn.pack_tails_rows

    def tracked_pack_tails(*args, **kwargs):
        packers_used.append("pack_tails")
        return real_pack_tails(*args, **kwargs)

    def forbid_other(*args, **kwargs):
        raise AssertionError("expected --pack-tails to use pack_tails_rows")

    monkeypatch.setattr(learn, "pack_tails_rows", tracked_pack_tails)
    monkeypatch.setattr(learn, "best_fit_rows", forbid_other)
    monkeypatch.setattr(learn, "packed_rows", forbid_other)

    built_models = []
    real_build = learn.build

    def tracked_build(*args, **kwargs):
        m = real_build(*args, **kwargs)
        built_models.append(m)
        return m

    monkeypatch.setattr(learn, "build", tracked_build)

    eval_observations = []

    def fake_score(predictor, tokenizer, data, selection, path):
        eval_observations.append((
            predictor.training,
            predictor.attention_window,
            [predictor._effective_window(i) for i in range(len(predictor.windows))],
            list(predictor.windows),
        ))
        return {"held_out_bpb": 1.0}

    monkeypatch.setattr(learn, "score", fake_score)

    base_argv = [
        "learn.py",
        "--out", str(out_dir),
        "--data", str(data_dir),
        "--model", "ours",
        "--layers", "2",
        "--width", "32",
        "--length", "16",
        "--mix", "fineweb-edu:1",
        "--doc-mask",
        "--pack-tails",
        "--skyladder-start", "4",
        "--skyladder-full", "0.5",
        "--decay-over", "2.0",
        "--log-steps", "1",
        "--checkpoint-minutes", "100000",
    ]

    # Phase 1: train to 0.75h, evaluate while SkyLadder is still capped (< 16)
    monkeypatch.setattr(sys, "argv", [*base_argv, "--eval-at", "0.75", "--until", "0.75"])
    try:
        learn.main()
    finally:
        gc.unfreeze()
        gc.enable()

    assert packers_used == ["pack_tails"]
    assert len(built_models) == 1
    assert built_models[0].config.doc_mask is True and built_models[0].config.doc_bos == 0
    assert len(eval_observations) == 1
    is_training, raw_cap, eff_windows, full_windows = eval_observations[0]
    assert is_training is False
    assert raw_cap == 10  # still capped at the 0.50h training step's window
    assert eff_windows == full_windows  # eval() always uses full layer windows

    # Phase 2: resume from checkpoint to 1.50h and confirm SkyLadder resumes smoothly and reaches full window
    monkeypatch.setattr(sys, "argv", [*base_argv, "--eval-at", "100", "--until", "1.5"])
    try:
        learn.main()
    finally:
        gc.unfreeze()
        gc.enable()

    assert packers_used == ["pack_tails", "pack_tails"]
    assert built_models[-1].attention_window is None  # uncapped once full_window (16) is reached

    events = [json.loads(line) for line in (out_dir / "log.jsonl").read_text().splitlines()]
    train_events = [e for e in events if e["event"] == "train"]
    assert [e["attn_window"] for e in train_events] == [4, 7, 10, 13, 16, 16]

