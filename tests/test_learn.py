import argparse
import dataclasses
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

from corpus_index import CorpusIndex
from gpt import GPT, GPTConfig
from learn import (FINDING_GROUPS, MODEL_FINDINGS, batch_losses, build, chosen_findings, cooling_scale, keep,
                   load_scored, next_point, parse_mix, planned_scale, save_scored, set_rates, spread)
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
    gate = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=1e-3)
    set_rates(optimizer, gate, 1e-3, 0.5, 0.05)
    assert all(group["lr"] == group["initial_lr"] * 0.5 for group in optimizer.param_groups)
    assert {group["weight_decay"] for group in optimizer.param_groups if group["kind"] == "muon"} == {0.05}
    assert gate.param_groups[0]["lr"] == 5e-4
    set_rates(optimizer, None, 1e-3, 1.0, 0.2)   # and back at the peak, without a gate
    assert all(group["lr"] == group["initial_lr"] for group in optimizer.param_groups)


def test_a_mix_lists_sources_with_their_weights():
    assert parse_mix(["fineweb-edu:2", "common-pile"]) == [("fineweb-edu", 2), ("common-pile", 1)]


def test_the_gate_learns_from_the_mixture_and_the_model_from_its_own_loss_or_for_a_share_from_the_mixtures():
    torch.manual_seed(1)
    x, y = torch.randint(1, 64, (2, 16)), torch.randint(1, 64, (2, 16))

    def fresh():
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
    parts = point_parts(["cache", "web"], 64, 0, [corpus_index])
    assert [part.name for part in parts] == ["cache", "web"] and parts[1] is corpus_index
    assert [part.name for part in point_parts(["cache", "web"], 64, 0)] == ["cache"]


@pytest.mark.parametrize("shared", [True, False], ids=["averaged", "cooled"])
def test_a_point_gives_back_the_weights_it_scored(tmp_path, shared):
    torch.manual_seed(0)
    model = GPT(GPTConfig(sequence_len=64, vocab_size=64, n_layer=2, n_embd=32, short_window=8, train_length=16,
                          head_group=16, pair_buckets=(61, 67)))
    model.init_weights()
    part = PARTS["cache"](64, 0)
    with torch.no_grad():
        model.pairs.weight.normal_()
    torch.save(dict(model=model.state_dict(), part_states={}), tmp_path / "checkpoint.pt")
    with torch.no_grad():  # the scored dense weights differ from the checkpoint's
        for parameter in model.dense_parameters():
            parameter.add_(1.0)
        if not shared:  # and a cooldown trains the sparse pair table on as well
            model.pairs.weight.add_(1.0)
    save_scored(tmp_path, model, [part], Gate(32, [part]), shared=shared, kind="ours", hours=1.0, cooldown=0.0)
    saved = load_scored(tmp_path)
    assert (saved["kind"], saved["parts"], saved["hours"]) == ("ours", ["cache"], 1.0)
    assert saved["model"].keys() == model.state_dict().keys()
    assert all(torch.equal(saved["model"][name], value) for name, value in model.state_dict().items())


def test_the_later_hybrids_recipe_builds_the_loops_model_with_the_changes_within_its_layers_inputs_and_mixers():
    settings = dict(width=256, layers=4, window_pattern=None, long_window=0)
    model = build("hybrid-pairs", 8192, argparse.Namespace(**settings))
    fields = [MODEL_FINDINGS[name][0] for name in FINDING_GROUPS["layers"] + FINDING_GROUPS["inputs"]]
    assert all(getattr(model.config, field) for field in fields) and model.config.mixers == "MAMA"
    loop = GPT(dataclasses.replace(model.config, mixers="CACA", **dict.fromkeys(fields, False)))
    weights = list(loop.parameters())
    assert (sum(weight.numel() for weight in weights), len(weights)) == (75_792_408, 51)  # as dfc078c reports
    assert model.config.n_head == 1 and model.windows == [1024] * 4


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
    assert chosen_findings(["memory", "inputs", "optimizer"]) == [
        "muon-beta2", "spelling-groups", "spelling-trigrams", "gated-states"]
    assert chosen_findings([]) == []
    with pytest.raises(ValueError):
        chosen_findings(["no-such-finding"])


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


def test_the_layer_findings_build_into_the_model_and_a_point_gives_them_back(tmp_path, monkeypatch):
    import types

    import score
    settings = dict(width=64, layers=2, window_pattern=None, long_window=0, findings=["layers"])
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


def refuse_to_run(*args, **kwargs):
    raise AssertionError("learn.py accepted the flags and began the run")


def test_build_supports_mlp_hidden_on_hybrid_pairs():
    settings = dict(width=64, layers=4, mlp_hidden=48, window_pattern=None, long_window=0)
    model = build("hybrid-pairs", 512, argparse.Namespace(**settings))
    assert model.config.mlp_hidden == 48
    assert model.transformer.h[0].mlp.c_fc.out_features == 96


def test_build_supports_pair_scale_on_hybrid_pairs_and_round_trips_scored_point(tmp_path, monkeypatch):
    import types

    import score
    from learn import _is_prime

    base = build("hybrid-pairs", 512, argparse.Namespace(width=384, layers=2, window_pattern=None, long_window=0))
    scaled = build(
        "hybrid-pairs", 512, argparse.Namespace(width=384, layers=2, pair_scale=4, window_pattern=None, long_window=0)
    )
    assert scaled.config.pair_dim == 24
    buckets = scaled.config.pair_buckets
    assert len(buckets) == 4 and len(set(buckets)) == 4
    assert all(b >= old * 4 and _is_prime(b) and b not in (1_000_003, 1_000_033)
               for b, old in zip(buckets, base.config.pair_buckets))
    assert tuple(scaled.pairs.weight.shape) == (sum(buckets), 24)
    assert tuple(scaled.pairs_proj.weight.shape) == (384, 96)
    assert abs(scaled.pairs.weight.numel() - base.pairs.weight.numel()) / base.pairs.weight.numel() < 1e-4

    # Round-trip scored point (both averaged/shared and standalone) through save_scored -> score.load_point.
    for shared in (True, False):
        point_dir = tmp_path / f"shared_{shared}"
        point_dir.mkdir()
        torch.manual_seed(0)
        small = build(
            "hybrid-pairs", 512, argparse.Namespace(width=64, layers=2, pair_scale=4, window_pattern=None, long_window=0)
        )
        small.init_weights()
        with torch.no_grad():
            small.pairs.weight.normal_(0, 0.05)
        if shared:
            torch.save(dict(model=small.state_dict(), part_states={}), point_dir / "checkpoint.pt")
        with torch.no_grad():
            small.pairs_proj.weight.add_(0.05)
        save_scored(point_dir, small, [], Gate(64, []), shared=shared, kind="hybrid-pairs", hours=1.0, cooldown=0.0)
        monkeypatch.setattr(score.Tokenizer, "load", lambda path: types.SimpleNamespace(vocab=512, bos=0))
        _, loaded, _, _, _ = score.load_point(point_dir)
        x = torch.randint(0, 512, (1, 24))
        assert torch.allclose(loaded(x), small(x), atol=1e-6)


@pytest.mark.parametrize("recipe, attr, flags", [
    ("ours", dict(mlp_hidden=64), ["--model", "ours", "--width", "64", "--mlp-hidden", "64"]),
    ("ours", dict(mlp_hidden=0), ["--model", "ours", "--width", "64", "--mlp-hidden", "0"]),
    ("hybrid-pairs", dict(mlp_hidden=0), ["--model", "hybrid-pairs", "--width", "64", "--mlp-hidden", "0"]),
    ("ours", dict(pair_scale=4), ["--model", "ours", "--width", "64", "--pair-scale", "4"]),
    ("hybrid-pairs", dict(pair_scale=0), ["--model", "hybrid-pairs", "--width", "64", "--pair-scale", "0"]),
    ("hybrid-pairs", dict(pair_scale=3), ["--model", "hybrid-pairs", "--width", "64", "--pair-scale", "3"]),
])
def test_invalid_architecture_flags_are_rejected_by_build_and_main(recipe, attr, flags, monkeypatch):
    import learn
    base = dict(width=64, layers=4, window_pattern=None, long_window=0)
    with pytest.raises(ValueError):
        build(recipe, 512, argparse.Namespace(**{**base, **attr}))
    monkeypatch.setattr(sys, "argv", ["learn.py", *flags])
    monkeypatch.setattr(learn.os, "makedirs", refuse_to_run)
    with pytest.raises(SystemExit):
        learn.main()


@pytest.mark.parametrize("flags", [
    ["--model", "hybrid-pairs", "--processes", "0"],
    ["--model", "hybrid-pairs", "--workers", "0"],
    ["--model", "hybrid-pairs", "--processes", "2", "--workers", "2"],
    ["--model", "hybrid-pairs", "--processes", "2", "--parts", "cache"],
    ["--model", "hybrid-pairs", "--processes", "3"],
])
def test_invalid_process_flags_are_rejected_by_main(flags, monkeypatch):
    import learn
    monkeypatch.setattr(sys, "argv", ["learn.py", *flags])
    monkeypatch.setattr(learn.os, "makedirs", refuse_to_run)
    with pytest.raises(SystemExit):
        learn.main()
