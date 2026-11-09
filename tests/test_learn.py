import math

import pytest
import torch
import torch.nn.functional as F

from gpt import GPT, GPTConfig
from learn import load_scored, next_point, parse_mix, save_scored
from original import OriginalConfig, OriginalGPT
from parts import PARTS, Gate


def test_measurements_come_at_the_listed_hours_then_at_a_fixed_interval():
    hours = lambda after: next_point([0.5, 1, 2], 4, after * 3600) / 3600
    assert [hours(-1), hours(0.5), hours(1.5), hours(2), hours(6)] == [0.5, 1, 2, 6, 10]


def test_a_mix_lists_sources_with_their_weights():
    assert parse_mix(["fineweb-edu:2", "common-pile"]) == [("fineweb-edu", 2), ("common-pile", 1)]


@pytest.mark.parametrize("shared", [True, False], ids=["averaged", "cooled"])
def test_a_point_gives_back_the_weights_it_scored(tmp_path, shared):
    torch.manual_seed(0)
    model = GPT(GPTConfig(sequence_len=64, vocab_size=64, n_layer=2, n_embd=32, short_window=8, train_length=16,
                          head_group=16, ngram_orders=(2,), ngram_rows=128))
    model.init_weights()
    part = PARTS["match"](64, 0)
    with torch.no_grad():
        model.ngrams[0].weight.normal_()  # tables and counts that the run has learned
    part.hits += 2
    part.trials += 3
    torch.save(dict(model=model.state_dict(), part_states={part.name: part.state_dict()}), tmp_path / "checkpoint.pt")
    with torch.no_grad():  # the scored dense weights differ from the checkpoint's
        for parameter in model.dense_parameters():
            parameter.add_(1.0)
        if not shared:  # and a cooldown trains the tables and counts on as well
            model.ngrams[0].weight.add_(1.0)
            part.hits += 1
    save_scored(tmp_path, model, [part], Gate(32, [part]), shared=shared, kind="ours", hours=1.0, cooldown=0.0)
    saved = load_scored(tmp_path)
    assert (saved["kind"], saved["parts"], saved["hours"]) == ("ours", ["match"], 1.0)
    assert saved["model"].keys() == model.state_dict().keys()
    assert all(torch.equal(saved["model"][name], value) for name, value in model.state_dict().items())
    assert torch.equal(saved["part_states"]["match"]["hits"], part.hits)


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
