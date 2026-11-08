import math

import torch
import torch.nn.functional as F

from learn import next_point, parse_mix
from original import OriginalConfig, OriginalGPT


def test_measurements_come_at_the_listed_hours_then_at_a_fixed_interval():
    hours = lambda after: next_point([0.5, 1, 2], 4, after * 3600) / 3600
    assert [hours(-1), hours(0.5), hours(1.5), hours(2), hours(6)] == [0.5, 1, 2, 6, 10]


def test_a_mix_lists_sources_with_their_weights():
    assert parse_mix(["fineweb-edu:2", "common-pile"]) == [("fineweb-edu", 2), ("common-pile", 1)]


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
