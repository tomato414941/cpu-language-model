import math

import torch

from gpt import GPT, GPTConfig
from parts import DocumentCache, Gate, Mixture, mix

VOCAB, BOS = 64, 0
CONFIG = dict(sequence_len=64, vocab_size=VOCAB, n_layer=2, n_embd=32, short_window=8, train_length=16, head_group=16)


def test_the_cache_counts_earlier_tokens_of_the_same_document_and_its_two_views_agree():
    cache = DocumentCache(VOCAB, BOS)
    x = torch.tensor([[BOS, 5, 7, 5, BOS, 9, 5]])
    full, features = cache.log_probs(x)
    assert torch.allclose(full.exp().sum(-1), torch.ones(1, 7))
    # after "5 7 5", the token 5 has 2 of 3 counted tokens; after the second BOS only 9 has been seen
    assert math.isclose(full[0, 3, 5].exp().item(), (2 + 1 / VOCAB) / 4, rel_tol=1e-5)
    assert math.isclose(full[0, 5, 5].exp().item(), (0 + 1 / VOCAB) / 2, rel_tol=1e-5)
    y = torch.tensor([[5, 7, 5, BOS, 9, 5, 9]])
    targets, target_features = cache.target_log_probs(x, y)
    assert torch.allclose(targets, full.gather(-1, y[..., None])[..., 0], atol=1e-5)
    assert torch.allclose(target_features, features)


def model():
    torch.manual_seed(0)
    gpt = GPT(GPTConfig(**CONFIG))
    gpt.init_weights()
    with torch.no_grad():
        for block in gpt.transformer.h:
            block.attn.c_proj.weight.normal_(0, 0.1)
            block.mlp.c_proj.weight.normal_(0, 0.1)
    return gpt


def test_a_new_part_barely_changes_the_predictions_and_the_mixture_stays_a_distribution():
    gpt = model()
    cache = DocumentCache(VOCAB, BOS)
    mixture = Mixture(gpt, [cache], Gate(32, [cache]))
    x = torch.randint(1, VOCAB, (2, 20))
    with torch.no_grad():
        alone, mixed = gpt(x), mixture(x)
    assert torch.allclose(mixed.exp().sum(-1), torch.ones(2, 20), atol=1e-4)
    # with a weight of about 0.7%, no prediction falls by more than that share, and little mass moves
    assert (alone - mixed).max() < 0.01
    assert (mixed.exp() - alone.exp()).abs().sum(-1).max() < 0.02
    y = torch.randint(1, VOCAB, (2, 20))
    with torch.no_grad():
        assert torch.allclose(mixture(x, y, reduction="none"), -mixed.gather(-1, y[..., None]).view(-1), atol=1e-4)


class Broken:
    name, features, vocab = "broken", 1, VOCAB

    def log_probs(self, x):
        raise RuntimeError("broken part")

    def target_log_probs(self, x, y):
        raise RuntimeError("broken part")


def test_a_failing_part_is_left_out_and_the_rest_keep_predicting():
    gpt = model()
    gate = Gate(32, [Broken()])
    with torch.no_grad():
        gate.logits["broken"].bias.fill_(3.0)  # even a part the gate trusts
    x = torch.randint(1, VOCAB, (2, 20))
    with torch.no_grad():
        assert torch.allclose(Mixture(gpt, [Broken()], gate)(x), gpt(x), atol=1e-5)


def test_the_gate_keeps_its_learned_weights_by_part_name_when_parts_come_and_go():
    cache = DocumentCache(VOCAB, BOS)
    old = Gate(32, [cache])
    with torch.no_grad():
        old.logits["cache"].bias.fill_(1.5)
    new = Gate(32, [Broken(), cache])
    new.load_state_dict(old.state_dict(), strict=False)
    assert new.logits["cache"].bias.item() == 1.5 and new.logits["broken"].bias.item() == -5.0


def test_mixing_weights_parts_and_rescales_when_one_is_left_out():
    weights = torch.log(torch.tensor([[[0.5, 0.25, 0.25]]]))
    a, b = torch.log(torch.tensor([[0.2]])), torch.log(torch.tensor([[0.6]]))
    assert math.isclose(mix(weights, [a, b, b]).exp().item(), 0.5 * 0.2 + 0.5 * 0.6, rel_tol=1e-6)
    nan = torch.full((1, 1), float("nan"))
    assert math.isclose(mix(weights, [a, b, nan]).exp().item(), (0.5 * 0.2 + 0.25 * 0.6) / 0.75, rel_tol=1e-6)


def test_a_mixture_of_some_of_the_gates_parts_weighs_only_those():
    gpt = model()
    cache = DocumentCache(VOCAB, BOS)
    gate = Gate(32, [Broken(), cache])
    with torch.no_grad():
        gate.logits["cache"].bias.fill_(0.0)  # the cache weighs as much as the GPT
    x = torch.randint(1, VOCAB, (2, 20))
    with torch.no_grad():
        alone = Mixture(gpt, [cache], gate)(x)
        both = Mixture(gpt, [cache], Gate(32, [cache]))
        both.gate.load_state_dict(gate.state_dict(), strict=False)
        assert torch.allclose(alone, both(x), atol=1e-6)
