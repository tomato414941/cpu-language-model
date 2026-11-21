import argparse
import types

import torch

import score
from learn import build, save_scored
from parts import Gate

VOCAB = 512


class Encoding:
    """A vocabulary of the 256 bytes, 128 pairs of small letters, the first 127 of them in capitals, and one special
    token."""
    special_tokens_set = {"<|bos|>"}

    def __init__(self):
        pairs = [bytes([97 + i // 26, 97 + i % 26]) for i in range(128)]
        self.pieces = [bytes([b]) for b in range(256)] + pairs + [pair.upper() for pair in pairs[:127]] + [b"<|bos|>"]
        assert len(self.pieces) == VOCAB

    def decode_single_token_bytes(self, token):
        return self.pieces[token]

    def encode_single_token(self, name):
        return self.pieces.index(name.encode())


def tokenizer():
    return types.SimpleNamespace(encoding=Encoding(), vocab=VOCAB, bos=VOCAB - 1)


def small_loop_model():
    torch.manual_seed(0)
    model = build("loop", VOCAB, argparse.Namespace(width=64, layers=2))
    model.init_weights()
    model.configure(tokenizer())
    with torch.no_grad():  # weights that have learned: tables, spellings, and outputs that are not all the same
        model.bigram_embed.weight.normal_()
        model.spelling_embed.weight.normal_()
        for block in model.transformer.h:
            block.attn.c_proj.weight.normal_(0, 0.1)
            block.mlp.c_proj.weight.normal_(0, 0.1)
    return model


def test_the_loop_models_whole_distribution_gives_the_targets_losses():
    model = small_loop_model()
    x, y = torch.randint(0, VOCAB, (2, 40)), torch.randint(0, VOCAB, (2, 40))
    logp, hidden = model(x, hidden=True)
    losses = model(x, y, reduction="none")
    assert torch.allclose(logp.exp().sum(-1), torch.ones(2, 40), atol=1e-5)
    assert torch.allclose(-logp.gather(-1, y[..., None]).view(-1), losses, atol=1e-5)
    assert hidden.shape == (2, 40, 64)


def test_the_loop_model_reads_tokens_spelled_alike_up_to_case_through_the_same_pair_rows():
    model = small_loop_model()
    lower, upper = 256, 256 + 128  # "aa" and "AA"
    assert model.memory_ids[lower] == model.memory_ids[upper] != model.memory_ids[lower + 1]


def test_a_loop_point_gives_back_the_predictions_it_scored(tmp_path, monkeypatch):
    model = small_loop_model()
    save_scored(tmp_path, model, [], Gate(64, []), shared=False, kind="loop", hours=1.0, cooldown=0.0)
    monkeypatch.setattr(score.Tokenizer, "load", lambda path: tokenizer())
    _, loaded, _, _, _ = score.load_point(tmp_path)
    x = torch.randint(0, VOCAB, (1, 30))
    assert torch.allclose(loaded(x), model(x), atol=1e-6)
