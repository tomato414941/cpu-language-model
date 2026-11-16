import math

import pytest
import torch

transformers = pytest.importorskip("transformers")

from published import Published, PublishedTokenizer, stories  # noqa: E402
from score import text_bits_per_byte  # noqa: E402

END = 27


class Letters:
    """A tokenizer of transformers' shape: a token for each letter and the space, and an end-of-text token."""
    eos_token_id = END

    def encode(self, text, add_special_tokens=False):
        return [26 if letter == " " else ord(letter) - ord("a") for letter in text]

    def decode(self, ids):
        return "".join(" " if token == 26 else chr(ord("a") + token) for token in ids if token < END)


def tiny_model():
    torch.manual_seed(0)
    return transformers.GPTNeoForCausalLM(transformers.GPTNeoConfig(
        vocab_size=END + 1, hidden_size=16, num_layers=1, num_heads=2, attention_types=[[["global"], 1]],
        max_position_embeddings=64, bos_token_id=END, eos_token_id=END))


class Always:
    """A predictor that gives one token all the probability."""

    def __init__(self, token):
        self.token = token

    def __call__(self, idx, targets=None, reduction="mean"):
        log_probs = torch.full((*idx.shape, END + 1), -30.0)
        log_probs[..., self.token] = 0.0
        return log_probs


def test_a_published_model_gives_each_positions_loss_as_the_lines_models_do():
    predictor = Published(tiny_model())
    idx, targets = torch.tensor([[END, 0, 1, 2]]), torch.tensor([[0, 1, 2, END]])
    losses = predictor(idx, targets, reduction="none")
    assert losses.shape == (4,)
    assert torch.allclose(losses, -predictor(idx)[0].gather(1, targets[0, :, None])[:, 0])


def test_a_published_model_that_finds_every_token_alike_scores_its_vocabulary_in_bits_per_byte(tmp_path):
    model = tiny_model()
    with torch.no_grad():
        model.get_output_embeddings().weight.zero_()
    path = tmp_path / "stories.txt"
    path.write_text("a cat\n<|endoftext|>\nthe dog ran\n")
    bits = text_bits_per_byte(Published(model), PublishedTokenizer(Letters()), path)
    assert bits == pytest.approx(math.log2(END + 1))


def test_writing_stops_at_the_end_of_a_story_or_after_so_many_tokens():
    tokenizer = PublishedTokenizer(Letters())
    assert stories(Always(END), tokenizer, ["a cat"], temperature=0) == ["a cat"]
    assert stories(Always(0), tokenizer, ["a cat", "the"], tokens=3, temperature=0) == ["a cataaa", "theaaa"]
