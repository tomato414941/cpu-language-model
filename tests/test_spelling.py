import types

import pytest
import torch

import score
from gpt import GPT, GPTConfig
from learn import save_scored
from parts import Gate
from spelling import output_places, spelling_bags, spelling_groups

LETTERS = [bytes([97 + i]) for i in range(26)]
PIECES = LETTERS + [letter.upper() for letter in LETTERS] + [b" the", b"The", b"\xc3"] + \
    [bytes([48 + i]) for i in range(8)] + [b"<|bos|>"]   # 64 tokens, the last one special


class Encoding:
    special_tokens_set = {"<|bos|>"}

    def decode_single_token_bytes(self, token):
        return PIECES[token]

    def encode_single_token(self, name):
        return PIECES.index(name.encode())


TOKENIZER = types.SimpleNamespace(encoding=Encoding(), vocab=len(PIECES), bos=len(PIECES) - 1)


def test_tokens_spelled_alike_but_for_case_and_spaces_are_one_group_and_a_special_token_its_own():
    groups = spelling_groups(PIECES, {63})
    assert groups[26] == groups[0] == 0          # "A" with "a"
    assert groups[53] == groups[52] == 52        # "The" with " the"
    assert groups[54] == 54 and groups[63] == 63  # a partial character and the special token alone


def test_each_tokens_spelling_is_a_bag_of_its_byte_trigrams_with_its_start_and_end():
    rows, offsets = spelling_bags(PIECES, {63}, buckets=4096)
    assert len(offsets) == len(PIECES) + 1 and offsets[0] == 0 and offsets[-1] == len(rows)
    assert offsets[1] - offsets[0] == 1 and offsets[53] - offsets[52] == 4   # "a": 1 trigram; " the": 4
    assert offsets[64] == offsets[63]   # the special token has none
    assert all(0 <= row < 4096 for row in rows)


def test_the_heads_groups_hold_tokens_in_the_order_of_their_bytes_and_a_special_token_keeps_its_place():
    places = output_places(PIECES, {63})
    assert sorted(places) == list(range(64))
    assert places[52] == 0 and places[55:63] == list(range(1, 9))   # " the", then the digits
    assert places[45] + 1 == places[53] == places[46] - 1            # "The" between "T" and "U"
    assert places[54] == 62 and places[63] == 63                     # a partial character last, the special token kept


def spelled_model(**changes):
    torch.manual_seed(0)
    model = GPT(GPTConfig(**{**dict(sequence_len=64, vocab_size=64, n_layer=2, n_embd=32, short_window=8,
                                    train_length=16, head_group=16, mixers="CACA", mlp="swiglu",
                                    pair_buckets=(61, 67), spelling_groups=True, spelling_trigrams=64), **changes}))
    model.init_weights()
    model.configure(TOKENIZER)
    with torch.no_grad():  # weights that have learned
        model.pairs.weight.normal_(0, 0.5)
        if model.spelling is not None:
            model.spelling.weight.normal_(0, 0.5)
        for block in model.transformer.h:
            block.attn.c_proj.weight.normal_(0, 0.1)
            block.mlp.c_proj.weight.normal_(0, 0.1)
    return model


def test_tokens_spelled_alike_read_the_same_pair_rows_and_differ_only_by_their_own_embeddings():
    model = spelled_model(spelling_trigrams=0)
    lower, upper = torch.tensor([[2, 0]]), torch.tensor([[2, 26]])   # "c a" and "c A"
    with torch.no_grad():
        model.transformer.wte.weight[26] = model.transformer.wte.weight[0]   # their embeddings made the same
    assert torch.equal(model.embed(lower, lower), model.embed(upper, upper))


def test_a_model_with_spellings_predicts_only_from_earlier_tokens_and_its_outputs_agree():
    model = spelled_model()
    x, y = torch.randint(0, 63, (2, 40)), torch.randint(0, 63, (2, 40))
    logp = model(x)
    assert torch.allclose(-logp.gather(-1, y[..., None])[..., 0].view(-1), model(x, y, reduction="none"), atol=1e-5)
    changed = x.clone()
    changed[:, 25:] = (changed[:, 25:] + 1) % 63
    assert torch.allclose(model(x)[:, :25], model(changed)[:, :25], atol=1e-5)


def test_a_head_that_places_tokens_by_their_bytes_gives_each_token_the_probability_of_its_place():
    model = spelled_model(output_spelling=True)
    plain = spelled_model()
    plain.load_state_dict({name: value for name, value in model.state_dict().items() if name != "lm_head.places"})
    x, y = torch.randint(0, 63, (2, 40)), torch.randint(0, 63, (2, 40))
    logp = model(x)
    assert torch.allclose(logp, plain(x)[..., torch.tensor(output_places(PIECES, {63}))], atol=1e-6)
    assert torch.allclose(-logp.gather(-1, y[..., None])[..., 0].view(-1), model(x, y, reduction="none"), atol=1e-5)


@pytest.mark.parametrize("changes", [{}, dict(output_spelling=True)], ids=["inputs", "inputs-and-outputs"])
def test_a_point_with_spellings_gives_back_its_predictions_without_the_tokenizer(tmp_path, monkeypatch, changes):
    model = spelled_model(**changes)
    save_scored(tmp_path, model, [], Gate(32, []), shared=False, kind="hybrid-pairs", hours=1.0, cooldown=0.0)
    monkeypatch.setattr(score.Tokenizer, "load", lambda path: types.SimpleNamespace(vocab=64, bos=63))
    _, loaded, _, _, _ = score.load_point(tmp_path)
    x = torch.randint(0, 63, (1, 30))
    assert torch.allclose(loaded(x), model(x), atol=1e-6)


@pytest.mark.parametrize("trigrams", [0, 64])
def test_a_model_with_spellings_reading_one_token_at_a_time_predicts_as_reading_the_row_whole(trigrams):
    model = spelled_model(spelling_trigrams=trigrams, mixers="A")
    x = torch.randint(0, 63, (1, 12))
    whole, cache = model(x), {}
    for position in range(12):
        logp, _ = model.step(int(x[0, position]), cache)
        assert torch.allclose(logp, whole[0, position], atol=1e-5)
