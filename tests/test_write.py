import types

import torch

import score
from gpt import GPT, GPTConfig
from learn import save_scored
from parts import Gate, Mixture, OnlineMixture
from write import write


def small_model():
    torch.manual_seed(0)
    model = GPT(GPTConfig(sequence_len=64, vocab_size=64, n_layer=2, n_embd=32, short_window=8, train_length=16,
                          head_group=16))
    model.init_weights()
    with torch.no_grad():  # a model as after training, whose predictions differ from token to token
        for block in model.transformer.h:
            block.attn.c_proj.weight.normal_(0, 0.1)
            block.mlp.c_proj.weight.normal_(0, 0.1)
    return model.eval()


def fixed(log_probs, seen=None):
    """A predictor that gives every position the same log-probabilities, and keeps how many tokens it was given."""

    def predictor(x):
        if seen is not None:
            seen.append(x.shape[1])
        return log_probs.expand(*x.shape, -1)

    return predictor


def test_writing_at_temperature_zero_continues_with_the_likeliest_token_each_time():
    model = small_model()
    prompt = [0, 5, 9]
    written = list(write(model, prompt, 6, temperature=0))
    read = list(prompt)
    for token in written:
        with torch.no_grad():
            assert token == int(model(torch.tensor([read]))[0, -1].argmax())
        read.append(token)


def test_writing_draws_only_among_the_top_k_likeliest_tokens():
    probs = torch.full((64,), 0.5 / 62)
    probs[3], probs[7] = 0.3, 0.2
    written = list(write(fixed(probs.log()), [0], 200, top_k=2, generator=torch.Generator().manual_seed(0)))
    assert set(written) == {3, 7}


def test_writing_reads_at_most_the_context_before_each_token():
    seen = []
    list(write(fixed(torch.zeros(64).log_softmax(-1), seen), [0, 1], 6, context=4))
    assert seen == [2, 3, 4, 4, 4, 4]


def test_the_predictor_that_score_and_write_share_mixes_in_the_continuous_caches_asked_for(tmp_path, monkeypatch):
    model = small_model()
    gate = Gate(32, [])
    (tmp_path / "point").mkdir()
    save_scored(tmp_path / "point", model, [], gate, shared=False, kind="ours", hours=1.0, cooldown=0.0)
    monkeypatch.setattr(score.Tokenizer, "load", lambda path: types.SimpleNamespace(vocab=64, bos=0))
    x = torch.tensor([[0, 4, 9, 4, 9, 4, 2, 7]])
    _, plain, _, _, _ = score.predictor_of(tmp_path / "point")
    _, mixed, _, _, _ = score.predictor_of(tmp_path / "point", online=0.3, continuous_caches=[5.0])
    expected = OnlineMixture(Mixture(model, [], gate), 0.3, [5.0], 0.1)
    with torch.no_grad():
        assert torch.allclose(plain(x), model(x), atol=1e-6)
        assert torch.allclose(mixed(x), expected(x), atol=1e-6)
        assert not torch.allclose(mixed(x), model(x), atol=1e-3)


def test_writing_with_the_mixing_that_learns_learns_and_remembers_nothing_that_it_wrote():
    mixture = Mixture(small_model(), [], Gate(32, []))
    online = OnlineMixture(mixture, 0.3, sharpness=(20.0,), prior=0.45)  # a cache that would repeat what it saw
    # after a BOS alone nothing is known: the cache spreads its weight evenly, and the model's choice is kept
    assert list(write(online, [0], 30, temperature=0)) == list(write(mixture.model, [0], 30, temperature=0))
