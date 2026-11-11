import json
import math

import numpy as np
import torch

from gpt import GPT, GPTConfig
from mixing import online_mixer, record, score_recording, ways
from state_counts import StateCounts, build, codes, count, fit, predictions, probabilities, states_of
from test_mixing import SUITES, encode, small_mixture
from test_olmes import make_selection

VOCAB = 64


def small_model():
    torch.manual_seed(0)
    model = GPT(GPTConfig(sequence_len=64, vocab_size=VOCAB, n_layer=2, n_embd=32, short_window=8, train_length=16,
                          head_group=16))
    model.init_weights()
    with torch.no_grad():  # a model as after training, whose states depend on what it read
        for block in model.transformer.h:
            block.attn.c_proj.weight.normal_(0, 0.1)
            block.mlp.c_proj.weight.normal_(0, 0.1)
    return model.eval()


def repeating(length=4000, period=7):
    """A corpus that says the same few tokens over and over, so that a state tells what follows."""
    return np.array([1 + position % period for position in range(length)], dtype=np.uint16)


def test_a_fitted_codes_bits_each_split_the_states_about_evenly_and_states_alike_share_more_of_them():
    generator = torch.Generator().manual_seed(0)
    states = torch.randn(4000, 24, generator=generator) * torch.linspace(3.0, 0.2, 24) + 5.0   # off centre, uneven
    mean, projection = fit(states, 12)
    coded = codes(states, mean, projection)
    for bit in range(12):
        assert 0.4 < ((coded >> bit) & 1).float().mean().item() < 0.6
    assert coded.max().item() < 1 << 12
    near = codes(states + 0.01 * torch.randn(states.shape, generator=generator), mean, projection)
    far = codes(states[torch.randperm(len(states), generator=generator)], mean, projection)
    differing = lambda other: sum(((coded ^ other) >> bit & 1).float().mean().item() for bit in range(12))
    assert differing(near) < 0.5 < 4 < differing(far)


def test_counting_keeps_for_each_levels_cells_what_followed_them_how_often_and_how_many_positions_they_hold():
    coded, following = [0b00, 0b00, 0b10, 0b10, 0b10, 0b11], [5, 5, 5, 6, 6, 7]
    tables = count(coded, following, vocab=10, levels=(1, 2))
    coarse, fine = tables[1], tables[2]
    assert coarse["keys"].tolist() == [5, 6, 17]   # the cell of the first bit: 0 (five positions), 1 (one)
    assert coarse["counts"].tolist() == [3, 2, 1]
    assert coarse["totals"].tolist() == [5, 1] and coarse["types"].tolist() == [2, 1]
    assert fine["keys"].tolist() == [5, 25, 26, 37] and fine["counts"].tolist() == [2, 1, 2, 1]
    assert fine["totals"].tolist() == [2, 0, 3, 1] and fine["types"].tolist() == [1, 0, 2, 1]


def test_a_level_gives_a_token_its_discounted_share_of_the_cell_and_the_rest_as_the_level_before_gave_it():
    coded, following = [0b00, 0b00, 0b10, 0b10, 0b10, 0b11], [5, 5, 5, 6, 6, 7]
    tables = count(coded, following, vocab=10, levels=(1, 2))
    start, d = 0.1, 0.75
    after = probabilities(tables, [0b10, 0b10, 0b01], [6, 9, 5], 10, [start] * 3, discount=d)
    coarse = (2 - d + d * 2 * start) / 5   # token 6 followed two of the five positions whose first bit is 0
    assert math.isclose(after[0, 0], coarse) and math.isclose(after[0, 1], (2 - d + d * 2 * coarse) / 3)
    unseen = d * 2 * start / 5   # token 9 followed none of them
    assert math.isclose(after[1, 0], unseen) and math.isclose(after[1, 1], d * 2 * unseen / 3)
    lone = (0 + d * 1 * start) / 1   # the cell of first bit 1 holds one position, followed by 7
    assert math.isclose(after[2, 0], lone) and math.isclose(after[2, 1], lone)   # the finer cell 01 is empty
    whole = probabilities(tables, [0b10] * 10, list(range(10)), 10, [start] * 10, discount=d)
    assert np.allclose(whole.sum(0), 1.0)   # after every level, a distribution over the tokens


def test_state_counts_of_a_corpus_that_repeats_give_what_follows_a_state_more_than_its_share_of_the_corpus(tmp_path):
    model, tokens = small_model(), repeating()
    reports = []
    state_counts = build(model, tokens, VOCAB, bits=16, levels=(4, 8, 12), length=32, rows=8, fit_rows=16,
                         report=lambda positions, seconds: reports.append(positions))
    assert state_counts.names == ["states 4", "states 8", "states 12"]
    states, after = next(states_of(model, tokens[1000:], 32, 4))
    log_probs, features = state_counts.target_log_probs(states, after)
    assert log_probs.shape == (4, 32, 3) and features.shape == (4, 32, 2)
    share = math.log(1 / 7)   # each of the seven tokens' share of the corpus, about
    assert log_probs[..., 0].mean().item() > share + 0.3 and log_probs[..., 2].mean() > log_probs[..., 0].mean()
    assert features[..., 1].max().item() == 3   # some state's cell of every level holds positions
    state_counts.save(tmp_path / "kept")
    (tmp_path / "kept" / "states.json").write_text(json.dumps(dict(levels=[4, 8, 12])))
    again = StateCounts.load(str(tmp_path / "kept"))
    assert again.names == ["kept 4", "kept 8", "kept 12"]
    assert torch.equal(again.target_log_probs(states, after)[0], log_probs)


def test_a_recordings_positions_are_predicted_after_each_level_and_score_beside_its_predictors(tmp_path):
    selection = make_selection(tmp_path)
    mixture = small_mixture()
    recording = record(mixture, encode, 0, selection, context=16, batch_tokens=40, suites=SUITES)
    corpus = np.array([token for text in ["the cat sat on the mat. "] * 80 for token in encode([text])[0]],
                      dtype=np.uint16)
    state_counts = build(mixture.model, corpus, VOCAB, bits=12, levels=(4, 8), length=16, rows=8, fit_rows=16)
    saved = predictions(state_counts, mixture.model, recording, encode, 0, selection, batch_tokens=40, suites=SUITES)
    assert saved["names"] == ["states 4", "states 8"]
    assert saved["log_probs"].shape == (len(recording["log_probs"]), 2) and saved["log_probs"].max() <= 0
    assert saved["features"].shape == (len(recording["log_probs"]), 2)
    for name, beside, mixer, prior in ways(recording, [0.05], [saved]):
        got, = score_recording(beside, selection, mixer, suites=SUITES, prior=prior)
        assert math.isfinite(got["bpb"])
