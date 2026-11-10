import math

import numpy as np
import pytest
import torch

from gpt import GPT, GPTConfig
from library import Library
from mixing import (components, evidence_mixer, gate_mixer, library_readings, online_mixer, read_again, record,
                    score_recording, ungated)
from olmes import evaluate
from parts import PARTS, Gate, Mixture, OnlineMixture, document_memory
from test_olmes import make_selection

SUITES = {"test:bpb": "bpb"}


def encode(texts):
    return [[byte % 63 + 1 for byte in text.encode("utf-8")] for text in texts]


def small_mixture():
    torch.manual_seed(0)
    model = GPT(GPTConfig(sequence_len=64, vocab_size=64, n_layer=2, n_embd=32, short_window=8, train_length=16,
                          head_group=16))
    model.init_weights()
    parts = [PARTS[name](64, 0) for name in ("cache", "match")]
    gate = Gate(32, parts)
    with torch.no_grad():  # a model and a gate as after training, so that every reader matters
        for block in model.transformer.h:
            block.attn.c_proj.weight.normal_(0, 0.1)
            block.mlp.c_proj.weight.normal_(0, 0.1)
        for logit in gate.logits.values():
            logit.weight.normal_(0, 0.5)
            logit.bias.fill_(-1.0)
    return Mixture(model.eval(), parts, gate)


def test_the_gates_mixing_of_a_recording_scores_the_questions_as_the_mixture_does(tmp_path):
    selection = make_selection(tmp_path)
    mixture = small_mixture()
    for context in (16, 6):  # whole rows, and rows read in several windows
        expected = evaluate(mixture, encode, 0, context, selection, suites=SUITES, batch_tokens=40)
        recording = record(mixture, encode, 0, selection, context=context, batch_tokens=40, suites=SUITES,
                           sharpness=(5.0,))  # a reader that the gate does not weigh, at no prior weight
        got, = score_recording(recording, selection, gate_mixer, suites=SUITES)
        assert abs(got["bpb"] - expected["bpb"]) < 1e-5


def test_an_online_mixture_scores_the_questions_as_the_online_mixer_scores_a_recording_of_them(tmp_path):
    selection = make_selection(tmp_path)
    mixture = small_mixture()
    for context in (16, 6):
        online = OnlineMixture(mixture, 0.3, sharpness=(5.0, 20.0), prior=0.1)
        expected = evaluate(online, encode, 0, context, selection, suites=SUITES, batch_tokens=40)
        recording = record(mixture, encode, 0, selection, context=context, batch_tokens=40, suites=SUITES,
                           sharpness=(5.0, 20.0))
        got, = score_recording(recording, selection, online_mixer(0.3), suites=SUITES, prior=0.1)
        assert abs(got["bpb"] - expected["bpb"]) < 1e-5


def test_readers_kept_without_the_gate_mix_from_their_prior_weights_alone(tmp_path):
    selection = make_selection(tmp_path)
    mixture = small_mixture()
    recording = record(mixture, encode, 0, selection, context=16, batch_tokens=40, suites=SUITES)
    score = lambda readers, prior: score_recording(ungated(recording, readers), selection, gate_mixer, suites=SUITES,
                                                   prior=prior)[0]["bpb"]
    model = evaluate(mixture.core, encode, 0, 16, selection, suites=SUITES, batch_tokens=40)["bpb"]
    assert abs(score(["model"], [1.0]) - model) < 1e-5  # the model alone, as its own evaluation scores it
    assert score(["cache", "match"], [1.0, 0.0]) == pytest.approx(score(["cache"], [1.0]))
    # two readers at a half each: as one reader that gives every token the mean of their probabilities
    names = recording["names"]
    mean = math.log(0.5) + torch.logaddexp(recording["log_probs"][:, names.index("cache")],
                                           recording["log_probs"][:, names.index("match")])
    one = dict(recording, names=["mean"], log_probs=mean[:, None], log_weights=recording["log_weights"][:, :0])
    expected, = score_recording(one, selection, gate_mixer, suites=SUITES, prior=[1.0])
    assert score(["cache", "match"], [0.5, 0.5]) == pytest.approx(expected["bpb"])


def answered_library(**settings):
    """A library whose corpus holds the selection's questions with their answers."""
    answered = [token for text in ("Q0? A: aaaa", "Q1? A: aab") for token in [0, *encode([text])[0]]]
    return Library.of(answered, 64, 0, **settings)


def test_an_online_mixture_with_libraries_scores_the_questions_as_the_online_mixer_scores_their_recorded_readings(
        tmp_path):
    selection = make_selection(tmp_path)
    mixture = small_mixture()
    libraries = [answered_library(threads=2), Library.of([0, *encode(["Q0? B: none of these"])[0]], 64, 0)]
    setting = [(libraries[0].lowest, libraries[0].discount, False)]
    for context in (16, 6):
        online = OnlineMixture(mixture, 0.3, sharpness=(5.0,), prior=0.1, libraries=libraries, library_prior=0.2)
        expected = evaluate(online, encode, 0, context, selection, suites=SUITES, batch_tokens=40)
        recording = record(mixture, encode, 0, selection, context=context, batch_tokens=40, suites=SUITES,
                           sharpness=(5.0,))
        read = [library_readings(recording, library, encode, 0, selection, settings=setting, suites=SUITES)
                for library in libraries]
        beside = dict(recording, names=recording["names"] + ["first", "second"],
                      log_probs=torch.cat([recording["log_probs"], *(each["log_probs"] for each in read)], 1))
        got, = score_recording(beside, selection, online_mixer(0.3), suites=SUITES, prior=[0.1, 0.2, 0.2])
        assert abs(got["bpb"] - expected["bpb"]) < 1e-5
        plain = evaluate(OnlineMixture(mixture, 0.3, sharpness=(5.0,), prior=0.1), encode, 0, context, selection,
                         suites=SUITES, batch_tokens=40)
        assert expected["bpb"] < plain["bpb"] - 0.1  # the first corpus holds the answers


def test_an_online_mixture_that_does_not_learn_and_remembers_nothing_reads_as_its_mixture():
    mixture = small_mixture()
    tokens = torch.randint(1, 64, (3, 25))
    tokens[:, 12] = 0  # a second document in each row
    idx, targets = tokens[:, :-1], tokens[:, 1:]
    with torch.no_grad():
        assert torch.allclose(OnlineMixture(mixture, 0.0)(idx, targets, reduction="none"),
                              mixture(idx, targets, reduction="none"), atol=1e-5)


@pytest.mark.parametrize("with_library", [False, True])
def test_an_online_mixtures_distributions_sum_to_one_and_give_each_next_token_the_probability_it_scores(with_library):
    mixture = small_mixture()
    tokens = torch.randint(1, 64, (3, 25))
    idx, targets = tokens[:, :-1], tokens[:, 1:]
    libraries = [Library.of(tokens.flatten().tolist() * 2, 64, 0), Library.of([0, 1, 2, 3], 64, 0)] * with_library
    online = OnlineMixture(mixture, 0.3, sharpness=(5.0,), prior=0.1, libraries=libraries, library_prior=0.2)
    with torch.no_grad():
        whole = online(idx)
        scored = -online(idx, targets, reduction="none").view(targets.shape)
    assert torch.allclose(whole.logsumexp(-1), torch.zeros(targets.shape), atol=1e-5)
    assert torch.allclose(whole.gather(-1, targets[..., None])[..., 0], scored, atol=1e-5)


def test_online_mixers_move_weight_to_the_reader_that_keeps_being_right():
    steps = 50
    log_probs = np.log(np.tile([0.01, 0.5], (1, steps, 1)))  # the gate's favourite reader keeps being wrong
    log_weights = np.log(np.tile([0.9, 0.1], (1, steps, 1)))
    valid = np.ones((1, steps), bool)
    gate = gate_mixer(log_probs, log_weights, valid)
    for mixer in (online_mixer(0.3), evidence_mixer(0.3, 1.0)):
        mixed = mixer(log_probs, log_weights, valid)
        assert np.isclose(mixed[0, 0], gate[0, 0])  # nothing read yet
        assert mixed[0, -1] > gate[0, -1] + 1.0


def test_a_document_memory_gives_a_target_the_weight_of_the_earlier_positions_like_this_one_that_it_followed():
    torch.manual_seed(0)
    hidden = torch.randn(1, 6, 8)
    hidden[0, 5] = hidden[0, 2]
    targets = torch.tensor([[1, 2, 7, 3, 4, 7]])
    log_p = document_memory(hidden, targets, sharpness=50.0, vocab=10, floor=0.01)
    assert math.isclose(log_p[0, 0].item(), math.log(1 / 10), rel_tol=1e-6)  # nothing read before it
    assert log_p[0, 5].exp().item() > 0.9  # its twin at position 2 was followed by the same token
    assert log_p[0, 3].exp().item() < 0.01  # no earlier position was followed by its target


def test_reading_a_recording_again_meets_the_same_tokens_at_the_same_positions(tmp_path):
    selection = make_selection(tmp_path)
    mixture = small_mixture()
    recording = record(mixture, encode, 0, selection, context=6, batch_tokens=40, suites=SUITES)

    def read(inputs, targets, model):
        again, _ = components(mixture, inputs, targets)
        return torch.stack([again[..., 0], model], -1)

    values = read_again(recording, read, encode, 0, selection, batch_tokens=17, suites=SUITES)  # in other batches
    assert torch.allclose(values[:, 0], recording["log_probs"][:, 0], atol=1e-5)
    assert torch.equal(values[:, 1], recording["log_probs"][:, 0])


def test_a_library_corrects_the_recorded_model_only_where_its_corpus_holds_the_context(tmp_path):
    selection = make_selection(tmp_path)
    recording = record(small_mixture(), encode, 0, selection, context=6, batch_tokens=40, suites=SUITES)
    model = recording["log_probs"][:, 0]
    apart = library_readings(recording, Library.of([0, 0, 0], 64, 0), encode, 0, selection, suites=SUITES)
    corrected = [column for column, name in enumerate(apart["names"]) if name.startswith("model+")]
    assert corrected and apart["names"][0].startswith("library")
    for column in corrected:  # a corpus of document starts alone shares no context of two tokens with the questions
        assert torch.allclose(apart["log_probs"][:, column], model, atol=1e-6)
    assert apart["features"].shape == (len(model), 2)
    read = library_readings(recording, answered_library(), encode, 0, selection, suites=SUITES)
    for column in corrected:  # a corpus that holds the questions with their answers
        assert read["log_probs"][:, column].sum() > model.sum() + 1
