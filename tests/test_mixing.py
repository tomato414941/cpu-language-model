import math

import numpy as np
import pytest
import torch

import olmes_measure
from language_model_evaluation import paloma

import evaluation
from corpus_index import CorpusIndex
from gpt import GPT, GPTConfig
from helpers import MEMBERS, fetched, members_files
from mixing import (EXACT_SETTINGS, as_one, components, corpus_index_predictions, dynamic_recording, evidence_mixer,
                    gate_mixer, load_candidates, load_models, model_sets, online_mixer, only, predict_again, record,
                    remembering_recording, score_recording, side_by_side, temperature_predictions, ungated, ways)
from olmes import answer_reader, evaluate
from parts import PARTS, Gate, Mixture, OnlineMixture, continuous_cache, continuous_caches, remembering_caches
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
    with torch.no_grad():  # a model and a gate as after training, so that every predictor matters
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
                           sharpness=(5.0,))  # a predictor that the gate does not weigh, at no prior weight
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


def test_predictors_kept_without_the_gate_mix_from_their_prior_weights_alone(tmp_path):
    selection = make_selection(tmp_path)
    mixture = small_mixture()
    recording = record(mixture, encode, 0, selection, context=16, batch_tokens=40, suites=SUITES)
    score = lambda predictors, prior: score_recording(ungated(recording, predictors), selection, gate_mixer,
                                                      suites=SUITES, prior=prior)[0]["bpb"]
    model = evaluate(mixture.model, encode, 0, 16, selection, suites=SUITES, batch_tokens=40)["bpb"]
    assert abs(score(["model"], [1.0]) - model) < 1e-5  # the model alone, as its own evaluation scores it
    assert score(["cache", "match"], [1.0, 0.0]) == pytest.approx(score(["cache"], [1.0]))
    # two predictors at a half each: as one predictor that gives every token the mean of their probabilities
    names = recording["names"]
    mean = math.log(0.5) + torch.logaddexp(recording["log_probs"][:, names.index("cache")],
                                           recording["log_probs"][:, names.index("match")])
    one = dict(recording, names=["mean"], log_probs=mean[:, None], log_weights=recording["log_weights"][:, :0])
    expected, = score_recording(one, selection, gate_mixer, suites=SUITES, prior=[1.0])
    assert score(["cache", "match"], [0.5, 0.5]) == pytest.approx(expected["bpb"])


def answered_corpus_index(**settings):
    """A corpus index whose corpus holds the selection's questions with their answers."""
    answered = [token for text in ("Q0? A: aaaa", "Q1? A: aab") for token in [0, *encode([text])[0]]]
    return CorpusIndex.of(answered, 64, 0, **settings)


def test_an_online_mixture_with_corpus_indexes_scores_the_questions_as_the_online_mixer_scores_their_recording(
        tmp_path):
    selection = make_selection(tmp_path)
    mixture = small_mixture()
    corpus_indexes = [answered_corpus_index(threads=2),
                      CorpusIndex.of([0, *encode(["Q0? B: none of these"])[0]], 64, 0)]
    setting = [(corpus_indexes[0].lowest, corpus_indexes[0].discount, False)]
    for context in (16, 6):
        online = OnlineMixture(mixture, 0.3, sharpness=(5.0,), prior=0.1, corpus_indexes=corpus_indexes,
                               corpus_index_prior=0.2)
        expected = evaluate(online, encode, 0, context, selection, suites=SUITES, batch_tokens=40)
        recording = record(mixture, encode, 0, selection, context=context, batch_tokens=40, suites=SUITES,
                           sharpness=(5.0,))
        predicted = [corpus_index_predictions(recording, corpus_index, encode, 0, selection, settings=setting,
                                              suites=SUITES) for corpus_index in corpus_indexes]
        beside = dict(recording, names=recording["names"] + ["first", "second"],
                      log_probs=torch.cat([recording["log_probs"], *(each["log_probs"] for each in predicted)], 1))
        got, = score_recording(beside, selection, online_mixer(0.3), suites=SUITES, prior=[0.1, 0.2, 0.2])
        assert abs(got["bpb"] - expected["bpb"]) < 1e-5
        plain = evaluate(OnlineMixture(mixture, 0.3, sharpness=(5.0,), prior=0.1), encode, 0, context, selection,
                         suites=SUITES, batch_tokens=40)
        assert expected["bpb"] < plain["bpb"] - 0.1  # the first corpus holds the answers


def test_an_online_mixture_that_does_not_learn_and_has_no_caches_predicts_as_its_mixture():
    mixture = small_mixture()
    tokens = torch.randint(1, 64, (3, 25))
    tokens[:, 12] = 0  # a second document in each row
    idx, targets = tokens[:, :-1], tokens[:, 1:]
    with torch.no_grad():
        assert torch.allclose(OnlineMixture(mixture, 0.0)(idx, targets, reduction="none"),
                              mixture(idx, targets, reduction="none"), atol=1e-5)


@pytest.mark.parametrize("with_corpus_index", [False, True])
def test_an_online_mixtures_distributions_sum_to_one_and_give_each_next_token_the_probability_it_scores(
        with_corpus_index):
    mixture = small_mixture()
    tokens = torch.randint(1, 64, (3, 25))
    idx, targets = tokens[:, :-1], tokens[:, 1:]
    corpus_indexes = [CorpusIndex.of(tokens.flatten().tolist() * 2, 64, 0),
                      CorpusIndex.of([0, 1, 2, 3], 64, 0)] * with_corpus_index
    online = OnlineMixture(mixture, 0.3, sharpness=(5.0,), prior=0.1, corpus_indexes=corpus_indexes,
                           corpus_index_prior=0.2)
    with torch.no_grad():
        whole = online(idx)
        scored = -online(idx, targets, reduction="none").view(targets.shape)
    assert torch.allclose(whole.logsumexp(-1), torch.zeros(targets.shape), atol=1e-5)
    assert torch.allclose(whole.gather(-1, targets[..., None])[..., 0], scored, atol=1e-5)


def test_online_mixers_move_weight_to_the_predictor_that_keeps_being_right():
    steps = 50
    log_probs = np.log(np.tile([0.01, 0.5], (1, steps, 1)))  # the gate's favourite predictor keeps being wrong
    log_weights = np.log(np.tile([0.9, 0.1], (1, steps, 1)))
    valid = np.ones((1, steps), bool)
    gate = gate_mixer(log_probs, log_weights, valid)
    for mixer in (online_mixer(0.3), evidence_mixer(0.3, 1.0)):
        mixed = mixer(log_probs, log_weights, valid)
        assert np.isclose(mixed[0, 0], gate[0, 0])  # nothing seen yet
        assert mixed[0, -1] > gate[0, -1] + 1.0


def test_a_continuous_cache_gives_a_target_the_weight_of_the_earlier_positions_like_this_one_that_it_followed():
    torch.manual_seed(0)
    hidden = torch.randn(1, 6, 8)
    hidden[0, 5] = hidden[0, 2]
    targets = torch.tensor([[1, 2, 7, 3, 4, 7]])
    log_p = continuous_cache(hidden, targets, sharpness=50.0, vocab=10, floor=0.01)
    assert math.isclose(log_p[0, 0].item(), math.log(1 / 10), rel_tol=1e-6)  # no position before it
    assert log_p[0, 5].exp().item() > 0.9  # its twin at position 2 was followed by the same token
    assert log_p[0, 3].exp().item() < 0.01  # no earlier position was followed by its target


def test_caches_of_several_sharpnesses_at_once_predict_as_each_does_alone():
    torch.manual_seed(0)
    hidden, targets = torch.randn(3, 40, 16), torch.randint(0, 6, (3, 40))
    targets[1, 5:9] = -1  # positions whose following token is not known are not used
    hidden[2, 1:] = -hidden[2, :1]  # a row whose later positions are all unlike its first
    sharpness = (5.0, 20.0, 200.0)
    together = continuous_caches(hidden, targets, sharpness, vocab=6)
    for found, each in zip(together, sharpness):
        alone = continuous_cache(hidden, targets, each, vocab=6)
        known = targets >= 0
        assert torch.allclose(found[known], alone[known], atol=1e-4)


def test_predicting_a_recording_again_meets_the_same_tokens_at_the_same_positions(tmp_path):
    selection = make_selection(tmp_path)
    mixture = small_mixture()
    recording = record(mixture, encode, 0, selection, context=6, batch_tokens=40, suites=SUITES)

    def predict(inputs, targets, model):
        again, _ = components(mixture, inputs, targets)
        return torch.stack([again[..., 0], model], -1)

    values = predict_again(recording, predict, encode, 0, selection, batch_tokens=17, suites=SUITES)  # other batches
    assert torch.allclose(values[:, 0], recording["log_probs"][:, 0], atol=1e-5)
    assert torch.equal(values[:, 1], recording["log_probs"][:, 0])


def test_a_corpus_index_corrects_the_recorded_model_only_where_its_corpus_holds_the_context(tmp_path):
    selection = make_selection(tmp_path)
    recording = record(small_mixture(), encode, 0, selection, context=6, batch_tokens=40, suites=SUITES)
    model = recording["log_probs"][:, 0]
    apart = corpus_index_predictions(recording, CorpusIndex.of([0, 0, 0], 64, 0), encode, 0, selection, suites=SUITES)
    corrected = [column for column, name in enumerate(apart["names"]) if name.startswith("model+")]
    assert corrected and apart["names"][0].startswith("corpus index")
    for column in corrected:  # a corpus of document starts alone shares no context of two tokens with the questions
        assert torch.allclose(apart["log_probs"][:, column], model, atol=1e-6)
    assert apart["features"].shape == (len(model), 2)
    informed = corpus_index_predictions(recording, answered_corpus_index(), encode, 0, selection, suites=SUITES)
    for column in corrected:  # a corpus that holds the questions with their answers
        assert informed["log_probs"][:, column].sum() > model.sum() + 1


def test_a_corpus_index_that_counts_exactly_names_its_settings_so_and_corrects_the_model_where_it_knows(tmp_path):
    selection = make_selection(tmp_path)
    recording = record(small_mixture(), encode, 0, selection, context=6, batch_tokens=40, suites=SUITES)
    model = recording["log_probs"][:, 0]
    exact = answered_corpus_index()
    exact.exact = True
    informed = corpus_index_predictions(recording, exact, encode, 0, selection, EXACT_SETTINGS, suites=SUITES)
    assert informed["names"] == ["exact corpus index 1 256", "exact corpus index 1 1024",
                                 "exact corpus index 1 4096", "model+exact corpus index 1 256"]
    assert informed["log_probs"][:, 3].sum() > model.sum() + 1   # the model, corrected by a corpus that holds answers


def test_models_side_by_side_are_predictors_of_their_own_beside_the_first_ones_parts(tmp_path):
    selection = make_selection(tmp_path)
    recording = record(small_mixture(), encode, 0, selection, context=16, batch_tokens=40, suites=SUITES)
    worse = dict(recording, log_probs=recording["log_probs"] - 1.0)   # a model that gives every target less
    beside = side_by_side({"one": recording, "other": worse})
    assert beside["names"] == ["one model", "other model", "cache", "match"]
    assert torch.equal(beside["log_probs"][:, 1], worse["log_probs"][:, 0])
    alone, = score_recording(side_by_side({"one": recording}), selection, online_mixer(0.3), suites=SUITES,
                             prior=[0.8, 0.1, 0.1])
    both, = score_recording(beside, selection, online_mixer(0.3), suites=SUITES, prior=[0.4, 0.4, 0.1, 0.1])
    assert alone["bpb"] < both["bpb"] < alone["bpb"] + 1.0   # the worse model costs something, less than its own gap


def predictions(recording, names, shift):
    """Predictions of a recording's positions under each name: the model's, less `shift`."""
    model = recording["log_probs"][:, :1]
    return dict(names=list(names), log_probs=torch.cat([model - shift] * len(names), 1))


def test_saved_predictions_are_scored_beside_the_recording_and_beside_the_corpus_indexes_side_by_side(tmp_path):
    selection = make_selection(tmp_path)
    recording = record(small_mixture(), encode, 0, selection, context=16, batch_tokens=40, suites=SUITES,
                       sharpness=(5.0,))
    saved = [predictions(recording, ["pairs near", "pairs far"], 0.5)]
    listed = {name: (beside, mixer, prior) for name, beside, mixer, prior in ways(recording, [0.05], saved)}
    assert list(listed) == ["gate", "online 0.3, continuous caches 0.1", "pairs near at 0.05", "pairs far at 0.05",
                            "all 2 at 0.05 each"]
    beside, mixer, prior = listed["all 2 at 0.05 each"]
    assert beside["names"] == recording["names"] + ["pairs near", "pairs far"] and prior == [0.1, 0.05, 0.05]
    indexed = [(label, predictions(recording, ["corpus index 1 0.75", "model+corpus index 2 0.75"], 0.2))
               for label in ("web", "code")]
    listed = {name: (beside, mixer, prior)
              for name, beside, mixer, prior in ways(recording, [0.05], saved, indexed, together=True,
                                                     predictors=["corpus index 1 0.75"])}
    assert list(listed) == [
        "gate", "online 0.3, continuous caches 0.1", "together: corpus index 1 0.75 at 0.05 each",
        "together and pairs near at 0.05", "together and pairs far at 0.05", "together and all 2 at 0.05 each",
        "without the model, the parts and the corpus indexes: corpus index 1 0.75",
        "without the model, the corpus indexes: corpus index 1 0.75"]
    beside, mixer, prior = listed["together and pairs far at 0.05"]
    assert beside["names"] == recording["names"] + ["web corpus index 1 0.75", "code corpus index 1 0.75", "pairs far"]
    assert prior == [0.1, 0.05, 0.05, 0.05]
    for beside, mixer, prior in listed.values():   # every way scores the questions
        got, = score_recording(beside, selection, mixer, suites=SUITES, prior=prior)
        assert math.isfinite(got["bpb"])


def test_many_corpus_indexes_together_are_scored_only_at_priors_that_leave_some_weight_to_the_model(tmp_path):
    selection = make_selection(tmp_path)
    recording = record(small_mixture(), encode, 0, selection, context=16, batch_tokens=40, suites=SUITES,
                       sharpness=(5.0,))
    indexed = [(f"slice {number}", predictions(recording, ["corpus index 1 0.75"], 0.2)) for number in range(20)]
    listed = {name: (beside, mixer, prior)
              for name, beside, mixer, prior in ways(recording, [0.05, 0.01], indexed=indexed, together=True)}
    assert "together: corpus index 1 0.75 at 0.01 each" in listed   # 0.1 + 20 x 0.01
    assert not any("at 0.05" in name for name in listed)            # 0.1 + 20 x 0.05 leaves the model nothing
    for beside, mixer, prior in listed.values():
        got, = score_recording(beside, selection, mixer, suites=SUITES, prior=prior)
        assert math.isfinite(got["bpb"])


def test_corpus_indexes_apart_are_each_scored_alone_and_beside_the_recording(tmp_path):
    selection = make_selection(tmp_path)
    recording = record(small_mixture(), encode, 0, selection, context=16, batch_tokens=40, suites=SUITES)
    indexed = [("web", predictions(recording, ["corpus index 1 0.75", "corpus index 2 0.75"], 0.2))]
    listed = {name: (beside, mixer, prior) for name, beside, mixer, prior in ways(recording, [0.1], indexed=indexed)}
    assert list(listed) == ["gate", "online 0.3, continuous caches 0.1", "web: corpus index 1 0.75 alone",
                            "web: corpus index 1 0.75 at 0.1", "web: corpus index 2 0.75 alone",
                            "web: corpus index 2 0.75 at 0.1"]
    beside, mixer, prior = listed["web: corpus index 2 0.75 alone"]
    alone, = score_recording(beside, selection, mixer, suites=SUITES, prior=prior)
    model, = score_recording(recording, selection, lambda log_probs, log_weights, valid: log_probs[..., 0],
                             suites=SUITES)
    assert alone["bpb"] > model["bpb"]   # the model's predictions less 0.2 nats a token


def test_a_recording_alone_is_scored_with_the_model_alone_the_gate_and_mixers_that_go_on_learning(tmp_path):
    selection = make_selection(tmp_path)
    recording = record(small_mixture(), encode, 0, selection, context=16, batch_tokens=40, suites=SUITES,
                       sharpness=(5.0,))
    names = [name for name, *_ in ways(recording)]
    assert names[:3] == ["model alone", "gate", "online 0.01"] and "online 0.3, continuous caches 0.1" in names
    plain = record(small_mixture(), encode, 0, selection, context=16, batch_tokens=40, suites=SUITES)
    assert not any("continuous caches" in name for name, *_ in ways(plain))


def test_models_are_scored_each_alone_the_later_ones_together_and_all_and_under_other_mixers_if_asked(tmp_path):
    selection = make_selection(tmp_path)
    recording = record(small_mixture(), encode, 0, selection, context=16, batch_tokens=40, suites=SUITES)
    worse = dict(recording, log_probs=recording["log_probs"] - 1.0)
    recordings = {"base": recording, "prose": worse, "code": worse}
    listed = {name: (beside, mixer, priors) for name, beside, mixer, priors in model_sets(recordings)}
    assert list(listed) == ["base", "prose", "code", "prose + code", "base + prose + code"]
    beside, mixer, priors = listed["base + prose + code"]
    assert beside["names"] == ["base model", "prose model", "code model", "cache", "match"]
    assert priors == pytest.approx([0.7 / 3] * 3 + [0.15] * 2)
    more = [name for name, *_ in model_sets(recordings, mixers=True)]
    assert "base" in more and "base, online 1" not in more   # a model alone has nothing to mix among models
    assert "prose + code, evidence 1 keep 1" in more and "base + prose + code, online 0.1" in more
    for name, beside, mixer, priors in model_sets({"base": recording, "prose": worse}, mixers=True):
        got, = score_recording(beside, selection, mixer, suites=SUITES, prior=priors)
        assert math.isfinite(got["bpb"])


def test_a_model_scored_by_itself_has_no_other_predictor_beside_it(tmp_path):
    selection = make_selection(tmp_path)
    recording = record(small_mixture(), encode, 0, selection, context=16, batch_tokens=40, suites=SUITES)
    listed = {name: (side, mixer, priors) for name, side, mixer, priors in model_sets({"base": recording}, plain=True)}
    assert list(listed) == ["base", "base, the model by itself"]
    side, mixer, priors = listed["base, the model by itself"]
    assert side["names"] == ["base model"] and priors == [1.0]
    alone, = score_recording(side, selection, mixer, suites=SUITES, prior=priors)
    model = lambda log_probs, log_weights, valid: log_probs[..., 0]
    expected, = score_recording(recording, selection, model, suites=SUITES)
    assert alone["bpb"] == pytest.approx(expected["bpb"])


def test_a_model_by_itself_is_scored_again_with_only_the_saved_predictions_beside_it(tmp_path):
    selection = make_selection(tmp_path)
    recording = record(small_mixture(), encode, 0, selection, context=16, batch_tokens=40, suites=SUITES,
                       sharpness=(5.0,))  # a continuous cache, which the model by itself leaves out
    saved = [predictions(recording, ["corpus index 1 0.75"], -0.3)]
    listed = {name: (side, mixer, priors) for name, side, mixer, priors
              in model_sets({"base": recording}, saved=saved, priors=[0.1], plain=True)}
    side, mixer, priors = listed["base, the model by itself, with 1 beside at 0.1 each"]
    assert side["names"] == ["base model", "corpus index 1 0.75"] and priors == pytest.approx([0.9, 0.1])
    beside, = score_recording(side, selection, mixer, suites=SUITES, prior=priors)
    side, mixer, priors = listed["base, the model by itself"]
    alone, = score_recording(side, selection, mixer, suites=SUITES, prior=priors)
    assert beside["bpb"] < alone["bpb"]  # the saved predictions are better than the model's own


def test_models_are_scored_again_with_saved_predictions_beside_them_which_take_their_share_from_all_the_others(
        tmp_path):
    selection = make_selection(tmp_path)
    recording = record(small_mixture(), encode, 0, selection, context=16, batch_tokens=40, suites=SUITES)
    worse = dict(recording, log_probs=recording["log_probs"] - 1.0)
    recordings = {"base": recording, "prose": worse}
    saved = [predictions(recording, ["corpus index 1 0.75", "model+corpus index 2 0.75"], -0.3) for _ in range(2)]
    listed = {name: (beside, mixer, priors)
              for name, beside, mixer, priors in model_sets(recordings, saved=saved, priors=[0.05],
                                                            predictors=["corpus index 1 0.75"])}
    assert list(listed) == ["base", "base, with 2 beside at 0.05 each", "prose", "prose, with 2 beside at 0.05 each",
                            "base + prose", "base + prose, with 2 beside at 0.05 each"]
    beside, mixer, priors = listed["base + prose, with 2 beside at 0.05 each"]
    assert beside["names"] == ["base model", "prose model", "cache", "match", "corpus index 1 0.75",
                               "corpus index 1 0.75"]
    assert priors == pytest.approx([0.315, 0.315, 0.135, 0.135, 0.05, 0.05])
    scores = {name: score_recording(beside, selection, mixer, suites=SUITES, prior=priors)[0]["bpb"]
              for name, (beside, mixer, priors) in listed.items()}
    assert scores["base, with 2 beside at 0.05 each"] < scores["base"]   # predictions that give every target more
    with pytest.raises(ValueError, match="other positions"):
        list(model_sets(recordings, saved=[dict(names=["short"], log_probs=recording["log_probs"][:5, :1])]))


def test_candidates_are_scored_each_added_to_the_saved_predictions_and_all_together(tmp_path):
    selection = make_selection(tmp_path)
    recording = record(small_mixture(), encode, 0, selection, context=16, batch_tokens=40, suites=SUITES)
    saved = [predictions(recording, ["corpus index 1 0.75"], 0.2) for _ in range(2)]
    torch.save(predictions(recording, ["corpus index 1 0.75", "model+corpus index 2 0.75"], -0.3), tmp_path / "news.pt")
    torch.save(predictions(recording, ["corpus index 1 0.75"], 1.0), tmp_path / "books.pt")
    candidates = load_candidates([tmp_path / "news.pt", tmp_path / "books.pt"], ["corpus index 1 0.75"])
    assert [label for label, _ in candidates] == ["news", "books"]
    listed = {name: (side, mixer, priors)
              for name, side, mixer, priors in model_sets({"base": recording}, saved=saved, priors=[0.05, 0.4],
                                                          candidates=candidates)}
    assert list(listed) == ["base", "base, with 2 beside at 0.05 each", "base, with 2 beside and news at 0.05 each",
                            "base, with 2 beside and books at 0.05 each", "base, with 2 beside and all 2 at 0.05 each",
                            "base, with 2 beside at 0.4 each"]   # 3 or 4 at 0.4 would leave the model nothing
    side, mixer, priors = listed["base, with 2 beside and news at 0.05 each"]
    assert side["names"][-3:] == ["corpus index 1 0.75", "corpus index 1 0.75", "news"]
    assert priors[-3:] == [0.05] * 3 and sum(priors) == pytest.approx(1.0)
    scores = {name: score_recording(side, selection, mixer, suites=SUITES, prior=priors)[0]["bpb"]
              for name, (side, mixer, priors) in listed.items()}
    # predictions that give every target more help; ones that give it less do not
    assert scores["base, with 2 beside and news at 0.05 each"] < scores["base, with 2 beside at 0.05 each"]
    assert scores["base, with 2 beside and books at 0.05 each"] > scores["base, with 2 beside and news at 0.05 each"]
    alone = [name for name, *_ in model_sets({"base": recording}, priors=[0.05], candidates=candidates)]
    assert alone == ["base", "base, with news at 0.05 each", "base, with books at 0.05 each",
                     "base, with all 2 at 0.05 each"]


def test_models_read_from_their_files_are_scored_in_every_set_with_the_first_ones_parts_beside(tmp_path):
    selection = make_selection(tmp_path)
    recording = record(small_mixture(), encode, 0, selection, context=16, batch_tokens=40, suites=SUITES)
    worse = dict(recording, log_probs=recording["log_probs"] - 1.0)
    saved = predictions(recording, ["corpus index 1 0.75", "model+corpus index 2 0.75"], -0.3)
    for name, value in (("base", recording), ("prose", worse), ("code", worse), ("web", saved)):
        torch.save(value, tmp_path / f"{name}.pt")
    recordings, beside = load_models([f"{name}={tmp_path / name}.pt" for name in ("base", "prose", "code")],
                                     [tmp_path / "web.pt"], ["corpus index 1 0.75"])
    assert sorted(recordings["prose"]) == ["log_probs", "windows"] and recordings["prose"]["log_probs"].shape[1] == 1
    assert beside[0]["names"] == ["corpus index 1 0.75"]
    listed = {name: (side, mixer, priors)
              for name, side, mixer, priors in model_sets(recordings, saved=beside, priors=[0.05])}
    assert list(listed) == [
        "base", "base, with 1 beside at 0.05 each", "prose", "prose, with 1 beside at 0.05 each", "code",
        "code, with 1 beside at 0.05 each", "prose + code", "prose + code, with 1 beside at 0.05 each",
        "base + prose + code", "base + prose + code, with 1 beside at 0.05 each"]
    side, mixer, priors = listed["prose + code"]   # a set without the first model still has the first one's parts
    assert side["names"] == ["prose model", "code model", "cache", "match"]
    assert torch.equal(side["log_probs"][:, 2:], recording["log_probs"][:, 1:])
    scores = {name: score_recording(side, selection, mixer, suites=SUITES, prior=priors)[0]["bpb"]
              for name, (side, mixer, priors) in listed.items()}
    assert all(math.isfinite(score) for score in scores.values()) and scores["base"] < scores["prose"]
    index = corpus_index_predictions(recording, CorpusIndex.of(encode(["the cat sat on the mat"])[0], 64, 0), encode,
                                     0, selection, suites=SUITES)
    torch.save(index, tmp_path / "slice.pt")
    _, merged = load_models([f"base={tmp_path / 'base'}.pt"], [tmp_path / "slice.pt"] * 4, ["corpus index 1 0.75"],
                            [2])
    assert len(merged) == 2 and merged[0]["names"] == ["corpus index 1 0.75"]   # twice the same slice: itself
    assert torch.allclose(merged[0]["log_probs"][:, 0], index["log_probs"][:, index["names"].index("corpus index 1 0.75")],
                          atol=1e-5)
    with pytest.raises(ValueError, match="groups of 2"):
        load_models([f"base={tmp_path / 'base'}.pt"], [tmp_path / "slice.pt"] * 3, None, [2])
    # a size for each corpus index: three slices of one, then one that is whole; each has the features of one index
    _, uneven = load_models([f"base={tmp_path / 'base'}.pt"], [tmp_path / "slice.pt"] * 4, ["corpus index 1 0.75"],
                            [3, 1])
    assert len(uneven) == 2 and "features" in uneven[0] and torch.equal(uneven[1]["features"], index["features"])
    assert torch.allclose(uneven[0]["log_probs"], merged[0]["log_probs"], atol=1e-5)
    with pytest.raises(ValueError, match="groups of 3 2"):
        load_models([f"base={tmp_path / 'base'}.pt"], [tmp_path / "slice.pt"] * 4, None, [3, 2])
    # a negative size leaves so many files out: two slices as one, another file left out, then one whole
    torch.save(dict(index, log_probs=index["log_probs"] - 5.0), tmp_path / "other.pt")
    _, parted = load_models([f"base={tmp_path / 'base'}.pt"],
                            [tmp_path / "slice.pt", tmp_path / "slice.pt", tmp_path / "other.pt", tmp_path / "slice.pt"],
                            ["corpus index 1 0.75"], [2, -1, 1])
    assert len(parted) == 2 and torch.allclose(parted[0]["log_probs"], merged[0]["log_probs"], atol=1e-5)
    assert torch.equal(parted[1]["log_probs"], uneven[1]["log_probs"])
    with pytest.raises(ValueError, match="groups of 2 -1"):
        load_models([f"base={tmp_path / 'base'}.pt"], [tmp_path / "slice.pt"] * 4, None, [2, -1])


def test_slices_of_a_corpus_index_are_read_as_one_by_the_slice_whose_context_was_found_longest():
    def slice_of(log_probs, orders, occurrences):
        features = torch.log1p(torch.tensor([orders, occurrences], dtype=torch.float64).T)
        return dict(names=["corpus index 1 0.75"], log_probs=torch.tensor(log_probs).log()[:, None], features=features)

    first = slice_of([0.8, 0.2, 0.6, 0.5], orders=[5, 2, 3, 0], occurrences=[10, 4, 30, 0])
    second = slice_of([0.1, 0.4, 0.2, 0.3], orders=[3, 4, 3, 0], occurrences=[99, 1, 10, 0])
    one = as_one([first, second])
    # the longer context alone; on a tie, in proportion to the occurrences; found in neither: equally
    assert one["log_probs"][:, 0].exp().tolist() == pytest.approx([0.8, 0.4, (30 * 0.6 + 10 * 0.2) / 40, 0.4])
    assert one["names"] == ["corpus index 1 0.75"]
    assert torch.allclose(as_one([first])["log_probs"], first["log_probs"])
    # the features of one index of all their text: the longest order found, its context's occurrences in all
    assert torch.expm1(one["features"].double()).round().tolist() == [[5, 10], [4, 1], [3, 40], [0, 0]]
    # slices taken one at a time from a generator, and slices read as one read again with another: the same
    third = slice_of([0.3, 0.3, 0.9, 0.1], orders=[5, 1, 4, 2], occurrences=[30, 2, 5, 7])
    every = as_one(iter([first, second, third]))
    assert every["log_probs"][:, 0].exp().tolist() == pytest.approx([(10 * 0.8 + 30 * 0.3) / 40, 0.4, 0.9, 0.1])
    assert torch.allclose(as_one([one, third])["log_probs"], every["log_probs"])


def test_saved_predictions_keep_only_the_named_predictors_and_a_scoring_gives_each_questions_log_likelihood(tmp_path):
    selection = make_selection(tmp_path)
    recording = record(small_mixture(), encode, 0, selection, context=16, batch_tokens=40, suites=SUITES)
    saved = predictions(recording, ["corpus index 1 0.75", "model+corpus index 2 0.75"], 0.2)
    kept = only(saved, ["model+corpus index 2 0.75", "something else"])
    assert kept["names"] == ["model+corpus index 2 0.75"] and torch.equal(kept["log_probs"], saved["log_probs"][:, 1:])
    assert only(saved, ["something else"]) is saved and only(saved, None) is saved
    rows = {}
    whole, = score_recording(recording, selection, gate_mixer, suites=SUITES, rows=rows)
    (task, totals), = rows.items()   # the selection's one task: a log-likelihood in nats for each of its questions
    assert len(totals) > 1 and all(total < 0 for total in totals)
    worse, = score_recording(dict(recording, log_probs=recording["log_probs"] - 1.0), selection, gate_mixer,
                             suites=SUITES)
    assert whole["bpb"] < worse["bpb"]


def test_the_model_at_temperature_one_predicts_as_recorded_and_flatter_gives_its_surest_tokens_less(tmp_path):
    selection = make_selection(tmp_path)
    mixture = small_mixture()
    recording = record(mixture, encode, 0, selection, context=16, batch_tokens=40, suites=SUITES)
    saved = temperature_predictions(recording, mixture.model, [1.0, 2.0, 0.5], encode, 0, selection, batch_tokens=40,
                                    suites=SUITES)
    assert saved["names"] == ["model at temperature 1", "model at temperature 2", "model at temperature 0.5"]
    model = recording["log_probs"][:, 0]
    assert torch.allclose(saved["log_probs"][:, 0], model, atol=1e-5)
    surest = model > model.quantile(0.9)   # the targets that the model gave most
    assert (saved["log_probs"][surest, 1] < model[surest]).all()
    assert (saved["log_probs"][surest, 2] > model[surest]).all()
    for name, beside, mixer, prior in ways(recording, [0.05], [saved]):
        got, = score_recording(beside, selection, mixer, suites=SUITES, prior=prior)
        assert math.isfinite(got["bpb"])


def test_a_recording_with_palomas_text_scores_what_is_read_as_reading_each_domains_rows_does(tmp_path):
    selection = make_selection(tmp_path)
    texts = members_files()
    texts["ptb/val/val.jsonl.gz"] = ["the cat sat on the mat and then the dog sat on the cat", "a mat"]
    artifact = fetched(tmp_path, texts)  # beside the selection
    mixture = small_mixture()
    token_bytes = torch.tensor([0] + [1] * 63)  # the tests' tokens are a byte each
    recording = record(mixture, encode, 0, selection, context=16, batch_tokens=40, suites=SUITES, sharpness=(5.0,),
                       text=artifact, token_bytes=token_bytes)
    assert recording["text"] == artifact.name
    got, even = score_recording(recording, selection, gate_mixer, suites=SUITES, keeps=(None, lambda i: i % 2 == 0))
    domains = {}
    for alias, rows in paloma.rows(artifact, encode, 0, 16):  # documents longer than the context are read in pieces
        nats, _ = answer_reader(mixture, 16, 0, batch_tokens=40)(rows)
        domains[alias.removeprefix("paloma:")] = paloma.bits_per_byte(sum(nats), sum(scored for _, scored in rows))
        assert recording["bytes"][alias].tolist() == [scored for _, scored in rows]
    expected = evaluation.read(domains)
    assert all(abs(got[category] - expected[category]) < 1e-5 for category in evaluation.READ)
    assert not set(evaluation.READ) & set(even)  # the text has no questions to choose among
    alone, = score_recording(record(mixture, encode, 0, selection, context=16, batch_tokens=40, suites=SUITES,
                                    sharpness=(5.0,)), selection, gate_mixer, suites=SUITES)
    assert abs(got["bpb"] - alone["bpb"]) < 1e-9 and not set(evaluation.READ) & set(alone)  # the questions score the same


def test_predicting_a_recording_with_text_again_reads_the_text_beside_the_selection(tmp_path):
    selection = make_selection(tmp_path)
    artifact = fetched(tmp_path, members_files())
    mixture = small_mixture()
    recording = record(mixture, encode, 0, selection, context=6, batch_tokens=40, suites=SUITES, text=artifact,
                       token_bytes=torch.tensor([0] + [1] * 63))
    predict = lambda inputs, targets, model: torch.stack([components(mixture, inputs, targets)[0][..., 0], model], -1)
    values = predict_again(recording, predict, encode, 0, selection, batch_tokens=17, suites=SUITES)
    assert len(values) == len(recording["log_probs"])
    assert torch.allclose(values[:, 0], recording["log_probs"][:, 0], atol=1e-5)
    assert torch.equal(values[:, 1], recording["log_probs"][:, 0])
    index = corpus_index_predictions(recording, CorpusIndex.of(encode(["the text of ptb"])[0], 64, 0), encode, 0,
                                     selection, suites=SUITES)
    beside = dict(recording, names=recording["names"] + index["names"][:1],
                  log_probs=torch.cat([recording["log_probs"], index["log_probs"][:, :1]], 1))
    with_index, = score_recording(beside, selection, online_mixer(0.3), suites=SUITES, prior=[0.2])
    without, = score_recording(recording, selection, online_mixer(0.3), suites=SUITES)
    assert with_index["news"] < without["news"]  # a corpus that holds the news' text predicts it


def test_the_reserves_recording_is_scored_by_the_tasks_and_the_text_that_the_reserve_holds(tmp_path):
    whole = make_selection(tmp_path)
    requests, = tmp_path.glob("requests-*")
    selection = olmes_measure.select(requests, tmp_path, ["test:bpb", "test:rc"], per_task=1)
    aside = olmes_measure.reserve(requests, selection, tmp_path, per_task=1)
    texts = members_files("test")
    texts["dolma-v1_5/test/test_books.jsonl.gz"] = []  # Paloma's test text has no books of Dolma's
    text = paloma.part(fetched(tmp_path / "paloma", texts, "test"), tmp_path, MEMBERS,
                       **evaluation.DEFINITION["paloma"]["part"])
    assert text.name.startswith("paloma-test-sample-")
    recording = record(small_mixture(), encode, 0, aside, context=16, batch_tokens=40, suites=SUITES, text=text,
                       token_bytes=torch.tensor([0] + [1] * 63))
    got, = score_recording(recording, aside, gate_mixer, suites=SUITES)
    assert math.isfinite(got["bpb"]) and all(math.isfinite(got[category]) for category in evaluation.READ)
    assert "paloma:dolma-v1_5/books" not in recording["windows"]
    assert len(recording["windows"]["qa:bpb"]) == 1  # the one question that the selection does not hold
    assert olmes_measure.read_selection(aside)[2]["qa:bpb"][0]["doc_id"] != \
        olmes_measure.read_selection(selection)[2]["qa:bpb"][0]["doc_id"]
    assert whole != aside


def test_a_model_that_learns_while_it_reads_predicts_a_long_documents_later_rows_better_and_changes_nothing_else(
        tmp_path):
    selection = make_selection(tmp_path)
    texts = members_files()
    story = "the old lighthouse keeper counted seven gulls on the grey rocks every morning. "
    texts["wikitext_103/val/val.jsonl.gz"] = [story * 4, "a short one"]   # a document of several rows, one of a row
    artifact = fetched(tmp_path, texts)
    mixture = small_mixture()
    recording = record(mixture, encode, 0, selection, context=16, batch_tokens=40, suites=SUITES, sharpness=(5.0,),
                       text=artifact, token_bytes=torch.tensor([0] + [1] * 63))
    before = [parameter.detach().clone() for parameter in mixture.model.parameters()]
    still = dynamic_recording(recording, mixture.model, encode, 0, selection, rate=0.0)
    assert torch.allclose(still["log_probs"], recording["log_probs"], atol=1e-5)   # learning nothing changes nothing
    learned = dynamic_recording(recording, mixture.model, encode, 0, selection, rate=0.03)
    assert all(torch.equal(a, b) for a, b in zip(before, mixture.model.parameters()))   # the model is given back
    assert torch.equal(learned["log_probs"][:, 1:], recording["log_probs"][:, 1:])   # the other predictors stay
    long = sorted(recording["windows"]["paloma:wikitext_103/wikitext_103"].tolist())   # in the order of its rows
    first, *later = [(offset, length) for _, offset, length, _ in long if length == 16][:6]
    for values in (recording, learned):   # the first row is read before anything is learned
        assert torch.equal(values["log_probs"][first[0]:first[0] + first[1], 0],
                           recording["log_probs"][first[0]:first[0] + first[1], 0])
    gained = sum(float(learned["log_probs"][at:at + n, 0].sum() - recording["log_probs"][at:at + n, 0].sum())
                 for at, n in later)
    assert gained > 0   # the story repeats: the later rows are predicted better once the earlier ones are learned
    questions = torch.cat([torch.arange(offset, offset + length) for alias, kept in recording["windows"].items()
                           if not alias.startswith("paloma:") for _, offset, length, _ in kept.tolist()])
    assert torch.equal(learned["log_probs"][questions], recording["log_probs"][questions])
    _, at, n, _ = long[-1]   # "a short one": a document of one row, from which a row at a time learns nothing
    assert torch.equal(learned["log_probs"][at:at + n, 0], recording["log_probs"][at:at + n, 0])
    pieces = dynamic_recording(recording, mixture.model, encode, 0, selection, rate=0.03, chunk=4)
    assert torch.allclose(pieces["log_probs"][at:at + 4, 0], recording["log_probs"][at:at + 4, 0], atol=1e-5)
    assert not torch.allclose(pieces["log_probs"][at + 4:at + n, 0], recording["log_probs"][at + 4:at + n, 0],
                              atol=1e-5)   # in pieces of four positions, it learns from its own first four


def test_caches_that_remember_nothing_are_the_rows_own_and_remembered_positions_count_like_earlier_ones():
    torch.manual_seed(0)
    hidden, following = torch.randn(1, 12, 8), torch.randint(0, 5, (1, 12))
    following[0, 3] = -1
    own = continuous_caches(hidden, following, [5.0, 20.0], 5)
    alone = remembering_caches(hidden[0], following[0], torch.zeros(0, 8), torch.zeros(0, dtype=torch.long),
                               [5.0, 20.0], 5)
    assert all(torch.allclose(a[0], b, atol=1e-6) for a, b in zip(own, alone))
    # the row's first half remembered: the second half's caches see it as they saw their own earlier positions
    unit = torch.nn.functional.normalize(hidden[0, :6], dim=-1)
    later = remembering_caches(hidden[0, 6:], following[0, 6:], unit, following[0, :6], [5.0, 20.0], 5)
    assert all(torch.allclose(a[0, 6:], b, atol=1e-6) for a, b in zip(own, later))


def test_caches_that_remember_a_documents_earlier_rows_predict_its_later_rows_better_and_change_nothing_else(tmp_path):
    selection = make_selection(tmp_path)
    texts = members_files()
    story = "the old lighthouse keeper counted seven gulls on the grey rocks every morning. "
    texts["wikitext_103/val/val.jsonl.gz"] = [story * 4, "a short one"]
    artifact = fetched(tmp_path, texts)
    mixture = small_mixture()
    recording = record(mixture, encode, 0, selection, context=16, batch_tokens=40, suites=SUITES, sharpness=(5.0,),
                       text=artifact, token_bytes=torch.tensor([0] + [1] * 63))
    remembered = remembering_recording(recording, mixture.model, encode, 0, selection, memory=64)
    cache = recording["names"].index("continuous cache 5")
    others = [at for at in range(recording["log_probs"].shape[1]) if at != cache]
    assert torch.equal(remembered["log_probs"][:, others], recording["log_probs"][:, others])
    long = sorted(recording["windows"]["paloma:wikitext_103/wikitext_103"].tolist())
    (_, first, n, _), *later = long[:6]
    assert torch.allclose(remembered["log_probs"][first:first + n, cache],
                          recording["log_probs"][first:first + n, cache], atol=1e-5)   # nothing is before the first row
    gained = sum(float(remembered["log_probs"][at:at + n, cache].sum() - recording["log_probs"][at:at + n, cache].sum())
                 for _, at, n, _ in later)
    assert gained > 0   # the story repeats: what the earlier rows saw follow is found again
    _, at, n, _ = long[-1]   # a document of one row is as it was
    assert torch.equal(remembered["log_probs"][at:at + n], recording["log_probs"][at:at + n])
