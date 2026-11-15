import itertools
import json
import math
import os
import shutil
import subprocess

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

import corpus_index
from corpus_index import CorpusIndex, after, build, collect, corpora, processors
from helpers import told

BOS, VOCAB = 0, 6


def corpus(length=400, seed=0):
    """Documents of a few random tokens each, so that contexts of several lengths repeat."""
    generator = torch.Generator().manual_seed(seed)
    tokens = torch.randint(1, VOCAB, (length,), generator=generator)
    tokens[torch.rand(length, generator=generator) < 0.1] = BOS
    return tokens.tolist()


def rows(seed=1, batch=2, length=40):
    generator = torch.Generator().manual_seed(seed)
    x = torch.randint(1, VOCAB, (batch, length), generator=generator)
    x[:, 0] = BOS
    x[0, 17] = BOS
    return x, torch.randint(0, VOCAB, (batch, length), generator=generator)


def by_hand(tokens, row, t, target, lowest, orders, discount, p=1 / VOCAB):
    """The probability of `target` after row[..t], starting from `p`, and the longest order that occurs with its
    occurrences, counted over the corpus one position at a time."""
    start = max(i for i in range(t + 1) if row[i] == BOS or i == 0)
    longest, occurrences = 0, 0
    for k in range(1, min(orders, t - start + 1) + 1):
        context = row[t - k + 1:t + 1]
        places = [i for i in range(len(tokens) - k + 1) if tokens[i:i + k] == context]
        if not places:
            break
        longest, occurrences = k, len(places)
        followers = [tokens[i + k] for i in places if i + k < len(tokens)]
        if k < lowest or not followers:
            continue
        count = followers.count(target)
        p = ((count - discount if count else 0.0) + discount * len(set(followers)) * p) / len(followers)
    return p, longest, occurrences


def test_a_corpus_index_gives_what_followed_a_context_in_its_corpus_the_most_probability():
    corpus_index = CorpusIndex.of([BOS, 1, 2, 3, 4, BOS, 5, 2, 3, 4, BOS, 1, 2, 3, 5], VOCAB, BOS)
    x = torch.tensor([[BOS, 5, 2, 3], [BOS, 1, 2, 3]])
    full, features = corpus_index.log_probs(x)
    assert full[0, 3].argmax() == 4                       # "5 2 3" was followed by 4
    assert full[1, 3, 4] > full[1, 3, 5] > full[1, 3, 1]  # "1 2 3" by 4 and by 5, "2 3" more often by 4, never by 1
    assert features[0, 3, 0] == pytest.approx(math.log1p(4))           # "BOS 5 2 3" occurs, once
    assert features[0, 3, 1] == pytest.approx(math.log1p(1))


@pytest.mark.parametrize("lowest", [1, 3])
def test_its_probabilities_are_those_of_counting_the_corpus_by_hand(lowest):
    tokens = corpus()
    corpus_index = CorpusIndex.of(tokens, VOCAB, BOS, lowest=lowest, orders=8, samples=len(tokens), discount=0.7)
    x, y = rows()
    log_probs, features = corpus_index.target_log_probs(x, y)
    for line in range(x.shape[0]):
        for t in range(x.shape[1]):
            p, longest, occurrences = by_hand(tokens, x[line].tolist(), t, int(y[line, t]), lowest, 8, 0.7)
            assert log_probs[line, t].exp() == pytest.approx(p, rel=1e-5)
            assert features[line, t].tolist() == pytest.approx([math.log1p(longest), math.log1p(occurrences)])


def exactly_by_hand(tokens, row, t, target, lowest, orders, prior, p=1 / VOCAB):
    """by_hand, counted exactly: each order's counts with the prior, (c + prior * p) / (m + prior)."""
    start = max(i for i in range(t + 1) if row[i] == BOS or i == 0)
    for k in range(1, min(orders, t - start + 1) + 1):
        context = row[t - k + 1:t + 1]
        places = [i for i in range(len(tokens) - k + 1) if tokens[i:i + k] == context]
        if not places:
            break
        followers = [tokens[i + k] for i in places if i + k < len(tokens)]
        if k >= lowest:
            p = (followers.count(target) + prior * p) / (len(followers) + prior)
    return p


@pytest.mark.parametrize("lowest", [1, 3])
def test_counted_exactly_its_probabilities_are_those_of_counting_every_occurrence_by_hand(lowest):
    tokens = corpus()
    corpus_index = CorpusIndex.of(tokens, VOCAB, BOS, lowest=lowest, orders=8, discount=0.5, exact=True, samples=2)
    x, y = rows()
    x[1, 30:] = torch.tensor(tokens[-10:])   # a context that ends the corpus, where nothing followed
    log_probs, features = corpus_index.target_log_probs(x, y)
    counted, passed, _ = corpus_index.shares(x, y, [(lowest, 0.5)])
    sampled = CorpusIndex.of(tokens, VOCAB, BOS, lowest=lowest, orders=8, samples=len(tokens))
    assert torch.equal(features, sampled.target_log_probs(x, y)[1])
    for line in range(x.shape[0]):
        for t in range(x.shape[1]):
            for start in (1 / VOCAB, 0.3):
                p = exactly_by_hand(tokens, x[line].tolist(), t, int(y[line, t]), lowest, 8, 0.5, start)
                shares = counted[line, t, 0].exp() + passed[line, t, 0].exp() * start
                assert float(shares) == pytest.approx(p, rel=1e-6)
            assert log_probs[line, t].exp() == pytest.approx(
                exactly_by_hand(tokens, x[line].tolist(), t, int(y[line, t]), lowest, 8, 0.5), rel=1e-5)


def test_it_suggests_what_most_often_followed_the_longest_context_it_holds():
    tokens = corpus()
    corpus_index = CorpusIndex.of(tokens, VOCAB, BOS, orders=8, samples=len(tokens))
    x, _ = rows()
    predicted, length, share = corpus_index.suggest(x)
    for line in range(x.shape[0]):
        row = x[line].tolist()
        for t in range(x.shape[1]):
            _, longest, _ = by_hand(tokens, row, t, 0, 1, 8, 0.5)
            assert length[line, t] == longest
            if not longest:
                assert predicted[line, t] == -1
                continue
            context = row[t - longest + 1:t + 1]
            followers = [tokens[i + longest] for i in range(len(tokens) - longest)
                         if tokens[i:i + longest] == context]
            if not followers:   # only at the corpus's end, where nothing followed
                assert predicted[line, t] == -1
                continue
            most = max(followers.count(token) for token in set(followers))
            assert followers.count(int(predicted[line, t])) == most
            assert share[line, t] == pytest.approx(most / len(followers))


def test_its_shares_give_a_targets_probability_from_wherever_the_prediction_starts():
    tokens = corpus()
    corpus_index = CorpusIndex.of(tokens, VOCAB, BOS, orders=8, samples=len(tokens))
    x, y = rows()
    counted, passed, _ = corpus_index.shares(x, y, [(1, 0.7), (3, 0.9)])
    for column, (lowest, discount) in enumerate([(1, 0.7), (3, 0.9)]):
        for line in range(x.shape[0]):
            for t in range(x.shape[1]):
                for start in (1 / VOCAB, 0.3, 1e-9):
                    p, _, _ = by_hand(tokens, x[line].tolist(), t, int(y[line, t]), lowest, 8, discount, start)
                    shares = counted[line, t, column].exp() + passed[line, t, column].exp() * start
                    assert float(shares) == pytest.approx(p, rel=1e-6)   # the discounts are 32-bit numbers


@pytest.mark.parametrize("samples", [3, 256])
@pytest.mark.parametrize("based", [False, True])
def test_its_distributions_sum_to_one_and_agree_with_the_targets_view(samples, based):
    corpus_index = CorpusIndex.of(corpus(), VOCAB, BOS, lowest=2, orders=8, samples=samples, discount=0.8)
    x, y = rows()
    base = torch.log_softmax(torch.randn(*x.shape, VOCAB, generator=torch.Generator().manual_seed(2)), -1)
    full, features = corpus_index.log_probs(x, base if based else None)
    assert torch.allclose(full.exp().sum(-1), torch.ones(x.shape), atol=1e-5)
    targets, target_features = corpus_index.target_log_probs(
        x, y, base.gather(-1, y[..., None])[..., 0] if based else None)
    assert torch.allclose(full.gather(-1, y[..., None])[..., 0], targets, atol=1e-5)
    assert torch.equal(features, target_features)


def test_it_predicts_under_several_settings_at_once_as_under_each_alone():
    tokens = corpus()
    x, y = rows()
    base = torch.log_softmax(torch.randn(*x.shape, generator=torch.Generator().manual_seed(3)), -1)
    settings = [(1, 0.75, False), (2, 0.6, True), (4, 0.9, True)]
    together, _ = CorpusIndex.of(tokens, VOCAB, BOS, orders=8).predictions(x, y, settings, base)
    for column, (lowest, discount, on_base) in enumerate(settings):
        alone = CorpusIndex.of(tokens, VOCAB, BOS, lowest=lowest, orders=8, discount=discount)
        expected, _ = alone.target_log_probs(x, y, base if on_base else None)
        assert torch.allclose(together[..., column], expected, atol=1e-6)


def test_it_predicts_the_same_with_its_rows_split_among_threads():
    tokens = corpus()
    x, y = rows(batch=5)
    base = torch.log_softmax(torch.randn(*x.shape, VOCAB, generator=torch.Generator().manual_seed(5)), -1)
    one, more = (CorpusIndex.of(tokens, VOCAB, BOS, lowest=2, orders=8, threads=threads) for threads in (1, 3))
    for got, expected in zip(more.log_probs(x, base) + more.target_log_probs(x, y),
                             one.log_probs(x, base) + one.target_log_probs(x, y)):
        assert torch.equal(got, expected)


def test_contexts_never_reach_back_past_a_document_start():
    corpus_index = CorpusIndex.of([BOS, 1, 2, 3, 4, 5], VOCAB, BOS)
    _, features = corpus_index.log_probs(torch.tensor([[BOS, 1, 2, BOS, 3, 4]]))
    assert features[0, 2, 0] == pytest.approx(math.log1p(3))   # "BOS 1 2" is in the corpus
    assert features[0, 5, 0] == pytest.approx(math.log1p(2))   # "3 4" is; "BOS 3 4" is not; "2 BOS 3 4" is not tried


def test_a_context_that_occurs_nowhere_leaves_the_base_as_it_is():
    corpus_index = CorpusIndex.of([BOS, 1, 2, 3], VOCAB, BOS)
    x = torch.tensor([[BOS, 4, 5]])
    base = torch.log_softmax(torch.randn(1, 3, VOCAB, generator=torch.Generator().manual_seed(4)), -1)
    full, features = corpus_index.log_probs(x, base)
    assert torch.allclose(full[0, 1:], base[0, 1:], atol=1e-6)   # neither 4 nor 5 is in the corpus
    assert features[0, 1:].abs().sum() == 0
    uniform, _ = corpus_index.log_probs(x)
    assert torch.allclose(uniform[0, 1:].exp(), torch.full((2, VOCAB), 1 / VOCAB))


class Words:
    """A tokenizer of one token per word: its number."""
    bos = BOS

    def encode(self, texts, bos=False):
        return [[BOS] * bos + [int(word) for word in text.split()] for text in texts]


def test_collecting_takes_each_sources_first_whole_documents_within_its_count_after_those_it_skips(
        tmp_path, monkeypatch):
    held = "7 7 7 7 7 7 7 7 7 7 7 7 7"  # a paragraph of the evaluation's text, which no corpus index holds
    told(tmp_path, monkeypatch, paragraphs=[held])
    for name, texts in (("finemath-4plus", ["1 2 3", held, "4 5", "1 1 1 1"]), ("cosmopedia-v2", ["2 2", "3 3 3"])):
        (tmp_path / name).mkdir()
        pq.write_table(pa.table({"text": texts}), tmp_path / name / "train-0.parquet")
    text, taken = collect(tmp_path, {"finemath-4plus": 8, "cosmopedia-v2": 100}, Words(), batch=2)
    assert text[::-1].tolist() == [BOS, 1, 2, 3, BOS, 4, 5, BOS, 2, 2, BOS, 3, 3, 3]   # "1 1 1 1" would pass 8
    assert text.dtype == np.uint16
    assert taken == {"finemath-4plus": dict(documents=2, tokens=7), "cosmopedia-v2": dict(documents=2, tokens=7)}
    later, taken = collect(tmp_path, {"finemath-4plus": 100}, Words(), batch=2, skips={"finemath-4plus": 1})
    assert later[::-1].tolist() == [BOS, 4, 5, BOS, 1, 1, 1, 1]   # after the first document
    assert taken == {"finemath-4plus": dict(documents=2, tokens=8, skipped=1)}


def test_a_corpus_index_built_after_another_takes_the_documents_that_follow_it(tmp_path, monkeypatch):
    (tmp_path / "data" / "finemath-4plus").mkdir(parents=True)
    told(tmp_path / "data", monkeypatch)
    pq.write_table(pa.table({"text": ["1 2 3", "4 5", "1 1 1 1", "6 6"]}),
                   tmp_path / "data" / "finemath-4plus" / "train-0.parquet")
    for name, taken in (("first", dict(documents=1, tokens=4)), ("second", dict(documents=2, tokens=8, skipped=1))):
        (tmp_path / name).mkdir()
        (tmp_path / name / "corpus_index.json").write_text(json.dumps(dict(sources={"finemath-4plus": taken})))
    assert after(tmp_path / "first", {"finemath-4plus": 100}) == {"finemath-4plus": 1}
    skips = after(tmp_path / "second", {"finemath-4plus": 100, "cosmopedia-v2": 100})
    assert skips == {"finemath-4plus": 3}   # those it skipped and those it took; a source it does not hold: none
    text, taken = collect(tmp_path / "data", {"finemath-4plus": 100}, Words(), batch=2, skips=skips)
    assert text[::-1].tolist() == [BOS, 6, 6] and taken == {"finemath-4plus": dict(documents=1, tokens=3, skipped=3)}


def test_corpora_one_after_another_hold_what_collecting_after_the_documents_of_those_before_would(
        tmp_path, monkeypatch):
    held = "7 7 7 7 7 7 7 7 7 7 7 7 7"
    told(tmp_path, monkeypatch, paragraphs=[held])
    for name, texts in (("finemath-4plus", ["1 2 3", held, "4 5", "1 1 1 1", "2"]),
                        ("cosmopedia-v2", ["2 2", "3", "4 4", "5"])):
        (tmp_path / name).mkdir()
        pq.write_table(pa.table({"text": texts}), tmp_path / name / "train-0.parquet")
    takes = {"finemath-4plus": 5, "cosmopedia-v2": 3}
    together = list(itertools.islice(corpora(tmp_path, takes, Words(), batch=2), 4))
    assert [text[::-1].tolist() for text, _ in together] == [
        [BOS, 1, 2, 3, BOS, 2, 2], [BOS, 4, 5, BOS, 3], [BOS, 1, 1, 1, 1, BOS, 4, 4], [BOS, 2, BOS, 5]]
    skips = {}
    for text, taken in together:
        alone, taken_alone = collect(tmp_path, takes, Words(), batch=2, skips=skips)
        assert text.tolist() == alone.tolist() and taken == taken_alone
        skips = {name: taken[name].get("skipped", 0) + taken[name]["documents"] for name in takes}
    assert together[-1][1] == {"finemath-4plus": dict(documents=1, tokens=2, skipped=3),
                               "cosmopedia-v2": dict(documents=1, tokens=2, skipped=3)}


def test_corpus_indexes_end_where_their_sources_run_out(tmp_path, monkeypatch):
    (tmp_path / "data" / "finemath-4plus").mkdir(parents=True)
    told(tmp_path / "data", monkeypatch)
    pq.write_table(pa.table({"text": ["1 2 3", "4 5", "1 1 1 1"]}),
                   tmp_path / "data" / "finemath-4plus" / "train-0.parquet")
    monkeypatch.setattr(corpus_index.Tokenizer, "load", staticmethod(lambda path: Words()))
    build([tmp_path / name for name in ("first", "second", "third")], tmp_path / "data", {"finemath-4plus": 8})
    records = [json.loads((tmp_path / name / "corpus_index.json").read_text()) for name in ("first", "second")]
    assert [record["sources"] for record in records] == [{"finemath-4plus": dict(documents=2, tokens=7)},
                                                         {"finemath-4plus": dict(documents=1, tokens=5, skipped=2)}]
    assert np.fromfile(tmp_path / "second" / "text.bin", dtype=np.uint16)[::-1].tolist() == [BOS, 1, 1, 1, 1]
    assert not (tmp_path / "third").exists()   # nothing was left for it


@pytest.mark.skipif(shutil.which("zstd") is None, reason="zstd keeps the texts")
def test_a_corpus_index_made_again_from_its_kept_text_predicts_as_it_did(tmp_path):
    from corpus_index import restore, suffix_array
    tokens = corpus()
    text = np.ascontiguousarray(np.asarray(tokens, dtype=np.uint16)[::-1])
    (tmp_path / "kept").mkdir()
    subprocess.run(["zstd", "-q", "-", "-o", str(tmp_path / "kept" / "text.bin.zst")], input=text.tobytes(),
                   check=True)
    (tmp_path / "kept" / "corpus_index.json").write_text(json.dumps(dict(tokens=len(tokens), sources={"web": {}})))
    restore(tmp_path / "again", tmp_path / "kept")
    assert np.array_equal(np.fromfile(tmp_path / "again" / "suffixes.bin", dtype=np.int32), suffix_array(text))
    record = json.loads((tmp_path / "again" / "corpus_index.json").read_text())
    assert record["sources"] == {"web": {}} and record["restored_from"] == "kept"
    x, y = rows()
    again = CorpusIndex.load(tmp_path / "again", VOCAB, BOS).target_log_probs(x, y)[0]
    assert torch.equal(again, CorpusIndex.of(tokens, VOCAB, BOS).target_log_probs(x, y)[0])
    (tmp_path / "kept" / "corpus_index.json").write_text(json.dumps(dict(tokens=len(tokens) + 1)))
    with pytest.raises(ValueError):
        restore(tmp_path / "wrong", tmp_path / "kept")   # a text that is not the one its record took


def test_processors_counts_those_that_the_process_is_kept_to():
    allowed = os.sched_getaffinity(0)
    try:
        os.sched_setaffinity(0, {min(allowed)})
        assert processors() == 1
    finally:
        os.sched_setaffinity(0, allowed)
    assert processors() == len(allowed)
