import json
import threading

import pytest
import torch

from corpus_index import CorpusIndex
from corpus_index_server import CorpusIndexServer, Groups, RemoteCorpusIndex, name_of, open_corpus_index
from mixing import as_one
from test_corpus_index import BOS, VOCAB, corpus, rows


@pytest.fixture
def served():
    """A server of two small corpus indexes, in a thread: its address and the corpus indexes."""
    corpus_indexes = {"first": CorpusIndex.of(corpus(), VOCAB, BOS, orders=8),
                      "second": CorpusIndex.of(corpus(seed=7), VOCAB, BOS)}
    server = CorpusIndexServer(("127.0.0.1", 0), corpus_indexes)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_address, corpus_indexes
    server.shutdown()
    server.server_close()


def test_a_corpus_index_kept_by_a_server_predicts_as_the_corpus_index_itself(served):
    address, corpus_indexes = served
    x, y = rows()
    base = torch.log_softmax(torch.randn(*x.shape, generator=torch.Generator().manual_seed(3)), -1)
    settings = [(1, 0.75, False), (2, 0.6, True)]
    remote, local = RemoteCorpusIndex(address, "first", VOCAB, orders=8), corpus_indexes["first"]
    for got, expected in zip(remote.predictions(x, y, settings, base), local.predictions(x, y, settings, base)):
        assert torch.equal(got, expected)
    again, features = remote.target_log_probs(x, y)   # a second request on the same connection
    expected, expected_features = local.target_log_probs(x, y)
    assert torch.equal(again, expected) and torch.equal(features, expected_features)


def test_a_server_answers_each_request_at_its_own_orders_and_samples(served):
    address, _ = served
    x, y = rows(batch=3)
    remote = RemoteCorpusIndex(address, "second", VOCAB, lowest=2, orders=3, samples=2, discount=0.9)
    local = CorpusIndex.of(corpus(seed=7), VOCAB, BOS, lowest=2, orders=3, samples=2, discount=0.9)
    for got, expected in zip(remote.target_log_probs(x, y), local.target_log_probs(x, y)):
        assert torch.equal(got, expected)


def test_a_client_is_told_what_was_wrong_with_its_request_and_the_server_goes_on(served):
    address, corpus_indexes = served
    x, y = rows()
    with pytest.raises(RuntimeError, match="missing"):
        RemoteCorpusIndex(address, "missing", VOCAB).target_log_probs(x, y)
    with pytest.raises(RuntimeError, match="orders"):
        RemoteCorpusIndex(address, "first", VOCAB, orders=0).target_log_probs(x, y)
    got, _ = RemoteCorpusIndex(address, "first", VOCAB, orders=8).target_log_probs(x, y)
    assert torch.equal(got, corpus_indexes["first"].target_log_probs(x, y)[0])


def test_an_entry_stands_for_the_corpus_index_in_a_directory_or_for_one_that_a_server_keeps(served, tmp_path):
    address, corpus_indexes = served
    local = corpus_indexes["first"]
    directory = tmp_path / "small"
    directory.mkdir()
    local.text.tofile(directory / "text.bin")
    local.suffixes.tofile(directory / "suffixes.bin")
    x, y = rows()
    for entry, name in ((str(directory), "small"), (f"first@{address[0]}:{address[1]}", "first")):
        assert name_of(entry) == name
        opened = open_corpus_index(entry, VOCAB, BOS, orders=8, lowest=2)
        expected = CorpusIndex.of(corpus(), VOCAB, BOS, orders=8, lowest=2).target_log_probs(x, y)
        for got, wanted in zip(opened.target_log_probs(x, y), expected):
            assert torch.equal(got, wanted)


def made(directory, tokens, written=True):
    """A slice as corpus_index.py keeps it: its arrays, then (`written`) its corpus_index.json, the last."""
    sliced = CorpusIndex.of(tokens, VOCAB, BOS)
    directory.mkdir(parents=True)
    sliced.text.tofile(directory / "text.bin")
    sliced.suffixes.tofile(directory / "suffixes.bin")
    if written:
        (directory / "corpus_index.json").write_text(json.dumps(dict(tokens=len(sliced.text))))


def without(tokens, *left_out):
    return [token for token in tokens if token not in left_out]


@pytest.fixture
def grouped(tmp_path):
    """A server, in a thread, of a group of two slices under a root directory: its address and the root. Neither slice
    holds the token 5, and the second holds no 4, so that some contexts are found in one slice alone or in none."""
    made(tmp_path / "web" / "0001", without(corpus(seed=11), 5))
    made(tmp_path / "web" / "0002", without(corpus(seed=12), 4, 5))
    server = CorpusIndexServer(("127.0.0.1", 0), {}, Groups(str(tmp_path), VOCAB, BOS))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_address, tmp_path
    server.shutdown()
    server.server_close()


def read_as_one(directories, x, y, settings, base=None):
    """The slices' predictions as mixing saves them ((N, S) and (N, 2)), read as one (mixing.as_one)."""
    def saved(directory):
        log_probs, features = CorpusIndex.load(str(directory), VOCAB, BOS).predictions(x, y, settings, base)
        return dict(names=[str(setting) for setting in settings], log_probs=log_probs.view(-1, len(settings)),
                    features=features.view(-1, 2))
    return as_one(saved(directory) for directory in directories)


def test_a_group_of_slices_kept_by_a_server_predicts_as_its_slices_predictions_read_as_one(grouped):
    address, root = grouped
    x, y = rows(batch=3)
    base = torch.log_softmax(torch.randn(*x.shape, generator=torch.Generator().manual_seed(3)), -1)
    settings = [(1, 0.75, False), (2, 0.6, True)]
    remote = RemoteCorpusIndex(address, "web", VOCAB)
    log_probs, features = remote.predictions(x, y, settings, base)
    expected = read_as_one([root / "web" / "0001", root / "web" / "0002"], x, y, settings, base)
    assert remote.slices == ["0001", "0002"]
    assert torch.allclose(log_probs.view(-1, 2), expected["log_probs"], atol=1e-5)
    assert torch.allclose(features.view(-1, 2), expected["features"])


def test_a_group_takes_in_slices_made_while_the_server_runs_and_a_client_keeps_to_those_of_its_first_answer(grouped):
    address, root = grouped
    x, y = rows()
    early = RemoteCorpusIndex(address, "web", VOCAB)
    before, _ = early.target_log_probs(x, y)
    made(root / "web" / "0003", corpus(seed=13), written=False)   # still being made
    waiting = RemoteCorpusIndex(address, "web", VOCAB)
    assert torch.equal(waiting.target_log_probs(x, y)[0], before) and waiting.slices == ["0001", "0002"]
    (root / "web" / "0003" / "corpus_index.json").write_text("{}")
    late = RemoteCorpusIndex(address, "web", VOCAB)
    got, _ = late.target_log_probs(x, y)
    assert late.slices == ["0001", "0002", "0003"]
    expected = read_as_one([root / "web" / number for number in ("0001", "0002", "0003")], x, y, [(1, 0.75, False)])
    assert torch.allclose(got.view(-1, 1), expected["log_probs"], atol=1e-5)
    assert torch.equal(early.target_log_probs(x, y)[0], before) and early.slices == ["0001", "0002"]


def test_a_client_is_told_when_the_group_or_the_slices_it_asks_for_are_not_there(grouped):
    address, root = grouped
    x, y = rows()
    (root / "empty").mkdir()
    for index, slices, message in (("empty", None, "no slice of empty is made yet"), ("missing", None, "missing"),
                                   ("..", None, "not a group"), ("web", ["0009"], "web has no slice 0009"),
                                   ("web", ["../web/0001"], "not a group")):
        remote = RemoteCorpusIndex(address, index, VOCAB)
        remote.slices = slices
        with pytest.raises(RuntimeError, match=message):
            remote.target_log_probs(x, y)
    pinned = RemoteCorpusIndex(address, "web", VOCAB)
    pinned.slices = ["0002"]
    got, _ = pinned.target_log_probs(x, y)
    assert torch.equal(got, CorpusIndex.load(str(root / "web" / "0002"), VOCAB, BOS).target_log_probs(x, y)[0])
