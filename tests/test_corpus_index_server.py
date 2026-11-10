import threading

import pytest
import torch

from corpus_index import CorpusIndex
from corpus_index_server import CorpusIndexServer, RemoteCorpusIndex, name_of, open_corpus_index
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
