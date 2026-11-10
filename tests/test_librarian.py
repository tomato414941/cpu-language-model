import threading

import pytest
import torch

from librarian import Librarian, RemoteLibrary
from library import Library
from test_library import BOS, VOCAB, corpus, rows


@pytest.fixture
def desk():
    """A librarian that reads two small libraries, in a thread: its address and the libraries."""
    libraries = {"first": Library.of(corpus(), VOCAB, BOS, orders=8), "second": Library.of(corpus(seed=7), VOCAB, BOS)}
    librarian = Librarian(("127.0.0.1", 0), libraries)
    threading.Thread(target=librarian.serve_forever, daemon=True).start()
    yield librarian.server_address, libraries
    librarian.shutdown()
    librarian.server_close()


def test_a_library_that_a_librarian_reads_reads_as_the_library_itself(desk):
    address, libraries = desk
    x, y = rows()
    base = torch.log_softmax(torch.randn(*x.shape, generator=torch.Generator().manual_seed(3)), -1)
    settings = [(1, 0.75, False), (2, 0.6, True)]
    remote = RemoteLibrary(address, "first", VOCAB, orders=8)
    for got, expected in zip(remote.readings(x, y, settings, base), libraries["first"].readings(x, y, settings, base)):
        assert torch.equal(got, expected)
    again, features = remote.target_log_probs(x, y)   # a second request on the same connection
    expected, expected_features = libraries["first"].target_log_probs(x, y)
    assert torch.equal(again, expected) and torch.equal(features, expected_features)


def test_a_librarian_reads_each_request_at_its_own_orders_and_samples(desk):
    address, _ = desk
    x, y = rows(batch=3)
    remote = RemoteLibrary(address, "second", VOCAB, lowest=2, orders=3, samples=2, discount=0.9)
    local = Library.of(corpus(seed=7), VOCAB, BOS, lowest=2, orders=3, samples=2, discount=0.9)
    for got, expected in zip(remote.target_log_probs(x, y), local.target_log_probs(x, y)):
        assert torch.equal(got, expected)


def test_a_reader_is_told_what_the_librarian_could_not_read_and_the_librarian_goes_on(desk):
    address, libraries = desk
    x, y = rows()
    with pytest.raises(RuntimeError, match="missing"):
        RemoteLibrary(address, "missing", VOCAB).target_log_probs(x, y)
    with pytest.raises(RuntimeError, match="orders"):
        RemoteLibrary(address, "first", VOCAB, orders=0).target_log_probs(x, y)
    got, _ = RemoteLibrary(address, "first", VOCAB, orders=8).target_log_probs(x, y)
    assert torch.equal(got, libraries["first"].target_log_probs(x, y)[0])
