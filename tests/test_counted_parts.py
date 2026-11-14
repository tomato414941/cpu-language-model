import numpy as np
import torch

from counted_parts import NAMES, count, made

BOS, VOCAB = 0, 8


def corpus(documents=40):
    """Documents in which 5 always follows 3 4, and a 6 once in a while."""
    tokens = []
    for index in range(documents):
        tokens += [BOS, 1, 2, 3, 4, 5, 1 + index % 7, 3, 4, 5]
    return np.array(tokens, dtype=np.uint16)


def test_counted_parts_predict_what_followed_in_the_corpus_more_likely_than_before_counting():
    x = torch.tensor([[BOS, 7, 3, 4]])
    y = torch.tensor([[7, 3, 4, 5]])
    before = {part.name: part.target_log_probs(x, y)[0] for part in made(VOCAB, BOS)}
    parts = made(VOCAB, BOS)
    count(parts, corpus(), length=16, batch=4)
    after = {part.name: part.target_log_probs(x, y)[0] for part in parts}
    assert after["ngram"][0, 3] > before["ngram"][0, 3]   # 5 after 3 4
    states = {part.name: part.state_dict() for part in parts if hasattr(part, "state_dict")}
    assert sorted(states) == sorted(set(NAMES) - {"cache"})
    again = {part.name: part.target_log_probs(x, y)[0] for part in made(VOCAB, BOS, states)}
    assert all(torch.equal(again[name], after[name]) for name in NAMES)


def test_a_match_model_counted_over_a_corpus_trusts_its_matches_as_often_as_they_held_there():
    parts = made(VOCAB, BOS)
    count(parts, corpus(), length=16, batch=4)
    match = next(part for part in parts if part.name == "match")
    assert match.trials.sum() > 0 and bool((match.hits <= match.trials).all())
    row = torch.tensor([[BOS, 3, 4, 5, 2, 3, 4]])
    log_probs, features = match.target_log_probs(row, torch.tensor([[3, 4, 5, 2, 3, 4, 5]]))
    assert features[0, 6, 0] == 1 and log_probs[0, 6] > -np.log(VOCAB)   # 3 4 again: 5 is expected, more than at random
