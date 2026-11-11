import numpy as np
import torch

from distant_pairs import DistantPairs, count, probabilities

BOS, VOCAB = 0, 5


def test_counting_pairs_at_a_distance_stays_within_a_document_and_within_the_range():
    tokens = np.array([BOS, 1, 2, 3, 4, BOS, 1, 2, 2], dtype=np.uint16)
    near, far = count(tokens, BOS, VOCAB, [(1, 1), (2, 3)], block=4)   # in blocks smaller than the corpus
    assert near[1, 2] == 2 and near[2, 3] == 1 and near[2, 2] == 1 and near[4, BOS] == 0 and near[BOS, 1] == 2
    assert far[1, 3] == 1 and far[1, 4] == 1 and far[1, 2] == 1 and far[BOS, 2] == 3 and far[3, 1] == 0
    assert near.sum() == 7 and far.sum() == 8


def test_the_prediction_is_the_mean_of_the_earlier_tokens_distributions_within_the_document():
    generator = torch.Generator().manual_seed(0)
    table = torch.softmax(torch.randn(VOCAB, VOCAB, generator=generator), -1)
    part = DistantPairs(table, 2, 3, BOS)
    x = torch.tensor([[BOS, 1, 2, 3, BOS, 4, 1]])
    y = torch.tensor([[1, 2, 3, 4, 4, 1, 2]])
    log_probs, features = part.target_log_probs(x, y)
    assert torch.isclose(log_probs[0, 0].exp(), torch.tensor(1 / VOCAB))   # nothing stands two places before it
    assert torch.isclose(log_probs[0, 1].exp(), table[BOS, 2])   # only the BOS does
    assert torch.isclose(log_probs[0, 3].exp(), (table[2, 4] + table[1, 4]).float() / 2)   # 2 and 1; not the BOS
    assert torch.isclose(log_probs[0, 6].exp(), (table[4, 2] + table[BOS, 2]).float() / 2)   # not past the document
    assert features[0, :, 0].tolist() == torch.log1p(torch.tensor([0.0, 1, 2, 2, 0, 1, 2])).tolist()
    whole, same = part.log_probs(x)
    assert torch.allclose(whole.exp().sum(-1), torch.ones(1, 7), atol=1e-5)
    assert torch.allclose(whole.gather(-1, y[..., None])[..., 0], log_probs, atol=1e-6) and torch.equal(same, features)


def test_counts_become_distributions_that_lean_on_all_the_counts_where_a_token_was_rarely_seen():
    counts = np.array([[0, 0, 0], [0, 900, 100], [50, 0, 50]])
    table = probabilities(counts, smoothing=100.0)
    assert np.allclose(table.sum(1), 1.0)
    overall = (counts.sum(0) + 1) / (counts.sum() + 3)
    assert np.allclose(table[0], overall, atol=1e-6)   # never seen: as all the counts are spread
    assert table[1, 1] > 0.85 and table[1, 0] > 0
