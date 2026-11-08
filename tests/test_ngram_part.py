import torch

from parts import CountedNgrams

BOS = 0


def shifted(x):
    return torch.cat([x[:, 1:], torch.full((x.shape[0], 1), -1)], 1)


def test_counting_raises_the_probability_of_the_continuations_seen():
    model = CountedNgrams(16, BOS, orders=3, buckets=1 << 10)
    x = torch.tensor([[BOS, 3, 4, 5, 3, 4, 5, 3, 4]])
    y = shifted(x)
    before, _ = model.target_log_probs(x, y)
    for _ in range(3):
        model.update(x, y)
    after, features = model.target_log_probs(x, y)
    assert after[0, 5].exp() > 0.5 > before[0, 5].exp()  # "3 4" was always followed by 5
    assert (features[0, 4:8] > 0).all()


def test_its_distributions_sum_to_one_and_agree_with_the_targets_view():
    model = CountedNgrams(16, BOS, orders=3, buckets=1 << 10)
    torch.manual_seed(0)
    x = torch.randint(1, 16, (2, 30))
    model.update(x, shifted(x))
    full, features = model.log_probs(x)
    assert torch.allclose(full.exp().sum(-1), torch.ones(2, 30), atol=1e-4)
    y = torch.randint(1, 16, (2, 30))
    targets, target_features = model.target_log_probs(x, y)
    assert torch.allclose(full.gather(-1, y[..., None])[..., 0], targets, atol=1e-4)
    assert torch.equal(features, target_features)


def test_contexts_never_reach_back_past_a_document_start():
    model = CountedNgrams(16, BOS, orders=3, buckets=1 << 10)
    x = torch.tensor([[BOS, 3, 4, BOS, 5, 6, 7]])
    model.update(x, shifted(x))
    _, features = model.target_log_probs(x, shifted(x))
    assert features[0, 4, 1] > 0      # "BOS 5" is a context of the second document
    assert features[0, 4, 2] == 0     # "4 BOS 5" would reach into the first
