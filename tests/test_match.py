import torch

from native import match_predict
from parts import MatchModel

BOS = 0


def test_a_repeat_predicts_what_followed_its_earlier_occurrence():
    x = torch.tensor([[BOS, 5, 6, 7, 8, 9, 5, 6, 7, 8]])
    predicted, length = match_predict(x, BOS, 2)
    # after the second "5 6", the earlier "5 6" was followed by 7, then the match grows
    assert predicted[0, 7].item() == 7 and length[0, 7].item() == 2
    assert predicted[0, 8].item() == 8 and length[0, 8].item() == 3
    assert predicted[0, 9].item() == 9 and length[0, 9].item() == 4
    assert (predicted[0, :7] == -1).all()


def test_matches_never_reach_back_across_a_document_start():
    x = torch.tensor([[BOS, 5, 6, 7, BOS, 5, 6, 7]])
    predicted, length = match_predict(x, BOS, 2)
    assert (predicted == -1).all() and (length == 0).all()


def test_every_prediction_continues_an_earlier_occurrence_of_the_matched_tokens():
    torch.manual_seed(0)
    x = torch.randint(1, 4, (8, 64))  # three tokens, so repeats are many
    predicted, length = match_predict(x, BOS, 2)
    for b in range(8):
        for t in range(64):
            n = length[b, t].item()
            if n == 0:
                continue
            assert any(torch.equal(x[b, s - n + 1:s + 1], x[b, t - n + 1:t + 1]) and x[b, s + 1] == predicted[b, t]
                       for s in range(n - 1, t))


def test_the_match_model_learns_its_confidence_and_gives_distributions():
    model = MatchModel(16, BOS)
    x = torch.tensor([[BOS, 5, 6, 7, 8, 5, 6, 7, 8, 5, 6]])
    y = torch.tensor([[5, 6, 7, 8, 5, 6, 7, 8, 5, 6, 7]])
    before = model.target_log_probs(x, y)[0]
    model.update(x, y)  # every prediction of this row is right
    after, features = model.target_log_probs(x, y)
    matched = features[..., 0] > 0
    assert (after[matched] > before[matched]).all()
    full, _ = model.log_probs(x)
    assert torch.allclose(full.exp().sum(-1), torch.ones(1, 11), atol=1e-5)
    assert torch.allclose(full.gather(-1, y[..., None])[..., 0], after, atol=1e-6)


def test_a_longer_minimum_waits_for_a_longer_repeat():
    x = torch.tensor([[BOS, 5, 6, 7, 8, 9, 3, 6, 7, 8, 9]])
    short, _ = match_predict(x, BOS, 2)
    long, _ = match_predict(x, BOS, 4)
    assert short[0, 8].item() == 8  # "6 7" repeats
    assert long[0, 9].item() == -1 and long[0, 10].item() == 3  # "6 7 8 9" is needed first
