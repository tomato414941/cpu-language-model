import torch

from ngram import NGram

EOT = 0


def stream_of(stories):
    tokens = [EOT]
    for story in stories:
        tokens += story + [EOT]
    return torch.tensor(tokens)


def built(stories, order, vocab):
    stream = stream_of(stories)
    model = NGram(order, vocab, EOT)
    model.build(lambda a, b: stream[a:b], len(stream))
    return model, stream


def distribution(model, history, vocab):
    """p(y | history) for every y, one query per y; the history starts with a story's end-of-text token."""
    rows = torch.tensor([history + [y] for y in range(vocab)])
    positions = torch.arange(vocab) * rows.shape[1] + len(history)
    return model.query(rows.flatten(), positions, torch.zeros(vocab, dtype=torch.bool)).double().exp()


def random_model(order=4, vocab=8):
    torch.manual_seed(0)
    stories = [torch.randint(1, vocab, (int(n),)).tolist() for n in torch.randint(2, 9, (60,))]
    return built(stories, order, vocab)


def test_probabilities_sum_to_one_over_the_vocabulary():
    model, _ = random_model()
    for history in ([EOT], [EOT, 3], [EOT, 3, 5], [EOT, 1, 2, 7], [EOT, 6, 6, 6, 6]):
        assert abs(distribution(model, history, 8).sum().item() - 1) < 1e-5


def test_full_distributions_agree_with_single_queries_with_and_without_leave_one_out():
    model, stream = random_model()
    positions = torch.arange(1, len(stream))
    for leave_one_out in (torch.zeros_like(positions, dtype=torch.bool), torch.ones_like(positions, dtype=torch.bool)):
        full = model.distribution(stream, positions, leave_one_out).double()
        assert torch.allclose(full.sum(1), torch.ones(len(positions), dtype=torch.double), atol=1e-5)
        single = model.query(stream, positions, leave_one_out).double().exp()
        assert torch.allclose(full[torch.arange(len(positions)), stream[positions]], single, rtol=1e-4)


def test_scores_follow_absolute_discounting_and_leave_one_out():
    # Stream: EOT 1 2 EOT 1 2 EOT 1 3 EOT. Bigram discount = n1 / (n1 + 2 n2) = 2 / (2 + 4).
    model, stream = built([[1, 2], [1, 2], [1, 3]], 2, 4)
    three = torch.tensor([8])
    held = model.query(stream, three, torch.tensor([False])).exp().item()
    left_out = model.query(stream, three, torch.tensor([True])).exp().item()
    assert abs(held - 10 / 39) < 1e-6  # (1 - 1/3 + 1/3 * 2 * 2/13) / 3
    assert abs(left_out - 1 / 72) < 1e-6  # (0 + 1/3 * 1 * 1/12) / 2


def test_a_story_start_does_not_depend_on_the_previous_story():
    model, _ = built([[1, 2], [3, 4], [5, 3, 4]], 3, 6)
    no = torch.tensor([False])
    after_a_story = model.query(torch.tensor([EOT, 1, 2, EOT, 3]), torch.tensor([4]), no)
    alone = model.query(torch.tensor([EOT, 3]), torch.tensor([1]), no)
    assert torch.allclose(after_a_story, alone)
