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
    """p(y | history) for every y; the history starts with a story's end-of-text token."""
    rows = torch.tensor([history + [y] for y in range(vocab)])
    positions = torch.arange(vocab) * rows.shape[1] + len(history)
    logp, _ = model.query(rows.flatten(), positions, torch.zeros(vocab, dtype=torch.bool))
    return logp.double().exp()


def test_probabilities_sum_to_one_over_the_vocabulary():
    torch.manual_seed(0)
    vocab = 8
    stories = [torch.randint(1, vocab, (int(n),)).tolist() for n in torch.randint(2, 9, (60,))]
    model, _ = built(stories, 4, vocab)
    for history in ([EOT], [EOT, 3], [EOT, 3, 5], [EOT, 1, 2, 7], [EOT, 6, 6, 6, 6]):
        assert abs(distribution(model, history, vocab).sum().item() - 1) < 1e-5


def test_scores_follow_absolute_discounting_and_leave_one_out():
    # Stream: EOT 1 2 EOT 1 2 EOT 1 3 EOT. Bigram discount = n1 / (n1 + 2 n2) = 2 / (2 + 4).
    model, stream = built([[1, 2], [1, 2], [1, 3]], 2, 4)
    three = torch.tensor([8])
    held = model.query(stream, three, torch.tensor([False]))[0].exp().item()
    left_out = model.query(stream, three, torch.tensor([True]))[0].exp().item()
    assert abs(held - 10 / 39) < 1e-6  # (1 - 1/3 + 1/3 * 2 * 2/13) / 3
    assert abs(left_out - 1 / 72) < 1e-6  # (0 + 1/3 * 1 * 1/12) / 2


def test_a_story_start_does_not_depend_on_the_previous_story():
    model, _ = built([[1, 2], [3, 4], [5, 3, 4]], 3, 6)
    no = torch.tensor([False])
    after_a_story = model.query(torch.tensor([EOT, 1, 2, EOT, 3]), torch.tensor([4]), no)[0]
    alone = model.query(torch.tensor([EOT, 3]), torch.tensor([1]), no)[0]
    assert torch.allclose(after_a_story, alone)
