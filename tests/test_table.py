import torch
import torch.nn.functional as F

from model import Transformer, pair_rows
from train import RowAdagrad, evaluate

EOT = 0


def test_a_story_starts_from_the_same_row_whatever_came_before():
    vocab, rows = 50, 1000
    tokens = torch.tensor([[EOT, 7, 9]] * 3)
    previous = torch.tensor([3, 41, vocab])  # the ends of two different stories, and nothing
    found = pair_rows(tokens, previous, rows, vocab, EOT)
    assert (found == found[0]).all()


def test_every_pair_gets_a_row_inside_the_table_and_few_pairs_share_one():
    vocab, rows = 50, 1 << 20
    before = torch.arange(vocab + 1).repeat_interleave(vocab - 1)  # every token, and nothing (vocab)
    token = torch.arange(1, vocab).repeat(vocab + 1)  # every token but end-of-text
    found = pair_rows(token[:, None], before, rows, vocab, EOT).flatten()
    assert found.min() >= 0 and found.max() < rows
    assert len(found.unique()) > 0.99 * len(found)


def test_a_step_changes_only_the_table_rows_that_the_batch_used():
    torch.manual_seed(0)
    vocab, rows = 32, 4096
    model = Transformer(vocab, 16, 2, 2, length=8, table_rows=rows, eot=EOT)
    optimizer = RowAdagrad(model.table.weight, lr=0.1)
    tokens = torch.randint(1, vocab, (2, 9))
    inputs, targets, previous = tokens[:, :-1], tokens[:, 1:], torch.tensor([5, vocab])
    F.cross_entropy(model(inputs, previous=previous).flatten(0, 1), targets.flatten()).backward()
    optimizer.step()
    used = torch.zeros(rows, dtype=torch.bool)
    used[pair_rows(inputs, previous, rows, vocab, EOT).flatten()] = True
    changed = model.table.weight.detach().ne(0).any(1)
    assert changed[used].all() and not changed[~used].any()


def test_table_steps_lower_the_loss_on_a_batch():
    torch.manual_seed(0)
    vocab = 32
    model = Transformer(vocab, 16, 2, 2, length=8, table_rows=4096, eot=EOT)
    optimizer = RowAdagrad(model.table.weight, lr=0.05)
    tokens = torch.randint(1, vocab, (4, 9))

    def loss():
        return F.cross_entropy(model(tokens[:, :-1]).flatten(0, 1), tokens[:, 1:].flatten())

    first = loss().item()
    for _ in range(20):
        model.zero_grad(set_to_none=True)
        loss().backward()
        optimizer.step()
    assert loss().item() < first - 0.1


def test_a_table_of_zeros_leaves_the_scores_unchanged():
    torch.manual_seed(0)
    vocab = 32
    plain = Transformer(vocab, 16, 2, 2, length=8)
    tabled = Transformer(vocab, 16, 2, 2, length=8, table_rows=64, eot=EOT)
    tabled.load_state_dict({**plain.state_dict(), "table.weight": torch.zeros(64, 16), "table_weight": torch.ones(2)})
    sequences = [torch.cat([torch.tensor([EOT]), torch.randint(1, vocab, (n,)), torch.tensor([EOT])]) for n in (3, 20)]
    sizes = [5, 11]
    assert abs(evaluate(plain, sequences, sizes, 8) - evaluate(tabled, sequences, sizes, 8)) < 1e-6
