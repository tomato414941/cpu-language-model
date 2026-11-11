import torch

from gpt import GPT, GPTConfig
from learn import RowAdagrad, load_scored, save_scored
from parts import Gate
from state_tables import StateTables, fit

CONFIG = dict(sequence_len=64, vocab_size=64, n_layer=2, n_embd=32, short_window=8, train_length=16, head_group=16)
TABLES = dict(state_heads=2, state_keys=8, state_dims=4, state_gather=64)


def trained(**more):
    torch.manual_seed(0)
    model = GPT(GPTConfig(**CONFIG, **more))
    model.init_weights()
    with torch.no_grad():
        for block in model.transformer.h:  # as if trained: the zero-initialized projections are no longer zero
            block.attn.c_proj.weight.normal_(0, 0.1)
            block.mlp.c_proj.weight.normal_(0, 0.1)
    return model


def test_fitted_directions_split_the_states_about_evenly_along_each():
    generator = torch.Generator().manual_seed(0)
    states = torch.randn(4000, 24, generator=generator) * torch.linspace(3.0, 0.2, 24) + 5.0   # off centre, uneven
    mean, directions = fit(states, 12)
    projected = (states - mean) @ directions
    assert directions.shape == (24, 12) and projected.mean(0).abs().max() < 0.05
    assert torch.allclose(projected.var(0), torch.ones(12), atol=0.1)   # they vary alike along each


def test_adding_state_tables_to_a_trained_model_leaves_its_predictions_unchanged():
    plain = trained()
    grown = GPT(GPTConfig(**CONFIG, **TABLES))
    grown.init_weights()
    missing, unexpected = grown.load_state_dict(plain.state_dict(), strict=False)
    assert not unexpected and missing and all(name.startswith("state_tables.") for name in missing)
    x = torch.randint(0, 64, (4, 40))
    assert torch.allclose(grown(x), plain(x), atol=1e-6)
    assert torch.allclose(grown(x[:, :-1], x[:, 1:]), plain(x[:, :-1], x[:, 1:]), atol=1e-6)
    assert grown.state_tables.fitted   # the directions and keys are fitted, and the rows are still at zero


def test_the_first_training_batch_fits_the_tables_and_an_update_changes_only_the_rows_that_its_states_named():
    model = trained(**TABLES)
    tables = model.state_tables
    optimizer = RowAdagrad(tables.rows.weight, 0.1)
    x, y = torch.randint(0, 64, (4, 32)), torch.randint(0, 64, (4, 32))
    before = model(x, y).item()
    assert tables.fitted and tables.centres.abs().sum() > 0
    model.eval()
    named = set(tables.named(model.states(x).reshape(-1, 32)).view(-1).tolist())
    assert len(named) > 2 and all(row < 2 * 8 * 8 for row in named)
    model.train()
    for _ in range(10):
        model(x, y).backward()
        optimizer.step()
    changed = set((tables.rows.weight.detach() != 0).any(1).nonzero().view(-1).tolist())
    assert changed and len(changed) < 2 * 8 * 8   # of 128 rows, those of the states met
    assert model(x, y).item() < before


def test_keys_follow_the_states_nearest_to_them_in_training_and_stay_where_they_are_otherwise():
    torch.manual_seed(0)
    tables = StateTables(width=16, heads=2, keys=8, dims=4, follow=0.5, gather=400)
    states = torch.randn(1, 400, 16)
    tables(states)   # fits, and follows once
    centres = tables.centres.clone()
    tables.eval()
    rows = tables.named(states[0])
    assert torch.equal(tables.centres, centres) and torch.equal(tables.named(states[0]), rows)
    assert rows.shape == (400, 2) and rows[:, 0].max() < 64 <= rows[:, 1].min()   # each head reads its own table
    tables.train()
    shifted = states + 3.0
    tables(shifted)
    assert not torch.equal(tables.centres, centres)
    moved = (tables.centres - centres).norm(dim=-1)
    assert (moved > 0).any() and (moved == 0).any()   # only the keys that some state was nearest to


def test_tables_add_nothing_until_training_has_shown_them_enough_states_to_fit_their_directions():
    tables = StateTables(width=16, heads=2, keys=8, dims=4, gather=100)
    tables.eval()
    assert torch.equal(tables(torch.randn(1, 400, 16)), torch.zeros(1, 400, 16)) and not tables.fitted
    tables.train()
    for _ in range(3):   # three batches of 30 states: not yet a hundred
        assert torch.equal(tables(torch.randn(1, 30, 16)), torch.zeros(1, 30, 16)) and not tables.fitted
    tables(torch.randn(1, 30, 16))
    assert tables.fitted and not tables.gathered   # fitted to the 120 states, which are then let go


def test_a_point_with_state_tables_gives_back_the_rows_of_its_checkpoint_and_the_keys_that_it_scored_with(tmp_path):
    model = trained(**TABLES)
    x, y = torch.randint(0, 64, (4, 32)), torch.randint(0, 64, (4, 32))
    optimizer = RowAdagrad(model.state_tables.rows.weight, 0.1)
    model(x, y).backward()   # fits the tables and teaches some rows
    optimizer.step()
    model.zero_grad(set_to_none=True)
    torch.save(dict(model=model.state_dict(), part_states={}), tmp_path / "checkpoint.pt")
    save_scored(tmp_path, model, [], Gate(32, []), shared=True, kind="hybrid", hours=1.0, cooldown=0.0)
    kept = torch.load(tmp_path / "scored.pt", weights_only=False)
    assert "state_tables.rows.weight" not in kept["model"] and "state_tables.centres" in kept["model"]
    saved = load_scored(tmp_path)
    again = GPT(GPTConfig(**saved["config"]))
    again.load_state_dict(saved["model"])
    again.eval()
    model.eval()
    assert again.state_tables.fitted and torch.equal(again(x), model(x))


def test_state_tables_refuse_more_directions_than_the_states_have_dimensions():
    import pytest
    with pytest.raises(ValueError, match="at least 64 dimensions"):
        StateTables(width=32, heads=2, keys=8, dims=16)


def test_a_run_goes_on_while_its_state_tables_still_gather_states_and_teaches_them_once_they_are_fitted():
    model = trained(state_heads=2, state_keys=8, state_dims=4, state_gather=300)
    optimizer = RowAdagrad(model.state_tables.rows.weight, 0.1)
    x, y = torch.randint(0, 64, (4, 32)), torch.randint(0, 64, (4, 32))
    for batch in range(4):   # 128 states a batch: fitted at the third
        model(x, y).backward()
        optimizer.step()   # nothing to do while the tables add nothing
        model.zero_grad(set_to_none=True)
        assert bool(model.state_tables.fitted) == (batch >= 2)
    assert (model.state_tables.rows.weight != 0).any()
