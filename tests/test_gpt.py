import pytest
import torch

from gpt import GPT, GPTConfig, current_names

HYBRID = dict(n_layer=4, attention_dim=24, mixers="CACA", mlp="swiglu")


def tiny(**changes):
    torch.manual_seed(0)
    model = GPT(GPTConfig(**{**dict(sequence_len=64, vocab_size=64, n_layer=2, n_embd=32, short_window=8,
                                    train_length=16, head_group=16), **changes}))
    model.init_weights()
    with torch.no_grad():  # weights that make every layer matter, as after training
        for block in model.transformer.h:
            block.attn.c_proj.weight.normal_(0, 0.1)
            block.mlp.c_proj.weight.normal_(0, 0.1)
            if hasattr(block.attn, "average_weights"):
                block.attn.average_weights.normal_(0, 0.5)
                block.attn.temporal.normal_(0, 0.5)
    return model


@pytest.mark.parametrize("changes", [{}, HYBRID], ids=["attention", "hybrid"])
def test_the_head_gives_a_distribution_whose_loss_matches_the_training_loss(changes):
    model = tiny(**changes)
    x = torch.randint(0, 64, (2, 40))
    y = torch.randint(0, 64, (2, 40))
    logp = model(x)
    assert torch.allclose(logp.exp().sum(-1), torch.ones(2, 40), atol=1e-5)
    picked = -logp.gather(-1, y[..., None])[..., 0]
    assert torch.allclose(model(x, y, reduction="none").view(2, 40), picked, atol=1e-5)


@pytest.mark.parametrize("changes", [{}, HYBRID], ids=["attention", "hybrid"])
def test_long_inputs_read_in_chunks_give_the_same_predictions_as_short_ones(changes):
    model = tiny(**changes)
    x = torch.randint(0, 64, (1, 40))
    assert torch.allclose(model(x)[:, :16], model(x[:, :16]), atol=1e-5)


@pytest.mark.parametrize("changes", [{}, HYBRID], ids=["attention", "hybrid"])
def test_each_prediction_reads_only_the_tokens_before_it(changes):
    model = tiny(**changes)
    x = torch.randint(0, 64, (2, 40))
    changed = x.clone()
    changed[:, 25:] = (changed[:, 25:] + 1) % 64
    assert torch.allclose(model(x)[:, :25], model(changed)[:, :25], atol=1e-5)
    assert not torch.allclose(model(x)[:, 25:], model(changed)[:, 25:], atol=1e-5)


def test_a_long_window_reads_no_further_back_than_its_length():
    model = tiny(n_layer=1, window_pattern="L", long_window=8, train_length=64)
    x = torch.randint(0, 64, (1, 40))
    far, near = x.clone(), x.clone()
    far[0, 30], near[0, 33] = (x[0, 30] + 1) % 64, (x[0, 33] + 1) % 64
    assert torch.allclose(model(far)[0, 39], model(x)[0, 39], atol=1e-6)  # 9 tokens back
    assert not torch.allclose(model(near)[0, 39], model(x)[0, 39], atol=1e-6)  # 6 tokens back


def test_the_hybrid_learns_with_its_optimizer():
    model = tiny(**HYBRID)
    optimizer = model.setup_optimizer(unembedding_lr=0.004, embedding_lr=0.3, matrix_lr=0.02, weight_decay=0.0,
                                      adam_betas=(0.8, 0.95), scalar_lr=0.5, router_lr_scale=2.0)
    x = torch.randint(0, 64, (4, 32))
    first = model(x[:, :-1], x[:, 1:]).item()
    for _ in range(30):
        model(x[:, :-1], x[:, 1:]).backward()
        optimizer.step()
        model.zero_grad(set_to_none=True)
    assert model(x[:, :-1], x[:, 1:]).item() < first - 0.5


def test_weights_saved_under_a_parameters_earlier_name_load_under_its_name_now():
    model = tiny(**HYBRID)
    saved = {name.replace("average_weights", "memory_weights"): value for name, value in model.state_dict().items()}
    assert any(name.endswith("memory_weights") for name in saved)
    loaded = GPT(model.config)
    loaded.load_state_dict(current_names(saved))
    x = torch.randint(0, 64, (2, 40))
    assert torch.equal(loaded(x), model(x))
