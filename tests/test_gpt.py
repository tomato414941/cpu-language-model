import torch

from gpt import GPT, GPTConfig


def tiny():
    torch.manual_seed(0)
    model = GPT(GPTConfig(sequence_len=64, vocab_size=64, n_layer=2, n_embd=32, short_window=8, train_length=16,
                          head_group=16))
    model.init_weights()
    return model


def test_the_head_gives_a_distribution_whose_loss_matches_the_training_loss():
    model = tiny()
    x = torch.randint(0, 64, (2, 40))
    y = torch.randint(0, 64, (2, 40))
    logp = model(x)
    assert torch.allclose(logp.exp().sum(-1), torch.ones(2, 40), atol=1e-5)
    picked = -logp.gather(-1, y[..., None])[..., 0]
    assert torch.allclose(model(x, y, reduction="none").view(2, 40), picked, atol=1e-5)


def test_long_inputs_read_in_chunks_give_the_same_predictions_as_short_ones():
    model = tiny()
    x = torch.randint(0, 64, (1, 40))
    assert torch.allclose(model(x)[:, :16], model(x[:, :16]), atol=1e-5)
