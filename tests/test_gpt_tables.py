import torch

from gpt import GPT, GPTConfig, ngram_rows
from learn import RowAdagrad

CONFIG = dict(sequence_len=64, vocab_size=64, n_layer=2, n_embd=32, short_window=8, train_length=16, head_group=16)


def test_an_ngram_gets_the_same_row_wherever_it_occurs_and_a_row_start_is_padded():
    tokens = torch.tensor([[5, 7, 9, 5, 7, 9]])
    bigrams = ngram_rows(tokens, 2, 1000, 64)
    assert bigrams[0, 1] == bigrams[0, 4] and bigrams[0, 2] == bigrams[0, 5]
    assert bigrams[0, 0] != bigrams[0, 3]  # (pad, 5) against (9, 5)
    trigrams = ngram_rows(tokens, 3, 1000, 64)
    assert trigrams[0, 2] == trigrams[0, 5] and trigrams[0, 2] != bigrams[0, 2]


def test_adding_tables_to_a_trained_model_leaves_its_predictions_unchanged():
    torch.manual_seed(0)
    plain = GPT(GPTConfig(**CONFIG))
    plain.init_weights()
    with torch.no_grad():
        for block in plain.transformer.h:  # as if trained: the zero-initialized projections are no longer zero
            block.attn.c_proj.weight.normal_(0, 0.1)
            block.mlp.c_proj.weight.normal_(0, 0.1)
    grown = GPT(GPTConfig(**CONFIG, ngram_orders=(2, 3), ngram_rows=128))
    grown.init_weights()
    missing, unexpected = grown.load_state_dict(plain.state_dict(), strict=False)
    assert not unexpected and all(name.startswith("ngrams.") for name in missing)
    x = torch.randint(0, 64, (2, 40))
    assert torch.allclose(grown(x), plain(x), atol=1e-6)


def test_narrower_tables_start_silent_and_learn_through_their_projection():
    torch.manual_seed(0)
    model = GPT(GPTConfig(**CONFIG, ngram_orders=(2, 3), ngram_rows=128, ngram_width=16))
    model.init_weights()
    assert [tuple(table.weight.shape) for table in model.ngrams] == [(128, 16), (128, 16)]
    plain = GPT(GPTConfig(**CONFIG))
    plain.load_state_dict({name: value for name, value in model.state_dict().items() if not name.startswith("ngram")})
    x = torch.randint(0, 64, (4, 33))
    assert torch.allclose(model(x), plain(x), atol=1e-6)
    optimizer = model.setup_optimizer(unembedding_lr=0.004, embedding_lr=0.3, matrix_lr=0.02, weight_decay=0.0,
                                      adam_betas=(0.8, 0.95), scalar_lr=0.5)
    tables = [RowAdagrad(table.weight, 0.1) for table in model.ngrams]
    projection = model.ngram_proj.weight.detach().clone()
    first = model(x[:, :-1], x[:, 1:]).item()
    for _ in range(20):
        model(x[:, :-1], x[:, 1:]).backward()
        optimizer.step()
        for table in tables:
            table.step()
        model.zero_grad(set_to_none=True)
    assert all(table.weight.abs().sum() > 0 for table in model.ngrams)
    assert not torch.equal(model.ngram_proj.weight, projection)
    assert model(x[:, :-1], x[:, 1:]).item() < first


def test_a_table_update_changes_only_the_rows_the_batch_used_and_lowers_the_loss():
    torch.manual_seed(0)
    model = GPT(GPTConfig(**CONFIG, ngram_orders=(2,), ngram_rows=128))
    model.init_weights()
    table = model.ngrams[0].weight
    optimizer = RowAdagrad(table, 0.1)
    x, y = torch.randint(0, 64, (2, 16)), torch.randint(0, 64, (2, 16))
    used = set(ngram_rows(x, 2, 128, 64).view(-1).tolist())
    before = model(x, y).item()
    model(x, y).backward()
    optimizer.step()
    changed = set((table.detach() != 0).any(1).nonzero().view(-1).tolist())
    assert changed and changed <= used
    assert model(x, y).item() < before
