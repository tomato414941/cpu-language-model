import pytest
import torch

from gpt import GPT, GPTConfig, ngram_rows
from learn import RowAdagrad, with_more_rows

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


def test_a_match_tables_row_names_what_followed_the_earlier_repeat_and_how_long_the_repeat_is():
    from gpt import MATCH_LENGTHS, match_rows
    tokens = torch.tensor([[0, 5, 7, 9, 11, 5, 7, 9, 13, 5, 7, 9]])
    rows, found = match_rows(tokens, bos=0, minlen=2, vocab=64)
    assert not found[0, :6].any()   # nothing repeats yet, or a repeat of one token is too short
    assert found[0, 6] and rows[0, 6] == 9 * MATCH_LENGTHS + 1   # "5 7" was followed by 9: a repeat of two tokens
    assert rows[0, 7] == 11 * MATCH_LENGTHS + 2   # "5 7 9" was followed by 11: three tokens, the row of up to four
    assert rows[0, 11] in (11 * MATCH_LENGTHS + 2, 13 * MATCH_LENGTHS + 2)   # either earlier place may be found


def test_a_match_table_starts_silent_and_learns_to_show_the_model_what_a_repeat_was_followed_by():
    torch.manual_seed(0)
    plain = GPT(GPTConfig(**CONFIG, ngram_orders=(2,), ngram_rows=128, ngram_width=16))
    plain.init_weights()
    model = GPT(GPTConfig(**CONFIG, ngram_orders=(2,), ngram_rows=128, ngram_width=16, match_table=2, match_bos=0))
    model.init_weights()
    missing, unexpected = model.load_state_dict(plain.state_dict(), strict=False)
    assert missing == ["match_rows.weight"] and not unexpected
    period = torch.randint(1, 64, (1, 11))
    x = torch.cat([torch.zeros(1, 1, dtype=torch.long), period.repeat(1, 5)], 1)[:, :50]   # a document that repeats
    assert torch.allclose(model(x), plain(x), atol=1e-6)
    table = RowAdagrad(model.match_rows.weight, 0.1)
    first = model(x[:, :-1], x[:, 1:]).item()
    for _ in range(30):
        model(x[:, :-1], x[:, 1:]).backward()
        table.step()
        model.zero_grad(set_to_none=True)
    assert model.match_rows.weight.abs().sum() > 0
    assert model(x[:, :-1], x[:, 1:]).item() < first   # the table alone has learned: no other weight moved


def test_a_suggestions_row_names_the_suggested_token_the_length_of_its_context_and_its_share():
    from gpt import SUGGESTION_LENGTHS, SUGGESTION_SHARES, suggestion_rows
    predicted = torch.tensor([[7, 7, 7, -1, 7]])
    length = torch.tensor([[1, 2, 6, 0, 16]], dtype=torch.int32)
    share = torch.tensor([[0.1, 0.5, 0.74, 0.0, 1.0]])
    rows, found = suggestion_rows(predicted, length, share)
    assert found.tolist() == [[True, True, True, False, True]]
    per_token = SUGGESTION_LENGTHS * SUGGESTION_SHARES
    assert rows[0, 0] == 7 * per_token + 0 * SUGGESTION_SHARES + 0   # one token of context, under a quarter
    assert rows[0, 1] == 7 * per_token + 1 * SUGGESTION_SHARES + 2   # two tokens, half
    assert rows[0, 2] == 7 * per_token + 3 * SUGGESTION_SHARES + 2   # up to eight tokens, under three quarters
    assert rows[0, 4] == 7 * per_token + 4 * SUGGESTION_SHARES + 3   # more than eight, all of them


def test_a_suggestion_table_starts_silent_and_learns_to_follow_what_the_corpus_index_suggests():
    from corpus_index import CorpusIndex
    torch.manual_seed(0)
    period = torch.randint(1, 64, (11,)).tolist()
    corpus = CorpusIndex.of([0] + period * 4, 64, 0, samples=8)   # a corpus in which the period repeats
    plain = GPT(GPTConfig(**CONFIG))
    plain.init_weights()
    model = GPT(GPTConfig(**CONFIG, index_suggestions=True))
    model.init_weights()
    missing, unexpected = model.load_state_dict(plain.state_dict(), strict=False)
    assert missing == ["suggested.weight"] and not unexpected
    x = torch.tensor([[0] + period * 4])[:, :40]
    with pytest.raises(RuntimeError):
        model(x)   # no corpus index to suggest
    model.suggest = corpus.suggest
    assert torch.allclose(model(x), plain(x), atol=1e-6)
    table = RowAdagrad(model.suggested.weight, 0.1)
    first = model(x[:, :-1], x[:, 1:]).item()
    for _ in range(30):
        model(x[:, :-1], x[:, 1:]).backward()
        table.step()
        model.zero_grad(set_to_none=True)
    assert model(x[:, :-1], x[:, 1:]).item() < first   # the table alone has learned: no other weight moved


def test_a_model_given_more_rows_of_its_tables_predicts_as_before_and_its_ngrams_can_then_come_apart():
    torch.manual_seed(0)
    small = GPT(GPTConfig(**CONFIG, ngram_orders=(2, 3), ngram_rows=128))
    small.init_weights()
    with torch.no_grad():
        for table in small.ngrams:  # as if trained
            table.weight.normal_(0, 0.5)
    large = GPT(GPTConfig(**CONFIG, ngram_orders=(2, 3), ngram_rows=512))
    large.init_weights()
    weights, times = with_more_rows(small.state_dict(), large)
    assert times == {"ngrams.0.weight": 4, "ngrams.1.weight": 4}
    large.load_state_dict(weights)
    x = torch.randint(0, 64, (4, 40))
    assert torch.allclose(large(x), small(x), atol=1e-6)
    rows_small, rows_large = ngram_rows(x, 2, 128, 64), ngram_rows(x, 2, 512, 64)
    assert torch.equal(rows_large % 128, rows_small)   # each bigram's new row is one of its old row's four
    assert len(set(rows_large.view(-1).tolist())) > len(set(rows_small.view(-1).tolist()))
    odd = GPT(GPTConfig(**CONFIG, ngram_orders=(2, 3), ngram_rows=200))
    with pytest.raises(RuntimeError, match="not a multiple"):
        with_more_rows(small.state_dict(), odd)
    assert with_more_rows(small.state_dict(), small)[1] == {}
