import torch

from stream import Documents, best_fit_rows, packed_rows


class Bytes:
    bos = 0

    def encode(self, texts, bos=False):
        return [([0] if bos else []) + [b + 1 for b in text.encode()] for text in texts]


def documents(texts):
    return Documents(["file"], lambda path: iter(texts))


def test_best_fit_rows_start_each_row_at_a_document_and_shift_targets_by_one():
    x, y = next(best_fit_rows(documents(["abc", "de", "fghij"]), Bytes(), 2, 5, buffer_size=3, encode_batch=3))
    assert (x[:, 0] == 0).all()
    assert torch.equal(x[:, 1:], y[:, :-1])


def test_packed_rows_continue_the_token_stream_across_batches():
    batches = packed_rows(documents(["abcdef"]), Bytes(), 1, 4)
    (x1, y1), (x2, y2) = next(batches), next(batches)
    stream = [0, *[b + 1 for b in b"abcdef"]]
    assert x1.view(-1).tolist() == stream[:4] and y1.view(-1).tolist() == stream[1:5]
    assert x2[0, 0].item() == y1[0, -1].item()


def test_documents_skip_what_a_previous_run_consumed():
    stream = Documents(["file"], lambda path: iter(["a", "b", "c"]), skip=2)
    assert stream.take(2) == ["c", "a"] and stream.consumed == 4
