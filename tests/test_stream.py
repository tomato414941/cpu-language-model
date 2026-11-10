import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from stream import Documents, best_fit_rows, packed_rows, read_parquet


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


def test_reading_a_parquet_file_holds_only_the_part_being_read(tmp_path):
    random = np.random.default_rng(0)
    texts = [random.bytes(2048).hex() for _ in range(8 * 1024)]  # 32 MiB that does not compress away
    pq.write_table(pa.table({"text": texts}), tmp_path / "train.parquet", row_group_size=64)
    before, held = pa.total_allocated_bytes(), 0
    for index, text in enumerate(read_parquet(tmp_path / "train.parquet")):
        assert text == texts[index]
        if index % 1024 == 512:  # in the middle of each batch of documents
            held = max(held, pa.total_allocated_bytes() - before)
    assert held < 8 * 2**20  # a batch of 1,024 documents is 4 MiB of the file's 32
