import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from collections import Counter
import gzip
import json

import pytest

from helpers import PARAGRAPH, QUESTION, told
from sources import HELD_OUT
from stream import (PIECE, Documents, best_fit_rows, count, in_turn, interleaved_rows, pack_tails_rows, packed_rows,
                    pieces, read_parquet, source, source_paths)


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


class Counted(int):
    """A token that counts those of its kind that are alive."""
    alive = 0

    def __new__(cls, value):
        cls.alive += 1
        return super().__new__(cls, value)

    def __del__(self):
        type(self).alive -= 1


class Long:
    """A tokenizer whose every document is 1,000 tokens after its BOS."""
    bos = 0

    def encode(self, texts, bos=False):
        return [[Counted(0)] + [Counted(1 + number % 7) for number in range(1000)] for _ in texts]


def test_best_fit_rows_keep_of_a_buffered_document_only_what_a_row_can_take():
    Counted.alive = 0
    rows = best_fit_rows(documents(["a"]), Long(), 2, 4, buffer_size=3, encode_batch=2)
    x, y = next(rows)
    assert x.tolist() == [[0, 1, 2, 3]] * 2 and y.tolist() == [[1, 2, 3, 4]] * 2  # each row a document's start
    assert Counted.alive <= (3 + 2) * 5  # at most the buffer's documents, a row's five tokens of each


def test_packed_rows_continue_the_token_stream_across_batches():
    batches = packed_rows(documents(["abcdef"]), Bytes(), 1, 4)
    (x1, y1), (x2, _) = next(batches), next(batches)
    stream = [0, *[b + 1 for b in b"abcdef"]]
    assert x1.view(-1).tolist() == stream[:4] and y1.view(-1).tolist() == stream[1:5]
    assert x2[0, 0].item() == y1[0, -1].item()


def test_interleaved_rows_spread_each_batchs_rows_over_several_batches_and_give_every_row_once():
    # eight batches of four rows, row r holding the token r, its target r + 100
    batches = iter((torch.arange(4 * i, 4 * i + 4).view(4, 1), torch.arange(4 * i, 4 * i + 4).view(4, 1) + 100)
                   for i in range(8))
    rows = interleaved_rows(batches)
    regrouped = [next(rows) for _ in range(8)]
    assert regrouped[0][0].view(-1).tolist() == [0, 4, 8, 12]
    assert sorted(row for x, _ in regrouped for row in x.view(-1).tolist()) == list(range(32))
    assert all(torch.equal(y, x + 100) for x, y in regrouped)
    # each batch holds rows of four batches, and the four rows of a batch go into four batches
    assert all(len({row // 4 for row in x.view(-1).tolist()}) == 4 for x, _ in regrouped)
    where = {row: index for index, (x, _) in enumerate(regrouped) for row in x.view(-1).tolist()}
    assert all(len({where[row] for row in range(4 * i, 4 * i + 4)}) == 4 for i in range(8))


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


def test_a_long_document_is_read_in_pieces_that_end_with_a_line_and_are_the_document_end_to_end():
    lines = [f"line {number} of the book\n" for number in range(30)]
    text = "".join(lines) + "its last line has no end"
    found = list(pieces(text, 100))
    assert "".join(found) == text and all(len(piece) <= 100 for piece in found) and len(found) > 5
    assert all(piece.endswith("\n") for piece in found[:-1])  # no line is cut
    long = "word " * 50  # one line longer than a piece: cut after a space
    cut = list(pieces("short\n" + long + "\nend", 100))
    assert "".join(cut) == "short\n" + long + "\nend" and all(len(piece) <= 100 for piece in cut)
    assert cut[0] == "short\n" and cut[1] == "word " * 20
    assert list(pieces("a short document")) == ["a short document"] and list(pieces("")) == []


def test_wikipedias_articles_alone_are_handed_out_and_a_long_one_in_pieces(tmp_path, monkeypatch):
    page = lambda text, wiki="wikipedia.com", namespace="0": {"text": text, "metadata": {"wiki": wiki,
                                                                                        "namespace": namespace}}
    long = "".join(f"Sentence {number} of a long article.\n" for number in range(PIECE // 20))
    (tmp_path / "wikipedia").mkdir()
    with gzip.open(tmp_path / "wikipedia" / "wikimedia-0006.json.gz", "wt", encoding="utf-8") as file:
        for record in (page("An article."), page("Talk about it.", namespace="1"), page("A recipe.", "wikibooks.com"),
                       page(long), page("Another article.")):
            file.write(json.dumps(record) + "\n")
    told(tmp_path, monkeypatch)
    handed = source(tmp_path, "wikipedia").take(4)
    assert handed[0] == "An article." and handed[-1] == "Another article."
    assert "".join(handed[1:3]) == long and all(len(piece) <= PIECE for piece in handed)
    # a second file: the documents come from the files in turn, and all of the longer file once the other has ended
    with gzip.open(tmp_path / "wikipedia" / "wikimedia-0009.json.gz", "wt", encoding="utf-8") as file:
        file.write(json.dumps(page("From the second file.")) + "\n")
    both = source(tmp_path, "wikipedia").take(5)
    assert both[:2] == ["An article.", "From the second file."] and both[-1] == "Another article."


def test_documents_in_turn_come_one_of_each_stream_round_and_round():
    assert list(in_turn(["abc", "d", "ef"])) == ["a", "d", "e", "b", "f", "c"]
    assert list(Documents(["x", "y"], lambda path: iter(f"{path}1 {path}2".split()), interleave=True).take(5)) == \
        ["x1", "y1", "x2", "y2", "x1"]  # again from the start when all have run out


def test_common_pile_interleaves_shards_and_pieces_long_files(tmp_path, monkeypatch):
    (tmp_path / "common-pile").mkdir()
    long_code = "".join(f"def fn_{number}(x):\n    return x + {number}\n" for number in range(PIECE // 20))
    with gzip.open(tmp_path / "common-pile" / "stack-edu-0000.json.gz", "wt", encoding="utf-8") as file:
        for text in ("# markdown doc 1\n", "# markdown doc 2\n"):
            file.write(json.dumps({"text": text}) + "\n")
    with gzip.open(tmp_path / "common-pile" / "stack-edu-0073.json.gz", "wt", encoding="utf-8") as file:
        for text in (long_code, "def short_py():\n    return 1\n"):
            file.write(json.dumps({"text": text}) + "\n")
    told(tmp_path, monkeypatch)
    taken = source(tmp_path, "common-pile").take(4)
    assert taken[0] == "# markdown doc 1\n"
    assert taken[1].startswith("def fn_0(x):\n") and len(taken[1]) <= PIECE
    assert taken[2] == "# markdown doc 2\n"
    assert len(taken[3]) <= PIECE and taken[3].startswith("def fn_")


def test_a_source_hands_out_its_documents_without_those_that_overlap_the_evaluation(tmp_path, monkeypatch):
    texts = ["one", f"copied: {QUESTION}", "two", f"quoted\n{PARAGRAPH}", "three"]
    (tmp_path / "finemath-4plus").mkdir()
    pq.write_table(pa.table({"text": texts}), tmp_path / "finemath-4plus" / "train-0.parquet")
    told(tmp_path, monkeypatch, [QUESTION], [PARAGRAPH])
    assert source(tmp_path, "finemath-4plus").take(4) == ["one", "two", "three", "one"]  # again from the start
    later = source(tmp_path, "finemath-4plus", skip=2)  # the documents handed out are those that count
    assert later.take(2) == ["three", "one"] and later.consumed == 4
    assert source(tmp_path, "finemath-4plus", whole=True).take(5) == texts
    several = source(tmp_path, "finemath-4plus", workers=2)  # the same, told by two processes
    assert several.take(4) == ["one", "two", "three", "one"]
    assert count(tmp_path, "finemath-4plus", 4) == dict(  # of the first four, whole
        source="finemath-4plus", documents=4, with_a_question=1, with_a_paragraph=1, with_a_stretch=0, left_out=2)


def test_source_paths_resolves_files_per_source_kind_and_excludes_held_out(tmp_path):
    (tmp_path / "fineweb-edu").mkdir()
    (tmp_path / "fineweb-edu" / "shard_00001.parquet").write_bytes(b"")
    (tmp_path / "fineweb-edu" / HELD_OUT["fineweb-edu"]).write_bytes(b"")
    assert [path.name for path in source_paths(tmp_path, "fineweb-edu")] == ["shard_00001.parquet"]

    (tmp_path / "wikipedia").mkdir()
    (tmp_path / "wikipedia" / "wikimedia-0002.json.gz").write_bytes(b"")
    (tmp_path / "wikipedia" / "wikimedia-0001.json.gz").write_bytes(b"")
    assert [path.name for path in source_paths(tmp_path, "wikipedia")] == [
        "wikimedia-0001.json.gz",
        "wikimedia-0002.json.gz",
    ]

    (tmp_path / "tinystories").mkdir()
    (tmp_path / "tinystories" / "TinyStoriesV2-GPT4-train.txt").write_text("")
    assert [path.name for path in source_paths(tmp_path, "tinystories")] == ["TinyStoriesV2-GPT4-train.txt"]

    assert source_paths(tmp_path, "nonexistent-source") == []


class _UniqueDocTokenizer:
    """Encodes 'doc_id:body_len' as [0, doc_id*1000+1, ..., doc_id*1000+body_len] so every token is uniquely tagged."""
    bos = 0

    def encode(self, texts, bos=False):
        encoded = []
        for text in texts:
            doc_id, body_len = (int(part) for part in text.split(":"))
            prefix = [0] if bos else []
            encoded.append(prefix + [doc_id * 1000 + i for i in range(1, body_len + 1)])
        return encoded


@pytest.mark.parametrize("length,batch", [(1, 1), (4, 2), (7, 3)])
def test_pack_tails_rows_preserves_every_transition_with_bos_at_every_mid_row_start(length, batch):
    # Mix empty-body (len 1), short, exact-length, slightly-over-length, and multi-row long documents.
    body_lens = [0, 1, 2, length - 1, length, length + 1, 2 * length, 2 * length + 2, 3 * length + 1, 1, length]
    target_docs = [f"{doc_id}:{body_len}" for doc_id, body_len in enumerate(body_lens, start=1)]
    expected = Counter()
    for doc_id, body_len in enumerate(body_lens, start=1):
        toks = [0] + [doc_id * 1000 + i for i in range(1, body_len + 1)]
        for a, b in zip(toks, toks[1:]):
            expected[(a, b)] += 1

    # Follow target documents with distinct filler documents so every target document fully drains.
    filler = [f"{1000 + i}:{length + 2}" for i in range(80)]
    stream = Documents(["file"], lambda _path: iter(target_docs + filler))
    rows = pack_tails_rows(stream, _UniqueDocTokenizer(), batch, length, buffer_size=6, encode_batch=4)

    observed = Counter()
    filler_seen = set()
    for _ in range(120):
        x, y = next(rows)
        assert x.shape == (batch, length) and y.shape == (batch, length)
        assert torch.equal(x[:, 1:], y[:, :-1])
        for r in range(batch):
            seq = x[r].tolist() + [y[r, -1].item()]
            for pos in range(1, len(seq)):
                a, b = seq[pos - 1], seq[pos]
                if b == 0:
                    # A new document starting at pos > 0 MUST start with BOS (0).
                    continue
                # Any non-BOS token at pos > 0 must be the exact next token of the same document.
                if a == 0:
                    assert b % 1000 == 1
                else:
                    assert b == a + 1 and (a // 1000) == (b // 1000)
                doc_id = b // 1000
                if doc_id <= len(body_lens):
                    observed[(a, b)] += 1
                else:
                    filler_seen.add(doc_id)
        if len(filler_seen) >= 20:
            break

    assert observed == expected


def test_pack_tails_rows_handles_remaining_one_without_dropping_or_looping():
    # length=4 -> row_len=5. A length-4 doc leaves remaining=1; all other docs have length 3 (> 1).
    target_docs = ["1:3", "2:2", "3:2", "4:2", "5:2", "6:3", "7:2"]
    expected = Counter()
    for text in target_docs:
        doc_id, body_len = (int(part) for part in text.split(":"))
        toks = [0] + [doc_id * 1000 + i for i in range(1, body_len + 1)]
        for a, b in zip(toks, toks[1:]):
            expected[(a, b)] += 1

    filler = [f"{1000 + i}:5" for i in range(40)]
    stream = Documents(["file"], lambda _path: iter(target_docs + filler))
    rows = pack_tails_rows(stream, _UniqueDocTokenizer(), 1, 4, buffer_size=4, encode_batch=4)

    observed = Counter()
    saw_remaining_one_bos = False
    for _ in range(40):
        x, y = next(rows)
        assert torch.equal(x[:, 1:], y[:, :-1])
        seq = x[0].tolist() + [y[0, -1].item()]
        if seq[-1] == 0:
            saw_remaining_one_bos = True
        for a, b in zip(seq, seq[1:]):
            if b == 0:
                continue
            if a == 0:
                assert b % 1000 == 1
            else:
                assert b == a + 1
            if (b // 1000) <= len(target_docs):
                observed[(a, b)] += 1
    assert saw_remaining_one_bos
    assert observed == expected


@pytest.mark.parametrize("length", [4, 9])
def test_pack_tails_rows_bounds_memory_on_long_documents(length):
    Counted.alive = 0
    rows = pack_tails_rows(documents(["a"]), Long(), batch=2, length=length, buffer_size=3, encode_batch=2)
    peak = 0
    for _ in range(30):
        x, y = next(rows)
        assert x.shape == (2, length) and torch.equal(x[:, 1:], y[:, :-1])
        peak = max(peak, Counted.alive)
    # Bounded regardless of number of batches pulled (each Long doc is 1,001 Counted tokens).
    assert peak <= (3 + 2 + 2) * 1001


def test_pack_tails_rows_interleaves_short_and_long_documents_without_starvation():
    # Alternating long (body=25) and short (body=2) documents on row length 4.
    docs = []
    for i in range(1, 30):
        docs.append(f"{2 * i - 1}:25")
        docs.append(f"{2 * i}:2")
    stream = Documents(["file"], lambda _path: iter(docs))
    rows = pack_tails_rows(stream, _UniqueDocTokenizer(), batch=1, length=4, buffer_size=8, encode_batch=4)

    seen_long, seen_short = set(), set()
    for _ in range(25):
        x, y = next(rows)
        for tok in x[0].tolist() + [y[0, -1].item()]:
            if tok == 0:
                continue
            doc_id = tok // 1000
            if doc_id % 2 == 1:
                seen_long.add(doc_id)
            else:
                seen_short.add(doc_id)
    assert len(seen_long) >= 2 and len(seen_short) >= 2
