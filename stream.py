"""Training batches from the allowed data, read as endless streams of documents.

Each source hands out its documents in file order, again from the start when it runs out, and counts how many it has
handed out, so that a restarted run skips them. The documents that overlap the evaluation are not among them: those
that hold a question of OLMES's or text of Paloma's, as language-model-evaluation's overlap test tells them from the
artifact that the line's evaluation names (evaluation.OVERLAP). Nothing that learns from a source or looks it up
reads them. All of the Common Pile's filtered sets (sources.COMMON_PILE_TEXT, including common-pile's educational
code) hand out a long document in pieces of at most PIECE characters, each a document of its own: a book, paper, or
code file that holds one line of the evaluation's then loses that piece and not the whole of it. Their files hold one
language, site, or stretch of years after another, so their documents are taken from all of a source's files in turn.
FineWeb-Edu's rows are packed best-fit and start at a document, as in cpu-language-model-autoresearch's prepare.py;
the other sources are packed as one continuous stream of tokens.

    python stream.py count SOURCE [--documents N]   # how many of a source's first documents overlap the evaluation
"""
import argparse
from collections import deque
import gzip
import itertools
import json
from pathlib import Path

import pyarrow.parquet as pq
import torch
from language_model_evaluation import overlap

import evaluation
from sources import COMMON_PILE_TEXT, HELD_OUT, MORE_COMMON_PILE


def read_parquet(path):
    # not pre-buffered: a pre-buffering reader keeps every byte it has read until the file is closed, so a stream
    # that takes a day to read a file would hold the whole of it by the end
    for batch in pq.ParquetFile(path, pre_buffer=False).iter_batches(batch_size=1024, columns=["text"]):
        yield from batch.column(0).to_pylist()


# The Common Pile's sets: each source's files, gzipped JSON lines.
JSON_LINES = {"common-pile": "stack-edu-*.json.gz", "wikipedia": "wikimedia-*.json.gz", "pes2o": "peS2o-*.json.gz",
              "stackexchange": "stackexchange-dolma-*.json.gz", "project-gutenberg": "project_gutenberg-dolma-*.json.gz",
              "news": "news-dolma-*.json.gz", "cccc": "dolma-cccc-filtered-*.json.gz"}
JSON_LINES.update({name: "*.json.gz" for name in MORE_COMMON_PILE})  # a directory of their own holds their files
PIECE = 16_000


def read_json_lines(path):
    with gzip.open(path, "rt", encoding="utf-8") as lines:
        for line in lines:
            yield json.loads(line)["text"]


def read_articles(path):
    """Wikipedia's articles in a file of Wikimedia's pages: not its talk, user and project pages, which the file
    holds too."""
    with gzip.open(path, "rt", encoding="utf-8") as lines:
        for line in lines:
            record = json.loads(line)
            if record["metadata"]["wiki"] == "wikipedia.com" and str(record["metadata"]["namespace"]) == "0":
                yield record["text"]


def pieces(text, limit=PIECE):
    """A document in pieces of at most `limit` characters that end where a line ends; a line longer than that is cut
    after a space. End to end the pieces are the document."""
    piece = ""
    for line in text.splitlines(keepends=True):
        while len(line) > limit:
            cut = line.rfind(" ", 0, limit) + 1 or limit
            if piece:
                yield piece
                piece = ""
            yield line[:cut]
            line = line[cut:]
        if piece and len(piece) + len(line) > limit:
            yield piece
            piece = ""
        piece += line
    if piece:
        yield piece


def read_stories(path, block=1 << 24, separator="<|endoftext|>"):
    """TinyStories' stories, which the file separates with <|endoftext|>, stripped of surrounding whitespace."""
    rest = ""
    with open(path, encoding="utf-8") as file:
        while chunk := file.read(block):
            parts = (rest + chunk).split(separator)
            rest = parts.pop()
            yield from (part.strip() for part in parts if part.strip())
    if rest.strip():
        yield rest.strip()


def in_turn(streams):
    """One of each stream after another, round and round, until all have run out."""
    streams = [iter(stream) for stream in streams]
    while streams:
        for stream in list(streams):
            try:
                yield next(stream)
            except StopIteration:
                streams.remove(stream)


class Documents:
    """The documents of some files, endlessly in file order, or with `interleave` from all the files in turn,
    without those that `leave_out` tells (a function of a document's text, or with `many`, of a list of documents'
    texts at once), and then keeping only those for which `keep` returns true; `consumed` counts those handed out."""

    def __init__(self, paths, read, skip=0, leave_out=None, many=False, interleave=False, keep=None):
        if not paths:
            raise FileNotFoundError("a source has no files")
        self.paths, self.read, self.leave_out, self.many = list(paths), read, leave_out, many
        self.interleave, self.keep = interleave, keep
        self.documents = self._all()
        for _ in range(skip):
            next(self.documents)
        self.consumed = skip

    def once(self):
        """The documents of every file, once."""
        texts = in_turn(self.read(path) for path in self.paths) if self.interleave else \
            (text for path in self.paths for text in self.read(path))
        if self.leave_out is None:
            allowed = texts
        elif not self.many:
            allowed = (text for text in texts if not self.leave_out(text))
        else:
            def _allowed_many():
                while chunk := list(itertools.islice(texts, 4096)):
                    yield from (text for text, left_out in zip(chunk, self.leave_out(chunk)) if not left_out)
            allowed = _allowed_many()
        if self.keep is None:
            yield from allowed
        else:
            yield from (text for text in allowed if self.keep(text))

    def _all(self):
        while True:
            yielded = False
            for text in self.once():
                yielded = True
                yield text
            if not yielded:
                raise RuntimeError("a source yielded no documents")
            if self.keep is not None and hasattr(self.keep, "reset_epoch"):
                self.keep.reset_epoch()

    def __next__(self):
        self.consumed += 1
        return next(self.documents)

    def take(self, count):
        return [next(self) for _ in range(count)]

    def close(self):
        if self.documents is not None:
            self.documents.close()
            self.documents = None


def source_paths(data, name):
    """The sorted files that `source(data, name)` reads, without opening them."""
    directory = Path(data) / name
    if name in JSON_LINES:
        return sorted(directory.glob(JSON_LINES[name]))
    if name == "tinystories":
        return sorted(directory.glob("TinyStoriesV2-GPT4-train.txt"))
    return [path for path in sorted(directory.glob("*.parquet")) if path.name != HELD_OUT.get(name)]


def source(data, name, skip=0, whole=False, workers=0, keep=None):
    """A training source's documents: fineweb-edu (without its held-out shard), tinystories, the Common Pile's sets
    (JSON_LINES, including common-pile's educational code; of wikipedia the articles alone; all of them in pieces,
    from all their files in turn), or any of the sources kept as parquet files with a text column (finemath-4plus,
    finemath-3plus, infiwebmath-4plus, cosmopedia-v2). Those that overlap the evaluation are left out, as the data
    directory's artifact tells them (evaluation.OVERLAP), unless the source is asked for `whole`; with `workers`, so
    many processes tell them, for a reader that takes documents faster than one process tells them. Optional `keep`
    filters non-overlapping documents."""
    paths = source_paths(data, name)
    found = None if whole else overlap.load(Path(data) / evaluation.OVERLAP)
    leave_out = None if whole else found.among(workers) if workers else found.holds
    if name in JSON_LINES:
        read = records = read_articles if name == "wikipedia" else read_json_lines
        if name in COMMON_PILE_TEXT:
            read = lambda path: (piece for text in records(path) for piece in pieces(text))
    elif name == "tinystories":
        read = read_stories
    else:
        read = read_parquet
    return Documents(paths, read, skip, leave_out, many=bool(workers) and not whole,
                     interleave=name in COMMON_PILE_TEXT, keep=keep)


def held_out(data):
    return Documents([Path(data) / "fineweb-edu" / HELD_OUT["fineweb-edu"]], read_parquet)


def best_fit_rows(documents, tokenizer, batch, length, buffer_size=1000, encode_batch=128):
    """Batches of rows of length + 1 tokens, each starting at a document's BOS: the largest buffered document that
    fits goes in next, and when none fits, the shortest is cropped to fill the row. A document too long for a row
    waits in the buffer until it is the shortest there, so the longest ones seen stay for good: the buffer keeps of
    each document its length and only the tokens that a row can take. Yields (inputs, targets)."""
    buffer = []  # (a document's length, its first length + 1 tokens)
    rows = torch.empty((batch, length + 1), dtype=torch.long)
    while True:
        for row in range(batch):
            position = 0
            while position < length + 1:
                while len(buffer) < buffer_size:
                    buffer.extend((len(tokens), tokens[:length + 1])
                                  for tokens in tokenizer.encode(documents.take(encode_batch), bos=True))
                remaining = length + 1 - position
                best, best_length = -1, 0
                for index, (size, _) in enumerate(buffer):
                    if best_length < size <= remaining:
                        best, best_length = index, size
                if best >= 0:
                    document = buffer.pop(best)[1]
                else:
                    shortest = min(range(len(buffer)), key=lambda index: buffer[index][0])
                    document = buffer.pop(shortest)[1][:remaining]
                rows[row, position:position + len(document)] = torch.tensor(document)
                position += len(document)
        yield rows[:, :-1].clone(), rows[:, 1:].clone()


def pack_tails_rows(documents, tokenizer, batch, length, buffer_size=1000, encode_batch=128):
    """Tail-preserving best-fit row packer: preserves 100% of tokens and transitions of every document (including
    long documents spanning multiple rows), places continuation segments only at position 0 so every mid-row segment
    begins with BOS (zero cross-document leakage under doc_mask), and keeps buffered memory strictly bounded.
    Yields (inputs, targets) of shape (batch, length)."""
    row_len = length + 1
    docs = []            # (seq, tokens) BOS-starting documents with len <= row_len
    long_docs = deque()  # (seq, tokens) BOS-starting documents with len > row_len
    tails = deque()      # continuation segments (len 2..row_len) from the active long or cropped document
    buffered = 0
    ingested = 0
    started = 0
    rows = torch.empty((batch, row_len), dtype=torch.long)

    def refill():
        nonlocal buffered, ingested
        while (not docs and not long_docs) or (
            len(docs) + len(long_docs) < buffer_size and buffered < buffer_size * row_len
        ):
            for tokens in tokenizer.encode(documents.take(encode_batch), bos=True):
                if len(tokens) > row_len:
                    long_docs.append((ingested, tokens))
                else:
                    docs.append((ingested, tokens))
                buffered += len(tokens)
                ingested += 1

    while True:
        for row in range(batch):
            position = 0
            if tails:
                seg = tails.popleft()
                rows[row, 0:len(seg)] = torch.tensor(seg, dtype=torch.long)
                position = len(seg)
            else:
                refill()
                if long_docs and (not docs or long_docs[0][0] <= started):
                    _, seg = long_docs.popleft()
                    buffered -= len(seg)
                    started += 1
                    rows[row, 0:row_len] = torch.tensor(seg[:row_len], dtype=torch.long)
                    position = row_len
                    for off in range(length, len(seg) - 1, length):
                        tails.append(seg[off:off + row_len])
            while position < row_len:
                refill()
                remaining = row_len - position
                best, best_length = -1, 0
                for index, (_, tokens) in enumerate(docs):
                    size = len(tokens)
                    if best_length < size <= remaining:
                        best, best_length = index, size
                if best >= 0:
                    _, seg = docs.pop(best)
                    buffered -= len(seg)
                    started += 1
                    rows[row, position:position + len(seg)] = torch.tensor(seg, dtype=torch.long)
                    position += len(seg)
                elif remaining == 1:
                    if docs:
                        shortest = min(range(len(docs)), key=lambda index: len(docs[index][1]))
                        bos_token = docs[shortest][1][0]
                    else:
                        bos_token = long_docs[0][1][0]
                    rows[row, position] = bos_token
                    position = row_len
                else:
                    if docs:
                        shortest = min(range(len(docs)), key=lambda index: len(docs[index][1]))
                        _, seg = docs.pop(shortest)
                    else:
                        _, seg = long_docs.popleft()
                    buffered -= len(seg)
                    started += 1
                    rows[row, position:row_len] = torch.tensor(seg[:remaining], dtype=torch.long)
                    position = row_len
                    for off in range(remaining - 1, len(seg) - 1, length):
                        tails.append(seg[off:off + row_len])
        yield rows[:, :-1].clone(), rows[:, 1:].clone()


def packed_rows(documents, tokenizer, batch, length):
    """Batches cut from one continuous stream of tokens (each document after a BOS); a batch's last target is the next
    batch's first input. Yields (inputs, targets)."""
    encoded, offset, previous = [], 0, None
    while True:
        packed = [] if previous is None else [previous]
        needed = batch * length + 1
        while len(packed) < needed:
            if offset == len(encoded):
                encoded, offset = tokenizer.encode([next(documents)], bos=True)[0], 0
            take = min(needed - len(packed), len(encoded) - offset)
            packed.extend(encoded[offset:offset + take])
            offset += take
        previous = packed[-1]
        tokens = torch.tensor(packed)
        yield tokens[:-1].view(batch, length), tokens[1:].view(batch, length)


def interleaved_rows(batches, packets=8):
    """The batches regrouped `packets` at a time (cpu-language-model-autoresearch 4c46465): each takes a block of rows
    from each of several of them in turn, so that a batch's rows go into as many batches as it has rows, up to
    `packets`. Every row comes out once, with its targets. Yields (inputs, targets)."""
    while True:
        taken = [next(batches) for _ in range(packets)]
        x, y = (torch.stack(part).transpose(0, 1).reshape(packets, *part[0].shape) for part in zip(*taken))
        yield from zip(x, y)


def mixture(*loaders):
    """Batches taken from the loaders in turn."""
    for loader in itertools.cycle(loaders):
        yield next(loader)


def count(data, name, documents):
    """Of a source's first documents, read one at a time: how many hold a question, how many a paragraph, how many
    a stretch of the text's letters, and how many are left out for any of these."""
    found = overlap.load(Path(data) / evaluation.OVERLAP)
    counts = dict(source=name, documents=0, with_a_question=0, with_a_paragraph=0, with_a_stretch=0, left_out=0)
    for text in itertools.islice(source(data, name, whole=True).once(), documents):
        letters = overlap.normalized(text)
        question, paragraph = found.holds_question(text, letters), found.holds_paragraph(text)
        stretch = found.holds_stretch(text, letters)
        counts["documents"] += 1
        counts["with_a_question"] += question
        counts["with_a_paragraph"] += paragraph
        counts["with_a_stretch"] += stretch
        counts["left_out"] += question or paragraph or stretch
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["count"])
    parser.add_argument("source")
    parser.add_argument("--documents", type=int, default=100_000, help="the source's first documents")
    parser.add_argument("--data", default="data")
    args = parser.parse_args()
    print(json.dumps(count(args.data, args.source, args.documents)))
