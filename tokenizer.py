"""The tokenizer: a byte-level BPE of 8,192 tokens trained with rustbpe on FineWeb-Edu's training shards (the first
billion characters, each document cut at 10,000), and used through tiktoken. The same recipe as
cpu-language-model-autoresearch's prepare.py, so that both lines read text the same way; one trained here is made
without the documents that overlap the evaluation (stream.py), as everything that learns is.

    python tokenizer.py      # trains data/tokenizer/tokenizer.pkl unless it is there
    python tokenizer.py --vocab 32768 --out data-32k/tokenizer   # another size, kept elsewhere
    python tokenizer.py --source tinystories --vocab 4096 --out data-s4k/tokenizer   # made on another source

A run reads the tokenizer of its data directory (DATA/tokenizer), so a tokenizer of another size goes with a data
directory of its own, whose sources may be links to the first one's.
"""
import argparse
import os
import pickle
import time
from pathlib import Path

import pyarrow.parquet as pq
import rustbpe
import tiktoken
from language_model_evaluation import overlap

import evaluation
from sources import HELD_OUT
from stream import source

VOCAB = 8192
# GPT-4's split pattern, with \p{N}{1,2} instead of {1,3}
SPLIT_PATTERN = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,2}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
SPECIAL = [f"<|reserved_{i}|>" for i in range(4)]
BOS = "<|reserved_0|>"


def training_texts(directory, max_chars=1_000_000_000, doc_cap=10_000):
    """FineWeb-Edu's training documents in file order, each cut at `doc_cap` characters, up to `max_chars` in all;
    those that overlap the evaluation, as the artifact beside the directory tells them, are not among them."""
    count, leave_out = 0, overlap.load(Path(directory).parent / evaluation.OVERLAP).holds
    for path in sorted(Path(directory).glob("shard_*.parquet")):
        if path.name == HELD_OUT["fineweb-edu"]:
            continue
        shard = pq.ParquetFile(path)
        for group in range(shard.num_row_groups):
            for text in shard.read_row_group(group, columns=["text"]).column("text").to_pylist():
                if leave_out(text):
                    continue
                text = text[:doc_cap]
                count += len(text)
                yield text
                if count >= max_chars:
                    return


def source_texts(data, name, max_chars=1_000_000_000, doc_cap=10_000):
    """A training source's documents once, in the order that a run reads them (stream.source, which leaves out those
    that overlap the evaluation), each cut at `doc_cap` characters, up to `max_chars` in all."""
    count = 0
    for text in source(data, name).once():
        text = text[:doc_cap]
        count += len(text)
        yield text
        if count >= max_chars:
            return


def train(directory="data/fineweb-edu", out="data/tokenizer", vocab=VOCAB, texts=None):
    """A tokenizer of `vocab` tokens, kept in `out`, trained on `texts`, by default FineWeb-Edu's training documents
    in `directory` (training_texts)."""
    start = time.time()
    bpe = rustbpe.Tokenizer()
    bpe.train_from_iterator(training_texts(directory) if texts is None else texts, vocab - len(SPECIAL),
                            pattern=SPLIT_PATTERN)
    ranks = {bytes(token): rank for token, rank in bpe.get_mergeable_ranks()}
    encoding = tiktoken.Encoding(name="rustbpe", pat_str=bpe.get_pattern(), mergeable_ranks=ranks,
                                 special_tokens={name: len(ranks) + i for i, name in enumerate(SPECIAL)})
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "tokenizer.pkl.part"), "wb") as file:
        pickle.dump(encoding, file)
    os.replace(os.path.join(out, "tokenizer.pkl.part"), os.path.join(out, "tokenizer.pkl"))
    print(f"trained {encoding.n_vocab} tokens in {time.time() - start:.0f} s", flush=True)


class Tokenizer:
    threads = 2  # the threads a batch of texts is encoded with

    def __init__(self, encoding):
        self.encoding = encoding
        self.bos = encoding.encode_single_token(BOS)
        self.vocab = encoding.n_vocab
        # UTF-8 bytes of each token; the special tokens count none
        self.token_bytes = [0 if i >= self.vocab - len(SPECIAL) else len(encoding.decode_single_token_bytes(i))
                            for i in range(self.vocab)]

    @classmethod
    def load(cls, directory="data/tokenizer"):
        with open(os.path.join(directory, "tokenizer.pkl"), "rb") as file:
            return cls(pickle.load(file))

    def encode(self, texts, bos=False):
        """Token ids of each text in a list, after a BOS token if asked."""
        rows = self.encoding.encode_ordinary_batch(texts, num_threads=self.threads)
        return [[self.bos, *row] for row in rows] if bos else rows

    def decode(self, ids):
        return self.encoding.decode(ids)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data")
    parser.add_argument("--vocab", type=int, default=VOCAB, help="how many tokens, the four reserved ones among them")
    parser.add_argument("--out", default=None, help="where to keep it (default: DATA/tokenizer)")
    parser.add_argument("--source", default=None,
                        help="train on this training source's documents, such as tinystories, instead of FineWeb-Edu's")
    args = parser.parse_args()
    out = args.out or os.path.join(args.data, "tokenizer")
    if os.path.exists(os.path.join(out, "tokenizer.pkl")):
        print("the tokenizer is already trained")
    else:
        train(os.path.join(args.data, "fineweb-edu"), out, args.vocab,
              source_texts(args.data, args.source) if args.source else None)
