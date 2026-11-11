"""Pairs of tokens at a distance: how likely a token is when another stood some places before it in the document.

Counting, over a corpus, the pairs (a token, the token d places after it) for every d of a range gives each earlier
token a distribution over later ones. The prediction at a position is the mean of those distributions over the tokens
that stand in the range before it: what a document has been about makes its words likely, beyond the reach of the
contexts that the model's n-grams or a corpus index match. It only counts, and a prediction is a few table lookups.

    python distant_pairs.py build runs/pairs --take fineweb-edu:20e6 common-pile:20e6 --ranges 3:8 9:32 33:128
    python distant_pairs.py predict runs/pairs runs/main/points/00024.000h   # POINT/beside-pairs-SELECTION.pt

`build` keeps one table for each range, pairs-LOW-HIGH.npy (the probabilities, float32), and pairs.json (what was
taken); `predict` predicts a point's recording (mixing.py record) with each, for `mixing.py score --beside`.
"""
import argparse
import json
import os

import numpy as np
import torch

from corpus_index import collect, processors
from tokenizer import Tokenizer


def count(tokens, bos, vocab, ranges, block=1 << 24):
    """For each (low, high) of `ranges`, counts[a, b] (uint32): how often b stands d places after a in the same
    document, low <= d <= high. `tokens` is a corpus in order, each document after a BOS."""
    counts = [torch.zeros(vocab * vocab, dtype=torch.int32) for _ in ranges]
    reach = max(high for _, high in ranges)
    for at in range(0, len(tokens), block):
        # the block with the tokens that reach into it
        piece = torch.from_numpy(tokens[max(0, at - reach):at + block].astype(np.int64))
        document = torch.cumsum(piece == bos, 0)
        first = at - max(0, at - reach)   # where the block's own tokens start in the piece
        for index, (low, high) in enumerate(ranges):
            for distance in range(low, high + 1):
                start = max(first, distance)
                same = document[start:] == document[start - distance:len(piece) - distance]
                pairs = (piece[start - distance:len(piece) - distance] * vocab + piece[start:])[same]
                counts[index].index_add_(0, pairs, torch.ones(len(pairs), dtype=torch.int32))
    return [table.view(vocab, vocab).numpy().view(np.uint32) for table in counts]


def probabilities(counts, smoothing=100.0, rows=1024):
    """Each earlier token's distribution over later ones (rows that sum to one, float32): its counts, with
    `smoothing` counts spread as all the counts are spread over the later tokens."""
    overall = counts.sum(0, dtype=np.float64) + 1.0
    overall /= overall.sum()
    table = np.empty(counts.shape, dtype=np.float32)
    for at in range(0, len(counts), rows):   # a few rows at a time, for the memory
        some = counts[at:at + rows].astype(np.float64)
        table[at:at + rows] = (some + smoothing * overall) / (some.sum(1, keepdims=True) + smoothing)
    return table


class DistantPairs:
    """A part that predicts from pairs at the distances low..high: the mean, over the tokens that stand so far before
    the target in its document, of their distributions (`table`, (V, V)). Its feature: log(1 + how many there are).
    With none, every token is equally likely."""

    features = 1

    def __init__(self, table, low, high, bos, name=None):
        self.table, self.low, self.high, self.bos = torch.as_tensor(table), low, high, bos
        self.vocab = self.table.shape[0]
        self.name = name or f"pairs-{low}-{high}"

    def _earlier(self, x):
        """For each distance: the token that far before each position's target, and whether it is in the document."""
        B, T = x.shape
        places = torch.arange(T).expand(B, T)
        start = torch.where(x == self.bos, places, torch.zeros_like(places)).cummax(1).values
        for distance in range(self.low, min(self.high, T) + 1):
            back = distance - 1   # the target follows position t, so the token `distance` before it is at t - back
            yield back, x[:, :T - back], places[:, back:] - back >= start[:, back:]

    def target_log_probs(self, x, y):
        total, found = torch.zeros(x.shape, dtype=torch.float64), torch.zeros(x.shape)
        for back, earlier, inside in self._earlier(x):
            total[:, back:] += self.table[earlier, y[:, back:]] * inside
            found[:, back:] += inside
        p = torch.where(found > 0, total / found.clamp(min=1), torch.full_like(total, 1 / self.vocab))
        return p.log().float(), torch.log1p(found)[..., None]

    def log_probs(self, x):
        total, found = torch.zeros(*x.shape, self.vocab, dtype=torch.float64), torch.zeros(x.shape)
        for back, earlier, inside in self._earlier(x):
            total[:, back:] += self.table[earlier] * inside[..., None]
            found[:, back:] += inside
        p = torch.where(found[..., None] > 0, total / found.clamp(min=1)[..., None],
                        torch.full_like(total, 1 / self.vocab))
        return p.log().float(), torch.log1p(found)[..., None]


def load(directory, bos):
    """The parts kept by `build` in a directory, one for each range, named after the directory and the range."""
    record = json.load(open(os.path.join(directory, "pairs.json")))
    label = os.path.basename(os.path.normpath(directory))
    return [DistantPairs(np.load(os.path.join(directory, f"pairs-{low}-{high}.npy")), low, high, bos,
                         f"{label}-{low}-{high}") for low, high in record["ranges"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["build", "predict"])
    parser.add_argument("directory")
    parser.add_argument("point", nargs="?", help="for predict: the point whose recording to predict")
    parser.add_argument("--take", nargs="+", metavar="SOURCE:TOKENS", help="how many tokens to count of each source")
    parser.add_argument("--ranges", nargs="+", default=["3:8", "9:32", "33:128"], metavar="LOW:HIGH",
                        help="the distances that each table counts")
    parser.add_argument("--data", default="data")
    parser.add_argument("--selection", default=None)
    args = parser.parse_args()
    tokenizer = Tokenizer.load(os.path.join(args.data, "tokenizer"))
    if args.action == "build":
        tokenizer.threads = processors()
        takes = {name: int(float(tokens)) for name, tokens in (take.split(":") for take in args.take)}
        ranges = [tuple(int(end) for end in text.split(":")) for text in args.ranges]
        text, taken = collect(args.data, takes, tokenizer)
        os.makedirs(args.directory, exist_ok=True)
        for (low, high), counts in zip(ranges, count(text[::-1], tokenizer.bos, tokenizer.vocab, ranges)):
            np.save(os.path.join(args.directory, f"pairs-{low}-{high}.npy"), probabilities(counts))
        record = dict(tokens=len(text), sources=taken, ranges=ranges)
        with open(os.path.join(args.directory, "pairs.json"), "w") as file:
            file.write(json.dumps(record, indent=2) + "\n")
        print(json.dumps(record), flush=True)
        return
    from mixing import part_predictions, recording_of
    recording, selection, named = recording_of(args.point, args.data, args.selection)
    predictions = part_predictions(recording, load(args.directory, tokenizer.bos), tokenizer.encode, tokenizer.bos,
                                   selection)
    label = os.path.basename(os.path.normpath(args.directory))
    path = os.path.join(args.point, f"beside-{label}-{named}.pt")
    torch.save(predictions, path)
    print(f"predicted {path}: {', '.join(predictions['names'])}", flush=True)


if __name__ == "__main__":
    main()
