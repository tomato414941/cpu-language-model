"""Counts of what followed hidden states alike.

The model's final hidden state at a position holds what the model has made of the text so far, and positions whose
states are alike are often followed by the same tokens, even where their texts share no words, as a corpus index's
contexts must. Here a state is given a code of bits: the signs of its projections onto directions fitted to the
states (their principal components, scaled alike and turned at random, so that every bit splits the states about
evenly). The states whose codes start with the same bits make a cell: few bits make coarse cells, more bits finer
ones. Counting, over a corpus, the tokens that followed each cell's states gives every cell a distribution, and a
position's prediction goes from the coarsest cell of its state to the finest, each level correcting the one before
with absolute discounting, as a corpus index goes from short contexts to long ones. The corpus is read by the model
once; a prediction is the model's state and a few lookups.

    python state_counts.py build runs/states runs/main/points/00024.000h --take fineweb-edu:20e6 common-pile:20e6
    python state_counts.py predict runs/states runs/main/points/00024.000h   # POINT/beside-states-SELECTION.pt

`build` keeps the code (code.pt), the tables of each level (keys-BITS.npy, counts-BITS.npy, totals-BITS.npy,
types-BITS.npy), the tokens' shares of the corpus (unigram.npy) and what was taken (states.json); `predict` predicts
a point's recording (mixing.py record) after each level, for `mixing.py score --beside`. The point is the one whose
model read the corpus: another model's states have other codes.
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from corpus_index import collect, processors
from tokenizer import Tokenizer

LEVELS = (8, 12, 16, 20, 24)


def fit(states, bits, seed=0):
    """The code of states like `states` ((N, D)): their mean and a projection ((D, bits)), the `bits` directions in
    which the states vary most, scaled so that they vary alike along each, and turned at random among themselves."""
    mean = states.mean(0, dtype=torch.float64)
    spread = torch.zeros(states.shape[1], states.shape[1], dtype=torch.float64)
    for some in states.split(1 << 16):   # a part of the states at a time, for the memory
        centered = some.double() - mean
        spread += centered.T @ centered
    variances, directions = torch.linalg.eigh(spread / len(states))
    most = torch.argsort(variances, descending=True)[:bits]
    scaled = directions[:, most] / variances[most].clamp(min=1e-12).sqrt()
    turn, _ = torch.linalg.qr(torch.randn(bits, bits, dtype=torch.float64,
                                          generator=torch.Generator().manual_seed(seed)))
    return mean.float(), (scaled @ turn).float()


def codes(states, mean, projection):
    """Each state's code, (...) int64 from (..., D): bit k is set where the state lies on the positive side of the
    projection's direction k."""
    sides = (states.float() - mean) @ projection > 0
    return (sides.to(torch.int64) << torch.arange(sides.shape[-1])).sum(-1)


def count(coded, following, vocab, levels=LEVELS):
    """The tables of each level, {bits: table}, from the codes of a corpus's positions and the token that followed
    each. A level's cells are the codes' first `bits` bits, and its table holds `keys`, every (cell, token) met as
    cell * vocab + token in order, `counts`, how often each was met, `totals`, the positions of each cell, and
    `types`, how many different tokens followed each cell."""
    coded, following, tables = np.asarray(coded), np.asarray(following), {}
    for bits in sorted(levels):
        cells = coded & ((1 << bits) - 1)
        keys = cells.astype(np.uint64) * np.uint64(vocab)
        np.add(keys, following, out=keys, casting="unsafe")
        keys.sort()
        first = np.concatenate([[True], keys[1:] != keys[:-1]]) if len(keys) else np.zeros(0, dtype=bool)
        starts = np.flatnonzero(first)
        keys = keys[first]
        tables[bits] = dict(
            keys=keys, counts=np.diff(np.append(starts, len(first))).astype(np.uint32),
            totals=np.bincount(cells, minlength=1 << bits).astype(np.uint32),
            types=np.bincount((keys // np.uint64(vocab)).astype(np.int64), minlength=1 << bits).astype(np.uint32))
    return tables


def probabilities(tables, coded, tokens, vocab, start, discount=0.75):
    """Each token's probability after its state, as it stands after each level from the coarsest: (N, levels).
    `start` (N,) is the token's probability before any level. At a level whose cell of the state holds positions,
    the probability becomes the token's discounted share of them plus what the discounts free, given out as the
    probability so far gives it; an empty cell leaves it as it was."""
    coded, tokens = np.asarray(coded), np.asarray(tokens)
    p, after = np.asarray(start, dtype=np.float64), []
    for bits in sorted(tables):
        table = tables[bits]
        cells = coded & ((1 << bits) - 1)
        keys = cells.astype(np.uint64) * np.uint64(vocab) + tokens.astype(np.uint64)
        at = np.minimum(np.searchsorted(table["keys"], keys), max(len(table["keys"]) - 1, 0))
        met = table["keys"][at] == keys if len(table["keys"]) else np.zeros(len(keys), dtype=bool)
        counted = np.where(met, table["counts"][at] if len(table["keys"]) else 0, 0).astype(np.float64)
        totals, types = table["totals"][cells].astype(np.float64), table["types"][cells]
        level = (np.maximum(counted - discount, 0.0) + discount * types * p) / np.maximum(totals, 1.0)
        p = np.where(totals > 0, level, p)
        after.append(p)
    return np.stack(after, -1)


class StateCounts:
    """What followed a corpus's states, with the code that the states were given: `tables` as count makes them,
    `unigram` the tokens' shares of the corpus (every token's above zero), where every prediction starts."""

    def __init__(self, mean, projection, tables, unigram, discount=0.75, name="states"):
        self.mean, self.projection, self.tables = mean, projection, tables
        self.unigram, self.discount, self.name = np.asarray(unigram, dtype=np.float64), discount, name
        self.vocab = len(self.unigram)
        self.names = [f"{name} {bits}" for bits in sorted(tables)]

    def target_log_probs(self, states, targets):
        """The log-probability of each target after its state, after each level: (..., levels) from the states
        (..., D) and the targets (...). The features, (..., 2): log(1 + the positions of the state's finest cell
        that holds any), and how many levels' cells of the state hold positions."""
        coded = codes(states, self.mean, self.projection).reshape(-1).numpy()
        tokens = targets.reshape(-1).numpy()
        after = probabilities(self.tables, coded, tokens, self.vocab, self.unigram[tokens], self.discount)
        held = np.stack([self.tables[bits]["totals"][coded & ((1 << bits) - 1)] for bits in sorted(self.tables)], -1)
        filled = (held > 0).sum(-1)
        finest = np.where(filled > 0, np.take_along_axis(held, np.maximum(filled - 1, 0)[:, None], -1)[:, 0], 0)
        features = np.stack([np.log1p(finest.astype(np.float64)), filled.astype(np.float64)], -1)
        return (torch.from_numpy(np.log(after)).float().view(*targets.shape, -1),
                torch.from_numpy(features).float().view(*targets.shape, 2))

    def save(self, directory):
        os.makedirs(directory, exist_ok=True)
        torch.save(dict(mean=self.mean, projection=self.projection), os.path.join(directory, "code.pt"))
        np.save(os.path.join(directory, "unigram.npy"), self.unigram)
        for bits, table in self.tables.items():
            for kind, values in table.items():
                np.save(os.path.join(directory, f"{kind}-{bits}.npy"), values)

    @classmethod
    def load(cls, directory, discount=0.75):
        """The state counts kept in a directory, named after it."""
        record = json.load(open(os.path.join(directory, "states.json")))
        code = torch.load(os.path.join(directory, "code.pt"))
        tables = {bits: {kind: np.load(os.path.join(directory, f"{kind}-{bits}.npy"))
                         for kind in ("keys", "counts", "totals", "types")} for bits in record["levels"]}
        return cls(code["mean"], code["projection"], tables, np.load(os.path.join(directory, "unigram.npy")),
                   discount, os.path.basename(os.path.normpath(directory)))


@torch.no_grad()
def states_of(model, tokens, length, rows):
    """The model's states of a corpus (its tokens in order) read in rows of `length` tokens, `rows` rows at a time:
    yields the states (B, length, D) and the token that followed each (B, length). The tokens left after the last
    whole row are not read."""
    count = (len(tokens) - 1) // length
    for at in range(0, count, rows):
        read = np.stack([tokens[row * length:(row + 1) * length + 1] for row in range(at, min(count, at + rows))])
        read = torch.from_numpy(read.astype(np.int64))
        yield model.states(read[:, :-1]), read[:, 1:]


def build(model, tokens, vocab, bits=32, levels=LEVELS, length=1024, rows=16, fit_rows=256, seed=0, report=None):
    """The state counts of a corpus under a model: the corpus's first `fit_rows` rows' states fit the code, then
    every position's state is coded and the token that followed it counted. `report(positions, seconds)` is called
    now and then while the model reads."""
    first = torch.cat([states.reshape(-1, states.shape[-1])
                       for states, _ in states_of(model, tokens[:fit_rows * length + 1], length, rows)])
    mean, projection = fit(first, bits, seed)
    del first
    positions = (len(tokens) - 1) // length * length
    coded, following = np.empty(positions, dtype=np.int64), np.empty(positions, dtype=np.uint16)
    at, start = 0, time.time()
    for batch, (states, after) in enumerate(states_of(model, tokens, length, rows)):
        coded[at:at + after.numel()] = codes(states, mean, projection).reshape(-1).numpy()
        following[at:at + after.numel()] = after.reshape(-1).numpy()
        at += after.numel()
        if report and batch % 100 == 99:
            report(at, time.time() - start)
    unigram = (np.bincount(following, minlength=vocab) + 1.0) / (positions + vocab)
    return StateCounts(mean, projection, count(coded, following, vocab, levels), unigram)


def predictions(state_counts, model, recording, encode, bos, selection, **kwargs):
    """The state counts' predictions at a recording's positions after each level, and their features there: names,
    (N, levels) and (N, 2). The model reads the recording's windows again for its states."""
    from mixing import predict_again

    @torch.no_grad()
    def predict(inputs, targets, recorded):
        return torch.cat(state_counts.target_log_probs(model.states(inputs), targets), -1)

    values = predict_again(recording, predict, encode, bos, selection, **kwargs)
    levels = len(state_counts.names)
    return dict(names=list(state_counts.names), log_probs=values[:, :levels].clone(),
                features=values[:, levels:].clone())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["build", "predict"])
    parser.add_argument("directory")
    parser.add_argument("point", help="the point whose model reads the corpus, or whose recording to predict")
    parser.add_argument("--take", nargs="+", metavar="SOURCE:TOKENS", help="how many tokens to read of each source")
    parser.add_argument("--bits", type=int, default=32, help="the bits of a state's code")
    parser.add_argument("--levels", type=int, nargs="+", default=list(LEVELS),
                        help="the levels: how many of a code's first bits name a cell")
    parser.add_argument("--length", type=int, default=1024, help="the tokens of a row that the model reads")
    parser.add_argument("--rows", type=int, default=16, help="the rows that the model reads at a time")
    parser.add_argument("--discount", type=float, default=0.75)
    parser.add_argument("--data", default="data")
    parser.add_argument("--selection", default=None)
    args = parser.parse_args()
    from score import load_point
    saved, model, _, _, tokenizer = load_point(args.point, args.data, names=[])
    model.eval()
    if args.action == "build":
        if max(args.levels) > args.bits or args.bits > 62:
            parser.error("a level takes at most the code's bits, and a code at most 62")
        start = time.time()
        tokenizer.threads = processors()
        takes = {name: int(float(tokens)) for name, tokens in (take.split(":") for take in args.take)}
        text, taken = collect(args.data, takes, tokenizer)
        tokens = np.ascontiguousarray(text[::-1])
        del text
        read = time.time()
        report = lambda positions, seconds: print(f"{positions} positions, {positions / seconds:.0f} a second",
                                                  flush=True)
        state_counts = build(model, tokens, tokenizer.vocab, args.bits, args.levels, args.length, args.rows,
                             report=report)
        state_counts.save(args.directory)
        record = dict(tokens=len(tokens), sources=taken, hours=round(saved["hours"], 3), bits=args.bits,
                      levels=sorted(args.levels), length=args.length,
                      keys={bits: len(table["keys"]) for bits, table in state_counts.tables.items()},
                      read_seconds=round(read - start, 1), count_seconds=round(time.time() - read, 1))
        with open(os.path.join(args.directory, "states.json"), "w") as file:
            file.write(json.dumps(record, indent=2) + "\n")
        print(json.dumps(record), flush=True)
        return
    from mixing import recording_of
    recording, selection, named = recording_of(args.point, args.data, args.selection)
    state_counts = StateCounts.load(args.directory, args.discount)
    path = os.path.join(args.point, f"beside-{state_counts.name}-{named}.pt")
    torch.save(predictions(state_counts, model, recording, tokenizer.encode, tokenizer.bos, selection), path)
    print(f"predicted {path}: {', '.join(state_counts.names)}", flush=True)


if __name__ == "__main__":
    main()
