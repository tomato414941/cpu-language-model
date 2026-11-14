"""Parts that only count (parts.py), counted over a corpus and kept, to predict a point's recording beside its model:
PAQ's match models, each with its confidence at every match length, and counted n-grams; the document cache, which
counts the document alone, comes with them. A run that learned without parts can have them so, without learning
again.

    python counted_parts.py build runs/counted --take fineweb-edu:56e6 common-pile:56e6 finemath-4plus:28e6
    python counted_parts.py predict runs/counted runs/main/points/00008.000h   # POINT/beside-counted-SELECTION.pt

`build` keeps counted.pt (the parts' counts) and counted.json (what was taken); `predict` predicts the point's
recording (mixing.py record) with them, for `mixing.py score --beside` and `mixing.py models --beside`.
"""
import argparse
import json
import os

import numpy as np
import torch

from corpus_index import collect, processors
from parts import PARTS
from tokenizer import Tokenizer

NAMES = ("match", "match1", "match4", "match8", "ngram", "cache")


def count(parts, tokens, length=2048, batch=64):
    """Let the parts that count count a corpus (its tokens in order, each document after a BOS), in rows of
    `length` tokens, `batch` rows at a time."""
    rows = (len(tokens) - 1) // length
    for at in range(0, rows, batch):
        n = min(batch, rows - at)
        piece = torch.from_numpy(np.asarray(tokens[at * length:(at + n) * length + 1], dtype=np.int64))
        x, y = piece[:-1].view(n, length), piece[1:].view(n, length)
        for part in parts:
            if hasattr(part, "update"):
                part.update(x, y)


def made(vocab, bos, states=None):
    """The parts of NAMES, with the counts of `states` ({name: state}) where it has them."""
    parts = [PARTS[name](vocab, bos) for name in NAMES]
    for part in parts:
        if part.name in (states or {}):
            part.load_state_dict(states[part.name])
    return parts


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["build", "predict"])
    parser.add_argument("directory")
    parser.add_argument("point", nargs="?", help="for predict: the point whose recording to predict")
    parser.add_argument("--take", nargs="+", metavar="SOURCE:TOKENS", help="how many tokens to count of each source")
    parser.add_argument("--length", type=int, default=2048, help="the rows' length in tokens while counting")
    parser.add_argument("--parts", nargs="+", default=list(NAMES), choices=NAMES,
                        help="for predict: the parts that predict (default: all)")
    parser.add_argument("--batch-tokens", type=int, default=1 << 14,
                        help="for predict: about so many tokens at a time (the document cache holds a row's every "
                             "pair of positions)")
    parser.add_argument("--data", default="data")
    parser.add_argument("--selection", default=None)
    args = parser.parse_args()
    tokenizer = Tokenizer.load(os.path.join(args.data, "tokenizer"))
    if args.action == "build":
        tokenizer.threads = processors()
        takes = {name: int(float(tokens)) for name, tokens in (take.split(":") for take in args.take)}
        text, taken = collect(args.data, takes, tokenizer)
        parts = made(tokenizer.vocab, tokenizer.bos)
        count(parts, text[::-1], args.length)
        os.makedirs(args.directory, exist_ok=True)
        torch.save({part.name: part.state_dict() for part in parts if hasattr(part, "state_dict")},
                   os.path.join(args.directory, "counted.pt"))
        record = dict(tokens=len(text), sources=taken, length=args.length)
        with open(os.path.join(args.directory, "counted.json"), "w") as file:
            file.write(json.dumps(record, indent=2) + "\n")
        print(json.dumps(record), flush=True)
        return
    from mixing import part_predictions, recording_of
    recording, selection, named = recording_of(args.point, args.data, args.selection)
    states = torch.load(os.path.join(args.directory, "counted.pt"))
    parts = [part for part in made(tokenizer.vocab, tokenizer.bos, states) if part.name in args.parts]
    predictions = part_predictions(recording, parts, tokenizer.encode, tokenizer.bos, selection,
                                   batch_tokens=args.batch_tokens)
    label = os.path.basename(os.path.normpath(args.directory))
    path = os.path.join(args.point, f"beside-{label}-{named}.pt")
    torch.save(predictions, path)
    print(f"predicted {path}: {', '.join(predictions['names'])}", flush=True)


if __name__ == "__main__":
    main()
