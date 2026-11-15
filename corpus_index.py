"""A corpus index: a corpus kept whole and indexed, in which the model looks up the tokens it has just read.

The dense model reads a few hundred million tokens a day on a small CPU. Sorting a corpus's suffixes takes no learning
and about a minute per hundred million tokens, so a corpus index can hold far more text than the model has read, six
bytes a token on disk. At every position it finds the earlier occurrences of the last tokens, as long a run of them as
occurs at all, and predicts from what followed them (native/corpus_index.c): an n-gram model of unbounded order, as
infini-gram's.

    python corpus_index.py runs/corpus-index --take fineweb-edu:50e6 finemath-4plus:25e6 common-pile:25e6
    python corpus_index.py runs/later --take fineweb-edu:50e6:200000   # after the source's first 200,000 documents
    python corpus_index.py runs/next --take fineweb-edu:50e6 --after runs/corpus-index   # the documents after its
    python corpus_index.py runs/first runs/second --take fineweb-edu:50e6   # the second after the first's documents
    python corpus_index.py runs/again --from-kept results/corpus-index-texts-1600m/corpus-index-pubmed-1600m

indexes the first tokens of each source, whole documents in file order, each after a BOS: text.bin (the corpus
reversed, uint16), suffixes.bin (its suffix array, int32) and corpus_index.json (what was taken). A corpus index that
predicts beside the model while it learns must not hold the documents the model is learning from, whose continuations
it would know by heart: take it from documents that the training stream has passed or will not reach.
"""
import argparse
import itertools
import json
import math
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from native import (corpus_index_distributions, corpus_index_exact_shares, corpus_index_shares, corpus_index_sort,
                    corpus_index_suggest)
from stream import source
from tokenizer import Tokenizer


class IndexPredictions:
    """The targets' predictions of whatever gives their shares: `shares(x, y, settings)`, with `vocab`, `lowest` and
    `discount`. Its features: log(1 + the longest order whose context occurs) and log(1 + that context's occurrences).
    With a `base` (the log-probabilities of another predictor) a prediction starts from that predictor's distribution
    instead of the uniform one, so that it is that predictor corrected by the corpus."""

    name = "corpus-index"
    features = 2

    def predictions(self, x, y, settings, base=None):
        """log p(y_t | the tokens up to t) under each of `settings`, (B, T, len(settings)), and the features,
        (B, T, 2). A setting is (lowest order, discount, whether to start from `base`), with `base` the targets'
        log-probabilities under another predictor, (B, T)."""
        counted, passed, features = self.shares(x, y, [(lowest, discount) for lowest, discount, _ in settings])
        return from_shares(counted, passed, self.vocab, [based for _, _, based in settings], base), features

    def target_log_probs(self, x, y, base=None):
        log_probs, features = self.predictions(x, y, [(self.lowest, self.discount, base is not None)], base)
        return log_probs[..., 0], features


class CorpusIndex(IndexPredictions):
    """A part that predicts from a corpus index. It reads the orders from `lowest` up, each with the same `discount`,
    and counts at most `samples` occurrences per order; or, `exact`, counts the targets' occurrences exactly and
    interpolates the orders with a prior, given where the discount is (native/corpus_index.c), which needs no samples
    and only predicts targets. A batch's rows are split among `threads` threads."""

    def __init__(self, text, suffixes, vocab, bos, lowest=1, orders=16, samples=256, discount=0.75, threads=1,
                 exact=False):
        if not 0 < samples < 1 << 16:
            raise ValueError("samples must fit a 16-bit count")
        if exact and not discount > 0:
            raise ValueError("counted exactly, the orders' prior must be above zero")
        self.text, self.suffixes, self.vocab, self.bos = text, suffixes, vocab, bos
        self.lowest, self.orders, self.samples, self.discount = lowest, orders, samples, discount
        self.threads, self.exact, self._last = threads, exact, None
        counts = np.zeros(vocab, dtype=np.int64)
        for at in range(0, len(text), 1 << 24):  # in blocks: bincount widens its input to 64 bits
            block = np.bincount(text[at:at + (1 << 24)], minlength=vocab)
            if len(block) > vocab:
                raise ValueError("the corpus index holds tokens outside the vocabulary")
            counts += block
        self.first = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)

    @classmethod
    def of(cls, tokens, vocab, bos, **settings):
        """The corpus index of a corpus given as its tokens."""
        text = np.ascontiguousarray(np.asarray(tokens, dtype=np.uint16)[::-1])
        return cls(text, suffix_array(text), vocab, bos, **settings)

    @classmethod
    def load(cls, directory, vocab, bos, **settings):
        """A corpus index kept by `build`, mapped from its files."""
        return cls(np.memmap(os.path.join(directory, "text.bin"), dtype=np.uint16, mode="r"),
                   np.memmap(os.path.join(directory, "suffixes.bin"), dtype=np.int32, mode="r"), vocab, bos, **settings)

    def _rows(self, compute, *tensors):
        """compute(*tensors), with the tensors' rows split among the threads (the native code holds no lock)."""
        if self.threads < 2 or len(tensors[0]) < 2:
            return compute(*tensors)
        chunks = zip(*(itertools.repeat(None) if tensor is None else tensor.chunk(self.threads) for tensor in tensors))
        with ThreadPoolExecutor(self.threads) as pool:
            results = list(pool.map(lambda chunk: compute(*chunk), chunks))
        return tuple(torch.cat(values) for values in zip(*results))

    def shares(self, x, y, settings):
        """What the corpus's counts give each target themselves and what they leave to the prediction's start, as
        logarithms (both (B, T, len(settings)), float64), and the features, (B, T, 2). A setting is (lowest order,
        discount). The shares depend on the corpus alone, so they can be looked up ahead of, or away from, any
        model. Counted exactly, a setting's second number is its prior."""
        lowest = [lowest for lowest, _ in settings]
        each = [[discount] * (self.orders + 1) for _, discount in settings]
        if self.exact:
            if not all(discount > 0 for _, discount in settings):
                raise ValueError("counted exactly, the orders' prior must be above zero")
            last = self.last()
            return self._rows(lambda x, y: corpus_index_exact_shares(
                self.text, self.suffixes, last, self.first, self.vocab, x, y, self.bos, self.orders, lowest, each),
                x, y)
        return self._rows(lambda x, y: corpus_index_shares(
            self.text, self.suffixes, self.first, self.vocab, x, y, self.bos, self.orders, self.samples, lowest,
            each), x, y)

    def suggest(self, x):
        """What the corpus suggests at each position of x (B, T), for a model to read (GPT's index suggestions): the
        token that most often followed the longest context it holds, among `samples` of that context's occurrences,
        (-1 if none), the context's length and the token's share; each (B, T)."""
        return self._rows(lambda x: corpus_index_suggest(self.text, self.suffixes, self.first, self.vocab, x, self.bos,
                                                         self.orders, self.samples), x)

    def last(self):
        """The rank of the suffix that starts at the reversed text's first position: the corpus's last token, which
        nothing followed (-1 for an empty corpus)."""
        if self._last is None:
            self._last = -1
            for at in range(0, len(self.suffixes), 1 << 24):
                found = np.flatnonzero(self.suffixes[at:at + (1 << 24)] == 0)
                if len(found):
                    self._last = at + int(found[0])
                    break
        return self._last

    def log_probs(self, x, base=None):
        """log p(w | the tokens up to t) for every w, (B, T, V), and the features; `base` is (B, T, V)."""
        if self.exact:
            raise ValueError("counted exactly, a corpus index predicts targets alone")
        return self._rows(lambda x, base: corpus_index_distributions(
            self.text, self.suffixes, self.first, self.vocab, x, self.bos, self.orders, self.samples, self.lowest,
            [self.discount] * (self.orders + 1), base), x, base)


def suggester(directory, vocab, bos, samples=32):
    """What a model that reads a corpus index's suggestions calls (GPT.suggest): CorpusIndex.suggest of the corpus
    index kept in `directory`, its rows split among the processors this process may run on."""
    if not os.path.exists(os.path.join(directory, "suffixes.bin")):
        raise FileNotFoundError(f"no corpus index in {directory}, whose suggestions the model reads")
    return CorpusIndex.load(directory, vocab, bos, threads=processors(), samples=samples).suggest


def from_shares(counted, passed, vocab, based, base=None):
    """The targets' log-probabilities, (B, T, settings), from their shares: log(counted + passed * p0), with p0 a
    target's probability under `base` (its log-probabilities, (B, T)) for the settings that are `based` on it, and
    under the uniform distribution over `vocab` tokens for the others."""
    uniform = torch.full(counted.shape[:-1], -math.log(vocab), dtype=torch.float64)
    start = torch.stack([uniform if base is None or not on_base else base.to(torch.float64) for on_base in based], -1)
    return torch.logaddexp(counted, passed + start).float()


def suffix_array(text):
    """The suffix array (int32) of a text of 16-bit tokens."""
    suffixes = np.empty(len(text), dtype=np.int32)
    corpus_index_sort(text, suffixes)
    return suffixes


def collect(data, takes, tokenizer, batch=1024, skips=None):
    """The first documents of each source in file order, after the first `skips[source]` of them, each after a BOS,
    for as long as they fit the source's count of tokens in `takes` ({source: tokens}). Returns the corpus reversed
    (uint16) and what was taken of each source."""
    return next(corpora(data, takes, tokenizer, batch, skips))


def corpora(data, takes, tokenizer, batch=1024, skips=None):
    """Corpora one after another in the sources' documents, as many as are asked for: the first is collect's, and
    each next one goes on from the document that did not fit the one before, as a corpus collected after it (`after`)
    would, but without reading again the documents before it."""
    passed, readers, waiting = dict(skips or {}), {}, {}
    while True:
        text = np.empty(int(sum(takes.values())), dtype=np.uint16)
        end, taken = len(text), {}
        for name, count in takes.items():
            skipped, used, read = passed.get(name, 0), 0, 0
            if name not in readers:
                readers[name] = tokens_of(data, name, tokenizer, batch, skipped)
            for tokens in itertools.chain([waiting.pop(name)] if name in waiting else [], readers[name]):
                if used + len(tokens) > count:
                    waiting[name] = tokens
                    break
                text[end - len(tokens):end] = tokens[::-1]
                end, used, read = end - len(tokens), used + len(tokens), read + 1
            passed[name] = skipped + read
            taken[name] = dict(documents=read, tokens=used, **({"skipped": skipped} if skipped else {}))
        yield np.ascontiguousarray(text[end:]), taken


def tokens_of(data, name, tokenizer, batch, skipped):
    """The tokens of a source's documents in file order, each after a BOS, after the first `skipped` of them, read
    and encoded `batch` documents at a time."""
    texts = itertools.islice(source(data, name, workers=processors()).once(), skipped, None)
    while chunk := list(itertools.islice(texts, batch)):
        yield from tokenizer.encode(chunk, bos=True)


def processors():
    """How many processors this process may run on: all of the machine's, or those it is kept to (taskset)."""
    return len(os.sched_getaffinity(0))


def after(directory, takes):
    """How many documents of each source of `takes` to skip so as to go on where the corpus index in `directory`
    ended: those it skipped and those it took."""
    with open(os.path.join(directory, "corpus_index.json")) as file:
        taken = json.load(file)["sources"]
    return {name: taken[name].get("skipped", 0) + taken[name]["documents"] for name in takes if name in taken}


def build(directories, data, takes, skips=None):
    """A corpus index in each directory, each of the documents after the one before (corpora), until the sources run
    out: the last may hold fewer tokens, and the directories after it are left unmade."""
    tokenizer = Tokenizer.load(os.path.join(data, "tokenizer"))
    tokenizer.threads = processors()
    texts = corpora(data, takes, tokenizer, skips=skips)
    for index, directory in enumerate(directories):
        start = time.time()
        text, taken = next(texts)
        if not len(text):
            print(f"the sources ran out: {len(directories) - index} of the corpus indexes left unmade", flush=True)
            return
        read = time.time()
        suffixes = suffix_array(text)
        os.makedirs(directory, exist_ok=True)
        text.tofile(os.path.join(directory, "text.bin"))
        suffixes.tofile(os.path.join(directory, "suffixes.bin"))
        record = dict(tokens=len(text), sources=taken, read_seconds=round(read - start, 1),
                      index_seconds=round(time.time() - read, 1))
        with open(os.path.join(directory, "corpus_index.json"), "w") as file:
            file.write(json.dumps(record, indent=2) + "\n")
        print(json.dumps(record), flush=True)
        del text, suffixes  # before the next corpus is read, so that one corpus's arrays are held at a time


def restore(directory, kept):
    """A corpus index made again from one that was kept as its text alone (jobs.py --keep: text.bin.zst and
    corpus_index.json in the directory `kept`): the text decompressed, its suffix array sorted again, and what it
    took as the kept one says, without reading its sources."""
    start = time.time()
    os.makedirs(directory, exist_ok=True)
    subprocess.run(["zstd", "-q", "-d", "-f", os.path.join(kept, "text.bin.zst"), "-o",
                    os.path.join(directory, "text.bin")], check=True)
    text = np.fromfile(os.path.join(directory, "text.bin"), dtype=np.uint16)
    read = time.time()
    suffix_array(text).tofile(os.path.join(directory, "suffixes.bin"))
    with open(os.path.join(kept, "corpus_index.json")) as file:
        record = json.load(file)
    if record.get("tokens") != len(text):
        raise ValueError(f"{kept} keeps {len(text)} tokens, but its record says {record.get('tokens')}")
    record.update(restored_from=os.path.basename(os.path.normpath(kept)), read_seconds=round(read - start, 1),
                  index_seconds=round(time.time() - read, 1))
    with open(os.path.join(directory, "corpus_index.json"), "w") as file:
        file.write(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directories", nargs="+", metavar="DIRECTORY",
                        help="where to keep the corpus index; with several, one in each, each of the documents "
                             "after the one before, the sources read once for them all")
    parser.add_argument("--from-kept", default=None, metavar="KEPT",
                        help="make the corpus index again from the text that a job kept (jobs.py --keep: a directory "
                             "holding text.bin.zst and corpus_index.json), instead of reading sources")
    parser.add_argument("--take", nargs="+", metavar="SOURCE:TOKENS[:DOCUMENTS]",
                        help="how many tokens to index of each source, as fineweb-edu:50e6, and how many of its "
                             "first documents to skip before them, as fineweb-edu:50e6:200000")
    parser.add_argument("--after", default=None, metavar="DIRECTORY",
                        help="go on where this corpus index ended: skip, of each source, the documents that it "
                             "skipped and took (several corpus indexes of one source, one after another)")
    parser.add_argument("--data", default="data")
    args = parser.parse_args()
    if args.from_kept:
        if args.take or args.after or len(args.directories) != 1:
            parser.error("--from-kept makes one corpus index, and takes no --take or --after")
        restore(args.directories[0], args.from_kept)
        return
    if not args.take:
        parser.error("--take (or --from-kept) is needed")
    entries = [take.split(":") for take in args.take]
    takes = {entry[0]: int(float(entry[1])) for entry in entries}
    skips = after(args.after, takes) if args.after else {}
    skips.update({entry[0]: int(float(entry[2])) for entry in entries if len(entry) > 2})
    build(args.directories, args.data, takes, skips)


if __name__ == "__main__":
    main()
