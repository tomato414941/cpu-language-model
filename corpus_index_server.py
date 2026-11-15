"""A server of corpus indexes: a process that keeps corpus indexes open and looks up in them for other processes, on
this machine or another.

Looking up in a corpus index is little work and its two arrays are all the memory it needs, so it need not live in
the process, or on the machine, that runs the model: a machine chosen for its memory or its disk can hold corpus
indexes far larger than the one that learns. A client sends a batch's rows and targets and gets back the targets'
shares (CorpusIndex.shares), which depend on the corpus alone; it works out its predictions from them itself, so the
rows can be sent ahead of the model.

    python corpus_index_server.py web=runs/corpus-index-fineweb-edu-200m code=runs/corpus-index-common-pile-200m

A corpus too large for one corpus index is kept in slices, and the server keeps groups of them: with --root, each
directory there is a group, whose slices (directories that corpus_index.py made) it reads as one, as mixing.as_one
reads their saved predictions, under the group's name. A group may hold the slices of one source or of several of
one kind. It grows while the server runs: a slice is taken in once its corpus_index.json, the last of its files, is
written, so the server answers from the slices made so far while the next ones are made:

    python corpus_index_server.py --root runs/served &
    python corpus_index.py runs/served/web/0001 runs/served/web/0002 runs/served/web/0003 --take fineweb-edu:1.6e9

A client keeps to the slices that the server's first answer to it read, so that all its predictions are of one corpus
however the group grows meanwhile.

Where a command takes corpus indexes (score.py, mixing.py), NAME@HOST:PORT stands for the one that the server at
HOST:PORT keeps under NAME, or for its group NAME, in place of a directory.

A message, either way, is a 4-byte length (big-endian), that many bytes of JSON, and then as many bytes of arrays as
the JSON's "bytes" says, little-endian. A request names a corpus index or a group (and, for a group, may name the
slices to read) and gives the rows' shape, the settings (each a lowest order and a discount), the orders and the
samples, followed by the rows and their targets as 32-bit integers. The answer (for a group, naming the slices it
read) is followed by the two shares as 64-bit numbers and the features as 32-bit ones, or says what was wrong with the
request in "error". The server listens on this machine alone unless --host says otherwise, and asks for no password:
reach it from another machine through a private network or an SSH tunnel.
"""
import argparse
import copy
import json
import math
import os
import re
import socket
import socketserver
import struct
import threading

import numpy as np
import torch

from corpus_index import CorpusIndex, IndexPredictions, processors
from tokenizer import Tokenizer

HEADER_LIMIT, ARRAYS_LIMIT = 1 << 20, 1 << 28   # the most bytes of a message's JSON and of its arrays


def exactly(connection, count):
    """The next `count` bytes of a connection; EOFError if it closes first."""
    chunks = []
    while count:
        chunk = connection.recv(min(count, 1 << 20))
        if not chunk:
            raise EOFError("the connection closed")
        chunks.append(chunk)
        count -= len(chunk)
    return b"".join(chunks)


def send(connection, header, *arrays):
    payload = b"".join(array.tobytes() for array in arrays)
    head = json.dumps(dict(header, bytes=len(payload))).encode()
    connection.sendall(struct.pack(">I", len(head)) + head + payload)


def receive(connection):
    """A message's JSON and the bytes of its arrays."""
    length = struct.unpack(">I", exactly(connection, 4))[0]
    if length > HEADER_LIMIT:
        raise ValueError("a message's JSON is too long")
    header = json.loads(exactly(connection, length))
    if not 0 <= header["bytes"] <= ARRAYS_LIMIT:
        raise ValueError("a message's arrays are too long")
    return header, exactly(connection, header["bytes"])


def merged_shares(parts):
    """Several corpus indexes' shares of the same targets, read as one corpus index's (mixing.as_one, on the shares
    that a prediction from any start is made of): at each position the corpus indexes whose context was found longest
    give the shares, each in proportion to that context's occurrences in it, and where none found its context, all
    equally. `parts` gives each one's (counted, passed, features) in turn, so that one is held at a time. The features
    are those of one corpus index of all their text: the longest order found and its context's occurrences in all."""
    count = 0
    for counted, passed, features in parts:
        order = torch.expm1(features[..., 0].double()).round()
        weight = torch.expm1(features[..., 1].double())
        weighed = [share + weight.log()[..., None] for share in (counted, passed)]   # -inf where it occurs nowhere
        if not count:
            longest, occurrences, found, every = order, weight, weighed, [counted, passed]
        else:
            longer, same = (order > longest)[..., None], (order == longest)[..., None]
            found = [torch.where(longer, new, torch.where(same, torch.logaddexp(old, new), old))
                     for old, new in zip(found, weighed)]
            occurrences = torch.where(order > longest, weight,
                                      torch.where(order == longest, occurrences + weight, occurrences))
            longest = torch.maximum(longest, order)
            every = [torch.logaddexp(old, new) for old, new in zip(every, (counted, passed))]
        count += 1
    seen = (occurrences > 0)[..., None]
    counted, passed = (torch.where(seen, share - occurrences.log()[..., None], whole - math.log(count))
                       for share, whole in zip(found, every))
    return counted, passed, torch.log1p(torch.stack([longest, occurrences], -1)).float()


NAME = re.compile(r"[\w.-]+")


class Groups:
    """The groups of corpus indexes in the directory `root`: each a directory of slices that corpus_index.py made,
    read as one. A slice is opened the first time it is asked for and kept open; one whose corpus_index.json is not
    written yet is still being made, and is not taken."""

    def __init__(self, root, vocab, bos, threads=1):
        self.root, self.vocab, self.bos, self.threads = root, vocab, bos, threads
        self.opened, self.lock = {}, threading.Lock()

    def path(self, *names):
        if not all(isinstance(name, str) and NAME.fullmatch(name) and name.strip(".") for name in names):
            raise ValueError(f"not a group or a slice: {names}")
        return os.path.join(self.root, *names)

    def all(self):
        """The groups' names."""
        return sorted(name for name in os.listdir(self.root)
                      if NAME.fullmatch(name) and name.strip(".") and os.path.isdir(os.path.join(self.root, name)))

    def made(self, group):
        """The names of the slices of `group` made so far, in order."""
        directory = self.path(group)
        return sorted(name for name in os.listdir(directory)
                      if os.path.isfile(os.path.join(directory, name, "corpus_index.json")))

    def slices(self, group, names=None):
        """The slices `names` of `group` (by default all those made so far) and their names."""
        if not os.path.isdir(self.path(group)):
            raise KeyError(group)
        names = self.made(group) if names is None else names
        if not isinstance(names, list) or not names:
            raise ValueError(f"no slice of {group} is made yet" if names == [] else "slices are a list of names")
        with self.lock:
            for name in names:
                path = self.path(group, name)
                if path not in self.opened:
                    if not os.path.isfile(os.path.join(path, "corpus_index.json")):
                        raise ValueError(f"{group} has no slice {name}")
                    self.opened[path] = CorpusIndex.load(path, self.vocab, self.bos, threads=self.threads)
            return [self.opened[self.path(group, name)] for name in names], names


def answer(server, header, payload):
    """The answer to a request: its JSON and its arrays."""
    name = header["index"]
    if name in server.corpus_indexes:
        parts, slices = [server.corpus_indexes[name]], None
    elif server.groups is not None:
        parts, slices = server.groups.slices(name, header.get("slices"))
    else:
        raise KeyError(name)
    orders, samples = int(header["orders"]), int(header["samples"])
    if not 0 < orders <= 64 or not 0 < samples < 1 << 16:
        raise ValueError("orders must be 1 to 64 and samples fit a 16-bit count")
    parts = [copy.copy(part) for part in parts]   # this request's orders and samples, on the same corpora
    for part in parts:
        part.orders, part.samples = orders, samples
    B, T = header["shape"]
    tokens = np.frombuffer(payload, dtype="<i4")
    if B < 1 or T < 1 or len(tokens) != 2 * B * T:
        raise ValueError("the rows and their targets do not fit the shape")
    x, y = (torch.from_numpy(tokens[part * B * T:(part + 1) * B * T].astype(np.int64)).view(B, T) for part in (0, 1))
    settings = [(int(lowest), float(discount)) for lowest, discount in header["settings"]]
    counted, passed, features = (parts[0].shares(x, y, settings) if len(parts) == 1 else
                                 merged_shares(part.shares(x, y, settings) for part in parts))
    return (dict(settings=len(settings), **({} if slices is None else dict(slices=slices))),
            counted.numpy().astype("<f8"), passed.numpy().astype("<f8"), features.numpy().astype("<f4"))


class Connection(socketserver.BaseRequestHandler):
    """One client's connection: its requests are answered in turn until it closes."""

    def handle(self):
        while True:
            try:
                header, payload = receive(self.request)
            except (EOFError, OSError, ValueError, KeyError):   # closed, or not a message: the connection ends
                return
            try:
                reply = answer(self.server, header, payload)
            except Exception as error:   # the client is told what was wrong, and the server goes on
                reply = (dict(error=f"{type(error).__name__}: {error}"),)
            send(self.request, *reply)


class CorpusIndexServer(socketserver.ThreadingTCPServer):
    """Looks up in `corpus_indexes` ({name: CorpusIndex}) and in the groups of `groups` (Groups, if any) for whoever
    connects to `address`, each connection in a thread."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, address, corpus_indexes, groups=None):
        super().__init__(address, Connection)
        self.corpus_indexes, self.groups = corpus_indexes, groups


class RemoteCorpusIndex(IndexPredictions):
    """A corpus index kept by a server: the targets' predictions as CorpusIndex's, with the corpus in another process.
    `address` is the server's (host, port) and `index` the name by which the server knows the corpus index, or its
    group of slices. For a group, `slices` names those that the server's first answer read; the later requests ask
    for them again."""

    def __init__(self, address, index, vocab, lowest=1, orders=16, samples=256, discount=0.75):
        self.address, self.index, self.vocab = tuple(address), index, vocab
        self.lowest, self.orders, self.samples, self.discount = lowest, orders, samples, discount
        self.connection, self.lock, self.slices = None, threading.Lock(), None

    def shares(self, x, y, settings):
        B, T = x.shape
        rows = [tensor.detach().to(torch.int32).contiguous().numpy().astype("<i4") for tensor in (x, y)]
        with self.lock:   # one request at a time on the connection
            request = dict(index=self.index, shape=[B, T], settings=[list(setting) for setting in settings],
                           orders=self.orders, samples=self.samples,
                           **({} if self.slices is None else dict(slices=self.slices)))
            if self.connection is None:
                self.connection = socket.create_connection(self.address)
            try:
                send(self.connection, request, *rows)
                header, payload = receive(self.connection)
            except BaseException:
                self.connection.close()
                self.connection = None
                raise
            if self.slices is None and "slices" in header:
                self.slices = header["slices"]
        if "error" in header:
            raise RuntimeError(f"the server could not look up in {self.index}: {header['error']}")
        count = B * T * len(settings)
        counted, passed = (torch.from_numpy(np.frombuffer(payload, "<f8", count, part * count * 8).copy())
                           .view(B, T, len(settings)) for part in (0, 1))
        features = torch.from_numpy(np.frombuffer(payload, "<f4", B * T * 2, 2 * count * 8).copy()).view(B, T, 2)
        return counted, passed, features


SERVED = re.compile(r"([^@/]+)@([^@/:]+):(\d+)")   # NAME@HOST:PORT


def name_of(entry):
    """What to call the corpus index that `entry` stands for: a directory's last part, or the NAME of NAME@HOST:PORT."""
    served = SERVED.fullmatch(entry)
    return served.group(1) if served else os.path.basename(os.path.normpath(entry))


def open_corpus_index(entry, vocab, bos, threads=None, **settings):
    """The corpus index that `entry` stands for, named as name_of names it: the one kept in a directory
    (CorpusIndex.load, its rows split among `threads`: by default, the processors this process may run on), or for
    NAME@HOST:PORT the one that the server there keeps under NAME."""
    served = SERVED.fullmatch(entry)
    if served:
        corpus_index = RemoteCorpusIndex((served.group(2), int(served.group(3))), served.group(1), vocab, **settings)
    else:
        corpus_index = CorpusIndex.load(entry, vocab, bos, threads=threads or processors(), **settings)
    corpus_index.name = name_of(entry)
    return corpus_index


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("corpus_indexes", nargs="*", metavar="NAME=DIRECTORY",
                        help="corpus indexes to keep open (corpus_index.py)")
    parser.add_argument("--root", default=None, metavar="DIRECTORY",
                        help="a directory of groups: each directory in it holds slices that corpus_index.py made, "
                             "read as one under the group's name; slices made while the server runs are taken in")
    parser.add_argument("--data", default="data", help="the data directory whose tokenizer the corpus indexes have")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7411)
    parser.add_argument("--threads", type=int, default=processors(),
                        help="the threads a request's rows are split among")
    args = parser.parse_args()
    if not args.corpus_indexes and not args.root:
        parser.error("give corpus indexes to keep open, or --root")
    tokenizer = Tokenizer.load(os.path.join(args.data, "tokenizer"))
    corpus_indexes = {name: CorpusIndex.load(directory, tokenizer.vocab, tokenizer.bos, threads=args.threads)
                      for name, directory in (entry.split("=", 1) for entry in args.corpus_indexes)}
    groups = Groups(args.root, tokenizer.vocab, tokenizer.bos, threads=args.threads) if args.root else None
    with CorpusIndexServer((args.host, args.port), corpus_indexes, groups) as server:
        print(json.dumps(dict(listening=list(server.server_address),
                              tokens={name: len(index.text) for name, index in corpus_indexes.items()},
                              groups={group: len(groups.made(group)) for group in groups.all()} if groups else {})),
              flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
