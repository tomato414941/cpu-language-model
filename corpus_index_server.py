"""A server of corpus indexes: a process that keeps corpus indexes open and looks up in them for other processes, on
this machine or another.

Looking up in a corpus index is little work and its two arrays are all the memory it needs, so it need not live in
the process, or on the machine, that runs the model: a machine chosen for its memory or its disk can hold corpus
indexes far larger than the one that learns. A client sends a batch's rows and targets and gets back the targets'
shares (CorpusIndex.shares), which depend on the corpus alone; it works out its predictions from them itself, so the
rows can be sent ahead of the model.

    python corpus_index_server.py web=runs/corpus-index-fineweb-edu-200m code=runs/corpus-index-common-pile-200m

Where a command takes corpus indexes (score.py, mixing.py), NAME@HOST:PORT stands for the one that the server at
HOST:PORT keeps under NAME, in place of a directory.

A message, either way, is a 4-byte length (big-endian), that many bytes of JSON, and then as many bytes of arrays as
the JSON's "bytes" says, little-endian. A request names a corpus index and gives the rows' shape, the settings (each a
lowest order and a discount), the orders and the samples, followed by the rows and their targets as 32-bit integers.
The answer is followed by the two shares as 64-bit numbers and the features as 32-bit ones, or says what was wrong
with the request in "error". The server listens on this machine alone unless --host says otherwise, and asks for no
password: reach it from another machine through a private network or an SSH tunnel.
"""
import argparse
import copy
import json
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


def answer(corpus_indexes, header, payload):
    """The answer to a request: its JSON and its arrays."""
    corpus_index = copy.copy(corpus_indexes[header["index"]])   # this request's orders and samples, on the same corpus
    corpus_index.orders, corpus_index.samples = int(header["orders"]), int(header["samples"])
    if not 0 < corpus_index.orders <= 64 or not 0 < corpus_index.samples < 1 << 16:
        raise ValueError("orders must be 1 to 64 and samples fit a 16-bit count")
    B, T = header["shape"]
    tokens = np.frombuffer(payload, dtype="<i4")
    if B < 1 or T < 1 or len(tokens) != 2 * B * T:
        raise ValueError("the rows and their targets do not fit the shape")
    x, y = (torch.from_numpy(tokens[part * B * T:(part + 1) * B * T].astype(np.int64)).view(B, T) for part in (0, 1))
    settings = [(int(lowest), float(discount)) for lowest, discount in header["settings"]]
    counted, passed, features = corpus_index.shares(x, y, settings)
    return (dict(settings=len(settings)), counted.numpy().astype("<f8"), passed.numpy().astype("<f8"),
            features.numpy().astype("<f4"))


class Connection(socketserver.BaseRequestHandler):
    """One client's connection: its requests are answered in turn until it closes."""

    def handle(self):
        while True:
            try:
                header, payload = receive(self.request)
            except (EOFError, OSError, ValueError, KeyError):   # closed, or not a message: the connection ends
                return
            try:
                reply = answer(self.server.corpus_indexes, header, payload)
            except Exception as error:   # the client is told what was wrong, and the server goes on
                reply = (dict(error=f"{type(error).__name__}: {error}"),)
            send(self.request, *reply)


class CorpusIndexServer(socketserver.ThreadingTCPServer):
    """Looks up in `corpus_indexes` ({name: CorpusIndex}) for whoever connects to `address`, each connection in a
    thread."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, address, corpus_indexes):
        super().__init__(address, Connection)
        self.corpus_indexes = corpus_indexes


class RemoteCorpusIndex(IndexPredictions):
    """A corpus index kept by a server: the targets' predictions as CorpusIndex's, with the corpus in another process.
    `address` is the server's (host, port) and `index` the name by which the server knows the corpus index."""

    def __init__(self, address, index, vocab, lowest=1, orders=16, samples=256, discount=0.75):
        self.address, self.index, self.vocab = tuple(address), index, vocab
        self.lowest, self.orders, self.samples, self.discount = lowest, orders, samples, discount
        self.connection, self.lock = None, threading.Lock()

    def shares(self, x, y, settings):
        B, T = x.shape
        rows = [tensor.detach().to(torch.int32).contiguous().numpy().astype("<i4") for tensor in (x, y)]
        request = dict(index=self.index, shape=[B, T], settings=[list(setting) for setting in settings],
                       orders=self.orders, samples=self.samples)
        with self.lock:   # one request at a time on the connection
            if self.connection is None:
                self.connection = socket.create_connection(self.address)
            try:
                send(self.connection, request, *rows)
                header, payload = receive(self.connection)
            except BaseException:
                self.connection.close()
                self.connection = None
                raise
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
    parser.add_argument("corpus_indexes", nargs="+", metavar="NAME=DIRECTORY",
                        help="the corpus indexes to keep open (corpus_index.py)")
    parser.add_argument("--data", default="data")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7411)
    parser.add_argument("--threads", type=int, default=processors(),
                        help="the threads a request's rows are split among")
    args = parser.parse_args()
    tokenizer = Tokenizer.load(os.path.join(args.data, "tokenizer"))
    corpus_indexes = {name: CorpusIndex.load(directory, tokenizer.vocab, tokenizer.bos, threads=args.threads)
                      for name, directory in (entry.split("=", 1) for entry in args.corpus_indexes)}
    with CorpusIndexServer((args.host, args.port), corpus_indexes) as server:
        print(json.dumps(dict(listening=list(server.server_address),
                              tokens={name: len(index.text) for name, index in corpus_indexes.items()})), flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
