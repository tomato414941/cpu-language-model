"""A librarian: a process that keeps libraries open and reads them for other processes, on this machine or another.

A library's index is all the memory it needs and reading it is little work, so it need not live in the process, or on
the machine, that runs the model: a machine chosen for its memory or its disk can hold libraries far larger than the
one that learns. A reader sends a batch's rows and targets and gets back the targets' shares (Library.shares), which
depend on the corpus alone; where its reading starts it works out itself, so the rows can be sent ahead of the model.

    python librarian.py web=runs/library-fineweb-edu-200m code=runs/library-common-pile-200m --port 7411

A message, either way, is a 4-byte length (big-endian), that many bytes of JSON, and then as many bytes of arrays as
the JSON's "bytes" says, little-endian. A request names a library and gives the rows' shape, the settings (each a
lowest order and a discount), the orders and the samples, followed by the rows and their targets as 32-bit integers.
The answer is followed by the two shares as 64-bit numbers and the features as 32-bit ones, or says what was wrong
with the request in "error". The librarian listens on this machine alone unless --host says otherwise, and asks for
no password: reach it from another machine through a private network or an SSH tunnel.
"""
import argparse
import copy
import json
import os
import socket
import socketserver
import struct
import threading

import numpy as np
import torch

from library import Library, Reader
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


def answer(libraries, header, payload):
    """The answer to a request: its JSON and its arrays."""
    library = copy.copy(libraries[header["library"]])   # this request's orders and samples, on the same corpus
    library.orders, library.samples = int(header["orders"]), int(header["samples"])
    if not 0 < library.orders <= 64 or not 0 < library.samples < 1 << 16:
        raise ValueError("orders must be 1 to 64 and samples fit a 16-bit count")
    B, T = header["shape"]
    tokens = np.frombuffer(payload, dtype="<i4")
    if B < 1 or T < 1 or len(tokens) != 2 * B * T:
        raise ValueError("the rows and their targets do not fit the shape")
    x, y = (torch.from_numpy(tokens[part * B * T:(part + 1) * B * T].astype(np.int64)).view(B, T) for part in (0, 1))
    settings = [(int(lowest), float(discount)) for lowest, discount in header["settings"]]
    counted, passed, features = library.shares(x, y, settings)
    return (dict(settings=len(settings)), counted.numpy().astype("<f8"), passed.numpy().astype("<f8"),
            features.numpy().astype("<f4"))


class Desk(socketserver.BaseRequestHandler):
    """One reader's connection: its requests are answered in turn until it closes."""

    def handle(self):
        while True:
            try:
                header, payload = receive(self.request)
            except (EOFError, OSError, ValueError, KeyError):   # closed, or not a message: the connection ends
                return
            try:
                reply = answer(self.server.libraries, header, payload)
            except Exception as error:   # the reader is told what was wrong, and the librarian goes on
                reply = (dict(error=f"{type(error).__name__}: {error}"),)
            send(self.request, *reply)


class Librarian(socketserver.ThreadingTCPServer):
    """Reads `libraries` ({name: Library}) for whoever connects to `address`, each connection in a thread."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, address, libraries):
        super().__init__(address, Desk)
        self.libraries = libraries


class RemoteLibrary(Reader):
    """A library that a librarian reads: the targets' readings as Library's, with the corpus in another process.
    `address` is the librarian's (host, port) and `library` the name it knows the library by."""

    def __init__(self, address, library, vocab, lowest=1, orders=16, samples=256, discount=0.75):
        self.address, self.library, self.vocab = tuple(address), library, vocab
        self.lowest, self.orders, self.samples, self.discount = lowest, orders, samples, discount
        self.connection, self.lock = None, threading.Lock()

    def shares(self, x, y, settings):
        B, T = x.shape
        rows = [tensor.detach().to(torch.int32).contiguous().numpy().astype("<i4") for tensor in (x, y)]
        request = dict(library=self.library, shape=[B, T], settings=[list(setting) for setting in settings],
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
            raise RuntimeError(f"the librarian could not read {self.library}: {header['error']}")
        count = B * T * len(settings)
        counted, passed = (torch.from_numpy(np.frombuffer(payload, "<f8", count, part * count * 8).copy())
                           .view(B, T, len(settings)) for part in (0, 1))
        features = torch.from_numpy(np.frombuffer(payload, "<f4", B * T * 2, 2 * count * 8).copy()).view(B, T, 2)
        return counted, passed, features


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("libraries", nargs="+", metavar="NAME=DIRECTORY", help="the libraries to keep open (library.py)")
    parser.add_argument("--data", default="data")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7411)
    parser.add_argument("--threads", type=int, default=os.cpu_count() or 2,
                        help="the threads a request's rows are split among")
    args = parser.parse_args()
    tokenizer = Tokenizer.load(os.path.join(args.data, "tokenizer"))
    libraries = {name: Library.load(directory, tokenizer.vocab, tokenizer.bos, threads=args.threads)
                 for name, directory in (entry.split("=", 1) for entry in args.libraries)}
    with Librarian((args.host, args.port), libraries) as librarian:
        print(json.dumps(dict(listening=list(librarian.server_address),
                              tokens={name: len(library.text) for name, library in libraries.items()})), flush=True)
        librarian.serve_forever()


if __name__ == "__main__":
    main()
