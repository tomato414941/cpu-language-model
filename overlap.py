"""The documents that overlap the evaluation, which nothing that learns or is looked up reads.

A configuration is judged by OLMES's questions and Paloma's text (olmes.py, paloma.py), so the documents that hold
them stay out of every training source: out of what a model learns from, what a corpus index holds and what a
tokenizer is made from (stream.source). As language-model-research's frame finds them (its decontaminate.py), a
document overlaps the evaluation when it holds

- a question of OLMES's suites, found by its middle characters: the WIDTH characters in the middle of the question's
  letters and digits (without case, marks and space), when the document's own letters and digits hold them; or
- a paragraph of Paloma's text: a line of the document is one of Paloma's lines of 13 tokens or more
  (paloma.paragraphs).

Every question of the requests that the selection was made from counts, and Paloma's validation and test text whole:
not only the questions and the part of the text that this line reads. `make` keeps what tells the documents as an
artifact small enough to go with the code to every machine, the questions' keys and the paragraphs' digests; OVERLAP
names the one in use, which is kept in the data directory.

    python overlap.py make OUT REQUESTS PALOMA_VAL PALOMA_TEST   # OUT/overlap-HASH, named by what it holds
    python overlap.py count SOURCE [--documents N]               # how many of a source's first documents overlap
"""
import argparse
import atexit
import gzip
import itertools
import json
import multiprocessing
import re
import tempfile
import unicodedata
from pathlib import Path

import numpy as np

import paloma

# `make` of the selection's requests (olmes.REQUESTS) and of Paloma's validation and test text (paloma-val-2b60e4850e11cb21
# and paloma-test-dcd7bc459cd70f37): 86,102 questions' keys and 1,272,004 paragraphs' digests
OVERLAP = "overlap-09cd9a1715c5ba33"
# The rule by which language-model's v6 corpus leaves out the documents that hold evaluation questions.
PREAMBLE = re.compile(r"^The following are questions \(with answers\) about [^\n]*\n\n")
WRAPPER = re.compile(r"^(?:Question:|質問：)\s*|\s*(?:Answer:|回答：)$")
WIDTH, MINIMUM = 64, 24
# Where OLMES's document of a question holds the question alone: most tasks' query, or the field that it is made from.
QUESTION_FIELDS = ("query", "question", "text", "sentence")


# ASCII's bytes that are no small letter or digit: of a text of ASCII alone in small letters, what is not kept
DROPPED = bytes(byte for byte in range(128) if not chr(byte).isdigit() and not chr(byte).islower())


def normalized(text):
    """A text's letters and digits, without case: Unicode's compatible forms folded, and no marks, space or
    underscores. A text of ASCII alone, as most are, is done by its bytes, which is many times as fast."""
    if text.isascii():
        return text.lower().encode().translate(None, DROPPED).decode()
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", text).casefold())


def question_key(question):
    """The middle characters by which a question is found, or None if it is too short to tell from other text."""
    text = normalized(WRAPPER.sub("", PREAMBLE.sub("", question)))
    if len(text) < MINIMUM:
        return None
    width = min(len(text), WIDTH)
    middle = (len(text) - width) // 2
    return text[middle:middle + width]


def olmes_questions(requests):
    """The text of each question in an olmes-measure requests artifact, as OLMES's document for it gives it."""
    import olmes_measure

    if olmes_measure.check(requests)["kind"] != "requests":
        raise ValueError(f"{requests} is no requests artifact")
    questions = set()
    for path in sorted(Path(requests, "requests").glob("*.jsonl.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as lines:
            for line in lines:
                document = json.loads(line)["doc"]
                field = next((field for field in QUESTION_FIELDS if isinstance(document.get(field), str)), None)
                if field is None:
                    raise ValueError(f"a document of {path.name} holds none of {', '.join(QUESTION_FIELDS)}")
                questions.add(document[field])
    return questions


def keys_of(questions):
    """The questions' keys, in order: what `Overlap` finds questions by."""
    return sorted({question_key(question) for question in questions} - {None})


def digests_of(paragraphs):
    """The paragraphs' digests, in order and end to end (16 bytes each): what `Overlap` finds paragraphs by."""
    return b"".join(sorted({paloma.digest(paragraph) for paragraph in paragraphs}))


class Overlap:
    """What tells a document that overlaps the evaluation, from the questions' keys (keys_of) and the paragraphs'
    digests (digests_of)."""

    def __init__(self, keys, digests):
        import ahocorasick

        self.automaton, self.pools = None, {}  # the processes of `among`, by how many they are
        for key in keys:
            self.automaton = self.automaton or ahocorasick.Automaton()
            self.automaton.add_word(key, key)
        if self.automaton is not None:
            self.automaton.make_automaton()
        # the digests' two halves: a line is looked up by its first half, and is a paragraph if the second is the same
        halves = np.frombuffer(digests, dtype=">u8").astype(np.uint64).reshape(-1, 2)
        self.first, self.second = halves[:, 0].copy(), halves[:, 1].copy()
        if (self.first[1:] <= self.first[:-1]).any():
            raise ValueError("the paragraphs' digests are not in order, or two begin alike")

    def holds_question(self, text):
        return self.automaton is not None and next(self.automaton.iter(normalized(text)), None) is not None

    def holds_paragraph(self, text):
        lines = (line.strip() for line in text.split("\n"))
        found = [paloma.digest(line) for line in lines if len(line) >= paloma.PARAGRAPH_TOKENS]
        if not found or not len(self.first):
            return False
        halves = np.frombuffer(b"".join(found), dtype=">u8").astype(np.uint64).reshape(-1, 2)
        at = np.minimum(np.searchsorted(self.first, halves[:, 0]), len(self.first) - 1)
        return bool(((self.first[at] == halves[:, 0]) & (self.second[at] == halves[:, 1])).any())

    def holds(self, text):
        """Whether a document overlaps the evaluation."""
        return self.holds_question(text) or self.holds_paragraph(text)

    def among(self, workers):
        """A function that tells of each of some documents whether it overlaps the evaluation, the documents divided
        among so many processes: for reading billions of tokens, as a corpus index does. The processes are forked
        the first time, with what this holds, and stay until the program ends."""
        global FORKED
        if workers not in self.pools:
            FORKED = self
            self.pools[workers] = multiprocessing.get_context("fork").Pool(workers)
            atexit.register(self.pools[workers].terminate)  # while the program can still end them in order
        pool = self.pools[workers]
        return lambda texts: pool.map(_holds, texts, chunksize=max(1, len(texts) // (4 * workers)))


FORKED = None  # what the processes of `among` tell by, which they take with them when they are forked


def _holds(text):
    return FORKED.holds(text)


def make(out, requests, texts):
    """The artifact of what tells the documents that overlap the evaluation: the keys of the questions of an
    olmes-measure requests artifact (questions.txt, a line each) and the digests of the paragraphs of artifacts of
    Paloma's text (paragraphs.bin, 16 bytes each), both in order."""
    import olmes_measure

    for artifact in texts:
        if olmes_measure.check(artifact)["revision"] != paloma.REVISION:
            raise ValueError(f"{artifact} was not prepared from Paloma {paloma.REVISION}")
    keys = keys_of(olmes_questions(requests))
    digests = digests_of(paragraph for artifact in texts for paths in paloma.files(artifact).values()
                         for text in paloma.documents(paths) for paragraph in paloma.paragraphs(text))
    return write(out, keys, digests, questions=Path(requests).name,
                 text=sorted(Path(artifact).name for artifact in texts))


def write(out, keys, digests, **made_from):
    """The artifact of these keys and digests, in the directory `out`."""
    import olmes_measure

    Overlap(keys, digests)  # what `load` will read
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(dir=out))
    (work / "questions.txt").write_text("".join(key + "\n" for key in keys), encoding="utf-8")
    (work / "paragraphs.bin").write_bytes(digests)
    return olmes_measure.seal(work, "overlap", width=WIDTH, minimum=MINIMUM, paragraph_tokens=paloma.PARAGRAPH_TOKENS,
                              **made_from)


LOADED = {}  # each artifact read once in a process


def load(artifact):
    """What an artifact of `make` tells."""
    import olmes_measure

    artifact = Path(artifact)
    if artifact not in LOADED:
        olmes_measure.check(artifact)
        LOADED[artifact] = Overlap((artifact / "questions.txt").read_text(encoding="utf-8").split(),
                                   (artifact / "paragraphs.bin").read_bytes())
    return LOADED[artifact]


def count(data, name, documents):
    """Of a source's first documents, read one at a time: how many hold a question, how many a paragraph, and how
    many are left out for either."""
    from stream import source  # stream reads this module

    overlap = load(Path(data) / OVERLAP)
    counts = dict(source=name, documents=0, with_a_question=0, with_a_paragraph=0, left_out=0)
    for text in itertools.islice(source(data, name, whole=True).once(), documents):
        question, paragraph = overlap.holds_question(text), overlap.holds_paragraph(text)
        counts["documents"] += 1
        counts["with_a_question"] += question
        counts["with_a_paragraph"] += paragraph
        counts["left_out"] += question or paragraph
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["make", "count"])
    parser.add_argument("arguments", nargs="+", help="make: OUT REQUESTS PALOMA_ARTIFACT...; count: SOURCE")
    parser.add_argument("--documents", type=int, default=100_000, help="for count: the source's first documents")
    parser.add_argument("--data", default="data")
    args = parser.parse_args()
    if args.action == "make":
        out, requests, *texts = args.arguments
        print(make(out, requests, texts))
    else:
        name, = args.arguments
        print(json.dumps(count(args.data, name, args.documents)))


if __name__ == "__main__":
    main()
