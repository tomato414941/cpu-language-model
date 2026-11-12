"""Paloma's text (AI2, arXiv 2312.10523): what a model reads, six of the eleven categories that judge a configuration.

Paloma holds the validation and test text of 16 sources in 546 domains, published for evaluation. As
language-model-research's frame does, this line reads all of its text in natural language that Paloma's own main
comparison reads, in six kinds, CATEGORIES: the web's, encyclopedias', papers', what people post, books' and the news.
As that comparison does, it leaves out the three fringe sources (4chan, Gab and the manosphere) and code, which
OLMES's code suite scores.

A domain's score is the bits per byte of its documents, each read by itself after a BOS token and, when it is longer
than the context, in disjoint pieces, as Paloma reads them. A member of a category is a source, which scores the mean
of its domains, or one domain of a source that mixes kinds, and a category scores the mean of its members.

The validation text of the six kinds is about 58 million of this line's tokens, nine times the OLMES selection: more
than a CPU reads at every measurement. `sample` takes a fixed part that leaves out no member and no domain. A member
gives MEMBER_BYTES, spread evenly over its domains, and a domain no less than DOMAIN_BYTES. A domain gives its
documents in their order, each from its beginning for the domain's bytes spread evenly over its documents and no less
than DOCUMENT_BYTES (about what a model reads at once, so that long documents are read far from their beginnings
too), until the domain's bytes are full. The part is chosen by the text's order alone, before anything is measured.
SAMPLE is that part of the validation text (about 4.7 million of this line's tokens), which the line's measurements
read; it is kept in the data directory beside the OLMES selection. RESERVE is the same part of the test text, kept
aside as OLMES's reserve is (olmes.py): read at milestones alone. Paloma's test text has no books of Dolma's, so
that member is not in it.

Nothing that learns or is looked up reads a document that holds a paragraph of Paloma's text: `paragraphs` gives the
paragraphs that count, as Paloma's guideline finds them (appendix C.1.1), and `holds_paragraph` finds a document.

    python paloma.py prepare OUT [SPLIT]   # download the split's files (val unless test is named) at REVISION into
                                           # the artifact OUT/paloma-SPLIT-HASH, named by the SHA-256 of what it holds
    python paloma.py sample ARTIFACT OUT   # the fixed part of an artifact, as OUT/paloma-SPLIT-sample-HASH

Paloma is gated: for `prepare`, HF_TOKEN must hold a token of a Hugging Face account that has accepted AI2's license.
"""
import collections
import gzip
import hashlib
import io
import json
import math
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

REPOSITORY = "allenai/paloma"
REVISION = "65cd6fc59dba021b21db414fa5e8d7765ffbe5e6"
# Each category's members: a source, or SOURCE/DOMAIN for one domain of Dolma or RedPajama, which mix kinds.
CATEGORIES = {
    "web": ("c4_en", "mc4", "falcon-refinedweb", "c4_100_domains", "dolma-v1_5/common-crawl", "redpajama/c4",
            "redpajama/commoncrawl"),
    "encyclopedia": ("wikitext_103", "m2d2_wikipedia_unsplit", "dolma-v1_5/wiki", "redpajama/wikipedia"),
    "papers": ("m2d2_s2orc_unsplit", "dolma-v1_5/pes2o", "redpajama/arxiv"),
    "posts": ("dolma_100_subreddits", "dolma-v1_5/reddit_uniform", "twitterAAE_HELM_fixed",
              "redpajama/stackexchange"),
    "books": ("dolma-v1_5/books", "redpajama/books"),
    "news": ("ptb",),
}
READ = tuple(CATEGORIES)
SAMPLE = "paloma-val-sample-0ee493497ff12446"  # `sample` of paloma-val-2b60e4850e11cb21, `prepare`'s validation text
RESERVE = "paloma-test-sample-67d8307ccfdc815a"  # `sample` of paloma-test-dcd7bc459cd70f37, `prepare`'s test text
# The fixed part that this line reads (sample): bytes of a member, the least of a domain, the least of a document.
MEMBER_BYTES, DOMAIN_BYTES, DOCUMENT_BYTES = 400_000, 24_000, 8_000
# A paragraph counts from this many tokens on, the length that Paloma takes from GPT-3's and Gopher's checks: shorter
# ones are in other text by chance. Paloma counts Unicode's segments; these are words and single marks.
PARAGRAPH_TOKENS = 13
TOKEN = re.compile(r"\w+|[^\w\s]")
ALIAS = "paloma:"  # what a recording calls a domain's text: paloma:SOURCE/DOMAIN


def domain(source, path):
    """The domain that a file of a source holds: NAME of `val_NAME.jsonl.gz`, or the source itself when it is one
    domain, whose files are `val.jsonl.gz` or the numbered parts `val-00000000.jsonl.gz`."""
    return Path(path).name.removesuffix(".jsonl.gz").partition("_")[2] or source


def listed(source, split):
    """The split's files of a source at REVISION, in the order of their names."""
    from huggingface_hub import HfApi

    tree = HfApi().list_repo_tree(REPOSITORY, repo_type="dataset", revision=REVISION, path_in_repo=f"{source}/{split}",
                                  token=os.environ["HF_TOKEN"])
    return sorted(item.path for item in tree if item.path.endswith(".jsonl.gz"))


def download(path, directory):
    """One file of Paloma at REVISION, fetched into the directory."""
    from huggingface_hub import hf_hub_download

    return hf_hub_download(REPOSITORY, path, repo_type="dataset", revision=REVISION, local_dir=directory,
                           token=os.environ["HF_TOKEN"])


def members():
    """Every category's members as (source, domain), the domain empty for a whole source."""
    return [(source, name) for names in CATEGORIES.values()
            for source, _, name in (member.partition("/") for member in names)]


def prepare(out, split="val", fetch=download, list_files=listed):
    """The artifact of the split's text: the files of the categories' members as Paloma gives them, under
    texts/SOURCE."""
    import olmes_measure

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(dir=out))
    wanted = collections.defaultdict(set)
    for source, name in members():
        wanted[source].add(name)
    with tempfile.TemporaryDirectory() as staging:
        for source, names in sorted(wanted.items()):
            (work / "texts" / source).mkdir(parents=True)
            kept = [path for path in list_files(source, split) if "" in names or domain(source, path) in names]
            missing = names - {""} - {domain(source, path) for path in kept}
            if missing or not kept:
                raise ValueError(f"{source} gives no {split} file of {sorted(missing) or 'its own'}")
            for path in kept:
                shutil.copyfile(fetch(path, staging), work / "texts" / source / Path(path).name)
    return olmes_measure.seal(work, f"paloma-{split}", repository=REPOSITORY, revision=REVISION,
                              categories={category: list(names) for category, names in CATEGORIES.items()})


def files(artifact):
    """An artifact's files by what they hold: {(source, domain): its files in the order of their names}."""
    found = collections.defaultdict(list)
    for path in sorted((Path(artifact) / "texts").glob("*/*.jsonl.gz")):
        found[path.parent.name, domain(path.parent.name, path)].append(path)
    return dict(sorted(found.items()))


def documents(paths):
    """The texts of the documents of a domain's files, in their order."""
    for path in paths:
        with gzip.open(path, "rt", encoding="utf-8") as lines:
            for line in lines:
                yield json.loads(line)["text"]


def beginning(text, limit):
    """The beginning of a text within `limit` bytes of UTF-8. A text that is cut ends after the last space within
    them, so that no word is cut."""
    data = text.encode("utf-8")
    if len(data) <= limit:
        return text
    cut = data[:limit].decode("utf-8", errors="ignore")
    return cut[:max(cut.rfind(" "), cut.rfind("\n")) + 1] or cut


def sample(artifact, out, member_bytes=MEMBER_BYTES, domain_bytes=DOMAIN_BYTES, document_bytes=DOCUMENT_BYTES):
    """The fixed part of an artifact that `prepare` made, as an artifact of its own with one file for each domain: of
    each domain the beginnings of its first documents, as the module's description gives them. Documents without
    text are passed over, and so is a domain without any."""
    import olmes_measure

    artifact, out = Path(artifact), Path(out)
    manifest = olmes_measure.check(artifact)
    held = files(artifact)
    owner, domains = {}, collections.Counter()  # each domain's member, and how many domains a member holds
    for member in members():
        for source, name in held:
            if source == member[0] and member[1] in ("", name):
                owner[source, name] = member
                domains[member] += 1
    if set(owner) != set(held) or set(domains) != set(members()):
        raise ValueError(f"{artifact} does not hold the text of the categories' members, each domain once")
    out.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(dir=out))
    for (source, name), paths in held.items():
        texts = [text for text in documents(paths) if text.strip()]
        if not texts:
            continue
        budget = max(member_bytes // domains[owner[source, name]], domain_bytes)
        share = max(budget // len(texts), document_bytes)
        kept, taken = [], 0
        for text in texts:
            if taken >= budget:
                break
            kept.append(beginning(text, min(share, budget - taken)))
            taken += len(kept[-1].encode("utf-8"))
        (work / "texts" / source).mkdir(parents=True, exist_ok=True)
        data = io.BytesIO()
        with gzip.GzipFile(fileobj=data, mode="wb", mtime=0) as file:  # no time in it: the same text, the same file
            for text in kept:
                file.write((json.dumps({"text": text}, ensure_ascii=False) + "\n").encode("utf-8"))
        (work / "texts" / source / paths[0].name).write_bytes(data.getvalue())
    return olmes_measure.seal(work, f"{manifest['kind']}-sample", of=artifact.name, member_bytes=member_bytes,
                              domain_bytes=domain_bytes, document_bytes=document_bytes,
                              categories={category: list(names) for category, names in CATEGORIES.items()})


def pieces(tokens, context):
    """The rows in which a model of `context` tokens reads a document's tokens, its BOS token first: the whole of
    it, or disjoint pieces, each after the last token of the piece before. A row is its tokens and how many of its
    last ones are scored, all but the first, as olmes-measure gives a question's row."""
    rows = [tokens[start:start + context + 1] for start in range(0, len(tokens) - 1, context)]
    return [(row, len(row) - 1) for row in rows]


def rows(artifact, encode, bos, context):
    """What a model of `context` tokens reads of an artifact, a domain at a time: (the domain's alias, its documents'
    rows as `pieces` gives them). `encode` gives texts' tokens without special tokens."""
    for (source, name), paths in files(artifact).items():
        texts, found = list(documents(paths)), []
        for at in range(0, len(texts), 2048):  # a few thousand at a time, as olmes-measure encodes its rows
            for tokens in encode(texts[at:at + 2048]):
                found += pieces([bos, *tokens], context)
        yield f"{ALIAS}{source}/{name}", found


def bits_per_byte(nats, size):
    """The bits per byte of text of `size` bytes whose tokens' log-likelihoods add up to `nats`."""
    return -nats / (math.log(2) * size)


def categories(domains, partial=False):
    """Each category's bits per byte (READ) from each domain's ({SOURCE/DOMAIN: BPB}): a member is its one domain or
    the mean of its source's, and a category the mean of its members. Every member is scored, unless the text is
    `partial`, as the reserve's is: its categories are of the members that it holds."""

    def member(name):
        source, _, one = name.partition("/")
        found = [bits for key, bits in domains.items()
                 if key.partition("/")[0] == source and one in ("", key.partition("/")[2])]
        if not found and not partial:
            raise ValueError(f"no domain of {name} is scored")
        return sum(found) / len(found) if found else None

    scores = {}
    for category, names in CATEGORIES.items():
        found = [bits for bits in map(member, names) if bits is not None]
        if not found:
            raise ValueError(f"no member of {category} is scored")
        scores[category] = sum(found) / len(found)
    return scores


def paragraphs(text):
    """The paragraphs by which a document of Paloma's is found in other text: its lines of PARAGRAPH_TOKENS tokens or
    more, without the space around them. A line of marks alone, which formatting repeats, does not count."""
    for line in text.split("\n"):
        line = line.strip()
        if len(line) >= PARAGRAPH_TOKENS and re.search(r"\w", line) and len(TOKEN.findall(line)) >= PARAGRAPH_TOKENS:
            yield line


def digest(paragraph):
    return hashlib.blake2b(paragraph.encode("utf-8"), digest_size=16).digest()


def paragraph_digests(artifacts):
    """The digest of every paragraph that counts in the documents of artifacts that `prepare` made."""
    return {digest(paragraph) for artifact in artifacts for paths in files(artifact).values()
            for text in documents(paths) for paragraph in paragraphs(text)}


def holds_paragraph(text, digests):
    """Whether a line of the text is one of the paragraphs with these digests."""
    lines = (line.strip() for line in text.split("\n"))
    return any(len(line) >= PARAGRAPH_TOKENS and digest(line) in digests for line in lines)


if __name__ == "__main__":
    if sys.argv[1:2] == ["prepare"] and len(sys.argv) in (3, 4):
        print(prepare(*sys.argv[2:4]))
    elif sys.argv[1:2] == ["sample"] and len(sys.argv) == 4:
        print(sample(*sys.argv[2:4]))
    else:
        raise SystemExit("usage: paloma.py prepare OUT [SPLIT] | paloma.py sample ARTIFACT OUT")
