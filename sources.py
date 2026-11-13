"""Download the allowed training data at pinned revisions, checking every file against its published size and SHA-256.

The allowed data is FineWeb-Edu (karpathy's shuffled shards), FineMath's finemath-3plus, finemath-4plus and
infiwebmath-4plus, Common Pile's stackv2_edu_filtered (educational code, every file under its original open license),
TinyStories V2's GPT-4 training stories and Cosmopedia v2 (SmolLM's corpus of textbooks and articles written by
Mixtral). FineWeb-Edu's last shard is held out: it only monitors training and is never trained on.

For the kinds of text that a configuration is judged to read (evaluation.py), six more of the Common Pile's filtered
sets, each document under its own open license or in the public domain: Wikipedia's articles (the files of
wikimedia_filtered that hold Wikipedia), papers (peS2o), Stack Exchange's questions and answers, Project Gutenberg's
books, news under Creative Commons licenses, and web pages under them (cccc). Their files hold the documents in the
order of where they come from (a site after another, a book's number, a crawl's date), so the files that --files
asks for are taken at even steps through a set, not from its start.

    python sources.py fineweb-edu --files 20      # the first 20 shards, and the held-out one
    python sources.py finemath-4plus --files 4
    python sources.py infiwebmath-4plus --files 1
    python sources.py common-pile --files 2
    python sources.py cosmopedia-v2 --files 1
    python sources.py tinystories
    python sources.py wikipedia --files 2

Each source goes to its own directory under --data, next to a manifest of its files at the pinned revision.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

FINEMATH = dict(repository="HuggingFaceTB/finemath", revision="e92b25a616738fe95dc186b64dfb19f9c8525594",
                license="ODC-By-1.0")
SOURCES = {
    "fineweb-edu": dict(repository="karpathy/fineweb-edu-100b-shuffle",
                        revision="4c8f30d6756da75362432a4d5569e1b229263b71", subset="",
                        pattern=r"shard_\d{5}\.parquet", license="ODC-By-1.0"),
    "finemath-3plus": dict(FINEMATH, subset="finemath-3plus", pattern=r"finemath-3plus/train-\d+-of-\d+\.parquet"),
    "finemath-4plus": dict(FINEMATH, subset="finemath-4plus", pattern=r"finemath-4plus/train-\d+-of-\d+\.parquet"),
    "infiwebmath-4plus": dict(FINEMATH, subset="infiwebmath-4plus",
                              pattern=r"infiwebmath-4plus/train-\d+-of-\d+\.parquet"),
    "common-pile": dict(repository="common-pile/stackv2_edu_filtered",
                        revision="c354dbe88469a1153e97c6a63ac50591849654de", subset="",
                        pattern=r"stack-edu-\d+\.json\.gz", license="each file's original open license"),
    "tinystories": dict(repository="roneneldan/TinyStories", revision="f54c09fd23315a6f9c86f9dc80f725de7d8f9c64",
                        subset="", pattern=r"TinyStoriesV2-GPT4-train\.txt", license="CDLA-Sharing-1.0"),
    "cosmopedia-v2": dict(repository="HuggingFaceTB/smollm-corpus", revision="3ba9d605774198c5868892d7a8deda78031a781f",
                          subset="cosmopedia-v2", pattern=r"cosmopedia-v2/train-\d+-of-\d+\.parquet",
                          license="ODC-By-1.0"),
}
# The Common Pile's filtered sets, as gzipped JSON lines; of wikimedia's files, those that hold Wikipedia (the others
# hold Wikibooks, Wikiversity, Wiktionary and Wikisource).
COMMON_PILE = dict(subset="", license="each document's own open license, or the public domain")
SOURCES.update({
    "wikipedia": dict(COMMON_PILE, repository="common-pile/wikimedia_filtered",
                      revision="0641bb84bd9b7162bcddf8be7836822161a9a342",
                      pattern=r"wikimedia-00(?:06|09|[123]\d)\.json\.gz"),
    "pes2o": dict(COMMON_PILE, repository="common-pile/peS2o_filtered",
                  revision="297747513bfb0ff1fbf61ddad3b03319d0f04597", pattern=r"peS2o-\d+\.json\.gz"),
    "stackexchange": dict(COMMON_PILE, repository="common-pile/stackexchange_filtered",
                          revision="c0ac7373830c688a43fc12d1988c4b19ccd884ab",
                          pattern=r"stackexchange-dolma-\d+\.json\.gz"),
    "project-gutenberg": dict(COMMON_PILE, repository="common-pile/project_gutenberg_filtered",
                              revision="3cdf6879c807f4e4e063f2ceb23bc268d8c29ab7",
                              pattern=r"project_gutenberg-dolma-\d+\.json\.gz"),
    "news": dict(COMMON_PILE, repository="common-pile/news_filtered",
                 revision="59aaa8f104e189e6fb8033f0ed319c5c343a03b1", pattern=r"news-dolma-\d+\.json\.gz"),
    "cccc": dict(COMMON_PILE, repository="common-pile/cccc_filtered",
                 revision="03a3de5713a0bb23267d26724346508af0f25327", pattern=r"dolma-cccc-filtered-\d+\.json\.gz"),
})
COMMON_PILE_TEXT = ("wikipedia", "pes2o", "stackexchange", "project-gutenberg", "news", "cccc")
HELD_OUT = {"fineweb-edu": "shard_01822.parquet"}  # never trained on, the tokenizer included


def _get(url, **kwargs):
    for attempt in range(6):
        try:
            response = requests.get(url, timeout=60, **kwargs)
            if response.status_code != 429 and response.status_code < 500:
                response.raise_for_status()
                return response
            response.close()
        except requests.ConnectionError:
            if attempt == 5:
                raise
        time.sleep(2 ** attempt)
    raise RuntimeError(f"{url} kept failing")


def sha256(path):
    value = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            value.update(block)
    return value.hexdigest()


def manifest(name, directory):
    """The source's files at its pinned revision (path, bytes, sha256), in path order: listed once by the Hugging Face
    API, then read from the directory's manifest.json."""
    source = SOURCES[name]
    path = Path(directory) / "manifest.json"
    if path.exists():
        metadata = json.loads(path.read_text())
        if any(metadata[key] != source[key] for key in ("repository", "revision", "subset")):
            raise ValueError(f"{path} lists another source")
        return metadata["files"]
    base = f"https://huggingface.co/api/datasets/{source['repository']}/tree/{source['revision']}"
    if source["subset"]:
        base += "/" + source["subset"]
    url, files = base + "?recursive=true&expand=false", []
    while url:
        if url.split("?", 1)[0] != base:
            raise ValueError("the listing's next page left the pinned revision")
        response = _get(url)
        url = response.links.get("next", {}).get("url")
        files += [dict(path=entry["path"], bytes=entry["size"], sha256=(entry.get("lfs") or {}).get("oid"))
                  for entry in response.json()
                  if entry["type"] == "file" and re.fullmatch(source["pattern"], entry["path"])]
    if not files or len({entry["path"] for entry in files}) != len(files):
        raise ValueError(f"{name} lists no files, or one twice")
    for entry in files:
        if not (isinstance(entry["bytes"], int) and entry["bytes"] > 0
                and isinstance(entry["sha256"], str) and re.fullmatch(r"[0-9a-f]{64}", entry["sha256"])):
            raise ValueError(f"{entry['path']} has no published size and SHA-256")
    files.sort(key=lambda entry: entry["path"])
    metadata = {key: source[key] for key in ("repository", "revision", "subset", "license")} | {"files": files}
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, suffix=".part", delete=False) as output:
        output.write(json.dumps(metadata, indent=2) + "\n")
    os.replace(output.name, path)
    return files


def select(name, files, count=None):
    """The first `count` training files in path order (all of them when count is None), then the held-out file. Of
    the Common Pile's sets of text, whose files follow where the documents come from, `count` files at even steps
    through the set, so that a few files hold many sites, years and kinds."""
    held_out = [entry for entry in files if Path(entry["path"]).name == HELD_OUT.get(name)]
    training = [entry for entry in files if entry not in held_out]
    if count is not None and name in COMMON_PILE_TEXT:
        steps = min(count, len(training))
        training = [training[index * len(training) // steps] for index in range(steps)]
    return (training if count is None else training[:count]) + held_out


def _matches(path, entry):
    return path.is_file() and path.stat().st_size == entry["bytes"] and sha256(path) == entry["sha256"]


def _fetch(name, entry, directory):
    source = SOURCES[name]
    url = f"https://huggingface.co/datasets/{source['repository']}/resolve/{source['revision']}/{entry['path']}"
    for attempt in range(5):
        temporary = None
        try:
            value, size = hashlib.sha256(), 0
            with _get(url, stream=True) as response, \
                    tempfile.NamedTemporaryFile("wb", dir=directory, suffix=".part", delete=False) as output:
                temporary = Path(output.name)
                for block in response.iter_content(chunk_size=1 << 20):
                    size += len(block)
                    if size > entry["bytes"]:
                        raise ValueError("larger than its published size")
                    output.write(block)
                    value.update(block)
            if size != entry["bytes"] or value.hexdigest() != entry["sha256"]:
                raise ValueError("differs from its published SHA-256")
            os.replace(temporary, directory / Path(entry["path"]).name)
            print(f"{name}: downloaded {entry['path']}", flush=True)
            return
        except (requests.RequestException, OSError, ValueError) as error:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
            print(f"{name}: attempt {attempt + 1} for {entry['path']} failed: {error}", flush=True)
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


def download(name, data="data", count=None, workers=4):
    """Download the selected files of a source that are missing or differ from the manifest; return their paths."""
    directory = Path(data) / name
    files = select(name, manifest(name, directory), count)
    paths = [directory / Path(entry["path"]).name for entry in files]
    pending = [entry for path, entry in zip(paths, files) if not _matches(path, entry)]
    needed = sum(entry["bytes"] for entry in pending)
    if needed > shutil.disk_usage(directory).free:
        raise OSError(f"{name} needs {needed:,} more bytes than the disk has free")
    if pending:
        with ThreadPoolExecutor(min(workers, len(pending))) as pool:
            list(pool.map(lambda entry: _fetch(name, entry, directory), pending))
    print(f"{name}: {len(paths)} files ready in {directory}", flush=True)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", choices=SOURCES)
    parser.add_argument("--files", type=int, default=None, help="the first N training files (default: all)")
    parser.add_argument("--data", default="data")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    download(args.source, args.data, args.files, args.workers)


if __name__ == "__main__":
    main()
