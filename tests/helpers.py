"""What several tests build: small artifacts of Paloma's text, and of what tells the documents that overlap."""
import gzip
import json
from pathlib import Path

from language_model_evaluation import definition, overlap, paloma

import evaluation

MEMBERS = definition.members(evaluation.DEFINITION)  # Paloma's members of each category that the line reads
QUESTION = "Which of the following best explains why the sky appears blue to an observer on the ground at noon?"
PARAGRAPH = "The quick brown fox jumps over the lazy dog and then it runs far away."


def members_files(split="val"):
    """A file of each domain of the categories' members that the definition's whole of the split holds, as Paloma
    names them: {path in the repository: its documents}."""
    text = evaluation.DEFINITION["paloma"]
    whole = text["whole"] if split == text["split"] else text["reserve"]["whole"]
    found = {}
    for key in evaluation.DEFINITION["domain_bytes"][whole]:
        source, _, name = key.partition("/")
        file = f"{split}.jsonl.gz" if name == source else f"{split}_{name}.jsonl.gz"
        found[f"{source}/{split}/{file}"] = [f"the text of {source} {name}"]
    return found


def fetched(directory, texts, split="val"):
    """The artifact of Paloma's text that a repository holding these files gives."""

    def download(path, staging):
        local = Path(staging) / path.replace("/", "-")
        with gzip.open(local, "wt", encoding="utf-8") as file:
            file.writelines(json.dumps({"text": text}) + "\n" for text in texts[path])
        return local

    listed = lambda source, split: sorted(path for path in texts if path.startswith(f"{source}/{split}/"))
    return paloma.fetch(directory, split, MEMBERS, download, listed)


def told(data, monkeypatch, questions=(), paragraphs=(), texts=()):
    """An artifact in the data directory that tells these questions and paragraphs, and the stretches of these
    documents' letters, as the one that the line's evaluation names."""
    artifact = overlap.write(data, overlap.keys_of(questions), overlap.digests_of(paragraphs),
                             overlap.stretches_of(texts))
    monkeypatch.setattr(evaluation, "OVERLAP", artifact.name)
    return artifact
