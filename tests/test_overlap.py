import gzip
import json
from pathlib import Path

import olmes_measure
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import overlap
import paloma
from stream import source
from test_paloma import members_files, prepared

QUESTION = "Which of the following best explains why the sky appears blue to an observer on the ground at noon?"
PARAGRAPH = "The quick brown fox jumps over the lazy dog and then it runs far away."


def told(data, monkeypatch, questions=(), paragraphs=(), texts=()):
    """An artifact in the data directory that tells these questions and paragraphs, and the stretches of these
    documents' letters, as the one in use."""
    artifact = overlap.write(data, overlap.keys_of(questions), overlap.digests_of(paragraphs),
                             overlap.stretches_of(texts))
    monkeypatch.setattr(overlap, "OVERLAP", artifact.name)
    return artifact


def test_a_question_is_found_by_the_middle_of_its_letters_and_digits_whatever_the_case_marks_and_space():
    key = overlap.question_key(QUESTION)
    letters = overlap.normalized(QUESTION)
    assert letters.startswith("whichofthefollowingbest") and len(key) == overlap.WIDTH and key in letters
    assert letters.index(key) == (len(letters) - overlap.WIDTH) // 2
    # what OLMES wraps a question in is not part of it; one too short to tell from other text has no key
    assert overlap.question_key(f"Question: {QUESTION}\nAnswer:") == key
    assert overlap.question_key("The following are questions (with answers) about physics.\n\n" + QUESTION) == key
    assert overlap.question_key("What is 2 + 2?") is None and overlap.keys_of(["What is 2 + 2?", QUESTION]) == [key]
    found = overlap.Overlap(overlap.keys_of([QUESTION]), b"")
    assert found.holds_question(f"A page.\n\nWHICH of the following -- best explains why the sky\nappears blue "
                                f"to an observer on the ground, at noon? Scattering.")
    assert not found.holds_question("Which of the following best explains why the sea is salty?")
    assert not overlap.Overlap([], b"").holds("anything at all")


def test_a_texts_letters_and_digits_are_the_same_with_and_without_characters_beyond_ascii():
    plain = "Fig. 3_a (2019):\tThe END -- of it_all\n"
    assert overlap.normalized(plain) == "fig3a2019theendofitall"
    assert overlap.normalized(plain + "é") == "fig3a2019theendofitallé"  # the same, by Unicode's rules
    assert overlap.normalized("Ｃａｆé ２０１９ — ǅ") == "café2019dž"  # compatible forms, and case folded


def test_a_document_holds_a_paragraph_when_one_of_its_lines_is_a_long_line_of_palomas():
    found = overlap.Overlap([], overlap.digests_of(paloma.paragraphs(f"A short line.\n  {PARAGRAPH}\n" * 2)))
    assert len(found.first) == 1  # the long line, once
    assert found.holds_paragraph(f"Something else.\n\t{PARAGRAPH}  \nAnd more.") and found.holds(PARAGRAPH)
    assert not found.holds(f"Something else. {PARAGRAPH} And more, all on one line.\nA short line.")
    many = overlap.Overlap([], overlap.digests_of(f"{PARAGRAPH} {number}" for number in range(100)))
    assert all(many.holds(f"{PARAGRAPH} {number}") for number in (0, 37, 99)) and not many.holds(f"{PARAGRAPH} 100")


def test_a_document_holds_a_stretch_of_palomas_text_however_it_is_spaced_cased_marked_or_broken_into_lines():
    article = " ".join(f"The {number} lobsters of the northern coast are caught in pots , weighed and sold ."
                       for number in range(40))  # as Paloma's WikiText stands: spaced around its marks
    found = overlap.Overlap([], b"", overlap.stretches_of([article, "too short to hold a stretch"]))
    letters = overlap.normalized(article)
    assert len(found.hashes) == len(range(0, len(letters) - overlap.LETTERS + 1, overlap.STRIDE))
    # the same text as an encyclopedia writes it, in other lines: no line is the same, and the letters are
    copy = article.replace(" ,", ",").replace(" .", ".").upper().replace("POTS, ", "POTS,\n")
    assert not set(copy.split("\n")) & set(article.split("\n")) and found.holds_stretch(copy) and found.holds(copy)
    # any LETTERS + STRIDE letters and digits in a row that the two share hold a stretch that is looked for
    share = overlap.LETTERS + overlap.STRIDE
    for start in (0, 1, 77, 500, len(letters) - share):
        assert found.holds_stretch("", "x" * 50 + letters[start:start + share] + "y" * 50)
    assert not found.holds_stretch("", letters[1:overlap.LETTERS])  # fewer letters than a stretch
    assert not found.holds("Crabs of the southern coast are another matter, and nobody weighs them at all. " * 20)
    # every stretch's hash, from one running sum: the sum of code[i + k] x MULTIPLIER^k
    by_hand = [sum(ord(c) * pow(overlap.MULTIPLIER, k, 1 << 64) for k, c in enumerate(letters[i:i + 5])) % (1 << 64)
               for i in range(len(letters[:40]) - 4)]
    assert overlap.stretches(letters[:40], 5).tolist() == by_hand


def test_the_artifact_tells_the_questions_of_the_requests_and_the_paragraphs_of_palomas_text(tmp_path):
    work = tmp_path / "work"
    (work / "requests").mkdir(parents=True)
    documents = [{"query": f"Question: {QUESTION}\nAnswer:", "choices": ["a", "b"]}, {"question": "What is 2 + 2?"}]
    with gzip.open(work / "requests" / "task.jsonl.gz", "wt", encoding="utf-8") as file:
        file.writelines(json.dumps({"doc": document}) + "\n" for document in documents)
    requests = olmes_measure.seal(work, "requests", olmes="test")
    texts = members_files()
    texts["ptb/val/val.jsonl.gz"] = [f"A short line.\n{PARAGRAPH}"]
    artifact = overlap.make(tmp_path, requests, [prepared(tmp_path, texts)])
    manifest = olmes_measure.check(artifact)
    assert artifact.name.startswith("overlap-") and manifest["questions"] == requests.name
    assert (artifact / "questions.txt").read_text() == overlap.question_key(QUESTION) + "\n"
    assert (artifact / "paragraphs.bin").read_bytes() == paloma.digest(PARAGRAPH)
    assert (artifact / "stretches.bin").read_bytes() == overlap.stretches_of(
        text for texts_ in texts.values() for text in texts_)  # of every document of the text, long or short
    found = overlap.load(artifact)
    assert found.holds(f"Homework help: {QUESTION.lower()}") and found.holds(f"Old news.\n{PARAGRAPH}")
    assert not found.holds("What is 2 + 2?\nA short line.")
    with pytest.raises(ValueError, match="no requests artifact"):
        overlap.make(tmp_path, artifact, [])


def test_a_source_hands_out_its_documents_without_those_that_overlap_the_evaluation(tmp_path, monkeypatch):
    texts = ["one", f"copied: {QUESTION}", "two", f"quoted\n{PARAGRAPH}", "three"]
    (tmp_path / "finemath-4plus").mkdir()
    pq.write_table(pa.table({"text": texts}), tmp_path / "finemath-4plus" / "train-0.parquet")
    told(tmp_path, monkeypatch, [QUESTION], [PARAGRAPH])
    assert source(tmp_path, "finemath-4plus").take(4) == ["one", "two", "three", "one"]  # again from the start
    later = source(tmp_path, "finemath-4plus", skip=2)  # the documents handed out are those that count
    assert later.take(2) == ["three", "one"] and later.consumed == 4
    assert source(tmp_path, "finemath-4plus", whole=True).take(5) == texts
    several = source(tmp_path, "finemath-4plus", workers=2)  # the same, told by two processes
    assert several.take(4) == ["one", "two", "three", "one"]
    assert overlap.count(tmp_path, "finemath-4plus", 4) == dict(  # of the first four, whole
        source="finemath-4plus", documents=4, with_a_question=1, with_a_paragraph=1, with_a_stretch=0, left_out=2)
