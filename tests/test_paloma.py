import gzip
import json
import math
from pathlib import Path

import olmes_measure
import pytest

import paloma


def members_files(split="val"):
    """A file of each member of the categories, as Paloma names them: {path in the repository: its documents}."""
    found = {}
    for source, name in paloma.members():
        file = f"{split}_{name}.jsonl.gz" if name else f"{split}.jsonl.gz"
        found[f"{source}/{split}/{file}"] = [f"the text of {source} {name}"]
    return found


def prepared(directory, texts, split="val"):
    """The artifact that `prepare` makes of a repository that holds these files."""

    def fetch(path, staging):
        local = Path(staging) / path.replace("/", "-")
        with gzip.open(local, "wt", encoding="utf-8") as file:
            file.writelines(json.dumps({"text": text}) + "\n" for text in texts[path])
        return local

    listed = lambda source, split: sorted(path for path in texts if path.startswith(f"{source}/{split}/"))
    return paloma.prepare(directory, split, fetch=fetch, list_files=listed)


def test_a_files_domain_is_named_after_the_split_or_is_its_source_when_the_source_is_one_domain():
    assert paloma.domain("dolma-v1_5", "dolma-v1_5/val/val_books.jsonl.gz") == "books"
    assert paloma.domain("c4_100_domains", "val_100_www.ign.com.jsonl.gz") == "100_www.ign.com"
    assert paloma.domain("ptb", "ptb/test/test.jsonl.gz") == "ptb"
    assert paloma.domain("c4_en", "c4_en/val/val-00000003.jsonl.gz") == "c4_en"


def test_prepare_keeps_the_members_files_and_leaves_out_the_other_domains_of_a_source_that_mixes_kinds(tmp_path):
    texts = members_files()
    texts["dolma-v1_5/val/val_code.jsonl.gz"] = ["print(1)"]
    texts["c4_100_domains/val/val_1_www.example.com.jsonl.gz"] = ["a page", "another"]
    artifact = prepared(tmp_path, texts)
    manifest = olmes_measure.check(artifact)
    assert artifact.name.startswith("paloma-val-") and manifest["revision"] == paloma.REVISION
    held = paloma.files(artifact)
    assert ("dolma-v1_5", "books") in held and ("dolma-v1_5", "code") not in held
    assert list(paloma.documents(held["c4_100_domains", "1_www.example.com"])) == ["a page", "another"]
    assert list(paloma.documents(held["ptb", "ptb"])) == ["the text of ptb "]


def test_prepare_refuses_a_source_that_gives_no_file_of_a_members_domain(tmp_path):
    texts = members_files()
    del texts["redpajama/val/val_arxiv.jsonl.gz"]
    with pytest.raises(ValueError, match="arxiv"):
        prepared(tmp_path, texts)


def test_a_sample_gives_each_domain_the_beginnings_of_its_first_documents_within_its_bytes(tmp_path):
    texts = members_files()
    words = lambda count, word="word": " ".join(f"{word}{i:02d}" for i in range(count))  # four bytes a word, with its space
    # one domain, the whole member, in two files: 100 bytes over its three documents with text, so 33 each
    del texts["c4_en/val/val.jsonl.gz"], texts["c4_100_domains/val/val.jsonl.gz"]
    texts["c4_en/val/val-00000000.jsonl.gz"] = [words(10, "a"), "   ", words(2, "b")]
    texts["c4_en/val/val-00000001.jsonl.gz"] = [words(10, "c")]
    # a member of four domains: 100 bytes over them would be 25 each, and a domain gives no less than 30
    for name in "1234":
        texts[f"c4_100_domains/val/val_{name}.jsonl.gz"] = [words(1, name)] * 20
    artifact = prepared(tmp_path / "whole", texts)
    part = paloma.sample(artifact, tmp_path / "part", member_bytes=100, domain_bytes=30, document_bytes=10)
    manifest = olmes_measure.check(part)
    assert part.name.startswith("paloma-val-sample-") and manifest["of"] == artifact.name
    held = paloma.files(part)
    assert set(held) == set(paloma.files(artifact))  # no domain is left out
    # each document from its beginning up to its share, cut after a space; the one without text is passed over
    assert list(paloma.documents(held["c4_en", "c4_en"])) == [words(8, "a") + " ", "b00 b01", words(8, "c") + " "]
    # documents shorter than the least of a document are whole, in their order, until the domain's bytes are full
    assert list(paloma.documents(held["c4_100_domains", "3"])) == ["300"] * 10
    # the same part whenever it is made
    assert paloma.sample(artifact, tmp_path / "again", member_bytes=100, domain_bytes=30,
                         document_bytes=10).name == part.name


def test_a_document_is_read_whole_within_the_context_and_in_disjoint_pieces_beyond_it():
    assert paloma.pieces([0, 5, 6, 7], 8) == [([0, 5, 6, 7], 3)]
    tokens = [0, *range(10, 20)]  # ten tokens after the BOS token
    rows = paloma.pieces(tokens, 4)
    # each piece begins with the last token of the one before, which it does not score again
    assert rows == [([0, 10, 11, 12, 13], 4), ([13, 14, 15, 16, 17], 4), ([17, 18, 19], 2)]
    assert [token for row, scored in rows for token in row[-scored:]] == tokens[1:]
    assert paloma.pieces([0], 4) == []  # a document without text has nothing to score


def test_an_artifacts_rows_are_each_domains_documents_under_its_alias_whatever_files_hold_them(tmp_path):
    texts = members_files()
    del texts["c4_en/val/val.jsonl.gz"]
    texts["c4_en/val/val-00000000.jsonl.gz"] = ["ab", "c"]
    texts["c4_en/val/val-00000001.jsonl.gz"] = ["defgh"]
    artifact = prepared(tmp_path, texts)
    encode = lambda batch: [[byte for byte in text.encode("utf-8")] for text in batch]
    rows = dict(paloma.rows(artifact, encode, 0, 3))
    assert rows["paloma:c4_en/c4_en"] == [([0, 97, 98], 2), ([0, 99], 1), ([0, 100, 101, 102], 3),
                                          ([102, 103, 104], 2)]
    assert len(rows) == len(paloma.members()) and "paloma:dolma-v1_5/books" in rows


def test_a_category_scores_the_mean_of_its_members_and_a_source_the_mean_of_its_domains():
    domains = {f"{source}/{name or source}": 1.0 for source, name in paloma.members()}
    del domains["c4_100_domains/c4_100_domains"]
    domains.update({"c4_100_domains/1_a": 2.0, "c4_100_domains/2_b": 4.0, "dolma-v1_5/books": 3.0})
    scores = paloma.categories(domains)
    assert tuple(scores) == paloma.READ == ("web", "encyclopedia", "papers", "posts", "books", "news")
    assert scores["web"] == pytest.approx((6 * 1.0 + 3.0) / 7)  # the source of two domains counts once, at their mean
    assert scores["books"] == pytest.approx(2.0) and scores["news"] == 1.0
    del domains["ptb/ptb"]
    with pytest.raises(ValueError, match="ptb"):
        paloma.categories(domains)


def test_a_text_that_lacks_a_member_scores_its_categories_from_the_others_only_when_it_is_partial(tmp_path):
    texts = members_files()
    texts["dolma-v1_5/val/val_books.jsonl.gz"] = ["", "  "]  # as Paloma's test text has no books of Dolma's
    part = paloma.sample(prepared(tmp_path / "whole", texts), tmp_path / "part")
    held = paloma.files(part)
    assert ("dolma-v1_5", "books") not in held and len(held) == len(paloma.members()) - 1
    domains = {f"{source}/{name}": 1.0 for source, name in held}
    domains["redpajama/books"] = 3.0
    with pytest.raises(ValueError, match="dolma-v1_5/books"):
        paloma.categories(domains)
    assert paloma.categories(domains, partial=True)["books"] == 3.0  # the one member of the books that is held
    del domains["ptb/ptb"]
    with pytest.raises(ValueError, match="news"):
        paloma.categories(domains, partial=True)  # a category with no member at all has no score


def test_bits_per_byte_are_the_negative_log_likelihood_in_bits_over_the_texts_bytes():
    assert paloma.bits_per_byte(-8 * math.log(2), 4) == pytest.approx(2.0)


def test_a_document_holds_a_paragraph_when_one_of_its_lines_is_a_long_line_of_palomas(tmp_path):
    long = "The quick brown fox jumps over the lazy dog and then it runs far away."
    marks = "-- " * 20
    text = f"A short line.\n   {long}  \n{marks}\n"
    assert list(paloma.paragraphs(text)) == [long]  # without the space around it; not the short line or the marks
    texts = members_files()
    texts["ptb/val/val.jsonl.gz"] = [text]
    digests = paloma.paragraph_digests([prepared(tmp_path, texts)])
    assert digests == {paloma.digest(long)}
    assert paloma.holds_paragraph(f"Something else.\n\t{long}\nAnd more.", digests)
    assert not paloma.holds_paragraph(f"Something else. {long} And more, all on one line.", digests)
    assert not paloma.holds_paragraph("A short line.\n" + marks, digests)
