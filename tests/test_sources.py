from sources import select
from helpers import PARAGRAPH, told


def test_selection_takes_the_first_training_files_in_order_and_always_the_held_out_shard():
    files = [dict(path=f"shard_{index:05d}.parquet") for index in (0, 1, 2, 1822)]
    assert [entry["path"] for entry in select("fineweb-edu", files, 2)] == \
        ["shard_00000.parquet", "shard_00001.parquet", "shard_01822.parquet"]
    assert [entry["path"] for entry in select("fineweb-edu", files)] == [entry["path"] for entry in files]


def test_wikipedias_files_are_those_of_wikimedia_that_hold_wikipedia():
    import re

    from sources import SOURCES
    held = [index for index in range(40) if re.fullmatch(SOURCES["wikipedia"]["pattern"], f"wikimedia-{index:04d}.json.gz")]
    assert held == [6, 9, *range(10, 40)]  # 0 to 5, 7 and 8 hold Wikibooks, Wikiversity, Wiktionary and Wikisource
    assert re.fullmatch(SOURCES["pes2o"]["pattern"], "peS2o-0090.json.gz")
    assert not re.fullmatch(SOURCES["cccc"]["pattern"], "README.md")


def test_the_rest_of_the_common_pile_is_allowed_and_wikimedias_other_files_are_the_ones_wikipedia_leaves():
    import re

    from sources import COMMON_PILE_TEXT, MORE_COMMON_PILE, SOURCES
    assert len(MORE_COMMON_PILE) == 25
    assert all(name in SOURCES and name in COMMON_PILE_TEXT for name in MORE_COMMON_PILE)
    assert all(re.fullmatch(r"[0-9a-f]{40}", SOURCES[name]["revision"]) for name in MORE_COMMON_PILE)
    names = [f"wikimedia-{index:04d}.json.gz" for index in range(35)]
    wikipedia = {name for name in names if re.fullmatch(SOURCES["wikipedia"]["pattern"], name)}
    other = {name for name in names if re.fullmatch(SOURCES["wikimedia-other"]["pattern"], name)}
    assert not wikipedia & other and wikipedia | other == set(names)
    assert re.fullmatch(SOURCES["uspto"]["pattern"], "USPTO-0255.json.gz")


def test_a_set_whose_files_follow_where_its_documents_come_from_gives_files_at_even_steps():
    files = [dict(path=f"stackexchange-dolma-{index:04d}.json.gz") for index in range(44)]
    chosen = [int(entry["path"][-12:-8]) for entry in select("stackexchange", files, 4)]
    assert chosen == [0, 11, 22, 33]
    assert select("stackexchange", files, 100) == files and select("stackexchange", files) == files
    assert select("news", files[:1], 3) == files[:1]


def test_common_pile_selects_files_at_even_steps_across_language_shards():
    import re

    from sources import SOURCES
    pattern = SOURCES["common-pile"]["pattern"]
    all_names = [f"stack-edu-{index:04d}.json.gz" for index in range(95)]
    matched = [name for name in all_names if re.fullmatch(pattern, name)]
    assert matched == [f"stack-edu-{index:04d}.json.gz" for index in range(18, 95)]
    files = [dict(path=name) for name in matched]
    chosen = [int(entry["path"][-12:-8]) for entry in select("common-pile", files, 4)]
    assert chosen == [18, 37, 56, 75]
    assert select("common-pile", files, 200) == files and select("common-pile", files) == files


def test_cached_manifest_filters_entries_by_source_pattern(tmp_path):
    import json

    from sources import SOURCES, manifest
    source = SOURCES["common-pile"]
    cached = {
        "repository": source["repository"],
        "revision": source["revision"],
        "subset": source["subset"],
        "license": source["license"],
        "files": [
            dict(path=f"stack-edu-{index:04d}.json.gz", bytes=100, sha256="0" * 64)
            for index in (0, 17, 18, 50, 94)
        ],
    }
    (tmp_path / "manifest.json").write_text(json.dumps(cached))
    filtered = manifest("common-pile", tmp_path)
    assert [entry["path"] for entry in filtered] == [
        "stack-edu-0018.json.gz",
        "stack-edu-0050.json.gz",
        "stack-edu-0094.json.gz",
    ]


def test_a_source_without_a_held_out_file_selects_only_training_files():
    files = [dict(path=f"finemath-4plus/train-{index:05d}-of-00064.parquet") for index in range(3)]
    assert select("finemath-4plus", files, 1) == files[:1]


def test_a_tokenizer_trains_to_the_size_asked_and_reads_text_back(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from tokenizer import Tokenizer, train, training_texts
    shards = tmp_path / "fineweb-edu"
    shards.mkdir()
    texts = ["the sum of two numbers is equal to the product of the others " * 4, "let x be a prime and y a ring " * 6]
    pq.write_table(pa.table({"text": [PARAGRAPH] + texts * 20}), shards / "shard_00000.parquet")
    told(tmp_path, monkeypatch, paragraphs=[PARAGRAPH])
    assert list(training_texts(shards)) == texts * 20  # without the document that overlaps the evaluation
    train(str(shards), str(tmp_path / "tokenizer"), vocab=300)
    tokenizer = Tokenizer.load(str(tmp_path / "tokenizer"))
    assert tokenizer.vocab == 300
    ids, = tokenizer.encode(["the sum of two primes"])
    assert tokenizer.decode(ids) == "the sum of two primes" and max(ids) < 300 - 4   # the last four are reserved


def test_a_tokenizer_trains_on_another_sources_documents_as_runs_read_them(tmp_path, monkeypatch):
    from tokenizer import Tokenizer, source_texts, train
    (tmp_path / "tinystories").mkdir()
    stories = ["Once upon a time there was a little cat who liked to play.", "Tom and Lily went to the park."]
    (tmp_path / "tinystories" / "TinyStoriesV2-GPT4-train.txt").write_text(
        "\n<|endoftext|>\n".join([PARAGRAPH] + stories * 20) + "\n")
    told(tmp_path, monkeypatch, paragraphs=[PARAGRAPH])
    assert list(source_texts(tmp_path, "tinystories")) == stories * 20  # without the story that overlaps the evaluation
    assert list(source_texts(tmp_path, "tinystories", max_chars=1)) == stories[:1]
    train(None, str(tmp_path / "tokenizer"), vocab=300, texts=source_texts(tmp_path, "tinystories"))
    tokenizer = Tokenizer.load(str(tmp_path / "tokenizer"))
    ids, = tokenizer.encode(["Tom and the little cat"])
    assert tokenizer.vocab == 300 and tokenizer.decode(ids) == "Tom and the little cat"
