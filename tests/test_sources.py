from sources import select
from test_overlap import PARAGRAPH, told


def test_selection_takes_the_first_training_files_in_order_and_always_the_held_out_shard():
    files = [dict(path=f"shard_{index:05d}.parquet") for index in (0, 1, 2, 1822)]
    assert [entry["path"] for entry in select("fineweb-edu", files, 2)] == \
        ["shard_00000.parquet", "shard_00001.parquet", "shard_01822.parquet"]
    assert [entry["path"] for entry in select("fineweb-edu", files)] == [entry["path"] for entry in files]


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
