from sources import select


def test_selection_takes_the_first_training_files_in_order_and_always_the_held_out_shard():
    files = [dict(path=f"shard_{index:05d}.parquet") for index in (0, 1, 2, 1822)]
    assert [entry["path"] for entry in select("fineweb-edu", files, 2)] == \
        ["shard_00000.parquet", "shard_00001.parquet", "shard_01822.parquet"]
    assert [entry["path"] for entry in select("fineweb-edu", files)] == [entry["path"] for entry in files]


def test_a_source_without_a_held_out_file_selects_only_training_files():
    files = [dict(path=f"finemath-4plus/train-{index:05d}-of-00064.parquet") for index in range(3)]
    assert select("finemath-4plus", files, 1) == files[:1]
