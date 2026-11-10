import subprocess

from jobs import RECORDING, corpus_index_steps, learn_steps, spec


def test_a_run_rents_the_lines_machine_type_and_runs_learn_with_its_arguments_into_runs_of_its_name():
    value = spec("trial", learn_steps("trial", ["--model", "hybrid", "--until", "2"]))
    assert (value["provider"]["kind"], value["provider"]["server_type"], value["provider"]["location"]) == \
        ("hetzner", "cx23", "hel1")
    assert value["store"] == {"kind": "r2", "bucket": "cpu-language-model", "prefix": "runs/trial"}
    assert value["steps"][0]["command"][2:] == ["learn.py", "--out", "runs/trial", "--model", "hybrid", "--until", "2"]
    assert any(command[1:2] == ["sources.py"] for command in value["setup"])


def test_the_results_step_gathers_the_log_settings_and_scores_without_the_weights(tmp_path):
    run = tmp_path / "runs" / "trial"
    (run / "points" / "00002.000h").mkdir(parents=True)
    for name in ("log.jsonl", "run.json", "checkpoint.pt", "points/00002.000h/scores.jsonl",
                 "points/00002.000h/checkpoint.pt", "points/00002.000h/scored.pt"):
        (run / name).write_text(name)
    results = learn_steps("trial", [])[-1]
    subprocess.run(results["command"], cwd=tmp_path, check=True)
    kept = sorted(str(path.relative_to(tmp_path / "results")) for path in (tmp_path / "results").rglob("*")
                  if path.is_file())
    assert kept == ["log.jsonl", "points/00002.000h/scores.jsonl", "run.json"]


def test_a_run_of_corpus_indexes_measures_one_of_each_source_alone_and_all_side_by_side_and_returns_the_scores(
        tmp_path):
    first, second = corpus_index_steps([200, 800])
    assert (first["name"], first["inputs"], first["outputs"]) == ("corpus-indexes-200m", [RECORDING],
                                                                  ["results/corpus-indexes-200m.txt"])
    files = [dict(path=RECORDING, key="inputs/recording.pt", sha256="0" * 64, bytes=1)]
    value = spec("corpus-indexes", [first, second], files=files)
    assert value["files"] == files
    assert [step["name"] for step in value["steps"]] == ["corpus-indexes-200m", "corpus-indexes-800m"]
    # run the step with a python that only records how it was called
    (tmp_path / ".venv" / "bin").mkdir(parents=True)
    fake = tmp_path / ".venv" / "bin" / "python"
    fake.write_text('#!/bin/sh\necho "$@" >> calls.txt\n'
                    'case "$2" in corpus_index.py) mkdir -p "$3"; echo "{}" > "$3/corpus_index.json"; '
                    ': > "$3/text.bin";; esac\n')
    fake.chmod(0o755)
    subprocess.run(second["command"], cwd=tmp_path, check=True)
    calls = (tmp_path / "calls.txt").read_text().splitlines()
    assert calls[0] == "-u corpus_index.py runs/corpus-index-fineweb-edu-800m --take fineweb-edu:800e6"
    assert calls[1] == "-u mixing.py corpus-index point --corpus-indexes runs/corpus-index-fineweb-edu-800m"
    assert len(calls) == 12 and "--together" in calls[-1] and calls[-1].count("runs/corpus-index-") == 5
    assert calls[-2].endswith("--predictors corpus index 1 0.75") and calls[-2].count("runs/corpus-index-") == 5
    assert not list(tmp_path.glob("runs/*/*.bin")) and (tmp_path / "results" / "corpus-indexes-800m.txt").exists()
