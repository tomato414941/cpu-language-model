import subprocess

from jobs import RECORDING, learn_steps, library_steps, spec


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


def test_a_library_run_measures_each_size_in_the_training_mixs_shares_on_the_recording_and_returns_its_scores():
    first, second = library_steps([400, 1600])
    assert (first["name"], first["inputs"], first["outputs"]) == ("library-400m", [RECORDING],
                                                                  ["results/library-400m.txt"])
    command = second["command"][2]
    assert ("library.py runs/library-1600m --take fineweb-edu:400000000 cosmopedia-v2:400000000 "
            "finemath-4plus:200000000 infiwebmath-4plus:200000000 common-pile:400000000 ") in command
    assert "mixing.py library point --libraries runs/library-1600m" in command
    assert "mixing.py score point --libraries runs/library-1600m > results/library-1600m.txt" in command
    files = [dict(path=RECORDING, key="inputs/recording.pt", sha256="0" * 64, bytes=1)]
    value = spec("libraries", [first, second], files=files)
    assert value["files"] == files and [step["name"] for step in value["steps"]] == ["library-400m", "library-1600m"]
