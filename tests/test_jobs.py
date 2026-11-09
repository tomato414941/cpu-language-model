import subprocess

from jobs import spec


def test_a_run_rents_the_lines_machine_type_and_runs_learn_with_its_arguments_into_runs_of_its_name():
    value = spec("trial", ["--model", "hybrid", "--until", "2"])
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
    results = spec("trial", [])["steps"][-1]
    subprocess.run(results["command"], cwd=tmp_path, check=True)
    kept = sorted(str(path.relative_to(tmp_path / "results")) for path in (tmp_path / "results").rglob("*")
                  if path.is_file())
    assert kept == ["log.jsonl", "points/00002.000h/scores.jsonl", "run.json"]
