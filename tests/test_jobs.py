import os
import shutil
import subprocess

import pytest

from jobs import (EXACT_PREDICTORS, INDEX_SOURCES, KEEP, RECORDING, RESERVE_RECORDING, START, configuration_steps,
                  corpus_index_steps, dynamic_steps, kept_files, kept_steps, learn_steps, spec, variant_steps,
                  weights_steps)
from evaluation import RESERVE, SELECTION
from mixing import EXACT_SETTINGS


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


def test_a_run_of_corpus_indexes_measures_one_of_each_source_and_returns_the_scores_and_each_ones_predictions(
        tmp_path):
    first, second = corpus_index_steps([200, 800])
    assert (first["name"], first["inputs"], first["outputs"]) == \
        ("corpus-indexes-200m", [RECORDING], ["results/corpus-indexes-200m.txt", "results/corpus-indexes-200m"])
    files = [dict(path=RECORDING, key="inputs/recording.pt", sha256="0" * 64, bytes=1)]
    value = spec("corpus-indexes", [first, second], files=files)
    assert value["files"] == files
    assert [step["name"] for step in value["steps"]] == ["corpus-indexes-200m", "corpus-indexes-800m"]
    # run the step with a python that only records how it was called and leaves the files that the real one would
    (tmp_path / ".venv" / "bin").mkdir(parents=True)
    (tmp_path / "point").mkdir()
    fake = tmp_path / ".venv" / "bin" / "python"
    fake.write_text('#!/bin/sh\necho "$@" >> calls.txt\n'
                    'case "$2" in corpus_index.py) mkdir -p "$3"; echo "{}" > "$3/corpus_index.json"; '
                    ': > "$3/text.bin";; '
                    'mixing.py) case "$3" in corpus-index) : > "point/corpus-index-$(basename "$6")-chosen.pt";; '
                    'esac;; esac\n')
    fake.chmod(0o755)
    subprocess.run(second["command"], cwd=tmp_path, check=True)
    calls = (tmp_path / "calls.txt").read_text().splitlines()
    assert calls[0] == "-u corpus_index.py runs/corpus-index-fineweb-edu-800m --take fineweb-edu:800e6"
    assert calls[1] == "-u mixing.py corpus-index point --corpus-indexes runs/corpus-index-fineweb-edu-800m"
    assert len(calls) == 12 and "--together" in calls[-1] and calls[-1].count("runs/corpus-index-") == 5
    assert calls[-2].endswith("--predictors corpus index 1 0.75") and calls[-2].count("runs/corpus-index-") == 5
    assert not list(tmp_path.glob("runs/*/*.bin")) and (tmp_path / "results" / "corpus-indexes-800m.txt").exists()
    kept = sorted(file.name for file in (tmp_path / "results" / "corpus-indexes-800m").iterdir())
    assert kept == sorted(f"corpus-index-corpus-index-{source}-800m-chosen.pt" for source in INDEX_SOURCES)
    assert not list((tmp_path / "point").iterdir())


def test_kept_corpus_indexes_are_made_again_and_scored_side_by_side_at_each_number_of_samples(tmp_path):
    import json
    record = {"outputs": {
        f"results/corpus-index-texts-1600m/{name}/{file}": dict(key=f"runs/k/outputs/{name}/{file}",
                                                               sha256=name[-1] * 64, bytes=7, step="s", at=0)
        for name in ("corpus-index-pubmed-1600m", "corpus-index-uspto-1600m")
        for file in ("text.bin.zst", "corpus_index.json")}}
    (tmp_path / "record.json").write_text(json.dumps(record))
    names = ["corpus-index-pubmed-1600m", "corpus-index-uspto-1600m"]
    files = kept_files(tmp_path / "record.json", names)
    assert [entry["path"] for entry in files] == [f"kept/{name}/{file}" for name in names
                                                  for file in ("text.bin.zst", "corpus_index.json")]
    with pytest.raises(ValueError):
        kept_files(tmp_path / "record.json", ["corpus-index-news-1600m"])   # a text that was not kept
    step, = kept_steps(names, samples=(256, 32))
    assert set(step["inputs"][1:]) == {entry["path"] for entry in files}
    (tmp_path / ".venv" / "bin").mkdir(parents=True)
    (tmp_path / "point").mkdir()
    # mixing.py as it names predictions: by the corpus index, and by its samples when they are not the default;
    # scoring fails when a corpus index's predictions at its samples are missing
    fake = tmp_path / ".venv" / "bin" / "python"
    fake.write_text('#!/bin/sh\necho "$@" >> calls.txt\n'
                    'case "$2" in\n'
                    'corpus_index.py) mkdir -p "$3"; : > "$3/text.bin";;\n'
                    'mixing.py) action=$3; shift 4; entries=""; samples=256\n'
                    '  while [ $# -gt 0 ]; do case "$1" in\n'
                    '    --corpus-indexes) shift; while [ $# -gt 0 ] && [ "${1#--}" = "$1" ]; do '
                    'entries="$entries $1"; shift; done;;\n'
                    '    --samples) samples=$2; shift 2;;\n'
                    '    *) shift;;\n'
                    '  esac; done\n'
                    '  suffix=""; [ "$samples" = 256 ] || suffix="-samples$samples"\n'
                    '  for entry in $entries; do file="point/corpus-index-$(basename "$entry")$suffix-chosen.pt"\n'
                    '    case "$action" in corpus-index) : > "$file";; score) [ -f "$file" ] || exit 1;; esac\n'
                    '  done;;\n'
                    'esac\n')
    fake.chmod(0o755)
    subprocess.run(step["command"], cwd=tmp_path, check=True)
    calls = (tmp_path / "calls.txt").read_text().splitlines()
    assert calls[0] == "-u corpus_index.py runs/corpus-index-pubmed-1600m --from-kept kept/corpus-index-pubmed-1600m"
    assert calls[1] == ("-u mixing.py corpus-index point --corpus-indexes runs/corpus-index-pubmed-1600m "
                        "--samples 256")
    assert calls[2].endswith("runs/corpus-index-pubmed-1600m --samples 32")
    scored = [call for call in calls if " score " in call]
    # each number of samples, its indexes side by side
    assert len(scored) == 2 and "--samples 32" in scored[1] and scored[1].count("runs/corpus-index-") == 2
    assert not any("--reserve" in call for call in calls) and RESERVE_RECORDING not in step["inputs"]
    assert not list(tmp_path.glob("runs/*/*.bin"))
    assert (tmp_path / "results" / "kept-indexes.txt").read_text().count("== samples") == 2
    assert len(list((tmp_path / "results" / "kept-indexes").iterdir())) == 4
    # with the reserve, each index predicts its positions too, once, and they are not scored
    reserved, = kept_steps(names, samples=(256, 32), reserve=True)
    assert reserved["inputs"][:2] == [RECORDING, RESERVE_RECORDING]
    (tmp_path / "calls.txt").unlink()
    subprocess.run(reserved["command"], cwd=tmp_path, check=True)
    calls = (tmp_path / "calls.txt").read_text().splitlines()
    assert calls[3] == "-u mixing.py corpus-index point --corpus-indexes runs/corpus-index-pubmed-1600m --reserve"
    assert sum("--reserve" in call for call in calls) == 2 and len([c for c in calls if " score " in c]) == 2


@pytest.mark.skipif(shutil.which("zstd") is None, reason="zstd compresses the kept texts")
def test_a_kept_corpus_index_brings_back_its_text_compressed_and_what_it_took(tmp_path):
    step, = corpus_index_steps([800], sources=("fineweb-edu",), keep=True)
    assert step["outputs"][-1] == "results/corpus-index-texts-800m"
    assert KEEP.format(texts="results/corpus-index-texts-800m") in step["command"][2]
    corpus_index = tmp_path / "runs" / "corpus-index-fineweb-edu-800m"
    corpus_index.mkdir(parents=True)
    (corpus_index / "text.bin").write_bytes(bytes(range(16)))
    (corpus_index / "corpus_index.json").write_text('{"tokens": 8}')
    keep = KEEP.format(texts="results/corpus-index-texts-800m")
    subprocess.run(["bash", "-c", f"corpus_index=runs/corpus-index-fineweb-edu-800m; true{keep}"], cwd=tmp_path,
                   check=True)
    kept = tmp_path / "results" / "corpus-index-texts-800m" / "corpus-index-fineweb-edu-800m"
    text = subprocess.run(["zstd", "-dc", str(kept / "text.bin.zst")], capture_output=True, check=True).stdout
    assert text == bytes(range(16)) and (kept / "corpus_index.json").read_text() == '{"tokens": 8}'


def test_a_run_of_sliced_corpus_indexes_builds_each_sources_one_after_another_and_scores_all_side_by_side(tmp_path):
    step, = corpus_index_steps([800], slices=2)
    (tmp_path / ".venv" / "bin").mkdir(parents=True)
    (tmp_path / "point").mkdir()
    fake = tmp_path / ".venv" / "bin" / "python"
    fake.write_text('#!/bin/sh\necho "$@" >> calls.txt\n'
                    'case "$2" in corpus_index.py) shift 2; for directory in "$@"; do '
                    '[ "$directory" = --take ] && break; mkdir -p "$directory"; '
                    'echo "{}" > "$directory/corpus_index.json"; done;; '
                    'mixing.py) case "$3" in corpus-index) : > "point/corpus-index-$(basename "$6")-chosen.pt";; '
                    'esac;; esac\n')
    fake.chmod(0o755)
    subprocess.run(step["command"], cwd=tmp_path, check=True)
    calls = (tmp_path / "calls.txt").read_text().splitlines()
    assert calls[0] == ("-u corpus_index.py runs/corpus-index-fineweb-edu-800m runs/corpus-index-fineweb-edu-800m-2 "
                        "--take fineweb-edu:800e6")   # both slices from one reading of the source
    assert calls[1:3] == ["-u mixing.py corpus-index point --corpus-indexes runs/corpus-index-fineweb-edu-800m",
                          "-u mixing.py corpus-index point --corpus-indexes runs/corpus-index-fineweb-edu-800m-2"]
    assert calls[3] == ("-u corpus_index.py runs/corpus-index-cosmopedia-v2-800m "
                        "runs/corpus-index-cosmopedia-v2-800m-2 --take cosmopedia-v2:800e6")
    assert len(calls) == 16 and calls[-1].count("runs/corpus-index-") == 10   # side by side alone, not each alone
    assert calls[-1].endswith("--priors 0.025 0.05")
    exact, = corpus_index_steps([800], slices=2, reserve=True, exact=True)
    assert "--corpus-indexes $corpus_index --exact && " in exact["command"][2]
    assert "--corpus-indexes $corpus_index --reserve --exact " in exact["command"][2]
    assert "'model+corpus index 2 0.75' 'exact corpus index 1 256' " in exact["command"][2]
    names = [f"{'model+' if based else ''}exact corpus index {lowest} {prior:g}" for lowest, prior, based
             in EXACT_SETTINGS]
    assert list(EXACT_PREDICTORS) == names   # the job scores the predictions that mixing.py names
    four, = corpus_index_steps([1600], slices=4)
    assert "--priors 0.0125 0.025 " in four["command"][2]
    assert len(list((tmp_path / "results" / "corpus-indexes-800m").iterdir())) == 10


def test_sliced_corpus_indexes_go_on_after_the_documents_that_earlier_slices_took_and_are_numbered_after_them(
        tmp_path):
    step, = corpus_index_steps([800], slices=2, sources=("fineweb-edu", "cosmopedia-v2"),
                               skip={"fineweb-edu": 5385440, "cosmopedia-v2": 7108264}, first=5)
    (tmp_path / ".venv" / "bin").mkdir(parents=True)
    (tmp_path / "point").mkdir()
    fake = tmp_path / ".venv" / "bin" / "python"
    fake.write_text('#!/bin/sh\necho "$@" >> calls.txt\n'
                    'case "$2" in corpus_index.py) shift 2; for directory in "$@"; do '
                    '[ "$directory" = --take ] && break; mkdir -p "$directory"; '
                    'echo "{}" > "$directory/corpus_index.json"; done;; '
                    'mixing.py) case "$3" in corpus-index) : > "point/corpus-index-$(basename "$6")-chosen.pt";; '
                    'esac;; esac\n')
    fake.chmod(0o755)
    subprocess.run(step["command"], cwd=tmp_path, check=True)
    calls = (tmp_path / "calls.txt").read_text().splitlines()
    assert calls[0] == ("-u corpus_index.py runs/corpus-index-fineweb-edu-800m-5 runs/corpus-index-fineweb-edu-800m-6 "
                        "--take fineweb-edu:800e6:5385440")
    assert calls[1:3] == ["-u mixing.py corpus-index point --corpus-indexes runs/corpus-index-fineweb-edu-800m-5",
                          "-u mixing.py corpus-index point --corpus-indexes runs/corpus-index-fineweb-edu-800m-6"]
    assert calls[3] == ("-u corpus_index.py runs/corpus-index-cosmopedia-v2-800m-5 "
                        "runs/corpus-index-cosmopedia-v2-800m-6 --take cosmopedia-v2:800e6:7108264")
    assert sorted(path.name for path in (tmp_path / "results" / "corpus-indexes-800m").iterdir()) == [
        f"corpus-index-corpus-index-{source}-800m-{slice}-chosen.pt"
        for source in ("cosmopedia-v2", "fineweb-edu") for slice in (5, 6)]
    unskipped, = corpus_index_steps([800], sources=("fineweb-edu",), skip={"cosmopedia-v2": 7108264})
    assert "for take in fineweb-edu; " in unskipped["command"][2]   # a source without a skip begins at its start


def test_a_source_that_runs_out_ends_its_slices_there_and_those_built_are_predicted_and_scored(tmp_path):
    step, = corpus_index_steps([800], slices=3, sources=("fineweb-edu", "cosmopedia-v2"))
    (tmp_path / ".venv" / "bin").mkdir(parents=True)
    (tmp_path / "point").mkdir()
    fake = tmp_path / ".venv" / "bin" / "python"   # cosmopedia-v2 holds enough for one slice and part of another
    fake.write_text('#!/bin/sh\necho "$@" >> calls.txt\n'
                    'case "$2" in corpus_index.py) shift 2; made=0; for directory in "$@"; do '
                    '[ "$directory" = --take ] && break; case "$directory" in *cosmopedia*-3) break;; esac; '
                    'mkdir -p "$directory"; echo "{}" > "$directory/corpus_index.json"; done;; '
                    'mixing.py) case "$3" in corpus-index) : > "point/corpus-index-$(basename "$6")-chosen.pt";; '
                    'esac;; esac\n')
    fake.chmod(0o755)
    subprocess.run(step["command"], cwd=tmp_path, check=True)
    calls = (tmp_path / "calls.txt").read_text().splitlines()
    predicted = [call.split()[-1] for call in calls if "mixing.py corpus-index" in call]
    assert predicted == [f"runs/corpus-index-{source}-800m{mark}" for source, marks in
                         (("fineweb-edu", ("", "-2", "-3")), ("cosmopedia-v2", ("", "-2"))) for mark in marks]
    assert calls[-1].split("--corpus-indexes ")[1].split(" --together")[0].split() == predicted
    assert len(list((tmp_path / "results" / "corpus-indexes-800m").iterdir())) == 5


def test_sources_joined_by_a_plus_make_one_corpus_index_of_the_size_of_each(tmp_path):
    step, = corpus_index_steps([800], sources=("fineweb-edu", "fineweb-edu+cosmopedia-v2"))
    (tmp_path / ".venv" / "bin").mkdir(parents=True)
    (tmp_path / "point").mkdir()
    fake = tmp_path / ".venv" / "bin" / "python"
    fake.write_text('#!/bin/sh\necho "$@" >> calls.txt\n'
                    'case "$2" in corpus_index.py) mkdir -p "$3"; echo "{}" > "$3/corpus_index.json";; '
                    'mixing.py) case "$3" in corpus-index) : > "point/corpus-index-$(basename "$6").pt";; '
                    'esac;; esac\n')
    fake.chmod(0o755)
    subprocess.run(step["command"], cwd=tmp_path, check=True)
    calls = (tmp_path / "calls.txt").read_text().splitlines()
    assert calls[0] == "-u corpus_index.py runs/corpus-index-fineweb-edu-800m --take fineweb-edu:800e6"
    assert calls[2] == ("-u corpus_index.py runs/corpus-index-fineweb-edu+cosmopedia-v2-800m "
                        "--take fineweb-edu:800e6 cosmopedia-v2:800e6")
    assert sorted(path.name for path in (tmp_path / "results" / "corpus-indexes-800m").iterdir()) == [
        "corpus-index-corpus-index-fineweb-edu+cosmopedia-v2-800m.pt", "corpus-index-corpus-index-fineweb-edu-800m.pt"]


def test_a_variant_learns_on_from_the_stored_checkpoint_and_its_last_point_is_measured(tmp_path):
    step, = variant_steps([("wide", ["--until", "26", "--corpus-indexes", "runs/later", "--points-only"])],
                          started=True)
    assert (step["name"], step["inputs"], step["outputs"]) == ("wide", [START], ["results/wide"])
    # run the step with a python that only records how it was called and leaves what the next call looks for
    (tmp_path / ".venv" / "bin").mkdir(parents=True)
    (tmp_path / "start").mkdir()
    (tmp_path / START).write_text("checkpoint")
    fake = tmp_path / ".venv" / "bin" / "python"
    fake.write_text('#!/bin/sh\necho "$@" >> calls.txt\n'
                    'case "$2" in learn.py) test -f "$4/checkpoint.pt" && mkdir -p "$4/points/00026.000h" '
                    '&& : > "$4/log.jsonl" && : > "$4/run.json" && : > "$4/points/00026.000h/scored.pt";; '
                    'mixing.py) case "$3" in record) : > "$4/mixing-selection.pt";; *) echo scored;; esac;; esac\n')
    fake.chmod(0o755)
    subprocess.run(step["command"], cwd=tmp_path, check=True)
    calls = (tmp_path / "calls.txt").read_text().splitlines()
    assert calls == [
        "-u learn.py --out runs/wide --until 26 --corpus-indexes runs/later --points-only",
        "-u mixing.py record runs/wide/points/00026.000h --corpus-indexes runs/later",
        f"-u mixing.py models wide=runs/wide/points/00026.000h/mixing-{SELECTION}.pt --plain "
        "--scores results/wide/scores.json"]
    kept = sorted(path.name for path in (tmp_path / "results" / "wide").iterdir())
    assert kept == ["log.jsonl", "mixing-selection.pt", "run.json", "scored.pt", "scores.txt"]
    assert (tmp_path / "results" / "wide" / "scores.txt").read_text() == "scored\n"
    assert not (tmp_path / "runs" / "wide").exists()
    fresh, = variant_steps([("small", ["--until", "2"])])
    assert fresh["inputs"] == [] and "checkpoint.pt" not in fresh["command"][2]


@pytest.fixture
def machine(tmp_path):
    """A directory to run steps in, with a python that only records how it was called and leaves what the next call
    looks for (learn.py fails when its arguments hold --fail), and a taskset that records the processors and runs the
    command. Returns the directory and the environment to run a step with."""
    (tmp_path / ".venv" / "bin").mkdir(parents=True)
    (tmp_path / "start").mkdir()
    (tmp_path / START).write_text("checkpoint")
    python = tmp_path / ".venv" / "bin" / "python"
    python.write_text('#!/bin/sh\necho "$@" >> calls.txt\n'
                      'case "$2" in learn.py) case "$*" in *--fail*) exit 1;; esac; '
                      'test -f "$4/checkpoint.pt" && mkdir -p "$4/points/00026.000h" '
                      '&& : > "$4/log.jsonl" && : > "$4/run.json" && : > "$4/points/00026.000h/scored.pt";; '
                      f'mixing.py) case "$3" in record) : > "$4/mixing-{SELECTION}.pt";; *) echo compared;; esac;; '
                      'esac\n')
    taskset = tmp_path / "bin" / "taskset"
    taskset.parent.mkdir()
    taskset.write_text('#!/bin/sh\necho "$2" >> processors.txt\nshift 2\nexec "$@"\n')
    for file in (python, taskset):
        file.chmod(0o755)
    return tmp_path, dict(os.environ, PATH=f"{tmp_path / 'bin'}:{os.environ['PATH']}")


def test_variants_at_once_run_as_one_step_each_on_two_processors_of_its_own_and_their_recordings_are_compared(
        machine):
    directory, environment = machine
    variants = [("base", ["--until", "26"]), ("wide", ["--until", "26", "--mix", "fineweb-edu:1"])]
    together, compare = variant_steps(variants, started=True, at_once=True, compare=[[]])
    assert (together["name"], together["inputs"], together["outputs"]) == \
        ("variants", [START], ["results/base", "results/wide"])
    recordings = [f"results/base/mixing-{SELECTION}.pt", f"results/wide/mixing-{SELECTION}.pt"]
    assert (compare["name"], compare["inputs"], compare["outputs"]) == ("compare", recordings, ["results/models.txt"])
    spec("pair", [together, compare], files=[dict(path=START, key="inputs/checkpoint.pt", sha256="0" * 64, bytes=1)])
    subprocess.run(together["command"], cwd=directory, env=environment, check=True)
    assert sorted((directory / "processors.txt").read_text().split()) == ["0,1", "2,3"]
    calls = (directory / "calls.txt").read_text().splitlines()
    assert "-u learn.py --out runs/base --until 26" in calls
    assert "-u learn.py --out runs/wide --until 26 --mix fineweb-edu:1" in calls
    for name in ("base", "wide"):
        kept = sorted(file.name for file in (directory / "results" / name).iterdir())
        assert kept == ["log.jsonl", f"mixing-{SELECTION}.pt", "output.txt", "run.json", "scored.pt", "scores.txt"]
    subprocess.run(compare["command"], cwd=directory, env=environment, check=True)
    assert (directory / "calls.txt").read_text().splitlines()[-1] == \
        f"-u mixing.py models base={recordings[0]} wide={recordings[1]} --mixers"
    assert (directory / "results" / "models.txt").read_text() == "compared\n---\n"


def test_several_comparisons_each_score_the_variants_that_they_name(machine):
    directory, environment = machine
    variants = [(name, ["--until", "26"]) for name in ("base", "prose", "code", "web")]
    *_, compare = variant_steps(variants, compare=[["base", "prose", "code"], ["base", "web", "code"]])
    assert compare["inputs"] == sorted(f"results/{name}/mixing-{SELECTION}.pt" for name in ("base", "prose", "code",
                                                                                             "web"))
    (directory / "results").mkdir()
    subprocess.run(compare["command"], cwd=directory, env=environment, check=True)
    calls = [call.split()[3:] for call in (directory / "calls.txt").read_text().splitlines()]
    assert [[entry.split("=")[0] for entry in call[:-1]] for call in calls] == [["base", "prose", "code"],
                                                                              ["base", "web", "code"]]
    assert (directory / "results" / "models.txt").read_text() == "compared\n---\ncompared\n---\n"
    with pytest.raises(ValueError, match="no variant is named wide"):
        variant_steps(variants, compare=[["base", "wide"]])


def test_a_variant_that_fails_among_those_at_once_is_marked_and_the_others_results_come_back(machine):
    directory, environment = machine
    together, = variant_steps([("base", ["--until", "26"]), ("broken", ["--fail"])], started=True, at_once=True)
    subprocess.run(together["command"], cwd=directory, env=environment, check=True)
    assert (directory / "results" / "base" / "scores.txt").exists()
    assert not (directory / "results" / "base" / "failed").exists()
    assert (directory / "results" / "broken" / "failed").read_text() == "1\n"
    assert (directory / "results" / "broken" / "output.txt").exists()


def test_a_configuration_is_scored_from_the_stores_recordings_with_the_saved_predictions_beside_them(machine):
    directory, environment = machine
    step, = configuration_steps(["base=in/base.pt", "prose=in/prose.pt"], ["in/web.pt", "in/code.pt"],
                                ["corpus index 1 0.75"], [0.05])
    assert (step["name"], step["inputs"], step["outputs"]) == \
        ("configuration", ["in/base.pt", "in/prose.pt", "in/web.pt", "in/code.pt"],
         ["results/configuration.txt", "results/configuration-rows.json", "results/configuration-scores.json"])
    files = [dict(path=path, key=f"inputs/{path}", sha256="0" * 64, bytes=1) for path in step["inputs"]]
    assert spec("configuration", [step], sources=(), files=files)["setup"][-1][-2:] == ["sync", "--frozen"]
    subprocess.run(step["command"], cwd=directory, env=environment, check=True)
    assert (directory / "calls.txt").read_text().splitlines() == [
        "-u mixing.py models base=in/base.pt prose=in/prose.pt --beside in/web.pt in/code.pt "
        "--predictors corpus index 1 0.75 --priors 0.05 --rows results/configuration-rows.json "
        "--scores results/configuration-scores.json"]
    assert (directory / "results" / "configuration.txt").read_text() == "compared\n"
    alone, = configuration_steps(["base=in/base.pt", "prose=in/prose.pt"])
    assert "--beside" not in alone["command"][2] and alone["inputs"] == ["in/base.pt", "in/prose.pt"]
    sliced, = configuration_steps(["base=in/base.pt"], ["in/web.pt", "in/web-2.pt"], merge=[2])
    assert "--beside in/web.pt in/web-2.pt --merge 2 --rows" in sliced["command"][2]
    uneven, = configuration_steps(["base=in/base.pt"], ["in/web.pt", "in/web-2.pt", "in/wiki.pt"], merge=[2, 1])
    assert "--beside in/web.pt in/web-2.pt in/wiki.pt --merge 2 1 --rows" in uneven["command"][2]
    # another grouping of the same files in a step of its own, with results of its own
    grouped, = configuration_steps(["base=in/base.pt"], ["in/web.pt", "in/web-2.pt", "in/wiki.pt"], merge=[3],
                                   name="configuration-2")
    assert (grouped["name"], grouped["outputs"]) == ("configuration-2", [
        "results/configuration-2.txt", "results/configuration-2-rows.json", "results/configuration-2-scores.json"])
    assert grouped["command"][2].endswith("--merge 3 --rows results/configuration-2-rows.json "
                                          "--scores results/configuration-2-scores.json > results/configuration-2.txt")
    held, = configuration_steps(["base=in/base.pt"], ["in/web.pt"], reserve=True)   # a milestone's check
    assert "models base=in/base.pt --beside in/web.pt --reserve --rows" in held["command"][2]
    assert "--reserve" not in sliced["command"][2]
    tried, = configuration_steps(["base=in/base.pt"], ["in/web.pt"], ["corpus index 1 0.75"], [0.01],
                                 added=["in/added/news.pt", "in/added/books.pt"])   # what each adds to the web
    assert tried["inputs"] == ["in/base.pt", "in/web.pt", "in/added/news.pt", "in/added/books.pt"]
    assert ("--beside in/web.pt --added in/added/news.pt in/added/books.pt --predictors 'corpus index 1 0.75' "
            "--priors 0.01 --rows") in tried["command"][2]


def test_a_variant_that_names_its_data_directory_is_measured_with_it(machine):
    directory, environment = machine
    step, = variant_steps([("large", ["--data", "data-32k", "--until", "2"])])
    subprocess.run(step["command"], cwd=directory, env=environment, check=False)
    calls = (directory / "calls.txt").read_text().splitlines()
    assert calls[0] == "-u learn.py --out runs/large --data data-32k --until 2"
    plain, = variant_steps([("small", ["--until", "2"])])
    assert "--data" not in plain["command"][2]
    assert step["command"][2].count("--data data-32k") == 3   # learning, the recording and its scoring


def test_the_reserve_is_recorded_only_when_asked_and_corpus_indexes_then_predict_it_unscored(machine):
    directory, environment = machine
    plain, = variant_steps([("base", ["--until", "26"])], started=True)
    assert "--reserve" not in plain["command"][2]
    step, = variant_steps([("base", ["--until", "26", "--corpus-indexes", "runs/later"])], started=True, reserve=True)
    subprocess.run(step["command"], cwd=directory, env=environment, check=True)
    calls = (directory / "calls.txt").read_text().splitlines()
    assert calls[1:3] == ["-u mixing.py record runs/base/points/00026.000h --corpus-indexes runs/later",
                          "-u mixing.py record runs/base/points/00026.000h --corpus-indexes runs/later --reserve"]
    indexed, = corpus_index_steps([800], reserve=True)
    assert indexed["inputs"] == [RECORDING, RESERVE_RECORDING] == [f"point/mixing-{SELECTION}.pt",
                                                                 f"point/mixing-{RESERVE}.pt"]
    command = indexed["command"][2]
    assert command.count("mixing.py corpus-index point --corpus-indexes $corpus_index --reserve") == 1
    assert command.count("--reserve") == 1  # predicted, and not scored
    assert corpus_index_steps([800])[0]["inputs"] == [RECORDING]


def test_a_run_of_corpus_indexes_indexes_the_sources_that_it_is_given():
    step, = corpus_index_steps([400], sources=["wikipedia", "pes2o"])
    command = step["command"][2]
    assert "for take in wikipedia pes2o;" in command and "fineweb-edu" not in command


def test_corpus_indexes_are_built_and_predict_with_the_tokenizer_of_the_data_directory_that_they_are_given(tmp_path):
    step, = corpus_index_steps([800], reserve=True, sources=("fineweb-edu",), data="data-16k")
    (tmp_path / ".venv" / "bin").mkdir(parents=True)
    (tmp_path / "point").mkdir()
    fake = tmp_path / ".venv" / "bin" / "python"
    fake.write_text('#!/bin/sh\necho "$@" >> calls.txt\n'
                    'case "$2" in corpus_index.py) mkdir -p "$3"; echo "{}" > "$3/corpus_index.json";; '
                    'mixing.py) case "$3" in corpus-index) : > "point/corpus-index-$(basename "$6")-chosen.pt";; '
                    'esac;; esac\n')
    fake.chmod(0o755)
    subprocess.run(step["command"], cwd=tmp_path, check=True)
    calls = (tmp_path / "calls.txt").read_text().splitlines()
    assert calls[:3] == [
        "-u corpus_index.py runs/corpus-index-fineweb-edu-800m --take fineweb-edu:800e6 --data data-16k",
        "-u mixing.py corpus-index point --corpus-indexes runs/corpus-index-fineweb-edu-800m --data data-16k",
        "-u mixing.py corpus-index point --corpus-indexes runs/corpus-index-fineweb-edu-800m --reserve --data data-16k"]
    assert len(calls) == 5 and all("--data data-16k" in call for call in calls[3:])   # scored alone and together
    assert "--data" not in corpus_index_steps([800], reserve=True)[0]["command"][2]


def test_stored_weights_are_recorded_again_on_the_selection_or_on_the_reserve(machine):
    directory, environment = machine
    (directory / "in").mkdir()
    (directory / "in" / "base.pt").write_text("weights")
    step, = weights_steps([("base", "in/base.pt")], reserve=True)
    assert (step["name"], step["inputs"], step["outputs"]) == ("base", ["in/base.pt"], ["results/base"])
    subprocess.run(step["command"], cwd=directory, env=environment, check=True)
    assert (directory / "calls.txt").read_text().splitlines() == [
        "-u mixing.py record runs/base/points/stored --reserve"]
    assert [file.name for file in (directory / "results" / "base").iterdir()] == [f"mixing-{SELECTION}.pt"]
    assert not (directory / "runs" / "base").exists()
    again, = weights_steps([("base", "in/base.pt")])
    assert "--reserve" not in again["command"][2]


def test_stored_weights_are_scored_while_they_learn_from_what_they_read_beside_their_own_recording(machine):
    directory, environment = machine
    (directory / "in").mkdir()
    (directory / "in" / "scored.pt").write_text("weights")
    (directory / "in" / "recording.pt").write_text("recording")
    step, = dynamic_steps("base", "in/scored.pt", "in/recording.pt", [1e-4, 3e-4], chunk=512)
    assert (step["inputs"], step["outputs"]) == (["in/scored.pt", "in/recording.pt"], ["results/base"])
    stored = "runs/base/points/stored"
    (directory / stored).mkdir(parents=True)
    for rate in ("0.0001", "0.0003"):   # what mixing.py dynamic leaves, which the fake python does not
        (directory / stored / f"mixing-dynamic-{rate}-chunk512-{SELECTION}.pt").write_text("recording")
    subprocess.run(step["command"], cwd=directory, env=environment, check=True)
    assert (directory / "calls.txt").read_text().splitlines() == [
        f"-u mixing.py dynamic {stored} --rates 0.0001 0.0003 --chunk 512",
        f"-u mixing.py models static={stored}/mixing-{SELECTION}.pt "
        f"dynamic-0.0001-chunk512={stored}/mixing-dynamic-0.0001-chunk512-{SELECTION}.pt "
        f"dynamic-0.0003-chunk512={stored}/mixing-dynamic-0.0003-chunk512-{SELECTION}.pt "
        "--plain --scores results/base/dynamic-scores.json"]
    assert sorted(file.name for file in (directory / "results" / "base").iterdir()) == [
        "dynamic.txt", f"mixing-dynamic-0.0001-chunk512-{SELECTION}.pt",
        f"mixing-dynamic-0.0003-chunk512-{SELECTION}.pt"]
    assert not (directory / "runs" / "base").exists()
    whole, = dynamic_steps("base", "in/scored.pt", "in/recording.pt", [1e-3])
    assert "--chunk" not in whole["command"][2] and "dynamic-0.001=" in whole["command"][2]
    assert "remember" not in whole["command"][2]
    remembering, = dynamic_steps("base", "in/scored.pt", "in/recording.pt", [1e-3], memory=4096)
    assert f"mixing.py remember {stored} --memory 4096 &&" in remembering["command"][2]
    assert f"remember-4096={stored}/mixing-remember-4096-{SELECTION}.pt --plain" in remembering["command"][2]
    assert f"cp {stored}/mixing-dynamic-*.pt {stored}/mixing-remember-*.pt results/base/" in remembering["command"][2]
