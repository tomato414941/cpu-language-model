"""The line's work as jobs for job-runner, which rents a Hetzner Cloud server by the hour, carries a run to its end
and deletes the server.

    python jobs.py runs-remote/NAME -- --model hybrid --ngram-orders 2 3 --until 2 --cooldown 0.1
    python jobs.py runs-remote/NAME --corpus-indexes 200 400 800 --recording KEY SHA256 BYTES --server-type cx53
    python jobs.py runs-remote/NAME --corpus-indexes 1600 --slices 4 --first-slice 5 --skip fineweb-edu:5385440 ...
    python jobs.py runs-remote/NAME --start KEY SHA256 BYTES --variant base "--until 26 ..." --variant wide "..."
    python jobs.py runs-remote/NAME --server-type cpx42 --at-once --compare --variant base "..." --variant wide "..."
    python jobs.py runs-remote/NAME ... --compare base prose code --compare base web wiki code   # two comparisons
    python jobs.py runs-remote/NAME --configuration base=in/base.pt prose=in/prose.pt --beside in/web.pt \
        --file in/base.pt KEY SHA256 BYTES --file in/prose.pt ... --file in/web.pt ...   # score what the store holds
    python jobs.py runs-remote/NAME --weights base=in/base.pt --file in/base.pt KEY SHA256 BYTES --reserve

write spec.json and code.tar.gz in runs-remote/NAME. The code is the committed tree with what git does not keep:
the native code, the tokenizer, the evaluation's selection, the part of Paloma's text that is read and what tells
the documents that overlap the evaluation. The server installs the locked environment with uv
and downloads the training data at its pinned revisions (sources.py); its check is the test suite. The first run is
learn.py with the given arguments, and its log, its settings and its points' scores (not their weights) come back to
the store under runs/NAME in the bucket cpu-language-model. The second measures corpus indexes (corpus_index.py) on
a point's recording (mixing.py record) that the store already holds under KEY: for each size, one corpus index of so
many million tokens of each source, scored each alone and all side by side, and the scores come back, one file for
each size. The third compares ways of learning on one machine: each variant learns with its own arguments of
learn.py, from the checkpoint that the store holds under KEY if --start names one, and its last point is measured:
its recording of the questions and of Paloma's text (mixing.py record), the recording's scores in the eleven
categories (the model by itself, and with what stands beside it under the mixing that goes on learning) and the
weights that it scored come back with its log and settings. With --at-once the variants run at the same time, each
on two processors of its own, as on the line's machine, so the rented machine needs two for each; with --compare the
variants' recordings are then scored side by side, the first against the others (mixing.py models): all the
variants, or those named, and --compare may be given several times. The fourth scores a configuration from files
that the store already holds: several models' recordings side by side, and again with saved predictions of the same
positions beside them (corpus indexes' predictions, for instance); the scores come back, as they are printed and as
a file of each set's, and each question's log-likelihood under each set. It trains nothing and downloads no training
data. The fifth records weights that the store holds (a point's scored weights, as a variant brings them back) again.

The reserve (evaluation.RESERVE and evaluation.TEXT_RESERVE) is recorded when --reserve asks: a variant's last point
on it as well, and stored weights on it instead of the selection. With --reserve-recording a run that measures corpus
indexes keeps their predictions of the reserve's positions too, unscored, so that no corpus index is built again for
a milestone. The reserve is scored by one thing alone: a configuration that --reserve asks for, of recordings and
predictions of the reserve, which is a milestone's check of what the selection has chosen.

`job-runner run DIRECTORY` carries a run, given the store's key (AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY and
AWS_ENDPOINT_URL), the Hetzner Cloud token (HCLOUD_TOKEN, which job-runner takes from its own .env, the one its
watcher runs with) and the file holding the private key whose public half the servers are given
(HETZNER_SSH_KEY_FILE).
"""
import argparse
import io
import json
import shlex
import subprocess
import sys
import tarfile
from pathlib import Path

from evaluation import OVERLAP, RESERVE, SELECTION, TEXT, TEXT_RESERVE

# the main line's machines' type and place, for comparable runs
MACHINE = {"kind": "hetzner", "server_type": "cx23", "location": "hel1", "image": "ubuntu-24.04"}
BUCKET = "cpu-language-model"
UV = "0.13.5"
SOURCES = (("fineweb-edu", 20), ("finemath-4plus", 4), ("common-pile", 2), ("cosmopedia-v2", 1),
           ("infiwebmath-4plus", 1))
# not in git, needed by runs: the native code, the tokenizer, what is measured on, and what tells the documents that
# overlap it, which no source hands out
BESIDE = ("native/libcpulm.so", "data/tokenizer/tokenizer.pkl", f"data/{SELECTION}", f"data/{TEXT}",
          f"data/{OVERLAP}")
RESERVED = (f"data/{RESERVE}", f"data/{TEXT_RESERVE}")  # the reserve, which goes with a run that records it
# The points' scores without their weights, gathered into results/ to come back to the store.
RESULTS = ("mkdir -p results/points && cp {out}/log.jsonl {out}/run.json results/ "
           "&& (cd {out}/points && find . -name '*.jsonl' -exec cp --parents {{}} ../../../results/points/ \\;)")


INDEX_SOURCES = ("fineweb-edu", "cosmopedia-v2", "finemath-4plus", "infiwebmath-4plus", "common-pile")
RECORDING = f"point/mixing-{SELECTION}.pt"  # where a run that measures corpus indexes finds its point's recording
RESERVE_RECORDING = f"point/mixing-{RESERVE}.pt"  # and a recording of the reserve, if it predicts that too
# Build a corpus index of each source and predict the recording's positions with it; then score the predictions, each
# corpus index alone and all of them side by side. The scores come back, and each corpus index's predictions, which
# can stand beside any models' recordings of the same positions later (mixing.py models --corpus-indexes).
# With several slices, a source has as many corpus indexes of the size, each of the documents after the one before,
# built together from one reading of the source and kept on disk until each has predicted; they are then scored side
# by side alone, not each by itself. A source that runs out ends its slices there: those built are the ones scored.
# The predictions of counting exactly, as mixing.py's EXACT_SETTINGS names them.
EXACT_PREDICTORS = ("exact corpus index 1 256", "exact corpus index 1 1024", "exact corpus index 1 4096",
                    "model+exact corpus index 1 256")
ALONE = (" && .venv/bin/python -u mixing.py score point --corpus-indexes $built{data} "
         "--predictors 'corpus index 1 0.75'{more} >> {scores}")
# Each source may come as SOURCE:DOCUMENTS, to begin after so many of its documents. With {data}, the corpus indexes
# are built and predict with the tokenizer of another data directory.
MEASURE = ("mkdir -p results && built= && for take in {sources}; do source=${{take%%:*}}; these=; "
           "for slice in {slices}; do these=\"$these runs/corpus-index-$source-{size}m$slice\"; done; "
           ".venv/bin/python -u corpus_index.py $these "
           "--take $(for part in ${{source//+/ }}; do echo $part:{size}e6${{take#$source}}; done){data} || exit 1; "
           "for corpus_index in $these; do [ -f $corpus_index/corpus_index.json ] || continue; "
           "built=\"$built $corpus_index\"; "
           ".venv/bin/python -u mixing.py corpus-index point --corpus-indexes $corpus_index{exact}{data}{reserve} "
           "&& cat $corpus_index/corpus_index.json >> {scores}{keep} && rm -f $corpus_index/*.bin || exit 1; "
           "done; done{alone} "
           "&& .venv/bin/python -u mixing.py score point --corpus-indexes $built --together{data} "
           "--predictors 'corpus index 1 0.75' 'model+corpus index 2 0.75'{more} --priors {priors} >> {scores} "
           "&& mkdir -p {predictions} && mv point/corpus-index-*.pt {predictions}/")


START = "start/checkpoint.pt"  # where a run of variants finds the checkpoint that they learn on from
# Learn, then measure the last point and keep what comes back; the run's own files go, to leave room for the next.
VARIANT = ("mkdir -p {out} results/{name}{start} "
           "&& .venv/bin/python -u learn.py --out {out} {learn} "
           "&& point=$(ls -d {out}/points/*h | sort | tail -n 1) "
           "&& .venv/bin/python -u mixing.py record $point{data}{indexes}{reserve} "
           "&& .venv/bin/python -u mixing.py models {name}=$point/mixing-{selection}.pt{data} --plain "
           "--scores results/{name}/scores.json > results/{name}/scores.txt "
           "&& cp $point/mixing-*.pt $point/scored.pt {out}/log.jsonl {out}/run.json results/{name}/ && rm -rf {out}")


def spec(name, steps, budget=2.0, machine=MACHINE, sources=SOURCES, files=()):
    """A run's spec.json: rent the machine, set it up with the sources' files, check it, and run the steps."""
    return {
        "name": f"cpu-language-model-{name}",
        "provider": machine,
        "store": {"kind": "r2", "bucket": BUCKET, "prefix": f"runs/{name}"},
        "code": {"path": "code.tar.gz"},
        "setup": [["bash", "-c", f"curl -LsSf https://astral.sh/uv/{UV}/install.sh | sh"],
                  ["/root/.local/bin/uv", "sync", "--frozen"]]
                 + [[".venv/bin/python", "sources.py", source, "--files", str(count)] for source, count in sources],
        "check": [[".venv/bin/python", "-m", "pytest", "-q", "-x", "tests"]],
        "files": list(files),
        "steps": steps,
        "policy": {"budget": budget},
    }


def learn_steps(name, learn_args):
    """Run learn.py into runs/NAME, then gather what comes back."""
    out = f"runs/{name}"
    return [{"name": "learn", "command": [".venv/bin/python", "-u", "learn.py", "--out", out, *learn_args]},
            {"name": "results", "command": ["bash", "-c", RESULTS.format(out=out)], "outputs": ["results"]}]


# What a corpus index keeps when it is kept (keep=True): its text, compressed, and what it took; the suffix array is
# sorted again from the text when it is needed (corpus_index.py), so it is not kept.
KEEP = (" && mkdir -p {texts}/$(basename $corpus_index) && zstd -q -3 -T0 $corpus_index/text.bin "
        "-o {texts}/$(basename $corpus_index)/text.bin.zst && cp $corpus_index/corpus_index.json "
        "{texts}/$(basename $corpus_index)/")


def corpus_index_steps(sizes, slices=1, reserve=False, sources=INDEX_SOURCES, exact=False, keep=False, skip=None,
                       first=1, data="data"):
    """For each size in millions of tokens, measure on the recording a corpus index of that size of each source, and
    bring back the scores and each corpus index's predictions of the recording's positions. With `slices`, each
    source has that many corpus indexes of the size, one after another in its documents, every one a predictor of
    its own; side by side they are scored at 0.05 and at 0.1 for each source's slices together. With `reserve`, each
    corpus index predicts the positions of the reserve's recording too, and those predictions come back unscored.
    With `exact`, the predictions also hold those of counting exactly (mixing.py corpus-index --exact). With `keep`,
    each corpus index's text comes back too, compressed (KEEP), so that it can be indexed again without reading its
    sources. With `skip` ({source: documents}), a source begins after so many of its documents, where earlier
    slices of it ended, and its slices are numbered from `first` on, after theirs. A source that runs out has fewer
    slices: those that it filled. A source may be several joined by '+': one corpus index of so many tokens of each of
    them (fineweb-edu+cosmopedia-v2), with no skip. With `data`, another data directory than data: the corpus indexes
    are built from its sources with its tokenizer, and predict with it, so the recordings must be of that tokenizer."""
    skip = skip or {}
    counting = " --exact" if exact else ""
    using = "" if data == "data" else f" --data {data}"
    also = (f" && .venv/bin/python -u mixing.py corpus-index point --corpus-indexes $corpus_index --reserve{counting}"
            f"{using}") if reserve else ""
    more = "".join(f" '{name}'" for name in EXACT_PREDICTORS) if exact else ""
    steps = []
    marks = ["" if slice == 1 else f"-{slice}" for slice in range(first, first + slices)]
    for size in sizes:
        scores, predictions = f"results/corpus-indexes-{size}m.txt", f"results/corpus-indexes-{size}m"
        priors = "0.05" if slices == 1 else f"{0.05 / slices:g} {0.1 / slices:g}"
        alone = ALONE.format(scores=scores, more=more, data=using) if slices == 1 else ""
        texts = f"results/corpus-index-texts-{size}m"
        steps.append({"name": f"corpus-indexes-{size}m", "inputs": [RECORDING] + [RESERVE_RECORDING] * reserve,
                      "outputs": [scores, predictions] + [texts] * keep,
                      "command": ["bash", "-c", MEASURE.format(
                          sources=" ".join(f"{source}:{skip[source]}" if skip.get(source) else source
                                           for source in sources),
                          size=size, scores=scores, predictions=predictions,
                          priors=priors, alone=alone, reserve=also, exact=counting, data=using,
                          more=more, keep=KEEP.format(texts=texts) if keep else "",
                          slices=" ".join(f"'{mark}'" for mark in marks))]})
    return steps


# Corpus indexes made again from kept texts (KEEP) instead of their sources, each predicting the recording's positions
# at several numbers of samples, then scored side by side at each number; the predictions take the time they print.
# mixing.py names a corpus index's predictions by its samples when they are not the default, and finds them again
# by the same --samples.
KEPT = ("mkdir -p results && for name in {names}; do "
        ".venv/bin/python -u corpus_index.py runs/$name --from-kept kept/$name || exit 1; "
        "for samples in {samples}; do "
        ".venv/bin/python -u mixing.py corpus-index point --corpus-indexes runs/$name --samples $samples "
        "|| exit 1; done; {reserve}rm -f runs/$name/*.bin; done "
        "&& for samples in {samples}; do echo \"== samples $samples\" >> {scores} "
        "&& .venv/bin/python -u mixing.py score point --corpus-indexes "
        "$(for name in {names}; do printf 'runs/%s ' $name; done) --samples $samples --together "
        "--predictors 'corpus index 1 0.75' --priors {priors} >> {scores} || exit 1; done "
        "&& mkdir -p {predictions} && mv point/corpus-index-*.pt {predictions}/")


def kept_steps(names, samples=(256,), priors=(0.05,), reserve=False):
    """One step that makes the corpus indexes `names` again from their kept texts (kept/NAME/text.bin.zst and
    corpus_index.json among the job's files) and scores them side by side beside the recording at each number of
    `samples`; the scores come back, and the predictions. With `reserve`, each also predicts the positions of the
    reserve's recording, and those predictions come back unscored."""
    scores, predictions = "results/kept-indexes.txt", "results/kept-indexes"
    inputs = [RECORDING] + [RESERVE_RECORDING] * reserve + [f"kept/{name}/{file}" for name in names
                                                            for file in ("text.bin.zst", "corpus_index.json")]
    also = ".venv/bin/python -u mixing.py corpus-index point --corpus-indexes runs/$name --reserve || exit 1; " \
        if reserve else ""
    return [{"name": "kept-indexes", "inputs": inputs, "outputs": [scores, predictions],
             "command": ["bash", "-c", KEPT.format(names=" ".join(names), samples=" ".join(map(str, samples)),
                                                   priors=" ".join(f"{prior:g}" for prior in priors),
                                                   scores=scores, predictions=predictions, reserve=also)]}]


def kept_files(record, names):
    """The job's files of the kept texts of corpus indexes `names`, from the record (record.json) of the job that kept
    them (jobs.py --keep): each kept/NAME/text.bin.zst and kept/NAME/corpus_index.json, by its key, SHA-256 and size."""
    outputs = json.loads(Path(record).read_text())["outputs"]
    files = []
    for name in names:
        for file in ("text.bin.zst", "corpus_index.json"):
            found = [entry for path, entry in outputs.items() if path.endswith(f"/{name}/{file}")]
            if len(found) != 1:
                raise ValueError(f"the record keeps {len(found)} files {name}/{file}")
            files.append(dict(path=f"kept/{name}/{file}", key=found[0]["key"], sha256=found[0]["sha256"],
                              bytes=found[0]["bytes"]))
    return files


# Several models' stored recordings side by side, and again with stored predictions beside them.
CONFIGURATION = ("mkdir -p results && .venv/bin/python -u mixing.py models {models}{beside}{reserve} "
                 "--rows results/{name}-rows.json --scores results/{name}-scores.json > results/{name}.txt")


def configuration_steps(models, beside=(), predictors=(), priors=(), merge=(1,), reserve=False, added=(),
                        name="configuration"):
    """One step that scores a configuration: the models' recordings (each LABEL=PATH) side by side, and with the
    saved predictions `beside` them (those of `predictors`, at each of `priors`; with `merge`, every so many in a
    row read as one corpus index's, or so many for each corpus index in turn). With `added`, also with each of those
    saved predictions added to them in turn, and with all of them: what each adds to the configuration. With
    `reserve`, the recordings and the predictions are of the reserve, and it is scored. The step reads every path;
    `name` names it and its results (results/NAME.txt), so that one job may score several groupings of `beside`."""
    extra = ""
    if beside or added:
        extra = " --beside " + shlex.join(beside) if beside else ""
        extra += " --added " + shlex.join(added) if added else ""
        extra += " --predictors " + shlex.join(predictors) if predictors else ""
        extra += " --priors " + " ".join(f"{prior:g}" for prior in priors) if priors else ""
        extra += " --merge " + " ".join(map(str, merge)) if list(merge) != [1] else ""
    return [{"name": name,
             "inputs": [entry.split("=", 1)[1] for entry in models] + list(beside) + list(added),
             "outputs": [f"results/{name}.txt", f"results/{name}-rows.json", f"results/{name}-scores.json"],
             "command": ["bash", "-c", CONFIGURATION.format(models=shlex.join(models), beside=extra, name=name,
                                                            reserve=" --reserve" if reserve else "")]}]


PROCESSORS = 2  # those that a variant runs on when several run at once: as many as the line's machine has
# Several variants at the same time, each kept to processors of its own, its output beside its results. A variant
# that fails leaves the file `failed` in its results, and the others' results come back all the same.
AT_ONCE = ("(taskset -c {processors} bash -c {command} > results/{name}/output.txt 2>&1 "
           "|| echo $? > results/{name}/failed) & ")
# Some variants' recordings side by side: each model alone, the others together, and all of them, the sets of
# several models under several mixers.
COMPARE = (".venv/bin/python -u mixing.py models {recordings} --mixers >> results/models.txt "
           "&& echo --- >> results/models.txt")


# Record stored weights again: a point's scored weights, put where a point keeps them.
WEIGHTS = ("mkdir -p runs/{name}/points/stored results/{name} && cp {path} runs/{name}/points/stored/scored.pt "
           "&& .venv/bin/python -u mixing.py record runs/{name}/points/stored{reserve} "
           "&& cp runs/{name}/points/stored/mixing-*.pt results/{name}/ && rm -rf runs/{name}")


DYNAMIC = ("mkdir -p runs/{name}/points/stored results/{name} && cp {weights} runs/{name}/points/stored/scored.pt "
           "&& cp {recording} runs/{name}/points/stored/mixing-{selection}.pt "
           "&& .venv/bin/python -u mixing.py dynamic runs/{name}/points/stored --rates {rates}{chunk}{remember} "
           "&& .venv/bin/python -u mixing.py models {models} --plain --scores results/{name}/dynamic-scores.json "
           "> results/{name}/dynamic.txt "
           "&& cp runs/{name}/points/stored/mixing-dynamic-*.pt {kept}results/{name}/ && rm -rf runs/{name}")


def dynamic_steps(name, weights, recording, rates, chunk=None, memory=None):
    """One step that scores stored weights while they learn from what they read (mixing.py dynamic): from the point's
    scored weights and its recording (paths of --files), a recording at each of the learning `rates` (after each
    row, or after every `chunk` positions of one), and with `memory` one whose caches remember that many positions
    of a document's earlier rows (mixing.py remember), scored beside the recording that they came from; the scores
    and the new recordings come back."""
    pieces = "" if chunk is None else f"-chunk{chunk}"
    stored = f"runs/{name}/points/stored"
    models = [f"static={stored}/mixing-{SELECTION}.pt"] + [
        f"dynamic-{rate:g}{pieces}={stored}/mixing-dynamic-{rate:g}{pieces}-{SELECTION}.pt" for rate in rates]
    if memory:
        models.append(f"remember-{memory}={stored}/mixing-remember-{memory}-{SELECTION}.pt")
    remember = (f" && .venv/bin/python -u mixing.py remember {stored} --memory {memory}" if memory else "")
    return [{"name": name, "inputs": [weights, recording], "outputs": [f"results/{name}"],
             "command": ["bash", "-c", DYNAMIC.format(
                 name=name, weights=shlex.quote(weights), recording=shlex.quote(recording), selection=SELECTION,
                 rates=" ".join(f"{rate:g}" for rate in rates), chunk="" if chunk is None else f" --chunk {chunk}",
                 remember=remember, models=" ".join(models),
                 kept=f"{stored}/mixing-remember-*.pt " if memory else "")]}]


def weights_steps(weights, reserve=False):
    """One step for each of the stored weights, a (name, path): record them on the selection, or with `reserve` on
    the reserve instead, and bring the recording back."""
    return [{"name": name, "inputs": [path], "outputs": [f"results/{name}"],
             "command": ["bash", "-c", WEIGHTS.format(name=name, path=shlex.quote(path),
                                                       reserve=" --reserve" if reserve else "")]}
            for name, path in weights]


def variant_steps(variants, started=False, at_once=False, compare=(), reserve=False):
    """One step for each variant, a (name, learn.py's arguments): learn, from the stored checkpoint if `started`,
    and measure the last point. The corpus indexes that a variant learns beside are its parts again when it is
    measured, with the data directory that it learned from if it names one (--data: its tokenizer). With `at_once`
    the variants are one step that runs them at the same time, each on PROCESSORS
    processors of its own; one that fails does not stop the others, and is marked in its results. `compare` lists
    comparisons, each the names of the variants whose recordings a last step scores side by side (none: all the
    variants). With `reserve`, each variant's last point is recorded on the reserve as well."""
    steps = []
    for name, learn_args in variants:
        indexes = []
        if "--corpus-indexes" in learn_args:
            for value in learn_args[learn_args.index("--corpus-indexes") + 1:]:
                if value.startswith("--"):
                    break
                indexes.append(value)
        # the variant's own data directory, which holds its tokenizer, is its measuring's too
        data = f" --data {shlex.quote(learn_args[learn_args.index('--data') + 1])}" if "--data" in learn_args else ""
        measured = "".join(f" {part}" for part in (["--corpus-indexes", *indexes] if indexes else []))
        again = f" && .venv/bin/python -u mixing.py record $point{data}{measured} --reserve" if reserve else ""
        command = VARIANT.format(out=f"runs/{name}", name=name, learn=shlex.join(learn_args), data=data,
                                 selection=SELECTION, reserve=again,
                                 start=f" && cp {START} runs/{name}/checkpoint.pt" if started else "",
                                 indexes=measured)
        steps.append({"name": name, "inputs": [START] if started else [], "outputs": [f"results/{name}"],
                      "command": ["bash", "-c", command]})
    if at_once:
        outputs = [output for step in steps for output in step["outputs"]]
        each = "".join(AT_ONCE.format(
            name=step["name"], command=shlex.quote(step["command"][2]),
            processors=",".join(str(index * PROCESSORS + own) for own in range(PROCESSORS)))
            for index, step in enumerate(steps))
        command = f"mkdir -p {' '.join(outputs)}; {each}wait"
        steps = [{"name": "variants", "inputs": [START] if started else [], "outputs": outputs,
                  "command": ["bash", "-c", command]}]
    if compare:
        recordings = {name: f"results/{name}/mixing-{SELECTION}.pt" for name, _ in variants}
        sets = [names or list(recordings) for names in compare]
        unknown = sorted({name for names in sets for name in names} - set(recordings))
        if unknown:
            raise ValueError(f"no variant is named {', '.join(unknown)}")
        commands = [COMPARE.format(recordings=" ".join(f"{name}={recordings[name]}" for name in names))
                    for names in sets]
        steps.append({"name": "compare", "inputs": sorted({recordings[name] for names in sets for name in names}),
                      "outputs": ["results/models.txt"],
                      "command": ["bash", "-c", "rm -f results/models.txt; " + " && ".join(commands)]})
    return steps


def write_code(path, beside=BESIDE):
    """The committed tree, its commit's short hash as COMMIT, and the files `beside`, as a gzipped tar."""
    if subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True,
                      check=True).stdout.strip():
        raise SystemExit("commit the changes first: the run takes the committed tree")
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True)
    tree = subprocess.run(["git", "archive", "--format=tar", "HEAD"], capture_output=True, check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(tree)) as committed, tarfile.open(path, "w:gz") as code:
        for member in committed.getmembers():
            code.addfile(member, committed.extractfile(member) if member.isfile() else None)
        stamp = tarfile.TarInfo("COMMIT")
        stamp.size = len(commit.stdout)
        code.addfile(stamp, io.BytesIO(commit.stdout.encode()))
        for item in beside:
            code.add(item)
    return commit.stdout.strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     usage="%(prog)s DIRECTORY [options] [-- LEARN.PY'S ARGUMENTS]")
    parser.add_argument("directory", type=Path, help="the run's directory; its name names the run")
    parser.add_argument("--budget", type=float, default=2.0, help="the most the run may spend on machines, in dollars")
    parser.add_argument("--server-type", default=MACHINE["server_type"], help="the Hetzner Cloud server type to rent")
    parser.add_argument("--sources", nargs="*", metavar="SOURCE:FILES", default=None,
                        help="the files to download of each source (default: "
                             + " ".join(f"{source}:{count}" for source, count in SOURCES) + ")")
    parser.add_argument("--corpus-indexes", type=int, nargs="+", metavar="MILLIONS",
                        help="measure corpus indexes of so many million tokens of each source, instead of running "
                             "learn.py")
    parser.add_argument("--index-sources", nargs="+", default=list(INDEX_SOURCES), metavar="SOURCE",
                        help="for --corpus-indexes: the sources to index, each by itself, or several joined by + "
                             "in one corpus index of the size's tokens of each (default: "
                             + " ".join(INDEX_SOURCES) + ")")
    parser.add_argument("--kept", nargs="+", default=None, metavar="NAME",
                        help="make these corpus indexes again from the texts that a job kept (--keep), instead of "
                             "reading sources, and score them beside --recording at each of --samples")
    parser.add_argument("--kept-record", default=None, metavar="RECORD",
                        help="for --kept: the record.json of the job that kept the texts")
    parser.add_argument("--samples", type=int, nargs="+", default=[256],
                        help="for --kept: the numbers of occurrences counted per order to compare")
    parser.add_argument("--keep", action="store_true",
                        help="for --corpus-indexes: bring back each corpus index's text, compressed, to index again")
    parser.add_argument("--exact", action="store_true",
                        help="for --corpus-indexes: the predictions also hold those of counting exactly")
    parser.add_argument("--slices", type=int, default=1,
                        help="for --corpus-indexes: so many corpus indexes of each size for each source, one after "
                             "another in its documents, or fewer if it runs out (a corpus index holds at most 2^31 "
                             "tokens)")
    parser.add_argument("--skip", nargs="+", default=[], metavar="SOURCE:DOCUMENTS",
                        help="for --corpus-indexes: begin a source after so many of its documents, where the slices "
                             "that an earlier job built ended (the skipped and taken documents of their last "
                             "corpus_index.json)")
    parser.add_argument("--first-slice", type=int, default=1,
                        help="for --corpus-indexes: number the slices from this one on, after an earlier job's")
    parser.add_argument("--recording", nargs=3, metavar=("KEY", "SHA256", "BYTES"),
                        help="the store's key of the point's recording that the corpus indexes are measured on")
    parser.add_argument("--data", default="data", metavar="DIRECTORY",
                        help="for --corpus-indexes: the data directory whose sources and tokenizer the corpus indexes "
                             "are built from and predict with (default: data); give its tokenizer with --file and "
                             "make it with --setup")
    parser.add_argument("--variant", nargs=2, action="append", metavar=("NAME", "ARGUMENTS"),
                        help="learn with these arguments of learn.py, given as one string, and measure the last "
                             "point; several variants run in turn on the one machine")
    parser.add_argument("--start", nargs=3, metavar=("KEY", "SHA256", "BYTES"),
                        help="the store's key of the checkpoint that the variants learn on from")
    parser.add_argument("--file", nargs=4, action="append", default=[], metavar=("PATH", "KEY", "SHA256", "BYTES"),
                        help="a file of the store that the variants or the configuration read, put at PATH before "
                             "they run")
    parser.add_argument("--configuration", nargs="+", metavar="LABEL=PATH",
                        help="score these models' recordings side by side (each a --file's PATH), instead of running "
                             "learn.py")
    parser.add_argument("--beside", nargs="+", default=[], metavar="PATH",
                        help="for --configuration: saved predictions to score beside each set of models (each a "
                             "--file's PATH)")
    parser.add_argument("--added", nargs="+", default=[], metavar="PATH",
                        help="for --configuration: saved predictions to add to --beside one at a time, and all "
                             "together, to see what each adds (each a --file's PATH, named by its file's name)")
    parser.add_argument("--predictors", nargs="+", default=["corpus index 1 0.75"],
                        help="for --configuration: the saved predictions' predictors to score")
    parser.add_argument("--priors", type=float, nargs="+", default=[0.05],
                        help="for --configuration: the prior weights to score each saved prediction at")
    parser.add_argument("--merge", type=int, nargs="+", action="append", default=None, metavar="SLICES",
                        help="for --configuration: every so many of --beside in a row are slices of one corpus "
                             "index, read as one; several numbers give each corpus index's slices in turn, and "
                             "a negative one leaves so many out; given "
                             "again, the configuration is scored again under each grouping, in a step of its own "
                             "(results/configuration-2.txt, ...)")
    parser.add_argument("--weights", nargs="+", metavar="NAME=PATH",
                        help="record these stored weights again (each a --file's PATH, a point's scored weights), "
                             "instead of running learn.py")
    parser.add_argument("--dynamic", nargs=3, metavar=("NAME", "WEIGHTS", "RECORDING"),
                        help="score stored weights while they learn from what they read: a point's scored weights "
                             "and its recording (each a --file's PATH), at each of --rates, instead of running "
                             "learn.py")
    parser.add_argument("--rates", type=float, nargs="+", default=[1e-4, 3e-4, 1e-3],
                        help="for --dynamic: the learning rates")
    parser.add_argument("--chunk", type=int, default=None,
                        help="for --dynamic: learn after every so many positions of a row (default: after each row)")
    parser.add_argument("--memory", type=int, default=None,
                        help="for --dynamic: also score caches that remember so many positions of a document's "
                             "earlier rows")
    parser.add_argument("--reserve", action="store_true",
                        help="record the reserve: each variant's last point on it as well, or the --weights on it "
                             "instead of the selection; with --configuration, score the reserve from its recordings")
    parser.add_argument("--reserve-recording", nargs=3, metavar=("KEY", "SHA256", "BYTES"),
                        help="for --corpus-indexes: the store's key of a recording of the reserve, whose positions "
                             "the corpus indexes then predict too")
    parser.add_argument("--setup", action="append", default=[], metavar="COMMAND",
                        help="a shell command to run on the machine after the usual setup")
    parser.add_argument("--at-once", action="store_true",
                        help="run the variants at the same time, each on two processors of its own")
    parser.add_argument("--compare", nargs="*", action="append", metavar="NAME",
                        help="score the recordings of these variants (all of them, if none is named) side by side, "
                             "the first against the others; give it again for another comparison")
    argv = sys.argv[1:]  # learn.py's arguments follow a --, the rest is this script's
    cut = argv.index("--") if "--" in argv else len(argv)
    args, learn_args = parser.parse_args(argv[:cut]), argv[cut + 1:]
    name = args.directory.name
    sources = SOURCES if args.sources is None else tuple(
        (source, int(count)) for source, count in (item.split(":") for item in args.sources))
    stored = [dict(path=path, key=key, sha256=sha256, bytes=int(size)) for path, key, sha256, size in args.file]
    if args.configuration:
        if learn_args or args.variant or args.corpus_indexes:
            parser.error("--configuration scores stored files alone")
        files = stored
        steps = [step for number, merge in enumerate(args.merge or [[1]], 1)
                 for step in configuration_steps(args.configuration, args.beside, args.predictors, args.priors, merge,
                                                 args.reserve, args.added,
                                                 "configuration" if number == 1 else f"configuration-{number}")]
        missing = [path for path in steps[0]["inputs"] if path not in {file["path"] for file in files}]
        if missing:
            parser.error("no --file gives " + ", ".join(missing))
        sources = () if args.sources is None else sources  # nothing learns: no training data is read
    elif args.dynamic:
        if learn_args or args.variant or args.corpus_indexes or args.weights:
            parser.error("--dynamic scores stored files alone")
        steps, files = dynamic_steps(*args.dynamic, args.rates, args.chunk, args.memory), stored
        missing = [path for path in steps[0]["inputs"] if path not in {file["path"] for file in files}]
        if missing:
            parser.error("no --file gives " + ", ".join(missing))
        sources = () if args.sources is None else sources  # nothing learns from the training data
    elif args.weights:
        if learn_args or args.variant or args.corpus_indexes:
            parser.error("--weights records stored files alone")
        steps, files = weights_steps([entry.split("=", 1) for entry in args.weights], args.reserve), stored
        missing = [step["inputs"][0] for step in steps if step["inputs"][0] not in {file["path"] for file in files}]
        if missing:
            parser.error("no --file gives " + ", ".join(missing))
        sources = () if args.sources is None else sources  # nothing learns: no training data is read
    elif args.kept:
        if not args.recording or not args.kept_record or learn_args:
            parser.error("--kept needs --recording and --kept-record, and takes no arguments of learn.py")
        key, sha256, size = args.recording
        steps = kept_steps(args.kept, args.samples, args.priors, bool(args.reserve_recording))
        files = [dict(path=RECORDING, key=key, sha256=sha256, bytes=int(size))] + kept_files(args.kept_record,
                                                                                            args.kept)
        if args.reserve_recording:
            key, sha256, size = args.reserve_recording
            files.append(dict(path=RESERVE_RECORDING, key=key, sha256=sha256, bytes=int(size)))
        sources = () if args.sources is None else sources  # the texts are kept: no source is read
    elif args.corpus_indexes:
        if not args.recording or learn_args:
            parser.error("--corpus-indexes needs --recording, and takes no arguments of learn.py")
        key, sha256, size = args.recording
        skip = {source: int(float(documents)) for source, documents in (entry.split(":") for entry in args.skip)}
        unknown = sorted(set(skip) - {source for source in args.index_sources if "+" not in source})
        if unknown:
            parser.error(f"--skip names sources that are not indexed by themselves: {' '.join(unknown)}")
        steps = corpus_index_steps(args.corpus_indexes, args.slices, bool(args.reserve_recording),
                                   args.index_sources, args.exact, args.keep, skip, args.first_slice, args.data)
        files = [dict(path=RECORDING, key=key, sha256=sha256, bytes=int(size))]
        if args.reserve_recording:
            key, sha256, size = args.reserve_recording
            files.append(dict(path=RESERVE_RECORDING, key=key, sha256=sha256, bytes=int(size)))
        files += stored  # another data directory's tokenizer, for one
        for step in steps:
            step["inputs"] = [*step["inputs"], *(path for path, *_ in args.file)]
    elif args.variant:
        if learn_args:
            parser.error("--variant takes learn.py's arguments itself")
        steps = variant_steps([(variant, shlex.split(text)) for variant, text in args.variant], bool(args.start),
                              args.at_once, args.compare or (), args.reserve)
        files = [dict(path=START, key=args.start[0], sha256=args.start[1], bytes=int(args.start[2]))] \
            if args.start else []
        files += stored
        for step in steps:  # every step that learns reads the files
            if step["name"] != "compare":
                step["inputs"] = [*step["inputs"], *(path for path, *_ in args.file)]
    else:
        steps, files = learn_steps(name, learn_args), []
    args.directory.mkdir(parents=True, exist_ok=True)
    reserved = args.reserve or bool(args.reserve_recording)
    commit = write_code(args.directory / "code.tar.gz", BESIDE + RESERVED * reserved)
    value = spec(name, steps, args.budget, dict(MACHINE, server_type=args.server_type), sources, files)
    value["setup"] += [["bash", "-c", command] for command in args.setup]
    (args.directory / "spec.json").write_text(json.dumps(value, indent=2) + "\n")
    print(json.dumps({"spec": str(args.directory / "spec.json"), "commit": commit,
                      "steps": [step["name"] for step in steps]}))


if __name__ == "__main__":
    main()
