"""The line's work as jobs for job-runner, which rents a Hetzner Cloud server by the hour, carries a run to its end
and deletes the server.

    python jobs.py runs-remote/NAME -- --model hybrid --ngram-orders 2 3 --until 2 --cooldown 0.1
    python jobs.py runs-remote/NAME --libraries 400 800 1600 --recording KEY SHA256 BYTES --server-type cx53

write spec.json and code.tar.gz in runs-remote/NAME. The code is the committed tree with what git does not keep:
the native library, the tokenizer and the evaluation's selection. The server installs the locked environment with uv
and downloads the training data at its pinned revisions (sources.py); its check is the test suite. The first run is
learn.py with the given arguments, and its log, its settings and its points' scores (not their weights) come back to
the store under runs/NAME in the bucket cpu-language-model. The second measures libraries (library.py) of so many
million tokens each on a point's recording (mixing.py record) that the store already holds under KEY, and its scores
come back, one file for each library.

`job-runner run DIRECTORY` carries a run, given the store's key (AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY and
AWS_ENDPOINT_URL), the Hetzner Cloud token (HCLOUD_TOKEN, which job-runner's own .env can give) and the file holding
the private half of the key that the Hetzner project knows as dev-ovh-sg-servers (HETZNER_SSH_KEY_FILE).
"""
import argparse
import io
import json
import subprocess
import sys
import tarfile
from pathlib import Path

from olmes import SELECTION

MACHINE = {"kind": "hetzner", "server_type": "cx23", "location": "hel1", "image": "ubuntu-24.04",
           "ssh_key": "dev-ovh-sg-servers"}  # the main line's machines' type and place, for comparable runs
BUCKET = "cpu-language-model"
UV = "0.13.5"
SOURCES = (("fineweb-edu", 20), ("finemath-4plus", 4), ("common-pile", 2), ("cosmopedia-v2", 1),
           ("infiwebmath-4plus", 1))
BESIDE = ("native/libcpulm.so", "data/tokenizer/tokenizer.pkl", f"data/{SELECTION}")  # not in git, needed by runs
# The points' scores without their weights, gathered into results/ to come back to the store.
RESULTS = ("mkdir -p results/points && cp {out}/log.jsonl {out}/run.json results/ "
           "&& (cd {out}/points && find . -name '*.jsonl' -exec cp --parents {{}} ../../../results/points/ \\;)")


MIX = (("fineweb-edu", 2), ("cosmopedia-v2", 2), ("finemath-4plus", 1), ("infiwebmath-4plus", 1), ("common-pile", 2))
RECORDING = f"point/mixing-{SELECTION}.pt"  # where a library run reads its point's recording
# Index a library, read the recording with it, score the readings, and keep the scores alone.
LIBRARY = ("mkdir -p results && .venv/bin/python -u library.py {library} --take {takes} "
           "&& .venv/bin/python -u mixing.py library point --libraries {library} "
           "&& .venv/bin/python -u mixing.py score point --libraries {library} > {scores} "
           "&& cat {library}/library.json >> {scores} && rm -rf {library} point/library-*.pt")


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


def library_steps(sizes):
    """For each size in millions of tokens, measure a library of the training mix's shares on the recording."""
    steps, shares = [], sum(share for _, share in MIX)
    for size in sizes:
        takes = " ".join(f"{source}:{size * share * 1000000 // shares}" for source, share in MIX)
        scores = f"results/library-{size}m.txt"
        steps.append({"name": f"library-{size}m", "inputs": [RECORDING], "outputs": [scores], "command": [
            "bash", "-c", LIBRARY.format(library=f"runs/library-{size}m", takes=takes, scores=scores)]})
    return steps


def write_code(path):
    """The committed tree, its commit's short hash as COMMIT, and the files of BESIDE, as a gzipped tar."""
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
        for item in BESIDE:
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
    parser.add_argument("--libraries", type=int, nargs="+", metavar="MILLIONS",
                        help="measure libraries of so many million tokens each, instead of running learn.py")
    parser.add_argument("--recording", nargs=3, metavar=("KEY", "SHA256", "BYTES"),
                        help="the store's key of the point's recording that the libraries are measured on")
    argv = sys.argv[1:]  # learn.py's arguments follow a --, the rest is this script's
    cut = argv.index("--") if "--" in argv else len(argv)
    args, learn_args = parser.parse_args(argv[:cut]), argv[cut + 1:]
    name = args.directory.name
    sources = SOURCES if args.sources is None else tuple(
        (source, int(count)) for source, count in (item.split(":") for item in args.sources))
    if args.libraries:
        if not args.recording or learn_args:
            parser.error("--libraries needs --recording, and takes no arguments of learn.py")
        key, sha256, size = args.recording
        steps, files = library_steps(args.libraries), [dict(path=RECORDING, key=key, sha256=sha256, bytes=int(size))]
    else:
        steps, files = learn_steps(name, learn_args), []
    args.directory.mkdir(parents=True, exist_ok=True)
    commit = write_code(args.directory / "code.tar.gz")
    value = spec(name, steps, args.budget, dict(MACHINE, server_type=args.server_type), sources, files)
    (args.directory / "spec.json").write_text(json.dumps(value, indent=2) + "\n")
    print(json.dumps({"spec": str(args.directory / "spec.json"), "commit": commit,
                      "steps": [step["name"] for step in steps]}))


if __name__ == "__main__":
    main()
