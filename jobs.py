"""A learn.py run as a job for job-runner, which rents a Hetzner Cloud server by the hour, carries the run to its end
and deletes the server.

    python jobs.py runs-remote/NAME -- --model hybrid --ngram-orders 2 3 --until 2 --cooldown 0.1

writes spec.json and code.tar.gz in runs-remote/NAME. The code is the committed tree with what git does not keep:
the native library, the tokenizer and the evaluation's selection. The server installs the locked environment with uv
and downloads the training data at its pinned revisions (sources.py); its check is the test suite; the run is learn.py
with the given arguments, and its log, its settings and its points' scores (not their weights) come back to the store
under runs/NAME in the bucket cpu-language-model.

`job-runner run DIRECTORY` carries it, given the store's key (AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY and
AWS_ENDPOINT_URL), the Hetzner Cloud token (HCLOUD_TOKEN) and the file holding the private half of the key that the
Hetzner project knows as dev-ovh-sg-servers (HETZNER_SSH_KEY_FILE).
"""
import argparse
import io
import json
import subprocess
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


def spec(name, learn_args, budget=2.0):
    """The run's spec.json: rent the machine, set it up, check it, and run learn.py into runs/NAME."""
    out = f"runs/{name}"
    return {
        "name": f"cpu-language-model-{name}",
        "provider": MACHINE,
        "store": {"kind": "r2", "bucket": BUCKET, "prefix": out},
        "code": {"path": "code.tar.gz"},
        "setup": [["bash", "-c", f"curl -LsSf https://astral.sh/uv/{UV}/install.sh | sh"],
                  ["/root/.local/bin/uv", "sync", "--frozen"]]
                 + [[".venv/bin/python", "sources.py", source, "--files", str(files)] for source, files in SOURCES],
        "check": [[".venv/bin/python", "-m", "pytest", "-q", "-x", "tests"]],
        "steps": [{"name": "learn", "command": [".venv/bin/python", "-u", "learn.py", "--out", out, *learn_args]},
                  {"name": "results", "command": ["bash", "-c", RESULTS.format(out=out)], "outputs": ["results"]}],
        "policy": {"budget": budget},
    }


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
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", type=Path, help="the run's directory; its name names the run")
    parser.add_argument("--budget", type=float, default=2.0, help="the most the run may spend on machines, in dollars")
    parser.add_argument("learn", nargs=argparse.REMAINDER, help="learn.py's arguments, after --")
    args = parser.parse_args()
    learn_args = args.learn[1:] if args.learn[:1] == ["--"] else args.learn
    args.directory.mkdir(parents=True, exist_ok=True)
    commit = write_code(args.directory / "code.tar.gz")
    (args.directory / "spec.json").write_text(
        json.dumps(spec(args.directory.name, learn_args, args.budget), indent=2) + "\n")
    print(json.dumps({"spec": str(args.directory / "spec.json"), "commit": commit, "learn": learn_args}))


if __name__ == "__main__":
    main()
