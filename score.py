"""Score a measured point of a run again, on the line's OLMES selection or another one (olmes.py).

A point is a directory that learn.py keeps under its run's points/: scored.pt holds the weights it scored (cooled down
or averaged), the model's kind and settings, and its parts; averaged weights take their n-gram tables and the parts'
states from the point's checkpoint.pt, which holds the same ones. The tasks' scores go to a file next to it, named
after the selection and the parts read, so that an interrupted scoring resumes, and the result is added to the
point's scores.jsonl.

    python score.py runs/main/points/00004.000h                # bits per byte on the BPB suites
    python score.py runs/main/points/00004.000h --rc           # accuracy on qa_rc
    python score.py runs/main/points/00004.000h --core-only    # the model without its parts
    python score.py runs/main/points/00004.000h --parts cache  # with only some of its parts
    python score.py runs/main/points/00004.000h --context 256  # reading at most 256 tokens before each answer token
    python score.py runs/main/points/00004.000h --online 0.1 --memories 5 10 20  # mixing that learns as it reads
    python score.py runs/main/points/00004.000h --online 0.3 --library runs/web runs/code   # with libraries beside them
"""
import argparse
import json
import os
import time

import olmes_measure

from gpt import GPT, GPTConfig
from learn import EVAL_LENGTH, load_scored, score, score_rc
from olmes import SELECTION
from original import OriginalConfig, OriginalGPT
from parts import PARTS, Gate, Mixture, OnlineMixture
from tokenizer import Tokenizer


def load_point(point, data="data", names=None):
    """A measured point's scored weights as (saved, model, parts, gate, tokenizer), with the parts `names` (all of the
    point's by default; [] for the model alone), their states and the gate's weights."""
    saved = load_scored(point)
    config = dict(saved["config"])
    if saved["kind"] != "original":
        config["ngram_orders"] = tuple(config["ngram_orders"])
        model = GPT(GPTConfig(**config))
    else:
        model = OriginalGPT(OriginalConfig(**config))
    model.load_state_dict(saved["model"])
    tokenizer = Tokenizer.load(os.path.join(data, "tokenizer"))
    names = saved["parts"] if names is None else [name for name in saved["parts"] if name in names]
    parts = [PARTS[name](tokenizer.vocab, tokenizer.bos) for name in names]
    for part in parts:
        if part.name in saved.get("part_states", {}):
            part.load_state_dict(saved["part_states"][part.name])
    gate = Gate(model.config.n_embd, parts)
    gate.load_state_dict(saved["gate"], strict=False)
    return saved, model, parts, gate, tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("point")
    parser.add_argument("--selection", default=None, help=f"default: data/{SELECTION}")
    parser.add_argument("--rc", action="store_true", help="score accuracy on qa_rc instead of the BPB suites")
    parser.add_argument("--data", default="data")
    parser.add_argument("--core-only", action="store_true", help="score the model without its parts")
    parser.add_argument("--parts", nargs="*", default=None, help="score with only these of its parts")
    parser.add_argument("--context", type=int, default=EVAL_LENGTH,
                        help="the most tokens read before each answer token (shorter ones leave out val_bpb)")
    parser.add_argument("--online", type=float, default=0.0,
                        help="mix with weights that go on learning at this rate while they read (parts.OnlineMixture)")
    parser.add_argument("--memories", type=float, nargs="*", default=[],
                        help="mix in a document memory of each of these sharpnesses (parts.document_memory)")
    parser.add_argument("--memory-prior", type=float, default=0.1, help="a document memory's weight at a row's start")
    parser.add_argument("--library", nargs="+", default=[], metavar="DIRECTORY",
                        help="mix in the reading of each of these libraries (library.py)")
    parser.add_argument("--library-prior", type=float, default=0.05, help="a library's weight at a row's start")
    parser.add_argument("--library-lowest", type=int, default=1, help="the lowest order of a library that is read")
    parser.add_argument("--library-discount", type=float, default=0.75, help="the libraries' discount")
    args = parser.parse_args()
    saved, model, parts, gate, tokenizer = load_point(args.point, args.data,
                                                      [] if args.core_only else args.parts)
    names = [part.name for part in parts]
    reader = Mixture(model, parts, gate) if parts else model
    libraries, read = [], {}
    if args.library:
        from library import Library
        libraries = [Library.load(directory, tokenizer.vocab, tokenizer.bos, lowest=args.library_lowest,
                                  discount=args.library_discount, threads=os.cpu_count() or 2)
                     for directory in args.library]
        read = dict(libraries=[os.path.basename(os.path.normpath(directory)) for directory in args.library],
                    library_prior=args.library_prior, library_lowest=args.library_lowest,
                    library_discount=args.library_discount)
    if args.online or args.memories or libraries:
        reader = OnlineMixture(Mixture(model, parts, gate), args.online, args.memories, args.memory_prior,
                               libraries=libraries, library_prior=args.library_prior)
    online = ((f"-online{args.online:g}" if args.online else "")
              + (f"-memories{'-'.join(f'{s:g}' for s in args.memories)}-prior{args.memory_prior:g}"
                 if args.memories else "")
              + ("-{}-prior{library_prior:g}-{library_lowest}-{library_discount:g}".format(
                  "-".join(read["libraries"]), **read) if libraries else ""))
    start = time.time()
    selection = args.selection or os.path.join(args.data, SELECTION)
    olmes_measure.check(selection)
    named = os.path.basename(os.path.normpath(selection))
    # the same file of task scores as learn.py's for the same parts, which holds BPB and accuracy tasks alike
    scores = (named + ("-core" if not parts else "" if names == saved["parts"] else "-" + "-".join(names))
              + online + ("" if args.context == EVAL_LENGTH else f"-context{args.context}") + ".jsonl")
    if args.rc:
        scorer = lambda *a: score_rc(*a, context=args.context)
    else:
        scorer = lambda *a: score(a[0], a[1], args.data, *a[2:], context=args.context)
    result = scorer(reader, tokenizer, selection, os.path.join(args.point, scores))
    record = dict(event="score", hours=round(saved["hours"], 3), model=saved["kind"], parts=[p.name for p in parts],
                  cooldown=saved["cooldown"], selection=named, context=args.context, online=args.online,
                  memories=args.memories, **({"memory_prior": args.memory_prior} if args.memories else {}), **read,
                  **result, seconds=round(time.time() - start, 1))
    with open(os.path.join(args.point, "scores.jsonl"), "a") as file:
        file.write(json.dumps(record) + "\n")
    print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
