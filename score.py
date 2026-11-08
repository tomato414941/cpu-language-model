"""Score a measured point of a run again, on another set of OLMES answers (the full set, for one).

A point is a directory that learn.py keeps under its run's points/: scored.pt holds the weights it scored (cooled down
or averaged), the model's kind and settings, and its parts. The tasks' scores go to a file next to it, named after the
answers, so that an interrupted scoring resumes, and the result is added to the point's scores.jsonl.

    python score.py runs/original/points/00001.000h --answers data/olmes-answers
    python score.py runs/main/points/00004.000h --core-only    # the model without its parts
    python score.py runs/main/points/00004.000h --parts cache  # with only some of its parts
    python score.py runs/main/points/00004.000h --rc           # accuracy on qa_rc (data/olmes-rc-subset)
"""
import argparse
import json
import os
import time

import torch

from gpt import GPT, GPTConfig
from learn import score, score_rc
from original import OriginalConfig, OriginalGPT
from parts import PARTS, Gate, Mixture
from tokenizer import Tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("point")
    parser.add_argument("--answers", default=None, help="default: data/olmes-answers, or data/olmes-rc-subset with --rc")
    parser.add_argument("--rc", action="store_true", help="score accuracy on qa_rc instead of the BPB suites")
    parser.add_argument("--data", default="data")
    parser.add_argument("--core-only", action="store_true", help="score the model without its parts")
    parser.add_argument("--parts", nargs="*", default=None, help="score with only these of its parts")
    args = parser.parse_args()
    saved = torch.load(os.path.join(args.point, "scored.pt"), weights_only=False, mmap=True)
    config = dict(saved["config"])
    if saved["kind"] == "ours":
        config["ngram_orders"] = tuple(config["ngram_orders"])
        model = GPT(GPTConfig(**config))
    else:
        model = OriginalGPT(OriginalConfig(**config))
    model.load_state_dict(saved["model"])
    tokenizer = Tokenizer.load(os.path.join(args.data, "tokenizer"))
    names = [] if args.core_only else saved["parts"] if args.parts is None else [n for n in saved["parts"] if n in args.parts]
    parts = [PARTS[name](tokenizer.vocab, tokenizer.bos) for name in names]
    for part in parts:
        if part.name in saved.get("part_states", {}):
            part.load_state_dict(saved["part_states"][part.name])
    gate = Gate(model.config.n_embd, parts)
    gate.load_state_dict(saved["gate"], strict=False)
    reader = Mixture(model, parts, gate) if parts else model
    start = time.time()
    args.answers = args.answers or ("data/olmes-rc-subset" if args.rc else "data/olmes-answers")
    name = os.path.basename(os.path.normpath(args.answers)) + ("-core" if not parts else "" if names == saved["parts"]
                                                              else "-" + "-".join(names))
    scorer = score_rc if args.rc else lambda *a: score(a[0], a[1], args.data, *a[2:])
    result = scorer(reader, tokenizer, args.answers, os.path.join(args.point, name + ".jsonl"))
    record = dict(event="score", hours=round(saved["hours"], 3), model=saved["kind"], parts=[p.name for p in parts],
                  cooldown=saved["cooldown"], answers=name, **result, seconds=round(time.time() - start, 1))
    with open(os.path.join(args.point, "scores.jsonl"), "a") as file:
        file.write(json.dumps(record) + "\n")
    print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
