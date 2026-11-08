"""Score a model on AI2's OLMES suites olmo3:base_easy:qa_bpb, math_bpb and code_bpb.

A suite is the mean of its tasks' scores, nested in groups as suites.json lists them; a task's score is the mean over
its questions of the bits per UTF-8 byte of the question's correct answer. The tasks, examples, prompts and formula
are those of olmes at revision 5a51f502d463b8cdc4a2dcad7d7096c41ff1197e. The answers come from
language-model-research's `frame.py answers`: one JSONL file per task with each question's context and correct
continuation, and suites.json. Scoring them needs no olmes; it follows frame.py's, which matches olmes's
Hugging Face wrapper.

The full set holds 99,886 answers of 109 tasks. The fixed subset keeps 100 random answers of each task (all of a task's
when it has fewer), drawn as cpu-language-model-autoresearch draws its subset, so the two lines' scores compare.

Tasks are scored one at a time, so memory holds one task's answers. Each task's score is appended to a file as soon as
it is known, and an interrupted evaluation resumes from the tasks already written.

    python olmes.py subset FULL_DIR SUBSET_DIR
"""
import argparse
import glob
import json
import math
import os
import random
import shutil

import torch

SUITES = {"olmo3:base_easy:qa_bpb": "qa_bpb", "olmo3:base_easy:math_bpb": "math_bpb",
          "olmo3:base_easy:code_bpb": "code_bpb"}
LENGTH = 4096              # the longest row olmes's wrapper passes; longer rows are cut from the start
LOG_2_OF_E = 1.44269504089  # olmes's value of log2(e), with which it turns a log-likelihood into bits


def subset(source, target, per_task=100, seed=0):
    """Keep a fixed random sample of each task's answers, in the questions' order, and the suites' groups."""
    paths = sorted(glob.glob(os.path.join(source, "*.jsonl")))
    if not paths or not os.path.exists(os.path.join(source, "suites.json")):
        raise FileNotFoundError(f"{source} holds no answers and suites.json from frame.py")
    os.makedirs(target, exist_ok=True)
    kept = 0
    for path in paths:
        name = os.path.basename(path)
        with open(path, encoding="utf-8") as file:
            lines = file.readlines()
        chosen = sorted(random.Random(f"{seed}:{name}").sample(range(len(lines)), min(per_task, len(lines))))
        with open(os.path.join(target, name), "w", encoding="utf-8") as file:
            file.writelines(lines[i] for i in chosen)
        kept += len(chosen)
    shutil.copyfile(os.path.join(source, "suites.json"), os.path.join(target, "suites.json"))
    print(f"kept {kept:,} answers of {len(paths)} tasks in {target}")


def answer_rows(encode, bos, requests, length=LENGTH):
    """Each answer's row as olmes's wrapper makes it: the context's trailing spaces move to the answer, the answer's
    tokens are what encoding context and answer together adds after the context's own tokens, BOS comes first, and a
    row keeps at most length + 1 tokens from its end. `encode` maps a list of texts to lists of token ids. Returns
    (row tokens, number of answer tokens) pairs."""
    contexts, wholes = [], []
    for request in requests:
        context, answer = request["context"], request["continuation"]
        if not context:
            raise ValueError("olmes's wrapper reads an answer without a context differently, and no task asks one")
        spaces = len(context) - len(context.rstrip())
        if spaces:
            context, answer = context[:-spaces], context[-spaces:] + answer
        contexts.append(context)
        wholes.append(context + answer)
    rows = []
    for context_ids, whole_ids in zip(encode(contexts), encode(wholes)):
        answer = whole_ids[len(context_ids):]
        if not 0 < len(answer) <= length:
            raise ValueError(f"an answer of {len(answer)} tokens, which olmes's wrapper refuses")
        rows.append((torch.tensor([bos, *context_ids, *answer][-(length + 1):]), len(answer)))
    return rows


def answer_windows(length, answer, context):
    """The windows (start, end, first) in which the model reads a row of `length` input tokens for the predictions at
    its last `answer` positions: a row within the context is read whole; a longer one in windows of the context that
    end at the row's end and step back by half of it, so that every position sees at least half a context."""
    if length <= context:
        return [(0, length, length - answer)]
    step, needed = context // 2, length - answer
    windows, end = [], length
    while end > needed:
        start = max(end - context, 0)
        first = end - step if start > 0 else 0
        windows.append((start, end, max(first, needed)))
        end = first
    return windows


@torch.no_grad()
def answer_log_likelihoods(model, rows, pad, context, batch_tokens):
    """The log-likelihood in nats that the model gives each answer: the sum over its tokens of the log-probability
    that the model gives them, as the log-softmax of olmes's logits does. Windows are read longest first, in batches of
    about batch_tokens tokens padded at the end. `model(tokens, targets, reduction="none")` returns the loss in nats of
    every target, 0 where the target is -1; asking only for the answers' targets spares a model with parts the
    distributions over the whole vocabulary."""
    windows = sorted(((index, *window) for index, (tokens, answer) in enumerate(rows)
                      for window in answer_windows(len(tokens) - 1, answer, context)),
                     key=lambda window: window[2] - window[1], reverse=True)
    sums = torch.zeros(len(rows), dtype=torch.float64)
    at = 0
    while at < len(windows):
        longest = windows[at][2] - windows[at][1]
        batch = windows[at:at + max(1, batch_tokens // longest)]
        at += len(batch)
        inputs = torch.full((len(batch), longest), pad, dtype=torch.long)
        lines, positions, targets, owners = [], [], [], []
        for line, (index, start, end, first) in enumerate(batch):
            tokens = rows[index][0]
            inputs[line, :end - start] = tokens[start:end]
            lines.append(torch.full((end - first,), line))
            positions.append(torch.arange(first - start, end - start))
            targets.append(tokens[first + 1:end + 1])
            owners.append(torch.full((end - first,), index))
        lines, positions = torch.cat(lines), torch.cat(positions)
        wanted = torch.full((len(batch), longest), -1, dtype=torch.long)
        wanted[lines, positions] = torch.cat(targets)
        losses = model(inputs, wanted, reduction="none").view(len(batch), longest).double()
        sums.index_add_(0, torch.cat(owners), -losses[lines, positions])
    return sums.tolist()


def score_task(model, encode, bos, path, context, batch_tokens=8192):
    """A task's score: the mean over its questions of -LOG_2_OF_E times the answer's log-likelihood over its bytes."""
    with open(path, encoding="utf-8") as file:
        requests = [json.loads(line) for line in file]
    totals = answer_log_likelihoods(model, answer_rows(encode, bos, requests), bos, context, batch_tokens)
    bits = [-LOG_2_OF_E * total / max(len(request["continuation"].encode("utf-8")), 1)
            for total, request in zip(totals, requests)]
    return sum(bits) / len(bits)


def evaluate(model, encode, bos, context, answers, scores=None, batch_tokens=8192):
    """The three suites' scores (qa_bpb, math_bpb, code_bpb) on the answers in the directory `answers`. With
    `scores`, a JSONL file, each task's score is appended to it when known and the tasks already there are reused."""
    tasks = {}
    if scores and os.path.exists(scores):
        with open(scores, encoding="utf-8") as file:
            for line in file:
                record = json.loads(line)
                tasks[record["task"]] = record["bpb"]
    for path in sorted(glob.glob(os.path.join(answers, "*.jsonl"))):
        name = os.path.basename(path).removesuffix(".jsonl")
        if name in tasks:
            continue
        tasks[name] = score_task(model, encode, bos, path, context, batch_tokens)
        if scores:
            with open(scores, "a", encoding="utf-8") as file:
                file.write(json.dumps({"task": name, "bpb": tasks[name]}) + "\n")
    with open(os.path.join(answers, "suites.json"), encoding="utf-8") as file:
        groups = json.load(file)

    def score(name):
        if name not in groups:
            return tasks[name]
        members = [score(member) for member in groups[name]]
        return sum(members) / len(members)

    result = {field: score(suite) for suite, field in SUITES.items()}
    if not all(math.isfinite(value) for value in result.values()):
        raise RuntimeError(f"a suite has no finite score: {result}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("subset", help="keep the fixed subset of the full set's answers")
    make.add_argument("source")
    make.add_argument("target")
    args = parser.parse_args()
    if args.command == "subset":
        subset(args.source, args.target)


if __name__ == "__main__":
    main()
