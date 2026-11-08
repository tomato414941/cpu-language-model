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

The suite olmo3:base_easy:qa_rc asks the same QA questions as qa_bpb but scores accuracy: whether the correct choice
is the most likely one, under the measure olmes sets for each task (`choices` makes its questions from olmes's
native requests, which keep every choice; `evaluate(..., suites=RC_SUITES, task_scorer=score_rc_task)` scores it).

    python olmes.py subset FULL_DIR SUBSET_DIR
    python olmes.py choices NATIVE_REQUESTS_DIR RC_DIR --subset SUBSET_DIR
"""
import argparse
import glob
import gzip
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
RC_SUITES = {"olmo3:base_easy:qa_rc": "qa_rc"}
UNCOND_OFFSET = 1_000_000  # olmes numbers the requests without the question after the question's doc_id by this
# olmes's primary metric for each task of qa_rc (its task configs at the pinned revision): accuracy with the
# log-likelihood per character, except for these
RC_METRICS = {"basic_skills": "acc_per_token", "qasper_yesno": "acc_raw", "sciriff_yesno": "acc_raw",
              "winogrande": "acc_raw", "csqa": "acc_uncond", "arc_challenge": "acc_uncond", "lambada": "greedy_acc"}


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


def rc_name(name):
    """The rc twin of a task or group of qa_bpb: the same questions, scored by accuracy."""
    return name.replace(":rc:bpb::", ":rc::") if ":rc:bpb::" in name else name.removesuffix(":bpb")


def rc_metric(name):
    task = name.split(":")[0]
    return RC_METRICS.get("basic_skills" if task.startswith("basic_skills") else task, "acc_per_char")


def choices(requests_dir, target, subset_dir):
    """Write the questions of qa_rc: for each question, its choices (context and continuation, in olmes's order),
    the label, the task's metric and, for acc_uncond, the choices' requests without the question. They come from
    olmes's native requests as language-model-autoresearch's evaluation/prepare_requests.py keeps them; with
    subset_dir, only the questions of the BPB answers there, whose correct choices must match."""
    os.makedirs(target, exist_ok=True)
    with open(os.path.join(subset_dir, "suites.json"), encoding="utf-8") as file:
        groups = json.load(file)
    kept = 0
    for meta in sorted(glob.glob(os.path.join(requests_dir, "task-*.json"))):
        with open(meta, encoding="utf-8") as file:
            info = json.load(file)
        alias = info["alias"]
        if not (":rc:bpb::" in alias or alias in ("lambada:bpb", "lab_bench_dbqa:bpb", "lab_bench_protocolqa:bpb")):
            continue
        with open(os.path.join(subset_dir, alias + ".jsonl"), encoding="utf-8") as file:
            answers = {record["doc_id"]: record for record in map(json.loads, file)}
        docs = {}
        with gzip.open(os.path.join(requests_dir, info["requests_file"]), "rt", encoding="utf-8") as file:
            for line in file:
                request = json.loads(line)
                uncond = request["doc_id"] >= UNCOND_OFFSET
                doc_id = request["doc_id"] - UNCOND_OFFSET * uncond
                if doc_id not in answers:
                    continue
                doc = docs.setdefault(doc_id, dict(label=request["label"], choices={}, uncond={}))
                pair = {key: request["request"][key] for key in ("context", "continuation")}
                doc["uncond" if uncond else "choices"][request["idx"]] = pair
        name, metric = rc_name(alias), rc_metric(rc_name(alias))
        if set(docs) != set(answers):
            raise ValueError(f"{alias}: the requests lack questions of the subset")
        with open(os.path.join(target, name + ".jsonl"), "w", encoding="utf-8") as file:
            for doc_id in sorted(docs):
                doc = docs[doc_id]
                pairs = [doc["choices"][i] for i in sorted(doc["choices"])]
                label = doc["label"] if isinstance(doc["label"], int) else 0
                if pairs[label] != {key: answers[doc_id][key] for key in ("context", "continuation")}:
                    raise ValueError(f"{alias} {doc_id}: the correct choice differs from the BPB answer")
                record = dict(doc_id=doc_id, label=label, metric=metric, choices=pairs)
                if metric == "acc_uncond":
                    record["uncond"] = [doc["uncond"][i] for i in sorted(doc["uncond"])]
                file.write(json.dumps(record) + "\n")
        kept += len(docs)

    def rename(name):
        members = groups.get(name)
        if members is None:
            return
        rc_groups[rc_name(name) if name != "olmo3:base_easy:qa_bpb" else "olmo3:base_easy:qa_rc"] = [
            rc_name(member) for member in members]
        for member in members:
            rename(member)

    rc_groups = {}
    rename("olmo3:base_easy:qa_bpb")
    with open(os.path.join(target, "suites.json"), "w", encoding="utf-8") as file:
        json.dump(rc_groups, file, indent=1)
    print(f"kept {kept:,} questions of qa_rc in {target}")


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


@torch.no_grad()
def answer_greedy(model, rows, pad, context, batch_tokens):
    """Whether the model gives each answer's every token the highest probability (olmes's is_greedy)."""
    windows = sorted(((index, *window) for index, (tokens, answer) in enumerate(rows)
                      for window in answer_windows(len(tokens) - 1, answer, context)),
                     key=lambda window: window[2] - window[1], reverse=True)
    greedy = torch.ones(len(rows), dtype=torch.bool)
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
        best = model(inputs)[torch.cat(lines), torch.cat(positions)].argmax(-1)
        greedy[torch.cat(owners)[best != torch.cat(targets)]] = False
    return greedy.tolist()


RC_MEASURES = {"acc_raw": lambda total, uncond, tokens, chars: total,
               "acc_per_token": lambda total, uncond, tokens, chars: total / max(tokens, 1),
               "acc_per_char": lambda total, uncond, tokens, chars: total / max(chars, 1),
               "acc_uncond": lambda total, uncond, tokens, chars: total - uncond}


def score_rc_task(model, encode, bos, path, context, batch_tokens=8192):
    """A qa_rc task's accuracy: the share of questions whose correct choice scores highest under the task's measure
    (olmes's MCAccuracy: the first of equal scores wins), or, for greedy_acc, whose answer the model would generate
    greedily."""
    with open(path, encoding="utf-8") as file:
        docs = [json.loads(line) for line in file]
    metric = docs[0]["metric"]
    requests = [pair for doc in docs for pair in doc["choices"] + doc.get("uncond", [])]
    rows = answer_rows(encode, bos, requests)
    if metric == "greedy_acc":
        greedy = answer_greedy(model, rows, bos, context, batch_tokens)
        return sum(greedy[at] for at in range(len(docs))) / len(docs)  # one request per question
    totals, right, at = answer_log_likelihoods(model, rows, bos, context, batch_tokens), 0, 0
    for doc in docs:
        n = len(doc["choices"])
        uncond = totals[at + n:at + 2 * n] if "uncond" in doc else [0.0] * n
        scores = [RC_MEASURES[metric](totals[at + i], uncond[i], rows[at + i][1], len(doc["choices"][i]["continuation"]))
                  for i in range(n)]
        right += scores.index(max(scores)) == doc["label"]
        at += n + len(doc.get("uncond", []))
    return right / len(docs)


def score_task(model, encode, bos, path, context, batch_tokens=8192):
    """A task's score: the mean over its questions of -LOG_2_OF_E times the answer's log-likelihood over its bytes."""
    with open(path, encoding="utf-8") as file:
        requests = [json.loads(line) for line in file]
    totals = answer_log_likelihoods(model, answer_rows(encode, bos, requests), bos, context, batch_tokens)
    bits = [-LOG_2_OF_E * total / max(len(request["continuation"].encode("utf-8")), 1)
            for total, request in zip(totals, requests)]
    return sum(bits) / len(bits)


def evaluate(model, encode, bos, context, answers, scores=None, batch_tokens=8192, suites=SUITES,
             task_scorer=score_task):
    """The suites' scores (by default qa_bpb, math_bpb and code_bpb) on the questions in the directory `answers`.
    With `scores`, a JSONL file, each task's score is appended to it when known and the tasks already there are
    reused."""
    tasks = {}
    if scores and os.path.exists(scores):
        with open(scores, encoding="utf-8") as file:
            for line in file:
                record = json.loads(line)
                tasks[record["task"]] = record.get("score", record.get("bpb"))
    for path in sorted(glob.glob(os.path.join(answers, "*.jsonl"))):
        name = os.path.basename(path).removesuffix(".jsonl")
        if name in tasks:
            continue
        tasks[name] = task_scorer(model, encode, bos, path, context, batch_tokens)
        if scores:
            with open(scores, "a", encoding="utf-8") as file:
                file.write(json.dumps({"task": name, "score": tasks[name]}) + "\n")
    with open(os.path.join(answers, "suites.json"), encoding="utf-8") as file:
        groups = json.load(file)

    def score(name):
        if name not in groups:
            return tasks[name]
        members = [score(member) for member in groups[name]]
        return sum(members) / len(members)

    result = {field: score(suite) for suite, field in suites.items()}
    if not all(math.isfinite(value) for value in result.values()):
        raise RuntimeError(f"a suite has no finite score: {result}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("subset", help="keep the fixed subset of the full set's answers")
    make.add_argument("source")
    make.add_argument("target")
    rc = commands.add_parser("choices", help="make qa_rc's questions from olmes's native requests")
    rc.add_argument("requests")
    rc.add_argument("target")
    rc.add_argument("--subset", required=True, help="the BPB answers whose questions to keep (with suites.json)")
    args = parser.parse_args()
    if args.command == "subset":
        subset(args.source, args.target)
    else:
        choices(args.requests, args.target, args.subset)


if __name__ == "__main__":
    main()
