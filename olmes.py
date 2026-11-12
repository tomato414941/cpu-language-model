"""Score a model on AI2's OLMES suites with olmes-measure, the measuring tool that every project shares.

olmes-measure (pinned in pyproject.toml) keeps OLMES's questions, prompts and score formulas at a pinned revision as
artifacts named by the SHA-256 of what they hold. This line declares its selection: the suites of SUITES and
RC_SUITES, PER_TASK questions of each task (the same questions for tasks that ask the same, such as a question's bits
per byte and its accuracy), from the requests that OLMES's own runner built (REQUESTS). Wherever it is made,

    python -m olmes_measure select REQUESTS_DIR data olmo3:base_easy:qa_bpb olmo3:base_easy:math_bpb \\
        olmo3:base_easy:code_bpb olmo3:base_easy:qa_rc --per-task 100

makes data/SELECTION, and `python -m olmes_measure check data/SELECTION` checks a copy.

The scores are olmes-measure's: its rows, its windows and its formulas. Only the reading differs: olmes-measure's
reader takes a model's logits at every position, while the models here give the losses of the answers' tokens alone
(`model(tokens, targets, reduction="none")`), which spares a model with parts its distributions over the whole
vocabulary; the log-likelihoods are the same. greedy_acc, which needs the most likely token, reads through
olmes-measure's own reader, in smaller batches (WHOLE_BATCH_TOKENS). Tasks are scored one at a time, and each task's
score is appended to a file as soon as it is known, so that an interrupted scoring resumes.

RESERVE is a second selection, of questions that SELECTION does not hold (`reserve`). It is kept aside: no ordinary
decision looks at it, and it is read at milestones alone, to see whether what got better on the selection got better
on questions that nothing was fitted to.

    python olmes.py reserve REQUESTS_DIR data/SELECTION data   # makes data/RESERVE
"""
import hashlib
import json
import math
import os
import random
import sys
import tempfile
from pathlib import Path

import olmes_measure
import torch

SUITES = {"olmo3:base_easy:qa_bpb": "qa_bpb", "olmo3:base_easy:math_bpb": "math_bpb",
          "olmo3:base_easy:code_bpb": "code_bpb"}
RC_SUITES = {"olmo3:base_easy:qa_rc": "qa_rc"}
PER_TASK = 100
REQUESTS = "requests-74552645d81c7ad6"
SELECTION = "selection-05cd62cea5a690b1"
RESERVE = "selection-3932ab426d85aebc"  # 99 of the 109 BPB tasks have other questions: 8,555 of them
# What a configuration is judged by: eleven categories that count equally, as language-model-research's frame divides
# them. Five are of what the model answers, ANSWERED, from the three suites; six are of what it reads, from Paloma's
# text (paloma.py). The evaluation is to show what the publishers' sets hold, not what suits a model: nothing of the
# suites is left out or weighed anew. The QA suite is divided as AI2 divides the same benchmarks for OLMo 3's base
# model (arXiv 2512.13961, section 3.3.1): clusters on which models rank alike, the multiple choice divided into STEM
# and the rest, with MMLU counting in the four parts that OLMES divides its subjects in; the four tasks that no
# cluster holds (LAB-Bench's two, Qasper's and SciRIFF's) count with STEM, as AI2 labels them science QA. Math is the
# math suite and code is the code suite, as OLMES averages them.
QA_CATEGORIES = {
    "stem_qa": ("arc:rc:bpb::olmes:full", "mmlu_stem", "medmcqa:rc:bpb::none", "medqa_en:rc:bpb::none",
                "sciq:rc:bpb::olmo3", "lab_bench_dbqa:bpb", "lab_bench_protocolqa:bpb", "qasper_yesno:rc:bpb::olmes",
                "sciriff_yesno:rc:bpb::olmes"),
    "nonstem_qa": ("mmlu_humanities", "mmlu_social_sciences", "mmlu_other", "csqa:rc:bpb::olmes:full",
                   "piqa:rc:bpb::olmes:full", "socialiqa:rc:bpb::olmes:full", "coqa:rc:bpb::gen2mc:xlarge",
                   "drop:rc:bpb::gen2mc:xlarge", "jeopardy:rc:bpb::gen2mc:xlarge", "naturalqs:rc:bpb::gen2mc:xlarge",
                   "squad:rc:bpb::gen2mc:xlarge"),
    "gen_qa": ("hellaswag:rc:bpb::olmes:full", "winogrande:rc:bpb::olmes:full", "lambada:bpb",
               "basic_skills:rc:bpb::olmes"),
}
MMLU = {
    "mmlu_stem": ("abstract_algebra", "astronomy", "college_biology", "college_chemistry", "college_computer_science",
                  "college_mathematics", "college_physics", "computer_security", "conceptual_physics",
                  "electrical_engineering", "elementary_mathematics", "high_school_biology", "high_school_chemistry",
                  "high_school_computer_science", "high_school_mathematics", "high_school_physics",
                  "high_school_statistics", "machine_learning"),
    "mmlu_humanities": ("formal_logic", "high_school_european_history", "high_school_us_history",
                        "high_school_world_history", "international_law", "jurisprudence", "logical_fallacies",
                        "moral_disputes", "moral_scenarios", "philosophy", "prehistory", "professional_law",
                        "world_religions"),
    "mmlu_social_sciences": ("econometrics", "high_school_geography", "high_school_government_and_politics",
                             "high_school_macroeconomics", "high_school_microeconomics", "high_school_psychology",
                             "human_sexuality", "professional_psychology", "public_relations", "security_studies",
                             "sociology", "us_foreign_policy"),
    "mmlu_other": ("anatomy", "business_ethics", "clinical_knowledge", "college_medicine", "global_facts",
                   "human_aging", "management", "marketing", "medical_genetics", "miscellaneous", "nutrition",
                   "professional_accounting", "professional_medicine", "virology"),
}
MMLU_GROUP = "mmlu:rc:bpb::olmes"
MMLU_TASK = "mmlu_{}:rc:bpb::olmes"
ANSWERED = (*QA_CATEGORIES, "math", "code")


def answered(groups, scores, partial=False):
    """The BPB of each category of what a model answers (ANSWERED), from each task's score ({task: BPB}) and the
    groups in which a selection of olmes-measure holds the suites' tasks. A selection holds every task that the
    categories divide; one that is `partial`, as a reserve is, may lack some, and its categories are of the others."""

    def held(name):
        if name in MMLU:
            return [task for task in map(MMLU_TASK.format, MMLU[name]) if task in groups[MMLU_GROUP]]
        return groups[name] if name in groups else [name] if name in scores else []

    def score(name):
        if name in MMLU:
            return _mean(scores[task] for task in held(name))
        return _mean(score(member) for member in groups[name]) if name in groups else scores[name]

    qa_suite, math_suite, code_suite = SUITES
    subjects = {MMLU_TASK.format(subject) for part in MMLU.values() for subject in part}
    divided = {member for members in QA_CATEGORIES.values() for member in members}
    members = (set(groups[qa_suite]) - {MMLU_GROUP}) | set(MMLU)
    if not (set(groups[MMLU_GROUP]) <= subjects and members <= divided):
        raise ValueError(f"{qa_suite} holds tasks that the QA categories do not divide")
    if not partial and (set(groups[MMLU_GROUP]) != subjects or members != divided):
        raise ValueError(f"the QA categories divide tasks that {qa_suite} does not hold")
    found = {category: _mean(score(member) for member in members if held(member))
             for category, members in QA_CATEGORIES.items()}
    return {**found, "math": score(math_suite), "code": score(code_suite)}


def reserve(requests, selection, out, per_task=PER_TASK, seed=1):
    """A selection of questions that `selection` does not hold, from the requests that it was made from: of each of
    its tasks, a fixed random `per_task` of the task's other questions (all of them, if they are fewer), the same for
    tasks that ask the same. A task without another question is left out, and so is a group that then holds none."""
    made = olmes_measure.check(selection)
    if made["requests"] != Path(requests).name:
        raise ValueError(f"{selection} was made from {made['requests']}")
    selection, out = Path(selection), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    groups = json.loads((selection / "suites.json").read_text())
    metrics = json.loads((selection / "tasks.json").read_text())
    work = Path(tempfile.mkdtemp(dir=out))
    (work / "tasks").mkdir()
    with tempfile.TemporaryDirectory(dir=out) as staging:
        whole = olmes_measure.select(requests, staging, made["suites"])  # every question, as a selection holds them
        for alias in sorted(metrics):
            with open(selection / "tasks" / f"{alias}.jsonl", encoding="utf-8") as lines:
                taken = {json.loads(line)["doc_id"] for line in lines}
            with open(whole / "tasks" / f"{alias}.jsonl", encoding="utf-8") as lines:
                others = [(json.loads(line)["doc_id"], line) for line in lines]
            others = [(doc_id, line) for doc_id, line in others if doc_id not in taken]
            if per_task < len(others):  # chosen by the questions that are left, which tasks that ask the same share
                left = hashlib.sha256(json.dumps([doc_id for doc_id, _ in others]).encode()).hexdigest()
                others = [others[k] for k in sorted(random.Random(f"{seed}:{left}").sample(range(len(others)),
                                                                                       per_task))]
            if others:
                (work / "tasks" / f"{alias}.jsonl").write_text("".join(line for _, line in others), encoding="utf-8")
    kept = {alias: metric for alias, metric in metrics.items() if (work / "tasks" / f"{alias}.jsonl").exists()}

    def holds(name):
        return any(holds(member) for member in groups[name]) if name in groups else name in kept

    pruned = {name: [member for member in members if holds(member)] for name, members in groups.items() if holds(name)}
    (work / "suites.json").write_text(json.dumps(pruned, indent=1))
    (work / "tasks.json").write_text(json.dumps(kept, indent=1))
    return olmes_measure.seal(work, "selection", requests=made["requests"], olmes=made["olmes"], suites=made["suites"],
                              reserve_of=selection.name, per_task=per_task, seed=seed)


def is_reserve(selection):
    """Whether a selection was made by `reserve`: of the questions that another one does not hold."""
    return "reserve_of" in json.loads((Path(selection) / "manifest.json").read_text())


def _mean(values):
    values = list(values)
    return sum(values) / len(values)
# Whole distributions take a (tokens, vocabulary) tensor for the model and for each of its parts, several gigabytes
# for a mixture at the answers' batch size, so they are read fewer tokens at a time.
WHOLE_BATCH_TOKENS = 512


def answer_reader(model, context, pad, batch_tokens):
    """A reader for olmes_measure.score: for rows of (tokens, answer length), the log-likelihood in nats of each
    answer, read in olmes-measure's windows of `context` tokens, longest first, in batches of about batch_tokens
    tokens padded at the end with `pad`. It gives no greedy flags."""

    @torch.no_grad()
    def read(rows):
        cut = sorted(((index, *window) for index, (tokens, answer) in enumerate(rows)
                      for window in olmes_measure.windows(len(tokens) - 1, answer, context)),
                     key=lambda window: window[2] - window[1], reverse=True)
        sums = torch.zeros(len(rows), dtype=torch.float64)
        at = 0
        while at < len(cut):
            longest = cut[at][2] - cut[at][1]
            batch = cut[at:at + max(1, batch_tokens // longest)]
            at += len(batch)
            inputs = torch.full((len(batch), longest), pad, dtype=torch.long)
            wanted = torch.full((len(batch), longest), -1, dtype=torch.long)
            lines, positions, owners = [], [], []
            for line, (index, start, end, first) in enumerate(batch):
                tokens = torch.as_tensor(rows[index][0])
                inputs[line, :end - start] = tokens[start:end]
                wanted[line, first - start:end - start] = tokens[first + 1:end + 1]
                lines.append(torch.full((end - first,), line))
                positions.append(torch.arange(first - start, end - start))
                owners.append(torch.full((end - first,), index))
            lines, positions = torch.cat(lines), torch.cat(positions)
            losses = model(inputs, wanted, reduction="none").view(len(batch), longest).double()
            sums.index_add_(0, torch.cat(owners), -losses[lines, positions])
        return sums.tolist(), None

    return read


def evaluate(model, encode, bos, context, selection, suites=SUITES, scores=None, batch_tokens=4096):
    """The scores of `suites` ({OLMES suite: field}) on a selection of olmes-measure, for a model that reads `context`
    tokens at once; `encode` maps texts to their tokens without special tokens. With `scores`, a JSONL file, each
    task's score is appended to it when known, and the tasks already there are not read again."""
    groups, metrics, tasks = olmes_measure.read_selection(selection)
    done = {}
    if scores and os.path.exists(scores):
        with open(scores, encoding="utf-8") as file:
            for line in file:
                record = json.loads(line)
                done[record["task"]] = record["score"]
    by_targets = answer_reader(model, context, bos, batch_tokens)
    by_logits = olmes_measure.reader(model, context, bos, "cpu", min(batch_tokens, WHOLE_BATCH_TOKENS))
    for alias in sorted({task for suite in suites for task in olmes_measure.leaves(groups, suite)}):
        if alias in done:
            continue
        questions = tasks[alias]
        rows = olmes_measure.encode_rows(encode, bos, olmes_measure.pairs({alias: questions}))
        totals, greedy = (by_logits if metrics[alias] == "greedy_acc" else by_targets)(rows)
        done[alias] = olmes_measure.task_score(metrics[alias], questions, totals, greedy, [n for _, n in rows])
        if scores:
            with open(scores, "a", encoding="utf-8") as file:
                file.write(json.dumps({"task": alias, "score": done[alias]}) + "\n")
    result = olmes_measure.suite_scores(olmes_measure.reached(groups, list(suites)), done)
    result = {field: result[suite] for suite, field in suites.items()}
    if not all(math.isfinite(value) for value in result.values()):
        raise RuntimeError(f"a suite has no finite score: {result}")
    return result


if __name__ == "__main__":
    if sys.argv[1:2] != ["reserve"] or len(sys.argv) != 5:
        raise SystemExit("usage: olmes.py reserve REQUESTS SELECTION OUT")
    print(reserve(*sys.argv[2:5]))
