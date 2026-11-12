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
"""
import json
import math
import os

import olmes_measure
import torch

SUITES = {"olmo3:base_easy:qa_bpb": "qa_bpb", "olmo3:base_easy:math_bpb": "math_bpb",
          "olmo3:base_easy:code_bpb": "code_bpb"}
RC_SUITES = {"olmo3:base_easy:qa_rc": "qa_rc"}
PER_TASK = 100
REQUESTS = "requests-74552645d81c7ad6"
SELECTION = "selection-05cd62cea5a690b1"
# What a configuration is judged by: ten categories that count equally, as language-model-research's frame divides
# them. Five are of what the model answers, ANSWERED, from the three suites' tasks; five are of what it reads, from
# Paloma's text. The QA suite is divided as AI2 divides the same benchmarks for OLMo 3's base model (arXiv 2512.13961,
# section 3.3.1): clusters on which models rank alike, the multiple choice divided into STEM and the rest, with MMLU
# counting in the four parts that OLMES divides its subjects in. The suite's tasks that no cluster holds are left out:
# LAB-Bench's two, Qasper's and SciRIFF's. Math is the math suite. Code is the mean over 17 languages: Python's is the
# mean of HumanEval and MBPP, and each other language's is its task of multilingual MBPP.
QA_CATEGORIES = {
    "stem_qa": ("arc:rc:bpb::olmes:full", "mmlu_stem", "medmcqa:rc:bpb::none", "medqa_en:rc:bpb::none",
                "sciq:rc:bpb::olmo3"),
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
PYTHON = ("codex_humaneval:3shot:bpb::none", "mbpp:3shot:bpb::none")
MULTILINGUAL_MBPP = "mt_mbpp_v2fix"
ANSWERED = (*QA_CATEGORIES, "math", "code")


def answered(groups, scores):
    """The BPB of each category of what a model answers (ANSWERED), from each task's score ({task: BPB}) and the
    groups in which a selection of olmes-measure holds the suites' tasks."""

    def score(name):
        if name in MMLU:
            return _mean(scores[MMLU_TASK.format(subject)] for subject in MMLU[name])
        return _mean(score(member) for member in groups[name]) if name in groups else scores[name]

    _, math_suite, code_suite = SUITES
    subjects = {MMLU_TASK.format(subject) for part in MMLU.values() for subject in part}
    if set(groups[MMLU_GROUP]) != subjects:
        raise ValueError(f"the categories divide MMLU's {len(subjects)} subjects, and {MMLU_GROUP} holds others")
    if set(groups[code_suite]) != {*PYTHON, MULTILINGUAL_MBPP}:
        raise ValueError(f"the code category reads HumanEval, MBPP and multilingual MBPP, and {code_suite} holds "
                         f"{groups[code_suite]}")
    languages = [_mean(scores[task] for task in PYTHON)]
    languages += [scores[task] for task in groups[MULTILINGUAL_MBPP] if task != f"{MULTILINGUAL_MBPP}:python"]
    found = {category: _mean(score(member) for member in members) for category, members in QA_CATEGORIES.items()}
    return {**found, "math": score(math_suite), "code": _mean(languages)}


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
