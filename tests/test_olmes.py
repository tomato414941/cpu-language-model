import gzip
import json
import os
import tempfile
from pathlib import Path

import olmes_measure
import pytest
import torch

from olmes import (ANSWERED, MMLU, MMLU_TASK, QA_CATEGORIES, SELECTION, SUITES, answer_reader, answered,
                   evaluate, is_reserve, reserve)

VOCAB = 257  # one token per byte, after the BOS token 0


def encode(texts):
    return [[byte + 1 for byte in text.encode("utf-8")] for text in texts]


def small_gpt(vocab=64):
    from gpt import GPT, GPTConfig
    torch.manual_seed(0)
    model = GPT(GPTConfig(sequence_len=64, vocab_size=vocab, n_layer=2, n_embd=32, short_window=8, train_length=16,
                          head_group=16))
    model.init_weights()
    with torch.no_grad():
        for block in model.transformer.h:
            block.attn.c_proj.weight.normal_(0, 0.1)
            block.mlp.c_proj.weight.normal_(0, 0.1)
    return model.eval()


def test_the_answer_reader_gives_the_log_likelihoods_of_olmes_measures_reader_even_beyond_the_context():
    model = small_gpt()
    rows = [(torch.randint(1, 64, (n + 1,)).tolist(), answer) for n, answer in [(12, 3), (30, 5), (7, 7), (50, 9)]]
    expected, _ = olmes_measure.reader(model, 16, 0, "cpu", batch_tokens=40)(rows)
    got, _ = answer_reader(model, 16, 0, batch_tokens=40)(rows)
    assert all(abs(a - b) < 1e-4 for a, b in zip(got, expected))


def request(doc_id, idx, label, context, continuation):
    return {"doc_id": doc_id, "native_id": doc_id, "idx": idx, "label": label,
            "request": {"context": context, "continuation": continuation}}


def make_selection(directory):
    """A selection of olmes-measure from a small requests artifact: one question's bits per byte and its accuracy in
    the suite test:bpb and test:rc, and a greedy task in test:rc."""
    choices = [request(doc_id, idx, label, f"Q{doc_id}? A:", answer)
               for doc_id, label in [(0, 1), (1, 0)] for idx, answer in enumerate([" aab", " aaaa", " b"])]
    tasks = {"qa:bpb": ({"task_name": "qa", "primary_metric": "bits_per_byte_corr"}, choices),
             "qa:rc": ({"task_name": "qa", "primary_metric": "acc_per_char"}, choices),
             "next": ({"task_name": "next", "primary_metric": "greedy_acc"},
                      [request(0, 0, 0, "x" * 40, "aaa"), request(1, 0, 0, "y", "aba")])}
    work = Path(tempfile.mkdtemp(dir=directory))
    (work / "requests").mkdir()
    for alias, (_, requests) in tasks.items():
        with gzip.open(work / "requests" / f"{alias}.jsonl.gz", "wt", encoding="utf-8") as file:
            file.writelines(json.dumps(r) + "\n" for r in requests)
    (work / "tasks.json").write_text(json.dumps({alias: config for alias, (config, _) in tasks.items()}))
    (work / "suites.json").write_text(json.dumps({"test:bpb": ["qa:bpb"], "test:rc": ["qa:rc", "next"]}))
    requests = olmes_measure.seal(work, "requests", olmes="test", suites=["test:bpb", "test:rc"])
    return olmes_measure.select(requests, directory, ["test:bpb", "test:rc"])


class Favors(torch.nn.Module):
    """Every position gives the byte `favored` (token favored + 1) most of the probability."""

    def __init__(self, favored):
        super().__init__()
        self.favored = favored

    def forward(self, tokens, targets=None, reduction="none"):
        logits = torch.zeros(*tokens.shape, VOCAB)
        logits[..., self.favored + 1] = 5.0
        logp = logits.log_softmax(-1)
        if targets is None:
            return logp
        return torch.where(targets >= 0, -logp.gather(-1, targets.clamp(min=0)[..., None])[..., 0], 0.0).view(-1)


def test_the_suites_score_as_olmes_measure_scores_them(tmp_path):
    selection = make_selection(tmp_path)
    model = Favors(ord("a"))
    _, _, tasks = olmes_measure.read_selection(selection)
    rows = olmes_measure.encode_rows(encode, 0, olmes_measure.pairs(tasks))
    _, expected = olmes_measure.score(selection, olmes_measure.reader(model, 16, 0, "cpu", 40), rows)
    got = evaluate(model, encode, 0, 16, selection, suites={"test:bpb": "bpb", "test:rc": "rc"}, batch_tokens=40)
    assert abs(got["bpb"] - expected["test:bpb"]) < 1e-6
    assert got["rc"] == expected["test:rc"] == (0.5 + 0.5) / 2  # one of two right in each task


def test_scoring_reuses_the_task_scores_already_written_and_writes_the_rest(tmp_path):
    selection = make_selection(tmp_path)
    scores = tmp_path / "scores.jsonl"
    scores.write_text(json.dumps({"task": "qa:bpb", "score": 9.0}) + "\n")
    got = evaluate(Favors(ord("a")), encode, 0, 16, selection, suites={"test:bpb": "bpb", "test:rc": "rc"},
                   scores=str(scores), batch_tokens=40)
    assert got["bpb"] == 9.0
    assert [json.loads(line)["task"] for line in scores.read_text().splitlines()] == ["qa:bpb", "next", "qa:rc"]


def test_the_three_qa_categories_hold_every_task_of_the_qa_suite_once():
    groups, _, tasks = olmes_measure.read_selection(os.path.join("data", SELECTION))

    def leaves(name):
        if name in MMLU:
            return [MMLU_TASK.format(subject) for subject in MMLU[name]]
        return [leaf for member in groups[name] for leaf in leaves(member)] if name in groups else [name]

    held = {category: [leaf for member in members for leaf in leaves(member)]
            for category, members in QA_CATEGORIES.items()}
    assert {category: len(found) for category, found in held.items()} == {"stem_qa": 27, "nonstem_qa": 47, "gen_qa": 9}
    everything = [leaf for found in held.values() for leaf in found]
    assert sorted(everything) == sorted(olmes_measure.leaves(groups, next(iter(SUITES))))


def test_a_category_scores_the_mean_of_its_members_with_mmlu_in_four_parts_and_math_and_code_as_their_suites():
    groups, _, tasks = olmes_measure.read_selection(os.path.join("data", SELECTION))
    scores = {task: 1.0 for task in tasks}
    scores["mmlu_astronomy:rc:bpb::olmes"] = 19.0       # one of MMLU's 18 STEM subjects, one of stem_qa's nine members
    scores["mbpp:3shot:bpb::none"] = 4.0                # one of the code suite's three members
    scores["minerva_math_algebra:bpb::olmes"] = 8.0     # one of the math suite's seven tasks
    found = answered(groups, scores)
    assert list(found) == list(ANSWERED)
    assert found["stem_qa"] == pytest.approx(1 + (19 - 1) / 18 / 9)
    assert found["nonstem_qa"] == pytest.approx(1.0) and found["gen_qa"] == pytest.approx(1.0)
    _, math_suite, code_suite = SUITES
    suites = olmes_measure.suite_scores(olmes_measure.reached(groups, list(SUITES)), scores)
    assert found["math"] == pytest.approx(2.0) == pytest.approx(suites[math_suite])
    assert found["code"] == pytest.approx(2.0) == pytest.approx(suites[code_suite])


def test_a_selection_that_lacks_tasks_scores_its_categories_from_the_others_only_when_it_is_partial():
    groups, _, tasks = olmes_measure.read_selection(os.path.join("data", SELECTION))
    gone = "mmlu_astronomy:rc:bpb::olmes"
    scores = {task: 19.0 if task == "mmlu_college_physics:rc:bpb::olmes" else 1.0 for task in tasks if task != gone}
    pruned = {name: [member for member in members if member != gone] for name, members in groups.items()}
    with pytest.raises(ValueError, match="does not hold"):
        answered(pruned, scores)
    found = answered(pruned, scores, partial=True)  # MMLU's STEM part: the mean of its 17 subjects that are held
    assert found["stem_qa"] == pytest.approx(1 + (19 - 1) / 17 / 9) and found["nonstem_qa"] == pytest.approx(1.0)


def test_a_reserve_holds_other_questions_of_each_task_and_no_task_without_any(tmp_path):
    work = tmp_path / "work"
    (work / "requests").mkdir(parents=True)
    asked = {"a:bpb": 5, "a:rc": 5, "b:bpb": 1}  # questions of each task; a:bpb and a:rc ask the same
    for alias, count in asked.items():
        with gzip.open(work / "requests" / f"{alias}.jsonl.gz", "wt", encoding="utf-8") as file:
            file.writelines(json.dumps(request(doc_id, idx, 0, f"Q{doc_id}? A:", answer)) + "\n"
                            for doc_id in range(count) for idx, answer in enumerate([" yes", " no"]))
    metric = {"a:bpb": "bits_per_byte_corr", "a:rc": "acc_per_char", "b:bpb": "bits_per_byte_corr"}
    (work / "tasks.json").write_text(json.dumps(
        {alias: {"task_name": alias.partition(":")[0], "primary_metric": metric[alias]} for alias in asked}))
    (work / "suites.json").write_text(json.dumps({"s:bpb": ["a:bpb", "small"], "small": ["b:bpb"], "s:rc": ["a:rc"]}))
    requests = olmes_measure.seal(work, "requests", olmes="test", suites=["s:bpb", "s:rc"])
    selection = olmes_measure.select(requests, tmp_path, ["s:bpb", "s:rc"], per_task=2)
    aside = reserve(requests, selection, tmp_path, per_task=2)
    assert is_reserve(aside) and not is_reserve(selection)
    assert olmes_measure.check(aside)["reserve_of"] == selection.name
    groups, metrics, tasks = olmes_measure.read_selection(aside)
    _, _, taken = olmes_measure.read_selection(selection)
    ids = lambda questions: [question["doc_id"] for question in questions]
    assert sorted(tasks) == ["a:bpb", "a:rc"] and groups == {"s:bpb": ["a:bpb"], "s:rc": ["a:rc"]}  # b has no other
    for alias in tasks:  # two of the three questions that the selection does not hold
        assert len(tasks[alias]) == 2 and not set(ids(tasks[alias])) & set(ids(taken[alias]))
    assert ids(tasks["a:bpb"]) == ids(tasks["a:rc"])  # the same for tasks that ask the same
    assert len(tasks["a:rc"][0]["pairs"]) == 2 and len(tasks["a:bpb"][0]["pairs"]) == 1  # as a selection holds them
    assert reserve(requests, selection, tmp_path, per_task=2).name == aside.name  # the same whenever it is made
    with pytest.raises(ValueError, match="was made from"):
        reserve(selection, selection, tmp_path)
