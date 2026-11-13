import gzip
import json
import os
import tempfile
from pathlib import Path

import olmes_measure
import pytest
import torch

from olmes import answer_reader, evaluate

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
