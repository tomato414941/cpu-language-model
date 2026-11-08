import json
import math

import torch

from olmes import answer_windows, evaluate

VOCAB = 257  # one token per byte, after the BOS token 0


def encode(texts):
    return [[byte + 1 for byte in text.encode("utf-8")] for text in texts]


class Uniform(torch.nn.Module):
    def forward(self, tokens, targets, reduction="none"):
        return torch.where(targets >= 0, math.log(VOCAB), 0.0).view(-1)


def write_answers(directory, tasks, groups):
    for name, requests in tasks.items():
        with open(directory / f"{name}.jsonl", "w") as file:
            file.writelines(json.dumps(request) + "\n" for request in requests)
    (directory / "suites.json").write_text(json.dumps(groups))


def test_a_uniform_model_scores_log2_vocabulary_bits_per_byte_even_for_rows_longer_than_its_context(tmp_path):
    tasks = {"short": [{"context": "Q: 2+2?\nA:", "continuation": " 4"}],
             "long": [{"context": "x" * 50, "continuation": " the long answer"}],
             "code": [{"context": "def f():", "continuation": "\n    return 1"}]}
    write_answers(tmp_path, tasks, {"olmo3:base_easy:qa_bpb": ["short"], "olmo3:base_easy:math_bpb": ["long"],
                                    "olmo3:base_easy:code_bpb": ["code"]})
    scores = evaluate(Uniform(), encode, 0, 16, str(tmp_path), batch_tokens=40)
    for value in scores.values():
        assert abs(value - math.log2(VOCAB)) < 1e-6  # the logits are float32


def test_windows_predict_every_answer_token_once_within_the_context():
    for length, answer, context in [(10, 3, 16), (50, 16, 16), (50, 5, 16), (4096, 700, 2048), (33, 33, 8)]:
        predicted = []
        for start, end, first in answer_windows(length, answer, context):
            assert end - start <= context and start <= first
            predicted += range(first, end)
        assert sorted(predicted) == list(range(length - answer, length))


def test_evaluation_reuses_the_task_scores_already_written_and_nests_groups_as_listed(tmp_path):
    answers = tmp_path / "answers"
    answers.mkdir()
    write_answers(answers, {"a": [], "b": [], "c": []},
                  {"olmo3:base_easy:qa_bpb": ["a"], "olmo3:base_easy:math_bpb": ["a", "b"],
                   "olmo3:base_easy:code_bpb": ["c", "group"], "group": ["a", "b"]})
    scores = tmp_path / "scores.jsonl"
    scores.write_text("".join(json.dumps({"task": task, "bpb": bpb}) + "\n" for task, bpb in
                              [("a", 1.0), ("b", 2.0), ("c", 4.0)]))
    assert evaluate(None, encode, 0, 16, str(answers), scores=str(scores)) == \
        {"qa_bpb": 1.0, "math_bpb": 1.5, "code_bpb": 2.75}


def test_the_answers_log_likelihood_is_what_the_models_distribution_gives_its_tokens():
    from gpt import GPT, GPTConfig
    from olmes import answer_log_likelihoods
    torch.manual_seed(0)
    model = GPT(GPTConfig(sequence_len=64, vocab_size=64, n_layer=2, n_embd=32, short_window=8, train_length=16,
                          head_group=16))
    model.init_weights()
    with torch.no_grad():
        for block in model.transformer.h:
            block.attn.c_proj.weight.normal_(0, 0.1)
            block.mlp.c_proj.weight.normal_(0, 0.1)
    rows = [(torch.randint(1, 64, (n + 1,)), answer) for n, answer in [(12, 3), (30, 5), (7, 7)]]
    expected = []
    for tokens, answer in rows:
        logp = model(tokens[None, :-1])[0]
        expected.append(sum(logp[i, tokens[i + 1]].item() for i in range(len(tokens) - 1 - answer, len(tokens) - 1)))
    got = answer_log_likelihoods(model, rows, 0, 64, batch_tokens=40)
    assert all(abs(a - b) < 1e-4 for a, b in zip(got, expected))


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


def write_rc(directory, name, docs):
    with open(directory / f"{name}.jsonl", "w") as file:
        file.writelines(json.dumps(doc) + "\n" for doc in docs)


def question(metric, label, continuations, uncond=None):
    doc = dict(doc_id=0, label=label, metric=metric,
               choices=[{"context": "Q? A:", "continuation": c} for c in continuations])
    if uncond is not None:
        doc["uncond"] = [{"context": "A:", "continuation": c} for c in uncond]
    return doc


def test_accuracy_follows_each_tasks_measure_as_olmes_does():
    from olmes import score_rc_task
    import tempfile, pathlib
    with tempfile.TemporaryDirectory() as root:
        root = pathlib.Path(root)
        model = Favors(ord("a"))
        cases = [
            # the raw log-likelihood prefers the shorter choice
            ("raw", question("acc_raw", 1, [" aaaa", " a"]), 1.0),
            # per character, " a" and " aaaa" differ only by the leading space's share; the longer is better here
            ("per_char", question("acc_per_char", 0, [" aaaa", " a"]), 1.0),
            # per token with one byte per token, the same as per character
            ("per_token", question("acc_per_token", 1, [" aaaa", " a"]), 0.0),
            # subtracting the likelihood without the question cancels everything: the first of equals wins
            ("uncond", question("acc_uncond", 0, [" b", " a"], uncond=[" b", " a"]), 1.0),
            # the favored byte is what the model would generate, another one is not
            ("greedy_yes", question("greedy_acc", 0, ["aaa"]), 1.0),
            ("greedy_no", question("greedy_acc", 0, ["aba"]), 0.0),
        ]
        for name, doc, expected in cases:
            write_rc(root, name, [doc])
            assert score_rc_task(model, encode, 0, root / f"{name}.jsonl", 16) == expected, name
