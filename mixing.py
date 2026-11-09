"""Ways of mixing a measured point's model and parts, scored without running the model again.

`record` reads a point's BPB questions as learn.py scores them (olmes-measure's windows of EVAL_LENGTH tokens) and
keeps, at every position of every window, the log-probability that the model and each part give the token that
follows, with the gate's log-weights. `score` scores ways of mixing them with olmes-measure's own formulas: the gate
as trained (the point's own scores), and mixers that go on learning while they read each window, as PAQ's mixers do.
A window's positions before its answer are its question, so a mixer learns from them which reader to trust.
`record` also keeps document memories as further readers (Grave et al.'s continuous cache over the model's final
hidden states), which the gate never saw; mixers give them a prior weight.

    python mixing.py record runs/main/points/00004.000h   # POINT/mixing-SELECTION.pt
    python mixing.py score runs/main/points/00004.000h    # the mixers' suite scores, on all questions and on halves
"""
import argparse
import os

import numpy as np
import olmes_measure
import torch
import torch.nn.functional as F

from learn import EVAL_LENGTH
from olmes import SELECTION, SUITES
from parts import part_outputs


def document_memory(hidden, targets, sharpness, vocab, floor=0.01):
    """Grave et al.'s continuous cache: the log-probability of each position's target under a distribution over the
    tokens that followed the earlier positions of the same row, weighted by exp(sharpness x the cosine of their final
    hidden states) and mixed with `floor` spread over the vocabulary; (B, T) from (B, T, D) states."""
    unit = F.normalize(hidden, dim=-1)
    earlier = torch.ones(hidden.shape[1], hidden.shape[1], dtype=torch.bool).tril(-1)
    scores = (sharpness * unit @ unit.transpose(1, 2)).masked_fill(~earlier, float("-inf"))
    weights = torch.softmax(scores, -1).nan_to_num(0.0)  # the first position has nothing before it
    same = targets[:, :, None] == targets[:, None, :]
    return torch.log((1 - floor) * (weights * same).sum(-1) + floor / vocab)


@torch.no_grad()
def components(mixture, inputs, targets, sharpness=()):
    """At every position, the log-probability of its target under the model, under each part and under a document
    memory of each `sharpness`, and the gate's log-weights (model and parts): (B, T, P) and (B, T, 1 + parts)."""
    losses, hidden = mixture.core(inputs, targets, reduction="none", hidden=True)
    outputs = part_outputs(mixture.parts, inputs, targets)
    log_weights = mixture.gate(hidden, [feature for _, feature in outputs], mixture.names)
    memories = [document_memory(hidden, targets, s, mixture.core.config.vocab_size) for s in sharpness]
    return torch.stack([-losses.view(targets.shape)] + [lp for lp, _ in outputs] + memories, -1), log_weights


def task_rows(encode, bos, groups, metrics, tasks, suites):
    """{task: rows} for every bits-per-byte task of the suites."""
    rows = {}
    for alias in sorted({task for suite in suites for task in olmes_measure.leaves(groups, suite)}):
        if metrics[alias] != "bits_per_byte_corr":
            raise ValueError(f"{alias} is scored by {metrics[alias]}, not bits per byte")
        rows[alias] = olmes_measure.encode_rows(encode, bos, olmes_measure.pairs({alias: tasks[alias]}))
    return rows


def record(mixture, encode, bos, selection, context=EVAL_LENGTH, batch_tokens=4096, suites=SUITES, sharpness=()):
    """The readers' log-probabilities and the gate's log-weights at every position of every window of the suites'
    questions: (N, P) tensors, with each task's windows as rows of (row, offset, length, answer's first position)."""
    groups, metrics, tasks = olmes_measure.read_selection(selection)
    log_probs, log_weights, windows, offset = [], [], {}, 0
    for alias, rows in task_rows(encode, bos, groups, metrics, tasks, suites).items():
        cut = sorted(((index, *window) for index, (tokens, answer) in enumerate(rows)
                      for window in olmes_measure.windows(len(tokens) - 1, answer, context)),
                     key=lambda window: window[2] - window[1], reverse=True)
        kept, at = [], 0
        while at < len(cut):
            longest = cut[at][2] - cut[at][1]
            batch = cut[at:at + max(1, batch_tokens // longest)]
            at += len(batch)
            inputs = torch.full((len(batch), longest), bos, dtype=torch.long)
            targets = torch.zeros((len(batch), longest), dtype=torch.long)  # past a window's end, unread
            for line, (index, start, end, first) in enumerate(batch):
                tokens = torch.as_tensor(rows[index][0])
                inputs[line, :end - start] = tokens[start:end]
                targets[line, :end - start] = tokens[start + 1:end + 1]
            lp, lw = components(mixture, inputs, targets, sharpness)
            for line, (index, start, end, first) in enumerate(batch):
                log_probs.append(lp[line, :end - start].float())
                log_weights.append(lw[line, :end - start].float())
                kept.append((index, offset, end - start, first - start))
                offset += end - start
        windows[alias] = torch.tensor(kept, dtype=torch.long)
    return dict(names=["model"] + list(mixture.names) + [f"memory {s:g}" for s in sharpness], context=context,
                windows=windows, log_probs=torch.cat(log_probs), log_weights=torch.cat(log_weights))


def _logsumexp(values):
    top = values.max(-1, keepdims=True)
    top = np.where(np.isfinite(top), top, 0.0)
    return top[..., 0] + np.log(np.exp(values - top).sum(-1))


def gate_mixer(log_probs, log_weights, valid):
    """The gate as trained: the mixture's own log-probabilities."""
    return _logsumexp(log_weights + log_probs)


def online_mixer(rate):
    """A mixer that adds a bias to the gate's logits and moves it, after every token of the window, along the
    gradient of that token's log-probability under the mixture (each reader's share of the prediction minus its
    weight), so that within a window the readers that have been right gain weight."""

    def mixer(log_probs, log_weights, valid):
        bias = np.zeros(log_probs[:, 0].shape)
        mixed = np.zeros(log_probs.shape[:2])
        for t in range(log_probs.shape[1]):
            logits = log_weights[:, t] + bias
            weights = logits - _logsumexp(logits)[:, None]
            joint = weights + log_probs[:, t]
            mixed[:, t] = _logsumexp(joint)
            share = np.exp(joint - mixed[:, t, None])
            bias += rate * (share - np.exp(weights)) * valid[:, t, None]
        return mixed

    return mixer


def evidence_mixer(rate, keep):
    """A mixer that adds to the gate's logits `rate` times each reader's log-probabilities of the window's tokens so
    far, discounted by `keep` per token: a Bayesian mixture over the window, with the gate as its prior."""

    def mixer(log_probs, log_weights, valid):
        evidence = np.zeros(log_probs[:, 0].shape)
        mixed = np.zeros(log_probs.shape[:2])
        for t in range(log_probs.shape[1]):
            logits = log_weights[:, t] + rate * evidence
            mixed[:, t] = _logsumexp(logits - _logsumexp(logits)[:, None] + log_probs[:, t])
            evidence = np.where(valid[:, t, None], keep * evidence + log_probs[:, t], evidence)
        return mixed

    return mixer


def task_totals(recording, alias, mixer, prior=0.0):
    """Each row's log-likelihood of its answer under `mixer`, summed over the row's windows. The readers that the
    gate does not weigh (document memories) start at weight `prior` each, the gate's readers sharing the rest."""
    windows = recording["windows"][alias].numpy()
    lengths = windows[:, 2]
    gated = recording["log_weights"].shape[1]
    log_probs = np.full((len(windows), lengths.max(), len(recording["names"])), 0.0)
    log_weights = np.zeros(log_probs.shape)  # past a window's end: uniform, and never counted
    extra = log_probs.shape[2] - gated
    with np.errstate(divide="ignore"):
        log_weights[..., gated:] = np.log(prior)
        shift = np.log(1.0 - prior * extra)
    for line, (_, offset, length, _) in enumerate(windows):
        log_probs[line, :length] = recording["log_probs"][offset:offset + length].double().numpy()
        log_weights[line, :length, :gated] = recording["log_weights"][offset:offset + length].double().numpy() + shift
    failed = ~np.isfinite(log_probs).all(1)  # a reader that failed in a window is left out of it
    log_probs = np.where(failed[:, None], 0.0, log_probs)
    log_weights = np.where(failed[:, None], -np.inf, log_weights)
    log_weights = log_weights - _logsumexp(log_weights)[..., None]
    valid = np.arange(lengths.max())[None] < lengths[:, None]
    mixed = mixer(log_probs, log_weights, valid)
    totals = np.zeros(windows[:, 0].max() + 1)
    for line, (row, _, length, first) in enumerate(windows):
        totals[row] += mixed[line, first:length].sum()
    return totals.tolist()


def score_recording(recording, selection, mixer, suites=SUITES, keeps=(None,), prior=0.0):
    """The suites' scores under `mixer` ({field: score}), one for each of `keeps`: None for every question, or a
    function of a question's index that tells which questions to count."""
    groups, metrics, tasks = olmes_measure.read_selection(selection)
    scores = [{} for _ in keeps]
    for alias in recording["windows"]:
        questions, totals = tasks[alias], task_totals(recording, alias, mixer, prior)
        if len(totals) != len(questions):
            raise ValueError(f"{alias}: {len(totals)} rows for {len(questions)} questions")
        for keep, kept in zip(keeps, scores):
            chosen = [i for i in range(len(questions)) if keep is None or keep(i)]
            kept[alias] = olmes_measure.task_score(metrics[alias], [questions[i] for i in chosen],
                                                   [totals[i] for i in chosen], None, [0] * len(chosen))
    reached = olmes_measure.reached(groups, list(suites))
    return [{field: olmes_measure.suite_scores(reached, kept)[suite] for suite, field in suites.items()}
            for kept in scores]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["record", "score"])
    parser.add_argument("point")
    parser.add_argument("--selection", default=None, help=f"default: data/{SELECTION}")
    parser.add_argument("--data", default="data")
    parser.add_argument("--sharpness", type=float, nargs="*", default=[5.0, 10.0, 20.0],
                        help="record a document memory of each sharpness")
    args = parser.parse_args()
    selection = args.selection or os.path.join(args.data, SELECTION)
    path = os.path.join(args.point, f"mixing-{os.path.basename(os.path.normpath(selection))}.pt")
    if args.action == "record":
        from parts import Mixture
        from score import load_point
        _, model, parts, gate, tokenizer = load_point(args.point, args.data)
        model.eval()
        olmes_measure.check(selection)
        torch.save(record(Mixture(model, parts, gate), tokenizer.encode, tokenizer.bos, selection,
                          sharpness=args.sharpness), path)
        print(f"recorded {path}", flush=True)
        return
    recording = torch.load(path, weights_only=False)
    model_alone = lambda log_probs, log_weights, valid: log_probs[..., 0]
    mixers = {"model alone": (model_alone, 0.0), "gate": (gate_mixer, 0.0),
              **{f"online {rate}": (online_mixer(rate), 0.0) for rate in (0.01, 0.03, 0.1, 0.3, 1.0)},
              **{f"evidence {rate} keep {keep}": (evidence_mixer(rate, keep), 0.0)
                 for rate in (0.1, 0.3, 1.0) for keep in (0.9, 0.99, 1.0)}}
    if len(recording["names"]) > recording["log_weights"].shape[1]:  # document memories, at a few prior weights
        for prior in (0.01, 0.03, 0.1):
            mixers[f"gate, memories {prior}"] = (gate_mixer, prior)
            for rate in (0.1, 0.3):
                mixers[f"online {rate}, memories {prior}"] = (online_mixer(rate), prior)
    print("readers:", ", ".join(recording["names"]), flush=True)
    for name, (mixer, prior) in mixers.items():
        whole, even, odd = score_recording(recording, selection, mixer, prior=prior,
                                           keeps=(None, lambda i: i % 2 == 0, lambda i: i % 2 == 1))
        print(f"{name:28s} " + "  ".join(f"{field} {whole[field]:.4f} ({even[field]:.4f}/{odd[field]:.4f})"
                                         for field in whole), flush=True)


if __name__ == "__main__":
    main()
