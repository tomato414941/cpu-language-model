"""Ways of mixing a measured point's model and parts, scored without running the model again.

`record` reads a point's BPB questions as learn.py scores them (olmes-measure's windows of EVAL_LENGTH tokens) and
keeps, at every position of every window, the log-probability that the model and each part give the token that
follows, with the gate's log-weights. `score` scores ways of mixing them with olmes-measure's own formulas: the gate
as trained (the point's own scores), and mixers that go on learning while they read each window, as PAQ's mixers do.
A window's positions before its answer are its question, so a mixer learns from them which predictor to trust.
`record` reads Paloma's text as well (evaluation.TEXT: the part of it that the line reads, each document in rows of
EVAL_LENGTH tokens that are scored whole), so that a scoring gives the categories that judge a configuration
(evaluation.py): five of what it answers, from the suites, and what it reads, Paloma's aggregate beside six
kinds of its text.
`record` also keeps continuous caches as further predictors (Grave et al.'s continuous cache over the model's final
hidden states), which the gate never saw; mixers give them a prior weight. `corpus-index` predicts the same positions
with corpus indexes (corpus_index.py) under a few settings, and `score` then scores each of their predictions beside
the other predictors at a prior weight; with --together it also scores the predictors that only count or look up (the
parts and the corpus indexes) without the model.

    python mixing.py record runs/main/points/00004.000h   # POINT/mixing-SELECTION.pt
    python mixing.py score runs/main/points/00004.000h    # the mixers' suite scores, on all questions and on halves
    python mixing.py corpus-index runs/main/points/00004.000h --corpus-indexes runs/web   # POINT/corpus-index-web-*.pt
    python mixing.py score runs/main/points/00004.000h --corpus-indexes runs/web
    python mixing.py score runs/main/points/00004.000h --corpus-indexes runs/web runs/code --together   # side by side
    python mixing.py score runs/main/points/00004.000h --beside FILE ...   # other saved predictions, mixed in
    python mixing.py score POINT --corpus-indexes runs/web runs/code --together --beside FILE   # and beside those
    python mixing.py models base=FILE prose=FILE code=FILE   # several models' recordings: one model against many
    python mixing.py models base=FILE prose=FILE --beside POINT/corpus-index-*.pt --predictors 'corpus index 1 0.75' \
        --priors 0.05   # each set of models again, with the corpus indexes' saved predictions beside it
    python mixing.py models base=FILE --beside WEB.pt WEB-2.pt CODE.pt CODE-2.pt --merge 2   # slices read as one
    python mixing.py models base=FILE --beside WEB.pt WEB-2.pt WIKI.pt --merge 2 1   # two slices of one, another whole
    python mixing.py models base=FILE --beside WEB.pt WEB-2.pt WIKI.pt --merge 2 -1   # the two slices, WIKI left out
    python mixing.py models base=FILE --beside WEB.pt CODE.pt --added NEWS.pt BOOKS.pt   # what each adds to those
    python mixing.py temperatures POINT   # the model flattened and sharpened: POINT/beside-temperatures-SELECTION.pt
    python mixing.py dynamic POINT --rates 1e-4 3e-4   # learning while reading: POINT/mixing-dynamic-RATE-SELECTION.pt
    python mixing.py remember POINT --memory 8192   # caches that remember earlier rows: POINT/mixing-remember-*.pt

`dynamic` is dynamic evaluation (Krause et al.): the model learns from Paloma's text while it reads it, each document
from the model as it was, so that the later rows of a long document are predicted by a model fitted to the earlier
ones (the rows are read apart, each without the text before it). Its recording is the point's, with the model's
predictions of what learning could change made again; `models` scores it beside the recording that it came from.
`remember` carries a document across its rows without learning: the continuous caches of a row remember the hidden
states of the document's earlier rows.

Other predictors keep their predictions of a recording's positions in the same form (part_predictions), and
`score --beside` mixes those files' predictions in, each at a prior weight: beside the recording's predictors, or with
--corpus-indexes and --together, beside the corpus indexes as well. `models --beside` mixes them in beside each set of
models: a corpus index's predictions do not depend on the model, so one file serves every model's recording.
"""
import argparse
import json
import math
import os
import time

import numpy as np
import olmes_measure
import torch
import torch.nn.functional as F
from language_model_evaluation.paloma import ALIAS, bits_per_byte
from language_model_evaluation.paloma import rows as text_rows

from corpus_index_server import name_of, open_corpus_index
from learn import EVAL_LENGTH
import evaluation
from evaluation import ANSWERED, READ, SELECTION, TEXT, answered, improvement
from evaluation import read as read_categories
from olmes import SUITES
from gpt import SPARSE
from parts import continuous_caches, part_outputs, remembering_caches
from tokenizer import Tokenizer


@torch.no_grad()
def components(mixture, inputs, targets, sharpness=()):
    """At every position, the log-probability of its target under the model, under each part and under a continuous
    cache of each `sharpness`, and the gate's log-weights (model and parts): (B, T, P) and (B, T, 1 + parts)."""
    losses, hidden = mixture.model(inputs, targets, reduction="none", hidden=True)
    outputs = part_outputs(mixture.parts, inputs, targets)
    log_weights = mixture.gate(hidden, [feature for _, feature in outputs], mixture.names)
    caches = continuous_caches(hidden, targets, sharpness, mixture.model.config.vocab_size) if sharpness else []
    return torch.stack([-losses.view(targets.shape)] + [lp for lp, _ in outputs] + caches, -1), log_weights


def task_rows(encode, bos, groups, metrics, tasks, suites):
    """{task: rows} for every bits-per-byte task of the suites."""
    rows = {}
    for alias in sorted({task for suite in suites for task in olmes_measure.leaves(groups, suite)}):
        if metrics[alias] != "bits_per_byte_corr":
            raise ValueError(f"{alias} is scored by {metrics[alias]}, not bits per byte")
        rows[alias] = olmes_measure.encode_rows(encode, bos, olmes_measure.pairs({alias: tasks[alias]}))
    return rows


def read_rows(encode, bos, selection, context, suites, text=None):
    """What is read, as (its name, its rows): every bits-per-byte task of the suites, and then each domain of `text`,
    an artifact of Paloma's text (language-model-evaluation's paloma.rows), if one is given."""
    groups, metrics, tasks = olmes_measure.read_selection(selection)
    yield from task_rows(encode, bos, groups, metrics, tasks, suites).items()
    if text:
        yield from text_rows(text, encode, bos, context)


def window_batches(encode, bos, selection, context=EVAL_LENGTH, batch_tokens=4096, suites=SUITES, text=None):
    """The windows of the suites' questions, and of `text`'s rows if it is given, in batches, each task's or
    domain's longest first: (task or domain, inputs, targets, windows), a window being (row, start, end, the
    answer's first position) in its row's tokens. A row of text is one window that is all answer."""
    for alias, rows in read_rows(encode, bos, selection, context, suites, text):
        cut = sorted(((index, *window) for index, (tokens, answer) in enumerate(rows)
                      for window in olmes_measure.windows(len(tokens) - 1, answer, context)),
                     key=lambda window: window[2] - window[1], reverse=True)
        at = 0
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
            yield alias, inputs, targets, batch


def record(mixture, encode, bos, selection, context=EVAL_LENGTH, batch_tokens=4096, suites=SUITES, sharpness=(),
           text=None, token_bytes=None):
    """The predictors' log-probabilities and the gate's log-weights at every position of every window of the suites'
    questions: (N, P) tensors, with each task's windows as rows of (row, offset, length, answer's first position).
    With `text`, an artifact of Paloma's text, the same of its rows, each domain's under its alias, with the bytes of
    each row's scored tokens (`bytes`, from `token_bytes`, each token's) and the artifact's name (`text`)."""
    log_probs, log_weights, windows, sizes, offset = [], [], {}, {}, 0
    for alias, inputs, targets, batch in window_batches(encode, bos, selection, context, batch_tokens, suites, text):
        lp, lw = components(mixture, inputs, targets, sharpness)
        for line, (index, start, end, first) in enumerate(batch):
            log_probs.append(lp[line, :end - start].float())
            log_weights.append(lw[line, :end - start].float())
            windows.setdefault(alias, []).append((index, offset, end - start, first - start))
            offset += end - start
            if alias.startswith(ALIAS):  # a row of text, read in this one window
                sizes.setdefault(alias, {})[index] = int(token_bytes[targets[line, :end - start]].sum())
    names = ["model"] + list(mixture.names) + [f"continuous cache {s:g}" for s in sharpness]
    read = {} if not text else dict(text=os.path.basename(os.path.normpath(text)), bytes={
        alias: torch.tensor([rows[index] for index in range(len(rows))]) for alias, rows in sizes.items()})
    return dict(names=names, context=context,
                windows={alias: torch.tensor(kept, dtype=torch.long) for alias, kept in windows.items()},
                log_probs=torch.cat(log_probs), log_weights=torch.cat(log_weights), **read)


def predict_again(recording, predict, encode, bos, selection, batch_tokens=4096, suites=SUITES):
    """What `predict(inputs, targets, model)` gives at every position of a recording, in the recording's order: (N, R)
    from its (B, T, R). `model` is the model's recorded log-probability of each target, (B, T). The text that the
    recording read, if it read one, is read again from the artifact of its name beside the selection."""
    values, offset, lines = [], 0, {}
    text = os.path.join(os.path.dirname(os.path.normpath(selection)), recording["text"]) if "text" in recording \
        else None
    for alias, inputs, targets, batch in window_batches(encode, bos, selection, recording["context"], batch_tokens,
                                                        suites, text):
        model = torch.zeros(inputs.shape)
        line = lines.get(alias, 0)
        for row, (index, start, end, first) in enumerate(batch):
            if recording["windows"][alias][line + row].tolist() != [index, offset, end - start, first - start]:
                raise ValueError(f"{alias}: the recording holds other windows")
            model[row, :end - start] = recording["log_probs"][offset:offset + end - start, 0]
            offset += end - start
        lines[alias] = line + len(batch)
        predicted = predict(inputs, targets, model)
        values.extend(predicted[row, :end - start].float() for row, (_, start, end, _) in enumerate(batch))
    if offset != len(recording["log_probs"]):
        raise ValueError("the recording holds more positions than were read again")
    return torch.cat(values)


# how a corpus index predicts for a recording: (lowest order, discount, whether it starts from the model's
# probabilities)
CORPUS_INDEX_SETTINGS = [(1, 0.5, False), (1, 0.75, False), (1, 0.9, False), (2, 0.75, False), (2, 0.75, True)]
# Counted exactly, each with its prior where the others have a discount (CorpusIndex's exact).
EXACT_SETTINGS = [(1, 256.0, False), (1, 1024.0, False), (1, 4096.0, False), (1, 256.0, True)]


def corpus_index_predictions(recording, corpus_index, encode, bos, selection, settings=CORPUS_INDEX_SETTINGS,
                             suites=SUITES):
    """A corpus index's predictions at a recording's positions under each setting, and its features there: names,
    (N, S) and (N, 2). It predicts in large batches, whose rows the corpus index splits among its threads. A corpus
    index that counts exactly names its settings so."""
    predict = lambda inputs, targets, model: torch.cat(corpus_index.predictions(inputs, targets, settings, model), -1)
    values = predict_again(recording, predict, encode, bos, selection, batch_tokens=1 << 16, suites=suites)
    exact = "exact " if getattr(corpus_index, "exact", False) else ""
    names = [f"{'model+' if based else ''}{exact}corpus index {lowest} {discount:g}"
             for lowest, discount, based in settings]
    return dict(names=names, log_probs=values[:, :len(settings)].clone(), features=values[:, len(settings):].clone())


def temperature_predictions(recording, model, temperatures, encode, bos, selection, **kwargs):
    """The model's predictions at a recording's positions with its distribution flattened or sharpened: at each
    temperature, every token's log-probability divided by it, and the distribution made to sum to one again (above
    one flattens, below one sharpens). Names and (N, temperatures)."""

    @torch.no_grad()
    def predict(inputs, targets, recorded):
        whole = model(inputs)
        return torch.stack([torch.log_softmax(whole / temperature, -1).gather(-1, targets[..., None])[..., 0]
                            for temperature in temperatures], -1)

    values = predict_again(recording, predict, encode, bos, selection, **kwargs)
    return dict(names=[f"model at temperature {temperature:g}" for temperature in temperatures], log_probs=values)


def dynamic_recording(recording, model, encode, bos, selection, rate, chunk=None):
    """A recording as `recording`, with the model's predictions of Paloma's text made again while the model learns
    from what it reads (dynamic evaluation). Each document is read from its start with the model's own weights, a
    piece of `chunk` positions at a time (a row at a time if `chunk` is None), each piece predicted and then learned
    from (an Adam step at `rate` on the model's dense weights; its sparse tables stay), so that the rest of the
    document is predicted by a model fitted to what came before it; each document starts again from the model as it
    was. Nothing is learned from what has not been predicted. The questions, and a document read in one piece, keep
    the recording's values, which nothing learned could change."""
    text = os.path.join(os.path.dirname(os.path.normpath(selection)), recording["text"])
    column = recording["log_probs"][:, 0].clone()
    named = list(model.named_parameters())
    dense = [parameter for name, parameter in named if not name.startswith(SPARSE)]
    flags = [parameter.requires_grad for _, parameter in named]
    kept = [parameter.detach().clone() for parameter in dense]
    for name, parameter in named:
        parameter.requires_grad_(not name.startswith(SPARSE))
    try:
        for alias, rows in text_rows(text, encode, bos, recording["context"]):
            windows = {index: (offset, length, first)
                       for index, offset, length, first in recording["windows"][alias].tolist()}
            for document in documents_of(rows, bos):
                pieces = [(index, at, min(at + (chunk or windows[index][1]), windows[index][1]))
                          for index in document for at in range(windows[index][2], windows[index][1],
                                                                chunk or windows[index][1])]
                if len(pieces) < 2:
                    continue
                with torch.no_grad():
                    for parameter, value in zip(dense, kept):
                        parameter.copy_(value)
                optimizer = torch.optim.Adam(dense, lr=rate)
                for step, (index, start, stop) in enumerate(pieces):
                    offset = windows[index][0]
                    tokens = torch.as_tensor(rows[index][0])
                    wanted = torch.full((1, stop), -1, dtype=torch.long)
                    wanted[0, start:stop] = tokens[start + 1:stop + 1]
                    with torch.enable_grad():
                        losses = model(tokens[None, :stop], wanted, reduction="none").view(stop)[start:stop]
                    column[offset + start:offset + stop] = -losses.detach().float()
                    if step < len(pieces) - 1:  # the last piece teaches nothing that is read after it
                        optimizer.zero_grad(set_to_none=True)
                        losses.mean().backward()
                        optimizer.step()
    finally:
        with torch.no_grad():
            for parameter, value in zip(dense, kept):
                parameter.copy_(value)
        for (_, parameter), flag in zip(named, flags):
            parameter.requires_grad_(flag)
            parameter.grad = None
    log_probs = recording["log_probs"].clone()
    log_probs[:, 0] = column
    return dict(recording, log_probs=log_probs)


def documents_of(rows, bos):
    """The rows of each document of a domain's rows, which follow one another, each document's first one opened by
    BOS: [range of row indices]."""
    starts = [index for index, (tokens, _) in enumerate(rows) if tokens[0] == bos] + [len(rows)]
    return [range(begin, end) for begin, end in zip(starts, starts[1:])]


@torch.no_grad()
def remembering_recording(recording, model, encode, bos, selection, memory=8192):
    """A recording as `recording`, with its continuous caches of Paloma's text made again so that they remember the
    rows of the same document read before (the rows are read apart, each without the text before it): a row's cache
    weighs, beside the row's own earlier positions, the last `memory` positions of the document before the row (their
    final hidden states and the tokens that followed them). The model's predictions stay, and so do the questions and
    a document read in one row."""
    text = os.path.join(os.path.dirname(os.path.normpath(selection)), recording["text"])
    columns = [at for at, name in enumerate(recording["names"]) if name.startswith("continuous cache ")]
    sharpness = [float(recording["names"][at].removeprefix("continuous cache ")) for at in columns]
    log_probs = recording["log_probs"].clone()
    vocab = model.config.vocab_size
    for alias, rows in text_rows(text, encode, bos, recording["context"]):
        windows = {index: (offset, length, first)
                   for index, offset, length, first in recording["windows"][alias].tolist()}
        for document in documents_of(rows, bos):
            if len(document) < 2:
                continue
            kept, remembered = torch.zeros(0, model.config.n_embd), torch.zeros(0, dtype=torch.long)
            for index in document:
                offset, length, first = windows[index]
                tokens = torch.as_tensor(rows[index][0])
                inputs, following = tokens[None, :length], tokens[1:length + 1].clone()
                following[:first] = -1
                _, hidden = model(inputs, following[None], reduction="none", hidden=True)
                caches = remembering_caches(hidden[0], following, kept, remembered, sharpness, vocab)
                for at, values in zip(columns, caches):
                    log_probs[offset + first:offset + length, at] = values[first:].float()
                kept = torch.cat([kept, F.normalize(hidden[0].float(), dim=-1)])[-memory:]
                remembered = torch.cat([remembered, following])[-memory:]
    return dict(recording, log_probs=log_probs)


def recording_of(point, data="data", selection=None):
    """A point's recording (the action record), with its selection's directory and its name."""
    selection = selection or os.path.join(data, SELECTION)
    named = os.path.basename(os.path.normpath(selection))
    return torch.load(os.path.join(point, f"mixing-{named}.pt"), weights_only=False), selection, named


def part_predictions(recording, parts, encode, bos, selection, suites=SUITES, batch_tokens=1 << 16):
    """The predictions of `parts` (anything with a name, features and target_log_probs) at a recording's positions,
    and their features there: names, (N, parts) and (N, all their features). They predict about `batch_tokens`
    tokens at a time."""

    def predict(inputs, targets, model):
        outputs = [part.target_log_probs(inputs, targets) for part in parts]
        return torch.cat([torch.stack([log_probs for log_probs, _ in outputs], -1)]
                         + [features for _, features in outputs], -1)

    values = predict_again(recording, predict, encode, bos, selection, batch_tokens=batch_tokens, suites=suites)
    return dict(names=[part.name for part in parts], log_probs=values[:, :len(parts)].clone(),
                features=values[:, len(parts):].clone())


def ungated(recording, predictors):
    """The recording with only `predictors` (names), none of them weighed by the gate, so that they mix from their
    prior weights alone: for mixtures without the model, whose hidden state the gate reads."""
    columns = [recording["names"].index(name) for name in predictors]
    return dict(recording, names=list(predictors), log_probs=recording["log_probs"][:, columns],
                log_weights=recording["log_weights"][:, :0])


def side_by_side(recordings, whole=None):
    """Several models' recordings of the same positions ({label: recording}) as one without a gate: each model as a
    predictor of its own, named after its label, with the other predictors (the parts and continuous caches) of the
    recording `whole` beside them: the first of them, if none is given. Of the others only the windows and the
    model's own predictions are read."""
    whole = next(iter(recordings.values())) if whole is None else whole
    for other in recordings.values():
        if other["windows"].keys() != whole["windows"].keys() or any(
                not torch.equal(whole["windows"][alias], other["windows"][alias]) for alias in whole["windows"]):
            raise ValueError("the recordings hold other windows")
    models = [recording["log_probs"][:, :1] for recording in recordings.values()]
    return dict(whole, names=[f"{label} model" for label in recordings] + whole["names"][1:],
                log_probs=torch.cat(models + [whole["log_probs"][:, 1:]], 1), log_weights=whole["log_weights"][:, :0])


def _logsumexp(values):
    top = values.max(-1, keepdims=True)
    top = np.where(np.isfinite(top), top, 0.0)
    return top[..., 0] + np.log(np.exp(values - top).sum(-1))


def gate_mixer(log_probs, log_weights, valid):
    """The gate as trained: the mixture's own log-probabilities."""
    return _logsumexp(log_weights + log_probs)


def online_mixer(rate):
    """A mixer that adds a bias to the gate's logits and moves it, after every token of the window, along the
    gradient of that token's log-probability under the mixture (each predictor's share of the prediction minus its
    weight), so that within a window the predictors that have been right gain weight."""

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
    """A mixer that adds to the gate's logits `rate` times each predictor's log-probabilities of the window's tokens so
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


def row_totals(recording, mixer, prior=0.0, positions=1 << 19):
    """Each row's log-likelihood of its answer under `mixer`, summed over the row's windows: {task or domain: [nats]}.
    The predictors that the gate does not weigh (continuous caches, corpus indexes) start at weight `prior` (one for
    all, or one for each), the gate's predictors sharing the rest. A mixer reads each window by itself, so the
    windows are mixed in batches of about `positions` positions, the longest first, whatever they belong to."""
    gated, predictors = recording["log_weights"].shape[1], len(recording["names"])
    priors = np.broadcast_to(np.asarray(prior, dtype=float), (predictors - gated,))
    with np.errstate(divide="ignore", invalid="ignore"):
        late = np.log(priors)
        shift = np.log(1.0 - priors.sum())  # what the gate's predictors share, if there are any
    every = sorted(((alias, *window) for alias, kept in recording["windows"].items() for window in kept.tolist()),
                   key=lambda window: window[3], reverse=True)
    totals = {alias: np.zeros(int(kept[:, 0].max()) + 1) for alias, kept in recording["windows"].items()}
    at = 0
    while at < len(every):
        batch = every[at:at + max(1, positions // every[at][3])]
        at += len(batch)
        lengths = np.array([length for _, _, _, length, _ in batch])
        log_probs = np.zeros((len(batch), lengths.max(), predictors))
        log_weights = np.zeros(log_probs.shape)  # past a window's end: uniform, and never counted
        log_weights[..., gated:] = late
        for line, (_, _, offset, length, _) in enumerate(batch):
            log_probs[line, :length] = recording["log_probs"][offset:offset + length].double().numpy()
            log_weights[line, :length, :gated] = \
                recording["log_weights"][offset:offset + length].double().numpy() + shift
        failed = ~np.isfinite(log_probs).all(1)  # a predictor that failed in a window is left out of it
        log_probs = np.where(failed[:, None], 0.0, log_probs)
        log_weights = np.where(failed[:, None], -np.inf, log_weights)
        log_weights = log_weights - _logsumexp(log_weights)[..., None]
        valid = np.arange(lengths.max())[None] < lengths[:, None]
        mixed = mixer(log_probs, log_weights, valid)
        for line, (alias, row, _, length, first) in enumerate(batch):
            totals[alias][row] += mixed[line, first:length].sum()
    return {alias: values.tolist() for alias, values in totals.items()}


def score_recording(recording, selection, mixer, suites=SUITES, keeps=(None,), prior=0.0, rows=None):
    """The suites' scores under `mixer` ({field: score}), one for each of `keeps`: None for every question, or a
    function of a question's index that tells which questions to count. Of the three suites of SUITES, the scores of
    the categories of what a model answers (evaluation.ANSWERED) come with them, and of a recording that holds
    Paloma's text, the categories of what it reads (evaluation.READ) come with the scores of every question. A reserve's
    categories are of the tasks and of the text that it holds. `rows`, a dict, is given each task's questions'
    log-likelihoods of their answers, and each domain's rows' ({task or domain: [nats]})."""
    groups, metrics, tasks = olmes_measure.read_selection(selection)
    partial = olmes_measure.is_reserve(selection)
    scores, domains = [{} for _ in keeps], {}
    for alias, totals in row_totals(recording, mixer, prior).items():
        if rows is not None:
            rows[alias] = totals
        if alias.startswith(ALIAS):  # a domain of the text: the bits per byte of its rows
            sizes = recording["bytes"][alias]
            if len(totals) != len(sizes):
                raise ValueError(f"{alias}: {len(totals)} rows, and the bytes of {len(sizes)}")
            domains[alias.removeprefix(ALIAS)] = bits_per_byte(sum(totals), int(sizes.sum()))
            continue
        questions = tasks[alias]
        if len(totals) != len(questions):
            raise ValueError(f"{alias}: {len(totals)} rows for {len(questions)} questions")
        for keep, kept in zip(keeps, scores):
            chosen = [i for i in range(len(questions)) if keep is None or keep(i)]
            kept[alias] = olmes_measure.task_score(metrics[alias], [questions[i] for i in chosen],
                                                   [totals[i] for i in chosen], None, [0] * len(chosen))
    reached = olmes_measure.reached(groups, list(suites))
    found = [{field: olmes_measure.suite_scores(reached, kept)[suite] for suite, field in suites.items()}
             for kept in scores]
    if suites is SUITES:  # the three suites whole: the categories of what a model answers come from their tasks
        found = [{**fields, **answered(groups, kept, partial)} for fields, kept in zip(found, scores)]
    if domains:
        read = read_categories(domains, partial)
        found = [{**fields, **read} if keep is None else fields for fields, keep in zip(found, keeps)]
    return found


def ways(recording, priors=(0.1,), saved=(), indexed=(), together=False, predictors=None):
    """The ways of mixing that `score` scores, each as (its name, the recording with its predictors, the mixer, the
    prior weights of the predictors that the gate does not weigh).

    Of a recording alone: the model alone, the gate, and mixers that go on learning, with the continuous caches at a
    few prior weights. With `saved` predictions of the recording's positions (each a dict of names and log_probs) or
    `indexed` ones (each a corpus index's (label, predictions)): beside the mixing that score.py does (online 0.3, the
    continuous caches at 0.1), at each of `priors`: each saved prediction and all of them; each corpus index's
    predictions alone and beside; or with `together`, the corpus indexes side by side, each a predictor of its own,
    then each saved prediction beside them and all of those, and the predictors that only count or look up (the parts
    and the corpus indexes) without the model. `predictors` names the predictions to keep; of a kind (the corpus
    indexes', the saved ones) of which it names none, all are kept."""
    gated = recording["log_weights"].shape[1]
    caches = len(recording["names"]) - gated
    last = lambda log_probs, log_weights, valid: log_probs[..., -1]
    named = lambda names: [name for name in names if name in (predictors or ())] or list(names)

    def beside(recording, names, columns):
        return dict(recording, names=recording["names"] + list(names),
                    log_probs=torch.cat([recording["log_probs"], *columns], 1))

    if not saved and not indexed:
        yield "model alone", recording, lambda log_probs, log_weights, valid: log_probs[..., 0], 0.0
        yield "gate", recording, gate_mixer, 0.0
        for rate in (0.01, 0.03, 0.1, 0.3, 1.0):
            yield f"online {rate}", recording, online_mixer(rate), 0.0
        for rate in (0.1, 0.3, 1.0):
            for keep in (0.9, 0.99, 1.0):
                yield f"evidence {rate} keep {keep}", recording, evidence_mixer(rate, keep), 0.0
        if caches:  # continuous caches, at a few prior weights
            for prior in (0.01, 0.03, 0.1):
                yield f"gate, continuous caches {prior}", recording, gate_mixer, prior
                for rate in (0.1, 0.3):
                    yield f"online {rate}, continuous caches {prior}", recording, online_mixer(rate), prior
        return
    yield "gate", recording, gate_mixer, 0.0
    yield "online 0.3, continuous caches 0.1", recording, online_mixer(0.3), 0.1
    every = [(name, predictions["log_probs"][:, column:column + 1])
             for predictions in saved for column, name in enumerate(predictions["names"])]
    chosen = [(name, column) for name, column in every if name in named([name for name, _ in every])]
    if not indexed:
        for prior in priors:
            for name, column in chosen:
                yield f"{name} at {prior:g}", beside(recording, [name], [column]), online_mixer(0.3), \
                    [0.1] * caches + [prior]
            if len(chosen) > 1:
                yield (f"all {len(chosen)} at {prior:g} each", beside(recording, *zip(*chosen)), online_mixer(0.3),
                       [0.1] * caches + [prior] * len(chosen))
        return
    if not together:
        for label, predictions in indexed:
            for column, predictor in enumerate(predictions["names"]):
                if predictor not in named(predictions["names"]):
                    continue
                one = beside(recording, [predictor], [predictions["log_probs"][:, column:column + 1]])
                yield f"{label}: {predictor} alone", one, last, 0.0
                for prior in priors:
                    yield f"{label}: {predictor} at {prior:g}", one, online_mixer(0.3), [0.1] * caches + [prior]
        return
    for predictor in named(indexed[0][1]["names"]):
        columns = [predictions["log_probs"][:, predictions["names"].index(predictor)][:, None]
                   for _, predictions in indexed]
        side = beside(recording, [f"{label} {predictor}" for label, _ in indexed], columns)
        for prior in priors:
            weights = [0.1] * caches + [prior] * len(columns)
            if sum(weights) >= 1:  # nothing would be left for the model
                print(f"together: {predictor} at {prior:g} each: not scored, the prior weights sum to "
                      f"{sum(weights):g}", flush=True)
                continue
            yield f"together: {predictor} at {prior:g} each", side, online_mixer(0.3), weights
            for name, column in chosen:
                yield (f"together and {name} at {prior:g}", beside(side, [name], [column]), online_mixer(0.3),
                       weights + [prior])
            if len(chosen) > 1 and sum(weights) + prior * len(chosen) < 1:
                yield (f"together and all {len(chosen)} at {prior:g} each", beside(side, *zip(*chosen)),
                       online_mixer(0.3), weights + [prior] * len(chosen))
        if predictor.startswith("model+"):
            continue
        # without the model: the predictors that only count or look up, starting at equal weights
        parts, corpus_indexes = recording["names"][1:gated], side["names"][len(recording["names"]):]
        for name, only in (("the parts and the corpus indexes", parts + corpus_indexes),
                           ("the corpus indexes", corpus_indexes)):
            yield (f"without the model, {name}: {predictor}", ungated(side, only), online_mixer(0.3),
                   [1 / len(only)] * len(only))


def only(predictions, predictors):
    """Saved predictions with those of their predictors alone that `predictors` names (all, if it names none); a
    corpus index's features stay with them."""
    kept = [column for column, name in enumerate(predictions["names"]) if name in (predictors or ())]
    if not kept:
        return predictions
    features = {"features": predictions["features"]} if "features" in predictions else {}
    return dict(names=[predictions["names"][column] for column in kept],
                log_probs=predictions["log_probs"][:, kept].clone(), **features)


def as_one(slices):
    """Several corpus indexes' saved predictions of the same positions, read as one corpus index's: at each position
    the slices whose context was found longest predict, each in proportion to that context's occurrences in it, and
    where no slice found its context, all equally. One corpus index of all their text would add their counts at every
    order; this comes near it from predictions that were made with one slice in memory at a time. The slices are
    taken in turn, so that a few of them are held at once however many there are (they may come from a generator).
    The features are those that one corpus index of all their text would give: the longest order whose context
    occurs, and that context's occurrences in all of them."""
    names = None
    for predictions in slices:
        order = torch.expm1(predictions["features"][:, 0].double()).round()
        weight = torch.expm1(predictions["features"][:, 1].double())
        log_probs = predictions["log_probs"].double()
        weighed = log_probs + weight.log()[:, None]  # log(occurrences x probability); -inf without occurrences
        if names is None:
            names, longest, occurrences, found, every, count = (predictions["names"], order, weight, weighed,
                                                                log_probs, 1)
            continue
        longer, same = (order > longest)[:, None], (order == longest)[:, None]
        found = torch.where(longer, weighed, torch.where(same, torch.logaddexp(found, weighed), found))
        occurrences = torch.where(longer[:, 0], weight, torch.where(same[:, 0], occurrences + weight, occurrences))
        longest = torch.maximum(longest, order)
        every, count = torch.logaddexp(every, log_probs), count + 1
    log_probs = torch.where((occurrences > 0)[:, None], found - occurrences.log()[:, None], every - math.log(count))
    return dict(names=names, log_probs=log_probs.float(),
                features=torch.log1p(torch.stack([longest, occurrences], 1)).float())


def load_models(entries, beside=(), predictors=None, merge=(1,)):
    """What `models` scores, read from its files: the recordings ({label: recording}, each entry LABEL=FILE), the
    first whole and of the later ones only what is read of them (their windows and their model's predictions), and
    the saved predictions of the files `beside`, with the predictors that `predictors` names alone. With `merge`,
    files in a row are slices of one corpus index and are read as one (as_one): every so many of them, or, when it
    gives several sizes, so many for each corpus index in turn; a negative size leaves so many files out, so that
    one list of files serves groupings of different parts of it."""
    recordings = {}
    for label, file in (entry.split("=", 1) for entry in entries):
        recording = torch.load(file, weights_only=False)
        recordings[label] = recording if not recordings else dict(
            windows=recording["windows"], log_probs=recording["log_probs"][:, :1].clone())
    sizes = list(merge) if len(merge) > 1 or merge[0] < 1 else list(merge) * (len(beside) // merge[0])
    if 0 in sizes or sum(map(abs, sizes)) != len(beside):
        raise ValueError(f"{len(beside)} files of saved predictions are not groups of {' '.join(map(str, merge))}")
    saved, start = [], 0
    for size in sizes:  # only what is scored stays in memory, slice by slice
        if size > 0:
            slices = (only(torch.load(file, weights_only=False), predictors) for file in beside[start:start + size])
            saved.append(as_one(slices) if size > 1 else next(slices))
        start += abs(size)
    return recordings, saved


def load_candidates(files, predictors=None):
    """Saved predictions to try one at a time beside what `models` scores, each with the predictors that
    `predictors` names alone, as (its file's name without the extension, the predictions)."""
    return [(os.path.splitext(os.path.basename(file))[0], only(torch.load(file, weights_only=False), predictors))
            for file in files]


def model_sets(recordings, prior=0.7, mixers=False, saved=(), predictors=None, priors=(0.1,), plain=False,
               candidates=()):
    """The sets of models that `models` scores, each as (its name, the models' recordings side by side, the mixer, the
    prior weights): each model alone, the models after the first together, and all of them. The first recording's
    other predictors (its parts and continuous caches) stand beside every set, so that the sets differ in their
    models alone; of the later recordings only the windows and the model's predictions are read. The models share
    `prior` at a row's start and the other predictors share the rest; the mixer goes on learning at rate 0.3. With
    `mixers`, each set of several models is also scored under other mixers: ones that learn slower and faster, and
    ones that weigh each predictor by how well it has predicted the row so far. With `plain`, each model is also
    scored by itself, with no other predictor beside it, and with `saved` predictions, by itself with them alone
    beside it: what write.py mixes when the model writes, which leaves the continuous caches out.

    With `saved` predictions of the same positions (each a dict of names and log_probs, as a corpus index's are),
    each set is scored again with those of them that `predictors` names (all, if it names none) beside it, each at
    each of `priors`; the models and the other predictors share what that leaves, in the same proportions.

    With `candidates` ((label, predictions) of the same positions), each set is scored again with each candidate's
    predictions added to the saved ones in turn, and with all of them, each at the same prior as the saved ones:
    what each candidate adds to what is already beside the models. A row that would leave the models and the other
    predictors nothing is left out."""
    labels = list(recordings)
    sets = [[label] for label in labels] + ([labels[1:], labels] if len(labels) > 2 else [labels])
    others = {"online 0.1": online_mixer(0.1), "online 1": online_mixer(1.0),
              "evidence 0.3 keep 0.99": evidence_mixer(0.3, 0.99), "evidence 1 keep 0.99": evidence_mixer(1.0, 0.99),
              "evidence 1 keep 1": evidence_mixer(1.0, 1.0)}
    every = [(name, predictions["log_probs"][:, column:column + 1])
             for predictions in saved for column, name in enumerate(predictions["names"])]
    named = [name for name, _ in every if name in (predictors or ())]
    added = [(name, column) for name, column in every if not named or name in named]
    # each candidate by its label, and by its predictors' names too when it has several
    tried = [(label if len(predictions["names"]) == 1 else f"{label} {name}",
              predictions["log_probs"][:, column:column + 1])
             for label, predictions in candidates for column, name in enumerate(predictions["names"])]
    whole = recordings[labels[0]]
    if any(len(column) != len(whole["log_probs"]) for _, column in added + tried):
        raise ValueError("the saved predictions are of other positions than the recordings")
    for chosen in dict.fromkeys(map(tuple, sets)):
        beside = side_by_side({label: recordings[label] for label in chosen}, whole)
        rest = len(beside["names"]) - len(chosen)
        shares = lambda left: [prior * left / len(chosen)] * len(chosen) + [(1 - prior) * left / rest] * rest
        yield " + ".join(chosen), beside, online_mixer(0.3), shares(1.0)
        if plain and len(chosen) == 1:
            alone = ungated(beside, beside["names"][:1])
            yield f"{chosen[0]}, the model by itself", alone, online_mixer(0.3), [1.0]
            for each in priors if added else ():  # what write.py mixes when the model writes: no continuous cache
                if each * len(added) < 1:
                    yield (f"{chosen[0]}, the model by itself, with {len(added)} beside at {each:g} each",
                           dict(alone, names=alone["names"] + [name for name, _ in added],
                                log_probs=torch.cat([alone["log_probs"], *(column for _, column in added)], 1)),
                           online_mixer(0.3), [1 - each * len(added)] + [each] * len(added))
        if mixers and len(chosen) > 1:
            for name, mixer in others.items():
                yield f"{' + '.join(chosen)}, {name}", beside, mixer, shares(1.0)
        if added or tried:
            wider = dict(beside, names=beside["names"] + [name for name, _ in added],
                         log_probs=torch.cat([beside["log_probs"], *(column for _, column in added)], 1))
            additions = [(f"with {len(added)} beside", [])] if added else []
            additions += [(f"with {len(added)} beside and {label}" if added else f"with {label}", [(label, column)])
                          for label, column in tried]
            if len(tried) > 1:
                additions.append((f"with {len(added)} beside and all {len(tried)}" if added
                                  else f"with all {len(tried)}", tried))
            for each in priors:
                for name, more in additions:
                    count = len(added) + len(more)
                    if each * count >= 1:  # nothing would be left for the models and the other predictors
                        print(f"{' + '.join(chosen)}, {name} at {each:g} each: not scored, the prior weights sum to "
                              f"{each * count:g}", flush=True)
                        continue
                    side = wider if not more else dict(
                        wider, names=wider["names"] + [label for label, _ in more],
                        log_probs=torch.cat([wider["log_probs"], *(column for _, column in more)], 1))
                    yield (f"{' + '.join(chosen)}, {name} at {each:g} each", side, online_mixer(0.3),
                           shares(1 - each * count) + [each] * count)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["record", "corpus-index", "temperatures", "dynamic", "remember", "score",
                                           "models"])
    parser.add_argument("point", nargs="+", help="the point; for models, the recordings to compare, as LABEL=FILE")
    parser.add_argument("--temperatures", type=float, nargs="+", default=[0.8, 0.9, 1.1, 1.25],
                        help="for temperatures: predict with the model's distribution at each of these")
    parser.add_argument("--selection", default=None, help=f"default: data/{SELECTION}")
    parser.add_argument("--rates", type=float, nargs="+", default=[1e-4, 3e-4, 1e-3],
                        help="for dynamic: the learning rates at which the model learns while it reads, a recording "
                             "for each")
    parser.add_argument("--chunk", type=int, default=None,
                        help="for dynamic: learn after every so many positions of a row (default: after each row)")
    parser.add_argument("--memory", type=int, default=8192,
                        help="for remember: how many of a document's positions before a row its caches remember")
    parser.add_argument("--reserve", action="store_true",
                        help="read the questions and the text that are kept aside instead (evaluation.RESERVE "
                             "and evaluation.TEXT_RESERVE in the data directory): at milestones alone")
    parser.add_argument("--text", default=None,
                        help=f"for record: the artifact of Paloma's text to read as well, which stays beside the "
                             f"selection (default: {TEXT} there; '' for the questions alone)")
    parser.add_argument("--data", default="data")
    parser.add_argument("--sharpness", type=float, nargs="*", default=[5.0, 10.0, 20.0],
                        help="record a continuous cache of each sharpness")
    parser.add_argument("--corpus-indexes", nargs="*", default=[], metavar="DIRECTORY",
                        help="the corpus indexes to predict the recording's positions with, or whose predictions to "
                             "score; NAME@HOST:PORT for one that a server keeps (corpus_index_server.py)")
    parser.add_argument("--priors", type=float, nargs="*", default=[0.1],
                        help="score a corpus index's predictions beside the other predictors at each of these prior "
                             "weights")
    parser.add_argument("--predictors", nargs="*", default=None,
                        help="score only these of the corpus indexes' predictions and of the saved ones; of a kind "
                             "of which it names none, all are scored")
    parser.add_argument("--beside", nargs="*", default=[], metavar="FILE",
                        help="score these saved predictions of the recording's positions beside its predictors, "
                             "each at each of the prior weights; with --corpus-indexes and --together, beside the "
                             "corpus indexes too; for models, beside each set of models (corpus indexes' saved "
                             "predictions, for instance)")
    parser.add_argument("--added", nargs="*", default=[], metavar="FILE",
                        help="for models: score each set again with each of these saved predictions added to those "
                             "of --beside in turn, and with all of them, each named by its file's name: what each "
                             "adds to what is already there")
    parser.add_argument("--models-prior", type=float, default=0.7,
                        help="for models: the weight that the models share at a row's start, the rest being the "
                             "other predictors'")
    parser.add_argument("--mixers", action="store_true",
                        help="for models: score each set of several models under other mixers as well")
    parser.add_argument("--plain", action="store_true",
                        help="for models: score each model by itself as well, with no other predictor beside it")
    parser.add_argument("--merge", type=int, nargs="+", default=[1], metavar="SLICES",
                        help="for models: every so many files of --beside in a row are the predictions of slices of "
                             "one corpus index, and are read as one: at each position the slices whose context was "
                             "found longest predict; several numbers give each corpus index's slices in turn, "
                             "and a negative one leaves so many files out")
    parser.add_argument("--rows", default=None, metavar="FILE",
                        help="for models: keep each set's questions' log-likelihoods of their answers in this JSON "
                             "file ({set: {task: [nats]}}), to see where a gain comes from")
    parser.add_argument("--scores", default=None, metavar="FILE",
                        help="for models: keep each set's scores in this JSON file ({set: {suite or category: "
                             "BPB}}), to hold a configuration against another's")
    parser.add_argument("--together", action="store_true",
                        help="score the corpus indexes' predictions side by side, each corpus index a predictor of "
                             "its own")
    parser.add_argument("--orders", type=int, default=16, help="the longest order at which a corpus index predicts")
    parser.add_argument("--samples", type=int, default=256,
                        help="the most occurrences a corpus index counts per order")
    parser.add_argument("--exact", action="store_true",
                        help="for corpus-index: also predict counting exactly, at each setting of EXACT_SETTINGS "
                             "(named 'exact corpus index LOWEST PRIOR')")
    args = parser.parse_args()
    selection = args.selection or os.path.join(args.data, evaluation.RESERVE if args.reserve else SELECTION)
    named = os.path.basename(os.path.normpath(selection))

    rows, scores = {}, {}  # each way's questions' log-likelihoods and its scores, for --rows and --scores

    def show(name, recording, mixer, prior):
        whole, even, odd = score_recording(recording, selection, mixer, prior=prior, rows=rows.setdefault(name, {}),
                                           keeps=(None, lambda i: i % 2 == 0, lambda i: i % 2 == 1))
        scores[name] = whole
        line = (f"{name:44s} " + "  ".join(f"{field} {whole[field]:.4f} ({even[field]:.4f}/{odd[field]:.4f})"
                                           for field in SUITES.values())
                + "  | " + "  ".join(f"{category} {whole[category]:.4f}" for category in ANSWERED))
        if all(category in whole for category in READ):  # with the text: every category, held to the first way
            line += ("  | " + "  ".join(f"{category} {whole[category]:.4f}" for category in READ)
                     + f"  | {improvement(whole, next(iter(scores.values()))):+.2%} on the first")
        print(line, flush=True)

    if args.action == "models":  # each set of models with the same other predictors, mixed from the same weights
        recordings, saved = load_models(args.point, args.beside, args.predictors, args.merge)
        candidates = load_candidates(args.added, args.predictors)
        for name, beside, mixer, priors in model_sets(recordings, args.models_prior, args.mixers, saved,
                                                      args.predictors, args.priors, args.plain, candidates):
            show(name, beside, mixer, priors)
        for file, kept in ((args.rows, rows), (args.scores, scores)):
            if file:
                with open(file, "w") as output:
                    json.dump(kept, output)
        return
    args.point, = args.point
    path = os.path.join(args.point, f"mixing-{named}.pt")
    # a corpus index's name with its orders and samples, when not the default ones
    label = lambda entry: (name_of(entry) + ("" if args.orders == 16 else f"-orders{args.orders}")
                           + ("" if args.samples == 256 else f"-samples{args.samples}"))
    predictions_path = lambda entry: os.path.join(args.point, f"corpus-index-{label(entry)}-{named}.pt")
    if args.action == "record":
        from parts import Mixture
        from score import load_point
        tokenizer = Tokenizer.load(os.path.join(args.data, "tokenizer"))
        # the corpus indexes that the point learned beside, its parts again
        opened = [open_corpus_index(entry, tokenizer.vocab, tokenizer.bos) for entry in args.corpus_indexes]
        _, model, parts, gate, tokenizer = load_point(args.point, args.data, corpus_indexes=opened)
        model.eval()
        olmes_measure.check(selection)
        read = args.text if args.text is not None else os.path.join(
            os.path.dirname(os.path.normpath(selection)), evaluation.TEXT_RESERVE if args.reserve else TEXT)
        if read:
            olmes_measure.check(read)
        torch.save(record(Mixture(model, parts, gate), tokenizer.encode, tokenizer.bos, selection,
                          sharpness=args.sharpness, text=read, token_bytes=torch.tensor(tokenizer.token_bytes)), path)
        print(f"recorded {path}", flush=True)
        return
    recording = torch.load(path, weights_only=False)
    if args.action == "temperatures":
        from score import load_point
        _, model, _, _, tokenizer = load_point(args.point, args.data, names=[])
        saved = os.path.join(args.point, f"beside-temperatures-{named}.pt")
        torch.save(temperature_predictions(recording, model, args.temperatures, tokenizer.encode, tokenizer.bos,
                                           selection), saved)
        print(f"predicted {saved}", flush=True)
        return
    if args.action == "dynamic":
        from score import load_point
        _, model, _, _, tokenizer = load_point(args.point, args.data, names=[])
        for rate in args.rates:
            start = time.time()
            pieces = "" if args.chunk is None else f"-chunk{args.chunk}"
            saved = os.path.join(args.point, f"mixing-dynamic-{rate:g}{pieces}-{named}.pt")
            torch.save(dynamic_recording(recording, model, tokenizer.encode, tokenizer.bos, selection, rate,
                                         args.chunk), saved)
            print(f"recorded {saved} in {time.time() - start:.0f} s", flush=True)
        return
    if args.action == "remember":
        from score import load_point
        _, model, _, _, tokenizer = load_point(args.point, args.data, names=[])
        start = time.time()
        saved = os.path.join(args.point, f"mixing-remember-{args.memory}-{named}.pt")
        torch.save(remembering_recording(recording, model, tokenizer.encode, tokenizer.bos, selection, args.memory),
                   saved)
        print(f"recorded {saved} in {time.time() - start:.0f} s", flush=True)
        return
    if args.action == "corpus-index":
        tokenizer = Tokenizer.load(os.path.join(args.data, "tokenizer"))
        # only the model's predictions are needed again: leave the memory to the corpus index
        recording = dict({key: recording[key] for key in ("context", "windows", "text") if key in recording},
                         log_probs=recording["log_probs"][:, :1].clone())
        for entry in args.corpus_indexes:
            start = time.time()
            corpus_index = open_corpus_index(entry, tokenizer.vocab, tokenizer.bos, orders=args.orders,
                                             samples=args.samples)
            predictions = corpus_index_predictions(recording, corpus_index, tokenizer.encode, tokenizer.bos, selection)
            if args.exact:
                exact = open_corpus_index(entry, tokenizer.vocab, tokenizer.bos, orders=args.orders, exact=True,
                                          discount=EXACT_SETTINGS[0][1])
                more = corpus_index_predictions(recording, exact, tokenizer.encode, tokenizer.bos, selection,
                                                EXACT_SETTINGS)
                predictions = dict(predictions, names=predictions["names"] + more["names"],
                                   log_probs=torch.cat([predictions["log_probs"], more["log_probs"]], 1))
            if getattr(corpus_index, "slices", None):   # a group that a server keeps: the slices that it read
                predictions["slices"] = corpus_index.slices
            torch.save(predictions, predictions_path(entry))
            read = f" from {len(predictions['slices'])} slices" if "slices" in predictions else ""
            print(f"predicted {predictions_path(entry)}{read} in {time.time() - start:.0f} s", flush=True)
        return

    print("predictors:", ", ".join(recording["names"]), flush=True)
    saved = [torch.load(file, weights_only=False) for file in args.beside]
    indexed = [(label(entry), torch.load(predictions_path(entry), weights_only=False)) for entry in args.corpus_indexes]
    for name, beside, mixer, prior in ways(recording, args.priors, saved, indexed, args.together, args.predictors):
        show(name, beside, mixer, prior)


if __name__ == "__main__":
    main()
