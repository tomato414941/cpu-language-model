"""Train a model on the allowed data for as long as wanted, and measure it now and then.

--model ours trains the line's own model (gpt.py: the short-run loop's best recipe, commit ec63ff0, with optional
n-gram tables and parts); --model hybrid, the same with the loop's later best model (7b4429f: gated causal
convolutions between the attention layers); --model hybrid-pairs, with its best model after that (dfc078c: narrower
layers, hashed tables of token pairs in the input, rows of 1,024 and 16,384 tokens per update; give it --width 256)
and the loop's later findings that gained on it here (--findings layers, muon-beta2, inputs and memory, which it takes
by itself);
--model original trains karpathy/autoresearch's model as it is (original.py), the baseline.
--mix chooses the training data: sources taken in turn, each as many times as its weight.

The learning rates stay at their peak, so a run can stop and go on any number of times: training for an hour and then
for another hour is the same as training for two. --hours trains that much more, measures and stops; without it, a
run goes on until it is stopped (SIGTERM stops it after the current update, with a checkpoint). With --decay-over H
the run's length is planned instead: its rates fall to zero over H hours of training (give --until H to end it there),
its points are scored as they stand, and a copy of a point that goes on with the same H on another mix finishes the
fall on that mix.

A run is measured at the training times of --eval-at (hours), then every --eval-every hours, on the line's OLMES
selection (evaluation.py) and FineWeb-Edu's held-out shard. By default the scored weights are a moving average of
the dense weights; with --cooldown F, a copy trains F times the elapsed time more with the learning rates falling to
zero and is scored, and the run then goes on from where it stopped (or, with --go-on-cooled, from the cooled copy, so
that the cooling is part of its training); --cooldown-shape chooses how they fall. --rate runs the whole run at a
share of the recipe's learning rates. Each measured point keeps its checkpoint (to branch from) and the scored
weights (to score again on other sets with score.py) in points/; run.json records each start's settings.

--ngram-orders adds hashed n-gram tables to the input of the line's model; --parts adds parts that predict beside it,
mixed by a gate (parts.py). Both can join a run that has been going without them. The model learns from its own loss,
so that it stands without its parts; with --mixture-loss it learns, for that share, from the mixture's loss instead,
which asks little of it where a part already predicts the token.

    python learn.py --out runs/main --parts cache
    python learn.py --out runs/original --model original --cooldown 0.1 --hours 24
"""
import argparse
import copy
import dataclasses
import gc
import json
import math
import os
import platform
import random
import resource
import shutil
import signal
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

import olmes_measure
import torch

from count_table import CountTable, DEFAULT_COUNT_OUTPUT_MAX_WEIGHT
from corpus_index import suggester
from corpus_index_server import open_corpus_index
from curation import PRESETS, DocumentFilter
from gpt import GPT, GPTConfig, SPARSE, TABLES, current_names
from in_context_cache import DEFAULT_MAX_ORDER, DEFAULT_MAX_WEIGHT, MAX_ORDER
from evaluation import SELECTION
from olmes import RC_SUITES, SUITES
from olmes import evaluate as evaluate_olmes
from original import OriginalConfig, OriginalGPT
from parts import PARTS, Gate, Mixture, mix, part_outputs
from stream import best_fit_rows, held_out, interleaved_rows, mixture, pack_tails_rows, packed_rows, source, source_paths
from tokenizer import Tokenizer

EVAL_LENGTH = 2048  # the longest input read when scoring
RECIPES = {
    # the short-run loop's best run (ec63ff0): rows of 256, 8,192 tokens per update
    "ours": dict(learning=dict(embedding_lr=0.3, unembedding_lr=0.008, matrix_lr=0.08, scalar_lr=0.5,
                               weight_decay=0.2, adam_betas=(0.8, 0.95)),
                 batch=16, length=256, accumulation=2, momentum=lambda step: 0.85),
    # the loop's best run at 7b4429f: the same training, with gated causal convolutions in place of every other
    # attention layer, attention 3/4 as wide, SwiGLU MLPs, and the router of the head learning twice as fast
    "hybrid": dict(learning=dict(embedding_lr=0.3, unembedding_lr=0.004, matrix_lr=0.08, scalar_lr=0.5,
                                 weight_decay=0.2, adam_betas=(0.8, 0.95), router_lr_scale=2.0),
                   batch=16, length=256, accumulation=2, momentum=lambda step: 0.85,
                   architecture=lambda width: dict(attention_dim=3 * width // 4, mixers="CACA", mlp="swiglu",
                                                   short_window=256)),
    # the loop's best run at dfc078c: MLPs and convolutions half as wide as the model, a convolution's channels
    # sharing their decay rates, four hashed tables of token pairs in the input, one attention head, Muon with its
    # momentum's rows at one norm; rows of 1,024 with a window as long, 16,384 tokens per update. (The loop's run
    # reads rows of 256 for its first half and lowers its rates to zero over its second: here --length and
    # --cooldown do that.) With it, the findings that the loop adopted after dfc078c and that gained on it at 16 hours
    # here (width 384, 8 layers): the changes within the layers, Muon's beta2 0.95, the two from tokens' spelling, and
    # the gated recurrent states. The loop's other findings lost.
    "hybrid-pairs": dict(findings=["layers", "muon-beta2", "inputs", "memory"],
                         learning=dict(embedding_lr=0.3, unembedding_lr=0.004, matrix_lr=0.08, scalar_lr=0.5,
                                       weight_decay=0.2, adam_betas=(0.8, 0.95), router_lr_scale=2.0,
                                       equilibrate=True),
                         batch=4, length=1024, accumulation=4, momentum=lambda step: 0.85, head_width=256,
                         architecture=lambda width: dict(attention_dim=3 * width // 4, mixers="CACA", mlp="swiglu",
                                                         mlp_hidden=width // 2, conv_hidden=width // 2,
                                                         shared_decays=True, short_window=1024,
                                                         pair_buckets=(262336, 263104, 264128, 264512))),
    # karpathy/autoresearch's: rows of 2,048 as there, but 8,192 tokens per update instead of 524,288
    "original": dict(learning=dict(embedding_lr=0.6, unembedding_lr=0.004, matrix_lr=0.04, scalar_lr=0.5,
                                   weight_decay=0.2, adam_betas=(0.8, 0.95)),
                     batch=1, length=2048, accumulation=4,
                     momentum=lambda step: 0.85 + 0.10 * min(step / 300, 1)),
}


# What cpu-language-model-autoresearch found after dfc078c, the commit that hybrid-pairs follows, by the commit that
# adopted each there. --findings takes them by name or by group; each changes the model's training here.
FINDINGS = {
    "muon-beta2": "030f949: Muon averages its second moments over more updates, beta2 0.95 instead of 0.80",
    "source-projection": "28fe9d0: within each mixer and MLP, the gradients of an update's microbatches, one source "
                         "each, are projected apart where they conflict (PCGrad), before Muon takes their sum",
    "lookahead": "668ab61: slow weights move halfway to the model's every five updates, and the model takes them "
                 "(Lookahead); a point measures the model just after such a step",
    "attention-local": "1b14440: each query, key and value channel mixed with its two earlier positions'",
    "attention-norm": "18e5029: the attention's output normalized before its projection",
    "mlp-norm": "5010a03: a SiLU-gated MLP's hidden products normalized before its projection",
    "mlp-shift": "14a959c: an MLP's input mixed with the position before's, by a learned share of each channel",
    "branch-tanh": "b89f71a: each branch reads a learned tanh(a x) * w + b instead of its input normalized",
    "head-slope": "bb1dd86: the head's in-group logits below zero scaled by a learned slope",
    "spelling-groups": "55715f6: tokens spelled alike but for case, accents and spaces read the pair tables' same rows",
    "spelling-trigrams": "93f2b44: the mean of 4,096 learned rows of byte trigrams of each token's spelling joins its "
                         "embedding",
    "output-spelling": "d97bc55: the head's groups hold the tokens in the order of their bytes, not of their ids",
    "interleaved-rows": "4c46465: each source's batches regrouped eight at a time, so that a batch's rows go into "
                        "several updates (stream.interleaved_rows)",
    "gated-states": "ede4d6d and d99c2e4: recurrent states that the input opens and closes through a low-rank gate "
                    "(gpt.GatedMemory) in place of the gated convolutions",
}
FINDING_GROUPS = {"optimizer": ["muon-beta2", "source-projection", "lookahead"],
                  "layers": ["attention-local", "attention-norm", "mlp-norm", "mlp-shift", "branch-tanh", "head-slope"],
                  "inputs": ["spelling-groups", "spelling-trigrams"], "outputs": ["output-spelling"],
                  "data": ["interleaved-rows"], "memory": ["gated-states"]}
# the findings that are the model's, with the GPTConfig field that each sets and its value, or what makes the value
# from the recipe's; the others are its training's
MODEL_FINDINGS = {**{name: (name.replace("-", "_"), True) for name in FINDING_GROUPS["layers"]},
                  "spelling-groups": ("spelling_groups", True), "spelling-trigrams": ("spelling_trigrams", 4096),
                  "output-spelling": ("output_spelling", True),
                  "gated-states": ("mixers", lambda mixers: mixers.replace("C", "M"))}


def chosen_findings(names):
    """The findings that these names of findings or groups choose, in FINDINGS's order."""
    chosen = set()
    for name in names:
        if name not in FINDINGS and name not in FINDING_GROUPS:
            raise ValueError(f"no finding or group of findings is called {name}")
        chosen.update(FINDING_GROUPS.get(name, [name]))
    return [name for name in FINDINGS if name in chosen]


def recipe_findings(recipe, names):
    """The findings that a run of `recipe` takes with --findings `names`: the recipe's own and those named."""
    return chosen_findings([*RECIPES[recipe].get("findings", []), *names])


def spread(model, microbatches, pool, processors):
    """An update's microbatches, each learned on its own thread of `pool` with `processors` processors: the mean of
    their losses, with its gradients left on the model's weights. The gradients are summed in the microbatches' order,
    so they are the same as when one thread learns them in turn. A run alone on four or more processors reads more
    this way, since a thread's own processors beyond two add little."""
    weights = [weight for weight in model.parameters() if weight.requires_grad]

    def gradients(pair):
        torch.set_num_threads(processors)
        loss = model(*pair) / len(microbatches)
        return loss.item(), torch.autograd.grad(loss, weights, allow_unused=True)

    total = 0.0
    for loss, parts in pool.map(gradients, microbatches):
        total += loss
        for weight, part in zip(weights, parts):
            if part is not None:
                weight.grad = part if weight.grad is None else weight.grad + part
    return total


class SourceProjection:
    """The gradients of an update's microbatches, each from one source, projected apart where they conflict, within
    each block's mixer and MLP: of the Muon weights there, each microbatch's gradient is kept (capture), and at the
    end of the update (finish) each module's gradients are summed after PCGrad (Yu et al. 2020) has taken from each
    the part that points against another's, the others taken in a random order. Muon then steps on that sum. The
    other weights' gradients add up over the microbatches as before. As cpu-language-model-autoresearch's
    ModuleGradientProjection at 28fe9d0."""

    def __init__(self, model, optimizer, microbatches):
        muon = {id(p) for group in optimizer.param_groups if group["kind"] == "muon" for p in group["params"]}
        self.params, self.modules, offset = [], [], 0
        for layer in range(model.config.n_layer):
            for part in ("attn", "mlp"):
                prefix = f"transformer.h.{layer}.{part}."
                params = [p for name, p in model.named_parameters() if name.startswith(prefix) and id(p) in muon]
                if params:
                    self.modules.append((offset, offset + sum(p.numel() for p in params)))
                    self.params += params
                    offset = self.modules[-1][1]
        self.microbatches, self.captured = microbatches, 0
        self.gradients = torch.empty(microbatches, offset)
        self.combined = torch.empty(offset)
        self.rng = random.Random(42)

    @torch.no_grad()
    def capture(self, micro):
        """Keep the microbatch's gradients of the projected weights, and clear them for the next."""
        if micro != self.captured:
            raise RuntimeError("microbatches are captured in order")
        torch.cat([p.grad.reshape(-1) for p in self.params], out=self.gradients[micro])
        for p in self.params:
            p.grad = None
        self.captured += 1

    @torch.no_grad()
    def finish(self):
        """Give the projected weights their update's gradients: in each module, the sum after PCGrad."""
        if self.captured != self.microbatches:
            raise RuntimeError("every microbatch is captured before the projection")
        orders = []
        for i in range(self.microbatches):
            order = [j for j in range(self.microbatches) if j != i]
            self.rng.shuffle(order)
            orders.append(order)
        for start, end in self.modules:
            values = self.gradients[:, start:end]
            gram = (values.double() @ values.double().T).tolist()
            weights = [0.0] * self.microbatches  # each gradient's share of the sum after the projections
            for i, order in enumerate(orders):
                own = [float(k == i) for k in range(self.microbatches)]
                for j in order:
                    inner = math.fsum(own[k] * gram[k][j] for k in range(self.microbatches))
                    if gram[j][j] > 0 and inner < 0:
                        own[j] -= inner / gram[j][j]
                weights = [w + o for w, o in zip(weights, own)]
            torch.mv(values.T, values.new_tensor(weights), out=self.combined[start:end])
        offset = 0
        for p in self.params:
            p.grad = self.combined[offset:offset + p.numel()].view_as(p)
            offset += p.numel()
        self.captured = 0


class Lookahead:
    """Slow weights that move `alpha` of the way to the model's weights every `every` updates, the model then taking
    them (Zhang et al. 2019), over all of its weights, the tables' rows that no batch read included."""

    def __init__(self, parameters, every=5, alpha=0.5):
        self.parameters = list(parameters)
        self.slow = [p.detach().clone() for p in self.parameters]
        self.every, self.alpha, self.pending = every, alpha, 0

    @torch.no_grad()
    def synchronize(self):
        """Move the slow weights and give them to the model, if the model has stepped since the last time."""
        if self.pending:
            torch._foreach_lerp_(self.slow, self.parameters, self.alpha)
            torch._foreach_copy_(self.parameters, self.slow)
            self.pending = 0

    def step(self):
        self.pending += 1
        if self.pending == self.every:
            self.synchronize()

    def state_dict(self):
        return dict(slow=self.slow, pending=self.pending)

    @torch.no_grad()
    def load_state_dict(self, state):
        torch._foreach_copy_(self.slow, state["slow"])
        self.pending = state["pending"]


class RowAdagrad:
    """Adagrad with one accumulator per row, for a table with sparse gradients. A step reads and writes only the rows
    that the batch used, so it costs the same whatever the table's size, and the state is one number per row."""

    def __init__(self, weight, lr, eps=1e-8):
        self.weight, self.lr, self.peak, self.eps = weight, lr, lr, eps   # peak: the rate that a schedule scales
        self.sums = torch.zeros(weight.shape[0])

    @torch.no_grad()
    def step(self):
        if self.weight.grad is None:  # the batch read none of the table's rows
            return
        grad = self.weight.grad.coalesce()
        rows, values = grad.indices()[0], grad.values()
        self.sums.index_add_(0, rows, values.square().mean(1))
        self.weight.index_add_(0, rows, values * (-self.lr / (self.sums[rows].sqrt() + self.eps))[:, None])
        self.weight.grad = None


def batch_losses(model, gate, parts, x, y, mixture_loss=0.0):
    """A batch's losses when parts predict beside the model: the model's own, the mixture's, the gate's log-weights,
    and what to minimize. The parts that learn by counting count the batch. The gate learns from the mixture alone,
    reading the model's hidden state as it is. The model learns from its own loss, and for the share `mixture_loss`
    from the mixture's loss under the gate's weights as they are: there a token weighs as much as the model's part
    in predicting it, so the model is asked little where a part already predicts the token."""
    losses, hidden = model(x, y, reduction="none", hidden=True)
    with torch.no_grad():
        outputs = part_outputs(parts, x, y)
        for part in parts:
            if hasattr(part, "update"):
                part.update(x, y)
    log_weights = gate(hidden.detach(), [feature for _, feature in outputs])
    theirs = [log_probs for log_probs, _ in outputs]
    own, log_probs = losses.mean(), -losses.view(y.shape)
    mixed = -mix(log_weights, [log_probs.detach()] + theirs).mean()  # only the gate learns from this
    objective = own + mixed
    if mixture_loss:
        shared = -mix(log_weights.detach(), [log_probs] + theirs).mean()  # only the model learns from this
        objective = (1 - mixture_loss) * own + mixture_loss * shared + mixed
    return own, mixed, log_weights, objective


def resident_mb():
    """The memory that the process holds now, in MB."""
    with open("/proc/self/statm") as file:
        return int(file.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") // 2**20


@torch.no_grad()
def held_out_bpb(model, tokenizer, data, tokens=2 * 524288, batch=4):
    """Bits per byte on the first `tokens` targets of FineWeb-Edu's held-out shard, read in rows of EVAL_LENGTH."""
    sizes = torch.tensor(tokenizer.token_bytes)
    rows = best_fit_rows(held_out(data), tokenizer, batch, EVAL_LENGTH)
    nats, size = 0.0, 0
    for _ in range(tokens // (batch * EVAL_LENGTH)):
        x, y = next(rows)
        losses = model(x, y, reduction="none").view(-1)
        counted = sizes[y.view(-1)]
        nats += (losses * (counted > 0)).sum().item()
        size += counted.sum().item()
    return nats / (math.log(2) * size)


def score(predictor, tokenizer, data, selection, scores, context=EVAL_LENGTH):
    """A model's bits per byte on the BPB suites of an OLMES selection (its tasks' scores kept in the file `scores`, so
    that an interrupted scoring resumes) and on FineWeb-Edu's held-out shard. With a shorter `context`, the model reads
    at most that many tokens before each answer token, and the held-out shard (read in rows of EVAL_LENGTH) is left
    out."""
    predictor.eval()
    with torch.no_grad():
        result = evaluate_olmes(predictor, tokenizer.encode, tokenizer.bos, context, selection, SUITES, scores)
        if context == EVAL_LENGTH:
            result["val_bpb"] = held_out_bpb(predictor, tokenizer, data)
    predictor.train()
    return result


def score_rc(predictor, tokenizer, selection, scores, context=EVAL_LENGTH):
    """A model's accuracy on qa_rc's questions in an OLMES selection (OLMES's multiple-choice measures)."""
    predictor.eval()
    with torch.no_grad():
        result = evaluate_olmes(predictor, tokenizer.encode, tokenizer.bos, context, selection, RC_SUITES, scores)
    predictor.train()
    return result


# how a cooling copy's rates fall, as the share of its starting rates when `done` (0 to 1) of the cooling is over
COOLDOWN_SHAPES = {"linear": lambda done: 1.0 - done, "sqrt": lambda done: 1.0 - math.sqrt(done)}


def cooling_scale(done, shape="linear"):
    """The share of its starting rates at which a cooling copy learns when `done` of its cooling is over: falling to
    zero in a straight line, or as one minus the square root, which falls fast at first and slowly at the end."""
    return max(0.0, COOLDOWN_SHAPES[shape](min(max(done, 0.0), 1.0)))


def planned_scale(seconds, decay_over, shape="linear"):
    """The share of its rates at which a run learns after `seconds` of training: all of them, or, when the rates are
    planned to fall to zero over `decay_over` hours of training, what the fall has left of them."""
    return 1.0 if decay_over is None else cooling_scale(seconds / (decay_over * 3600), shape)


def skyladder_window(progress, start, full_window, full_fraction):
    """Linearly grow the training attention window cap from `start` to `full_window` over `full_fraction` of the run."""
    if not math.isfinite(full_fraction) or not (0.0 < full_fraction <= 1.0):
        raise ValueError(f"full_fraction must be finite and in (0, 1], got {full_fraction!r}")
    if start <= 0 or start >= full_window:
        return full_window
    done = min(1.0, max(0.0, progress / full_fraction))
    return min(full_window, max(start, int(round(start + done * (full_window - start)))))


def set_rates(optimizer, tables, gate_optimizer, gate_lr, rate, weight_decay):
    """Give the optimizers their learning rates at `rate` of their peak (the recipe's rates, the tables' and the
    gate's), and Muon its weight decay (and the hashed MLPs' blocks theirs, in the scale of their rate)."""
    for group in optimizer.param_groups:
        group["lr"] = group["initial_lr"] * rate
        if group["kind"] in ("muon", "block_adamw"):
            group["weight_decay"] = weight_decay * group.get("weight_decay_scale", 1.0)
    for table in tables.values():
        table.lr = table.peak * rate
    if gate_optimizer:
        for group in gate_optimizer.param_groups:
            group["lr"] = gate_lr * rate


def save_scored(point, model, parts, gate, shared, **settings):
    """Keep the weights that a point scores in its scored.pt. With `shared` (averaged weights), only the dense weights
    differ from the point's checkpoint, so the tables and the parts' states are left to the checkpoint."""
    weights = model.state_dict()
    states = {part.name: part.state_dict() for part in parts if hasattr(part, "state_dict")}
    if shared:
        weights = {name: value for name, value in weights.items() if not name.startswith(SPARSE)}
        states = {}
    torch.save(dict(settings, config=dataclasses.asdict(model.config), model=weights, parts=[p.name for p in parts],
                    gate=gate.state_dict(), part_states=states, shared=shared), os.path.join(point, "scored.pt"))


def with_more_rows(weights, model):
    """Saved weights ({name: tensor}) with each n-gram table that the model has more rows of repeated to the model's
    size, and how many times each was repeated ({name: times}). A table's row is an n-gram's hash modulo the rows,
    so in a table of a whole multiple of the rows every n-gram finds what its old row had learned, and the model
    predicts as before; the n-grams that shared a row can then come apart."""
    weights, times = dict(weights), {}
    for name, weight in model.named_parameters():
        if name.startswith("ngrams.") and name in weights and len(weight) != len(weights[name]):
            times[name], rest = divmod(len(weight), len(weights[name]))
            if rest or not times[name]:
                raise RuntimeError(f"{name}: {len(weight)} rows are not a multiple of the checkpoint's "
                                   f"{len(weights[name])}")
            weights[name] = weights[name].repeat(times[name], 1)
    return weights, times


def keep(checkpoint, path):
    """Keep a checkpoint as it stands under another name. A later checkpoint replaces the file and never writes in
    it, so a link keeps it without a second copy on the disk; where the file system has no links, it is copied."""
    if os.path.exists(path):
        os.remove(path)
    try:
        os.link(checkpoint, path)
    except OSError:
        shutil.copyfile(checkpoint, path)


def load_scored(point):
    """The weights that a point scored (save_scored), with what it shares read from its checkpoint."""
    saved = torch.load(os.path.join(point, "scored.pt"), weights_only=False, mmap=True)
    if saved.get("shared"):
        checkpoint = torch.load(os.path.join(point, "checkpoint.pt"), weights_only=False, mmap=True)
        tables = {name: value for name, value in checkpoint["model"].items() if name.startswith(SPARSE)}
        saved["model"] = {**tables, **saved["model"]}
        saved["part_states"] = checkpoint.get("part_states", {})
    saved["model"] = current_names(saved["model"])
    return saved


def measure_points(eval_at, every):
    """The training times (seconds) at which a run is measured, in order, without end."""
    hours = sorted(eval_at)
    yield from (3600 * h for h in hours)
    last = hours[-1] if hours else 0.0
    while True:
        last += every
        yield 3600 * last


def next_point(eval_at, every, after):
    """The first measuring time later than `after` seconds."""
    for point in measure_points(eval_at, every):
        if point > after + 1e-6:
            return point


def build(name, vocab, args, bos=0):
    recipe = RECIPES[name]
    count_output = bool(getattr(args, "count_output", False))
    raw_count_out_max_weight = getattr(args, "count_output_max_weight", None)
    count_output_max_weight = (DEFAULT_COUNT_OUTPUT_MAX_WEIGHT if raw_count_out_max_weight is None
                               else raw_count_out_max_weight)
    in_context_cache = bool(getattr(args, "in_context_cache", False))
    raw_ic_order = getattr(args, "in_context_order", None)
    raw_ic_max_weight = getattr(args, "in_context_max_weight", None)
    in_context_order = DEFAULT_MAX_ORDER if raw_ic_order is None else raw_ic_order
    in_context_max_weight = DEFAULT_MAX_WEIGHT if raw_ic_max_weight is None else raw_ic_max_weight
    raw_heads = getattr(args, "heads", None)
    raw_mlp_hidden = getattr(args, "mlp_hidden", None)
    exclusive_attention = bool(getattr(args, "exclusive_attention", False))
    pair_signs = bool(getattr(args, "pair_signs", False))
    stem = bool(getattr(args, "stem", False))
    doc_mask = bool(getattr(args, "doc_mask", False))
    if name != "original":
        if raw_count_out_max_weight is not None and not count_output:
            raise ValueError("--count-output-max-weight requires --count-output")
        # heads of 128 dimensions of the model's width (or as wide as the recipe says), one head below that
        heads = max(1, args.width // recipe.get("head_width", 128)) if raw_heads is None else raw_heads
        if heads < 1:
            raise ValueError("--heads must be at least 1")
        architecture = recipe.get("architecture", lambda width: {})(args.width)
        for finding in recipe_findings(name, getattr(args, "findings", [])):
            if finding in MODEL_FINDINGS:
                field, value = MODEL_FINDINGS[finding]
                architecture[field] = value(architecture.get(field, getattr(GPTConfig, field))) if callable(value) \
                    else value
        if raw_mlp_hidden is not None:
            if raw_mlp_hidden < 1:
                raise ValueError("--mlp-hidden must be at least 1")
            if architecture.get("mlp", GPTConfig.mlp) != "swiglu":
                raise ValueError("--mlp-hidden requires a SwiGLU MLP recipe")
            architecture["mlp_hidden"] = raw_mlp_hidden
        if args.window_pattern:
            architecture.update(window_pattern=args.window_pattern, long_window=args.long_window)
        # windows shorter than a row are attended in chunks of 128 queries above the recipe's row length
        return GPT(GPTConfig(sequence_len=EVAL_LENGTH, vocab_size=vocab, train_length=recipe["length"],
                             n_layer=args.layers, n_embd=args.width, n_head=heads, n_kv_head=heads,
                             ngram_orders=tuple(args.ngram_orders),
                             ngram_rows=args.ngram_rows if args.ngram_orders else 0,
                             ngram_width=args.ngram_width if args.ngram_orders else 0,
                             match_table=args.match_table, match_bos=bos,
                             state_heads=args.state_heads, state_keys=args.state_keys, state_dims=args.state_dims,
                             memory_sub_keys=getattr(args, "memory_keys", 0),
                             memory_key_dim=getattr(args, "memory_key_dim", 128),
                             memory_topk=getattr(args, "memory_topk", 8),
                             memory_layer=getattr(args, "memory_layer", 1),
                             mlp_blocks=getattr(args, "mlp_blocks", 0), mlp_active=getattr(args, "mlp_active", 1),
                             exit_layer=getattr(args, "exit_layer", 0), exit_share=getattr(args, "exit_share", 0.5),
                             deep_loops=getattr(args, "deep_loops", 1),
                             index_suggestions=bool(getattr(args, "index_suggestions", None)),
                             count_table=bool(getattr(args, "count_table", None)),
                             count_output=count_output,
                             count_output_max_weight=count_output_max_weight,
                             code_syntax=getattr(args, "code_syntax", False),
                             in_context_cache=in_context_cache,
                             in_context_order=in_context_order,
                             in_context_bos=bos,
                             in_context_max_weight=in_context_max_weight,
                             exclusive_attention=exclusive_attention,
                             pair_signs=pair_signs,
                             stem=stem,
                             doc_mask=doc_mask,
                             doc_bos=bos,
                             **architecture))
    if raw_heads is not None:
        raise ValueError("--heads requires a GPT recipe")
    if raw_mlp_hidden is not None:
        raise ValueError("--mlp-hidden requires a GPT recipe")
    if exclusive_attention:
        raise ValueError("--exclusive-attention requires a GPT recipe")
    if pair_signs:
        raise ValueError("--pair-signs requires a GPT recipe")
    if stem:
        raise ValueError("--stem requires a GPT recipe")
    if doc_mask:
        raise ValueError("--doc-mask requires a GPT recipe")
    if getattr(args, "mlp_blocks", 0) or getattr(args, "mlp_active", 1) != 1:
        raise ValueError("--mlp-blocks requires a GPT recipe")
    if getattr(args, "code_syntax", False):
        raise ValueError("--code-syntax requires a GPT recipe")
    if (getattr(args, "exit_layer", 0) or getattr(args, "exit_share", 0.5) != 0.5
            or getattr(args, "deep_loops", 1) != 1):
        raise ValueError("--exit-layer, --exit-share and --deep-loops require a GPT recipe")
    if count_output or raw_count_out_max_weight is not None:
        raise ValueError("--count-output is supported only for the line's GPT models, not --model original")
    if in_context_cache or raw_ic_order is not None or raw_ic_max_weight is not None:
        raise ValueError("--in-context-cache is supported only for the line's GPT models, not --model original")
    # the original's own size knob: width = 64 * depth rounded up to heads of 128 (depth 8: width 512, 4 heads)
    width = -(-64 * args.depth // 128) * 128
    return OriginalGPT(OriginalConfig(sequence_len=EVAL_LENGTH, vocab_size=vocab, n_layer=args.depth,
                                      n_head=width // 128, n_kv_head=width // 128, n_embd=width))


def parse_mix(entries):
    """["fineweb-edu:2", "finemath-4plus:1"] -> [("fineweb-edu", 2), ("finemath-4plus", 1)]"""
    mix_ = []
    for entry in entries:
        name, _, weight = entry.partition(":")
        mix_.append((name, int(weight or 1)))
    return mix_


@dataclasses.dataclass(frozen=True)
class MixSchedule:
    """Immutable schedule of (progress_threshold, mix_spec) phases across a run."""

    phases: tuple[tuple[float, tuple[tuple[str, int], ...]], ...]

    def __post_init__(self):
        if not self.phases:
            raise ValueError("mix schedule must have at least one phase")
        previous = -math.inf
        for index, (threshold, mix_spec) in enumerate(self.phases):
            if not math.isfinite(threshold) or not (0.0 <= threshold < 1.0):
                raise ValueError("phase thresholds must be finite and in [0.0, 1.0)")
            if index == 0 and threshold != 0.0:
                raise ValueError("first mix phase must start at progress 0.0")
            if threshold <= previous:
                raise ValueError("phase thresholds must be strictly increasing")
            if not mix_spec:
                raise ValueError("each mix phase must list at least one source")
            for name, weight in mix_spec:
                if not name or isinstance(weight, bool) or not isinstance(weight, int) or weight < 1:
                    raise ValueError(f"invalid mix entry: {(name, weight)!r}")
            previous = threshold

    @classmethod
    def build(cls, main_mix, final_mix=None, final_mix_share=0.0):
        main = tuple((name, weight) for name, weight in main_mix)
        if final_mix is None:
            if not math.isfinite(final_mix_share) or final_mix_share != 0.0:
                raise ValueError("--final-mix-share requires --final-mix")
            return cls(((0.0, main),))
        if not math.isfinite(final_mix_share) or not (0.0 < final_mix_share < 1.0):
            raise ValueError("--final-mix-share must be finite and in (0, 1)")
        final = tuple((name, weight) for name, weight in final_mix)
        return cls(((0.0, main), (1.0 - final_mix_share, final)))

    def phase_for(self, progress):
        phase = 0
        for index, (threshold, _) in enumerate(self.phases):
            if progress >= threshold:
                phase = index
        return phase

    def mix_for(self, phase):
        return self.phases[phase][1]

    def all_sources(self):
        seen = []
        for _, mix_spec in self.phases:
            for name, _ in mix_spec:
                if name not in seen:
                    seen.append(name)
        return seen


def current_commit(root="."):
    """Return the checkout's short git SHA (+ '-dirty' for tracked edits), falling back to a tarball COMMIT stamp."""
    head = subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True, check=False)
    if head.returncode == 0 and head.stdout.strip():
        dirty = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, check=False)
        suffix = "-dirty" if dirty.returncode == 0 and dirty.stdout.strip() else ""
        return head.stdout.strip() + suffix
    stamp = os.path.join(root, "COMMIT")
    if os.path.exists(stamp):
        text = open(stamp).read().strip()
        return text or None
    return None


def held_weights(model, only):
    """The weights that --only (prefixes of names) leaves out, with the values that they keep: none without it."""
    return [(parameter, parameter.detach().clone()) for name, parameter in model.named_parameters()
            if only and not name.startswith(SPARSE) and not name.startswith(tuple(only))]


def balance_exits(model, learn, held):
    """After an update, the share of its tokens that went on through the blocks after --exit-layer (gpt.GPT.deep;
    None without a router). The router's bias moves toward letting on --exit-share of them, unless the layers do not
    learn (--learn tables) or --only leaves the bias out."""
    frozen = learn == "tables" or any(parameter is model.exit_bias for parameter, _ in held)
    return model.balance_exits(update=not frozen)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="runs/main")
    parser.add_argument("--data", default="data")
    parser.add_argument("--model", choices=sorted(RECIPES), default="ours")
    parser.add_argument("--depth", type=int, default=8, help="the original model's depth, which sets its width")
    parser.add_argument("--layers", type=int, default=4, help="the line's model's layers")
    parser.add_argument("--width", type=int, default=128, help="the line's model's width")
    parser.add_argument("--heads", type=int, default=None,
                        help="number of attention heads (default: width // recipe head_width, at least 1)")
    parser.add_argument("--mlp-hidden", type=int, default=None,
                        help="SwiGLU MLP hidden width override (default: recipe's)")
    parser.add_argument("--length", type=int, default=None,
                        help="tokens per training row (default: the recipe's), with as many tokens per update")
    parser.add_argument("--window-pattern", default=None,
                        help="each layer's attention window, repeated: S = the recipe's short one, L = --long-window")
    parser.add_argument("--long-window", type=int, default=0, help="the L layers' window (0: everything read)")
    parser.add_argument("--doc-mask", action="store_true",
                        help="isolate self-attention across BOS document boundaries within packed rows")
    parser.add_argument("--skyladder-start", type=int, default=0,
                        help="initial training attention window cap for SkyLadder linear growth (0: disabled)")
    parser.add_argument("--skyladder-full", type=float, default=0.6,
                        help="fraction of --decay-over at which SkyLadder reaches the full attention window, in (0, 1]")
    parser.add_argument("--pack-tails", action="store_true",
                        help="pack training rows with tail-preserving best-fit packing (stream.pack_tails_rows)")
    parser.add_argument("--mix", nargs="+", default=["fineweb-edu:2", "finemath-4plus:1", "common-pile:1"],
                        help="training sources and their weights; fineweb-edu rows are packed best-fit")
    parser.add_argument("--curate", choices=["off", *sorted(PRESETS)], default="off",
                        help="per-document CPU quality filtering and bounded-memory deduplication preset")
    parser.add_argument("--final-mix", nargs="+", default=None,
                        help="late-stage training sources and weights (SOURCE:WEIGHT), active for --final-mix-share "
                             "of --decay-over")
    parser.add_argument("--final-mix-share", type=float, default=0.0,
                        help="share of --decay-over spent on --final-mix, in (0, 1)")
    parser.add_argument("--hours", type=float, default=None,
                        help="train this many more hours, measure and stop (0: measure where the run stands)")
    parser.add_argument("--until", type=float, default=None, help="train until this many training hours, measure and stop")
    parser.add_argument("--eval-at", type=float, nargs="*", default=[1 / 6, 0.5, 1, 2, 4, 8, 16, 24],
                        help="training hours at which to measure")
    parser.add_argument("--eval-every", type=float, default=24, help="hours between measurements after --eval-at")
    parser.add_argument("--selection", default=None, help=f"the OLMES selection to score on (default: data/{SELECTION})")
    parser.add_argument("--cooldown", type=float, default=0.0,
                        help="measure a copy cooled down for this fraction of the elapsed training time")
    parser.add_argument("--cooldown-shape", choices=sorted(COOLDOWN_SHAPES), default="linear",
                        help="how a cooling copy's rates fall to zero: in a straight line, or as one minus the square "
                             "root of the share of the cooling that is over")
    parser.add_argument("--rate", type=float, default=1.0,
                        help="learn at this share of the recipe's learning rates (its weight decay stays)")
    parser.add_argument("--decay-over", type=float, default=None, metavar="HOURS",
                        help="plan the run's length: its rates fall to zero over this many hours of training (as "
                             "--cooldown-shape says); its points are scored as they stand, without --cooldown")
    parser.add_argument("--go-on-cooled", action="store_true",
                        help="after a cooled copy is measured, go on from the copy at the run's rates, instead of "
                             "from where the run stood before the cooling: the cooling then counts in the training "
                             "time, and the later points' hours with it")
    parser.add_argument("--average", type=float, default=0.998, help="decay per update of the weights' moving average")
    parser.add_argument("--checkpoint-minutes", type=float, default=30)
    parser.add_argument("--memory-keys", type=int, default=0,
                        help="a product-key memory of this many sub-keys a half, so of its square of rows (0: none)")
    parser.add_argument("--memory-key-dim", type=int, default=128, help="the width of the memory's query")
    parser.add_argument("--memory-topk", type=int, default=8, help="the memory's rows that each token reads")
    parser.add_argument("--memory-layer", type=int, default=1, help="the block after which the memory adds its rows")
    parser.add_argument("--mlp-blocks", type=int, default=0,
                        help="split each SiLU-gated MLP into this many blocks of hidden units, of which each token "
                             "uses --mlp-active, chosen by hashing the token (gpt.HashedMLP; 0: one dense MLP)")
    parser.add_argument("--mlp-active", type=int, default=1,
                        help="the blocks that each token uses, each the MLP's width divided by this")
    parser.add_argument("--exclusive-attention", action="store_true",
                        help="enable Gated XSA (subtract learned per-head projection along own value)")
    parser.add_argument("--pair-signs", action="store_true",
                        help="multiply pair-table embeddings by deterministic +/-1 per-pair sign vectors")
    parser.add_argument("--stem", action="store_true",
                        help="replace SwiGLU up-projections on alternating layers with sparse STEM token tables")
    parser.add_argument("--exit-layer", type=int, default=0,
                        help="after this many blocks, a router at each position lets the token on through the other "
                             "blocks or has it leave with what it has (gpt.GPT.deep; 0: every token reads every block)")
    parser.add_argument("--exit-share", type=float, default=0.5,
                        help="the share of the tokens that the router lets on (1: all of them, without a router)")
    parser.add_argument("--deep-loops", type=int, default=1,
                        help="the times that the tokens let on read the blocks after --exit-layer, with the same "
                             "weights")
    parser.add_argument("--index-suggestions", default=None, metavar="DIRECTORY",
                        help="a corpus index whose suggestion at each position (the token that most often followed "
                             "the longest context it holds, by that context's length and the token's share) the "
                             "model reads through a table that starts at zero; it must hold none of the documents "
                             "that the run learns from")
    parser.add_argument("--count-table", default=None, metavar="DIRECTORY",
                        help="a precomputed COUNT n-gram table (count_table.py) whose candidate hints are gated "
                             "into the residual stream; it must hold none of the documents that the run learns from")
    parser.add_argument("--count-table-mmap", action="store_true",
                        help="keep the COUNT table memory-mapped during training instead of preloading it into RAM "
                             "(requires --count-table; useful for multi-GB tables)")
    parser.add_argument("--count-output", action="store_true",
                        help="mix the output distribution directly with the COUNT n-gram table's conditional "
                             "probabilities (requires --count-table)")
    parser.add_argument("--count-output-max-weight", type=float, default=None,
                        help=f"upper bound on the COUNT output mixture weight "
                             f"(default: {DEFAULT_COUNT_OUTPUT_MAX_WEIGHT:g})")
    parser.add_argument("--code-syntax", action="store_true",
                        help="condition predictions on the brackets, strings, comments and indentation read so far")
    parser.add_argument("--in-context-cache", action="store_true",
                        help="enable causal in-context higher-order suffix working memory (residual hint and gated "
                             "output mixture; in_context_cache.py)")
    parser.add_argument("--in-context-order", type=int, default=None,
                        help=f"longest in-context suffix length tracked per document (1..{MAX_ORDER}, "
                             f"default: {DEFAULT_MAX_ORDER})")
    parser.add_argument("--in-context-max-weight", type=float, default=None,
                        help=f"upper bound on the in-context cache output mixture weight "
                             f"(default: {DEFAULT_MAX_WEIGHT:g})")
    parser.add_argument("--ngram-orders", type=int, nargs="*", default=[])
    parser.add_argument("--ngram-rows", type=int, default=1 << 19)
    parser.add_argument("--ngram-width", type=int, default=0,
                        help="width of the n-gram tables (0: the model's width); narrower ones are projected up")
    parser.add_argument("--ngram-lr", type=float, default=0.01)
    parser.add_argument("--match-table", type=int, default=0, metavar="LENGTH",
                        help="show the model what an earlier repeat of at least so many tokens was followed by, "
                             "through a table added to its input")
    parser.add_argument("--state-heads", type=int, default=0,
                        help="tables read by the final hidden state (state_tables.py): how many")
    parser.add_argument("--state-keys", type=int, default=256,
                        help="the keys of each of a state table's two groups; it has their square in rows")
    parser.add_argument("--state-dims", type=int, default=16, help="the directions of a state table's group")
    parser.add_argument("--state-lr", type=float, default=0.01)
    parser.add_argument("--learn", choices=["all", "tables", "layers"], default="all",
                        help="which of the model's weights learn: all of them, the tables alone (the n-gram, match "
                             "and state tables), or all but the tables; the gate learns in every case")
    parser.add_argument("--only", nargs="+", default=None, metavar="PREFIX",
                        help="of the weights that are not tables, only those whose names start with one of these "
                             "learn (as transformer.h.3. or lm_head.); the others keep their values")
    parser.add_argument("--parts", nargs="*", default=[], choices=sorted(PARTS))
    parser.add_argument("--corpus-indexes", nargs="*", default=[], metavar="DIRECTORY",
                        help="corpus indexes that predict beside the model as parts, each named after its directory "
                             "(corpus_index.py), or NAME@HOST:PORT for one that a server keeps; none may hold the "
                             "documents that the run learns from")
    parser.add_argument("--gate-lr", type=float, default=1e-3)
    parser.add_argument("--mixture-loss", type=float, default=0.0,
                        help="the share of the model's loss that is the mixture's with its parts (0: its own alone)")
    parser.add_argument("--eval-model-alone", action="store_true", help="also score the model without its parts")
    parser.add_argument("--eval-each", action="store_true", help="also score the model with each part alone")
    parser.add_argument("--eval-rc", action="store_true", help="also score accuracy on qa_rc (and the model without "
                        "its parts with --eval-model-alone)")
    parser.add_argument("--points-only", action="store_true",
                        help="keep each point's weights unscored, for score.py to score elsewhere")
    parser.add_argument("--log-steps", type=int, default=200)
    parser.add_argument("--workers", type=int, default=1,
                        help="learn an update's microbatches at once on this many threads, which share the "
                             "processors; the gradients stay the same, and each thread's microbatch takes memory")
    parser.add_argument("--findings", nargs="*", default=[], metavar="NAME",
                        help="what cpu-language-model-autoresearch found, by name or group: " +
                             "; ".join(f"{name} ({description})" for name, description in FINDINGS.items()) +
                             "; groups: " + "; ".join(f"{group}: {' '.join(names)}"
                                                      for group, names in FINDING_GROUPS.items()) +
                             "; " + "; ".join(f"--model {name} takes {' '.join(recipe['findings'])} by itself"
                                              for name, recipe in RECIPES.items() if recipe.get("findings")))
    args = parser.parse_args()
    findings = recipe_findings(args.model, args.findings)
    if args.model == "original":
        if args.heads is not None:
            parser.error("--heads requires a GPT recipe")
        if args.mlp_hidden is not None:
            parser.error("--mlp-hidden requires a GPT recipe")
        if args.exclusive_attention:
            parser.error("--exclusive-attention requires a GPT recipe")
        if args.pair_signs:
            parser.error("--pair-signs requires a GPT recipe")
        if args.stem:
            parser.error("--stem requires a GPT recipe")
        if args.doc_mask:
            parser.error("--doc-mask requires a GPT recipe")
        if args.skyladder_start > 0:
            parser.error("--skyladder-start requires a GPT recipe")
    else:
        arch_recipe = RECIPES[args.model]
        architecture = arch_recipe.get("architecture", lambda width: {})(args.width)
        for finding in findings:
            if finding in MODEL_FINDINGS:
                field, value = MODEL_FINDINGS[finding]
                architecture[field] = value(architecture.get(field, getattr(GPTConfig, field))) if callable(value) \
                    else value
        heads = max(1, args.width // arch_recipe.get("head_width", 128)) if args.heads is None else args.heads
        if heads < 1:
            parser.error("--heads must be at least 1")
        attn_dim = architecture.get("attention_dim") or args.width
        if attn_dim < 2 or attn_dim % heads != 0 or (attn_dim // heads) % 2 != 0:
            parser.error(
                f"--heads {heads} must divide attention dimension {attn_dim} with an even head_dim >= 2"
            )
        if args.mlp_hidden is not None:
            if args.mlp_hidden < 1:
                parser.error("--mlp-hidden must be at least 1")
            if architecture.get("mlp", GPTConfig.mlp) != "swiglu":
                parser.error("--mlp-hidden requires a SwiGLU MLP recipe")
        if args.pair_signs and not architecture.get("pair_buckets"):
            parser.error("--pair-signs requires a recipe with pair_buckets")
        if args.stem:
            if architecture.get("mlp", GPTConfig.mlp) != "swiglu" or args.mlp_blocks:
                parser.error("--stem requires dense SwiGLU MLPs (mlp='swiglu' and --mlp-blocks 0)")
            if args.layers < 2:
                parser.error("--stem requires at least 2 layers")
    if args.model == "original" and (args.mlp_blocks or args.mlp_active != 1):
        parser.error("--mlp-blocks requires a GPT recipe")
    if args.code_syntax and args.model == "original":
        parser.error("--code-syntax requires a GPT recipe")
    if args.model == "original" and (args.exit_layer or args.exit_share != 0.5 or args.deep_loops != 1):
        parser.error("--exit-layer, --exit-share and --deep-loops require a GPT recipe")
    if not 0 < args.exit_share <= 1 or args.deep_loops < 1 or args.exit_layer < 0:
        parser.error("--exit-share is in (0, 1], --deep-loops at least 1 and --exit-layer at least 0")
    if args.deep_loops != 1 and not args.exit_layer:
        parser.error("--deep-loops loops the blocks after --exit-layer")
    if args.count_table_mmap and not args.count_table:
        parser.error("--count-table-mmap requires --count-table")
    if args.count_output_max_weight is not None and not args.count_output:
        parser.error("--count-output-max-weight requires --count-output")
    if args.count_output and args.model == "original":
        parser.error("--count-output requires a GPT recipe")
    if args.count_output and not args.count_table:
        parser.error("--count-output requires --count-table")
    if args.count_output_max_weight is not None and (
        not math.isfinite(args.count_output_max_weight) or not (0.0 <= args.count_output_max_weight < 1.0)
    ):
        parser.error("--count-output-max-weight must be finite and in [0.0, 1.0)")
    if (args.in_context_order is not None or args.in_context_max_weight is not None) and not args.in_context_cache:
        parser.error("--in-context-order and --in-context-max-weight require --in-context-cache")
    if args.in_context_cache and args.model == "original":
        parser.error("--in-context-cache requires a GPT recipe")
    if args.in_context_order is not None and not (1 <= args.in_context_order <= MAX_ORDER):
        parser.error(f"--in-context-order must be in 1..{MAX_ORDER}")
    if args.in_context_max_weight is not None and (
        not math.isfinite(args.in_context_max_weight) or not (0.0 <= args.in_context_max_weight < 1.0)
    ):
        parser.error("--in-context-max-weight must be finite and in [0.0, 1.0)")
    if args.decay_over is not None and args.cooldown:
        parser.error("--decay-over plans the run's own fall; --cooldown cools a copy of a run at its rates")
    if args.decay_over is not None and (not math.isfinite(args.decay_over) or args.decay_over <= 0):
        parser.error("--decay-over must be finite and > 0")
    if args.final_mix is not None and args.decay_over is None:
        parser.error("--final-mix requires --decay-over")
    if args.skyladder_start < 0:
        parser.error("--skyladder-start must be >= 0")
    if not math.isfinite(args.skyladder_full) or not (0.0 < args.skyladder_full <= 1.0):
        parser.error("--skyladder-full must be finite and in (0, 1]")
    if args.skyladder_start > 0:
        if args.decay_over is None:
            parser.error("--skyladder-start requires --decay-over")
        effective_length = args.length or RECIPES[args.model]["length"]
        if args.skyladder_start > effective_length:
            parser.error(f"--skyladder-start ({args.skyladder_start}) must be <= row length ({effective_length})")
    try:
        schedule = MixSchedule.build(
            parse_mix(args.mix),
            parse_mix(args.final_mix) if args.final_mix is not None else None,
            args.final_mix_share,
        )
    except ValueError as error:
        parser.error(str(error))
    os.makedirs(args.out, exist_ok=True)
    selection = args.selection or os.path.join(args.data, SELECTION)
    olmes_measure.check(selection)  # its name and every file, before hours of training lead to its scoring
    for name in schedule.all_sources():
        if not source_paths(args.data, name):
            raise FileNotFoundError(f"source {name!r} has no files under {args.data}")
    named = os.path.basename(os.path.normpath(selection))
    recipe = RECIPES[args.model]
    torch.manual_seed(42)

    tokenizer = Tokenizer.load(os.path.join(args.data, "tokenizer"))
    model = build(args.model, tokenizer.vocab, args, tokenizer.bos)
    model.init_weights()
    if hasattr(model, "configure"):  # prepare the vocabulary features before weights are loaded
        model.configure(tokenizer)
    if args.index_suggestions:
        model.suggest = suggester(args.index_suggestions, tokenizer.vocab, tokenizer.bos)
    if args.count_table:
        model.count = CountTable(args.count_table, mmap=args.count_table_mmap)
        if model.count.bos != tokenizer.bos or model.count.vocab != tokenizer.vocab:
            raise ValueError(f"COUNT table (vocab={model.count.vocab}, bos={model.count.bos}) "
                             f"does not match tokenizer (vocab={tokenizer.vocab}, bos={tokenizer.bos})")
    learning = dict(recipe["learning"])
    if "muon-beta2" in findings:
        learning["muon_beta2"] = 0.95
    optimizer = model.setup_optimizer(**learning)
    lookahead = Lookahead(model.parameters()) if "lookahead" in findings else None
    # the tables' own optimizers, by the tables' names
    tables = {name: RowAdagrad(weight, args.state_lr if name.startswith("state_tables.") else args.ngram_lr)
              for name, weight in model.named_parameters() if name.startswith(TABLES)}
    parts = [PARTS[name](tokenizer.vocab, tokenizer.bos) for name in args.parts]
    parts += [open_corpus_index(entry, tokenizer.vocab, tokenizer.bos) for entry in args.corpus_indexes]
    gate = Gate(model.config.n_embd, parts)
    gate_optimizer = torch.optim.AdamW(gate.parameters(), lr=args.gate_lr, weight_decay=0.0) if parts else None
    dense = model.dense_parameters()
    average = [parameter.detach().clone() for parameter in dense]
    state = dict(step=0, seconds=0.0, consumed={}, last_eval=-1.0, curate=args.curate)
    checkpoint = os.path.join(args.out, "checkpoint.pt")
    log = open(os.path.join(args.out, "log.jsonl"), "a")

    def write(record):
        log.write(json.dumps(record) + "\n")
        log.flush()

    def save(path):
        torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), average=average, state=state,
                        lookahead=lookahead.state_dict() if lookahead else None,
                        table_sums={name: table.sums for name, table in tables.items()}, gate=gate.state_dict(),
                        part_states={part.name: part.state_dict() for part in parts if hasattr(part, "state_dict")}),
                   path + ".part")
        os.replace(path + ".part", path)

    def load(path):
        saved = torch.load(path, weights_only=False, mmap=True)  # mapped, so a large table is not held twice
        weights, repeated = with_more_rows(current_names(saved["model"]), model)
        missing, unexpected = model.load_state_dict(weights, strict=False)
        # tables new to the checkpoint start at zero; state tables bring their directions and keys with them
        if unexpected or any(not name.startswith((*TABLES, "state_tables.")) for name in missing):
            raise RuntimeError(f"the checkpoint does not fit the model: {missing} {unexpected}")
        # copied: the optimizer would keep the mapped tensors, and with them the file, whose room on the disk a
        # later checkpoint that replaces it could then not have
        optimizer.load_state_dict(copy.deepcopy(saved["optimizer"]))
        sums = saved.get("table_sums", {})
        if isinstance(sums, list):  # checkpoints from before tables other than the n-gram ones: theirs, in order
            sums = {f"ngrams.{index}.weight": value for index, value in enumerate(sums)}
        for name, table in tables.items():
            if name in sums:  # a table new to the checkpoint starts with none
                # the rows of a table repeated share what its old rows had gathered, as they will share the updates
                times = repeated.get(name, 1)
                table.sums = (sums[name] / times).repeat(times)
        gate.load_state_dict(saved.get("gate", {}), strict=False)  # parts new to the checkpoint start near zero
        for part in parts:
            if part.name in saved.get("part_states", {}):
                part.load_state_dict(saved["part_states"][part.name])
        average[:] = [value.clone() for value in saved["average"]]
        if lookahead and saved.get("lookahead"):
            lookahead.load_state_dict(saved["lookahead"])
        elif lookahead:  # a run that takes Lookahead up starts its slow weights where it stands
            lookahead.slow = [p.detach().clone() for p in lookahead.parameters]
        state.clear()
        state.update(saved["state"])
        if "last_eval" not in state:  # checkpoints from before measurement schedules
            state["last_eval"] = state.get("next_eval", 3600.0) - 3600.0
        return missing

    if os.path.exists(checkpoint):
        added = load(checkpoint)
        saved_curate = state.get("curate", "off")
        if saved_curate != args.curate:
            log.close()
            raise RuntimeError(
                f"checkpoint was trained with --curate {saved_curate!r}, cannot resume with --curate {args.curate!r}"
            )
        state["curate"] = args.curate
        print(f"resumed at step {state['step']} after {state['seconds'] / 3600:.2f} h"
              + (f", with new tables {added}" if added else ""), flush=True)
    held = held_weights(model, args.only)
    if args.only:
        learning = sum(parameter.numel() for parameter in dense) - sum(value.numel() for _, value in held)
        print(f"only {' '.join(args.only)} learn among the layers: {learning:,} weights", flush=True)
    with open(os.path.join(args.out, "run.json"), "a") as file:
        commit = current_commit()
        cpu = next((line.split(":", 1)[1].strip() for line in open("/proc/cpuinfo") if line.startswith("model name")),
                   platform.processor())
        file.write(json.dumps(dict(started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), args=vars(args),
                                   commit=commit, host=platform.node(), cpu=cpu, torch=torch.__version__,
                                   step=state["step"], hours=state["seconds"] / 3600)) + "\n")
    print(f"{args.model}: {sum(p.numel() for p in dense):,} dense parameters, "
          f"{sum(p.numel() for name, p in model.named_parameters() if name.startswith(SPARSE)):,} in tables; "
          f"{model.estimate_flops(args.length or recipe['length']):.3e} FLOPs per token", flush=True)

    batch, length, accumulation = recipe["batch"], recipe["length"], recipe["accumulation"]
    if args.length:  # the same tokens per microbatch in rows of another length
        if batch * length % args.length:
            raise ValueError(f"rows of {args.length} do not divide {batch * length} tokens per microbatch")
        batch, length = batch * length // args.length, args.length
    projection = SourceProjection(model, optimizer, accumulation) if "source-projection" in findings else None
    if args.workers > 1 and (parts or projection):
        raise ValueError("--workers learns the model alone, without parts or source-projection")
    processors = torch.get_num_threads()
    pool = ThreadPoolExecutor(args.workers) if args.workers > 1 else None
    loop = {}

    def run_progress(seconds):
        if args.decay_over is None:
            return 0.0
        return min(1.0, max(0.0, seconds / (args.decay_over * 3600)))

    def open_source(name):
        if name in loop["streams"]:
            return
        doc_filter = DocumentFilter.from_preset(args.curate) if args.curate != "off" else None
        stream = source(args.data, name, state["consumed"].get(name, 0), keep=doc_filter)
        if args.pack_tails:
            loader = pack_tails_rows(stream, tokenizer, batch, length)
        else:
            loader = (best_fit_rows if name == "fineweb-edu" else packed_rows)(stream, tokenizer, batch, length)
        if "interleaved-rows" in findings:
            loader = interleaved_rows(loader)
        loop["streams"][name] = stream
        loop["loaders"][name] = loader
        if doc_filter is not None:
            loop["filters"][name] = doc_filter

    def activate_phase(phase, emit=False):
        phase_mix = schedule.mix_for(phase)
        active_names = {name for name, _ in phase_mix}
        previous_batches = loop.pop("batches", None)
        if hasattr(previous_batches, "close"):
            previous_batches.close()
        del previous_batches
        retired = False
        for name in list(loop["streams"]):
            if name not in active_names:
                retired_stream = loop["streams"].pop(name)
                retired_loader = loop["loaders"].pop(name)
                retired_filter = loop["filters"].pop(name, None)
                state["consumed"][name] = retired_stream.consumed
                if retired_filter is not None:
                    loop["retired_curate_stats"][name] = retired_filter.summary()
                if hasattr(retired_loader, "close"):
                    retired_loader.close()
                if hasattr(retired_stream, "close"):
                    retired_stream.close()
                del retired_stream, retired_loader, retired_filter
                retired = True
        if retired:
            gc.collect()
        for name, _ in phase_mix:
            open_source(name)
        loop["batches"] = mixture(*[loop["loaders"][name] for name, weight in phase_mix for _ in range(weight)])
        loop["phase"] = phase
        if emit:
            write(dict(event="mix_switch", step=state["step"], hours=round(state["seconds"] / 3600, 4),
                       phase=phase, mix=[f"{name}:{weight}" for name, weight in phase_mix]))

    def start_streams():
        loop["streams"], loop["loaders"], loop["filters"], loop["retired_curate_stats"] = {}, {}, {}, {}
        activate_phase(schedule.phase_for(run_progress(state["seconds"])), emit=False)

    def curate_summary():
        return {
            **loop["retired_curate_stats"],
            **{name: doc_filter.summary() for name, doc_filter in loop["filters"].items()},
        }

    start_streams()

    def checkpoint_now():
        # a source that the run does not read now keeps its place, for when a later mix reads it again
        state["consumed"] = {**state["consumed"],
                             **{name: stream.consumed for name, stream in loop["streams"].items()}}
        save(checkpoint)
        return time.time()

    def update(scale=1.0):
        """One update with the learning rates (and Muon's weight decay) at `scale` of the run's: --rate of their peak
        for the rates, the recipe's for the weight decay."""
        start = time.time()
        set_rates(optimizer, tables, gate_optimizer, args.gate_lr, args.rate * scale,
                  recipe["learning"]["weight_decay"] * scale)
        for group in optimizer.param_groups:
            if group["kind"] == "muon":
                group["momentum"] = recipe["momentum"](state["step"])
        total = mixed_total = 0.0
        weights = torch.zeros(1 + len(parts))
        if pool:
            total = spread(model, [next(loop["batches"]) for _ in range(accumulation)], pool,
                           max(1, processors // args.workers))
            torch.set_num_threads(processors)  # the threads set it for the whole process
        else:
            for micro in range(accumulation):
                x, y = next(loop["batches"])
                if not parts:
                    loss = model(x, y) / accumulation
                    loss.backward()
                    total += loss.item()
                else:
                    own, mixed, log_weights, objective = batch_losses(model, gate, parts, x, y, args.mixture_loss)
                    (objective / accumulation).backward()
                    total += (own / accumulation).item()
                    mixed_total += (mixed / accumulation).item()
                    weights += log_weights.detach().exp().mean((0, 1)) / accumulation
                if projection:
                    projection.capture(micro)
        if projection:
            projection.finish()
        if args.learn != "tables":
            optimizer.step()
            with torch.no_grad():
                for parameter, value in held:
                    parameter.copy_(value)
        if args.learn != "layers":
            for table in tables.values():
                table.step()
        if gate_optimizer:
            gate_optimizer.step()
            gate.zero_grad(set_to_none=True)
        if lookahead:
            lookahead.step()
        model.zero_grad(set_to_none=True)
        if hasattr(model, "balance_exits"):
            loop["deep_share"] = balance_exits(model, args.learn, held)
        if not math.isfinite(total):
            raise RuntimeError(f"the loss became {total} at step {state['step']}")
        state["step"] += 1
        elapsed = time.time() - start
        state["seconds"] += elapsed
        return total, mixed_total, weights, elapsed

    def measure():
        """Score the run at this point (unless --points-only), keep the point, and go on from where it stood."""
        if lookahead:  # the point is the model just after a Lookahead step, from which the run goes on
            lookahead.synchronize()
        checkpoint_now()  # an interrupted measurement starts again from here
        hours = state["seconds"] / 3600
        point = os.path.join(args.out, "points", f"{hours:09.3f}h")
        os.makedirs(point, exist_ok=True)
        keep(checkpoint, os.path.join(point, "checkpoint.pt"))
        start = time.time()
        if args.cooldown:
            target, spent = state["seconds"] * args.cooldown, 0.0
            while spent < target:
                spent += update(cooling_scale(spent / target, args.cooldown_shape))[3]
            live = None
        elif args.decay_over is not None:
            live = None  # a planned run is scored as it stands: its rates have fallen as far as its plan has them
        else:
            live = [p.detach().clone() for p in dense]
            with torch.no_grad():
                for parameter, value in zip(dense, average):
                    parameter.copy_(value)
        cooled = time.time() - start
        model.eval()  # scoring teaches the model nothing: its state tables' keys stay where they are
        predictor = Mixture(model, parts, gate) if parts else model
        save_scored(point, model, parts, gate, shared=live is not None, kind=args.model, hours=hours,
                    cooldown=args.cooldown, index_suggestions=args.index_suggestions,
                    count_table=args.count_table, findings=findings)
        result = {}
        if not args.points_only:
            # one file of task scores per predictor, holding its BPB tasks and its accuracy tasks alike
            result = score(predictor, tokenizer, args.data, selection, os.path.join(point, named + ".jsonl"))
            if parts and args.eval_model_alone:  # the same weights without the parts: what the parts add
                model_alone = score(model, tokenizer, args.data, selection,
                                    os.path.join(point, named + "-model-alone.jsonl"))
                result.update({"model_alone_" + name: value for name, value in model_alone.items()})
            if len(parts) > 1 and args.eval_each:  # what each part adds on its own
                for part in parts:
                    alone = score(Mixture(model, [part], gate), tokenizer, args.data, selection,
                                  os.path.join(point, f"{named}-{part.name}.jsonl"))
                    result.update({f"{part.name}_{name}": value for name, value in alone.items()})
            if args.eval_rc:
                result.update(score_rc(predictor, tokenizer, selection, os.path.join(point, named + ".jsonl")))
                if parts and args.eval_model_alone:
                    model_alone = score_rc(model, tokenizer, selection,
                                           os.path.join(point, named + "-model-alone.jsonl"))
                    result.update({"model_alone_" + name: value for name, value in model_alone.items()})
        record = dict(event="point" if args.points_only else "eval", step=state["step"], hours=round(hours, 3),
                      tokens=state["step"] * batch * length * accumulation, model=args.model, parts=args.parts,
                      cooldown=args.cooldown, cooldown_seconds=round(cooled, 1), selection=named,
                      **result, seconds=round(time.time() - start, 1),
                      peak_rss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024))
        if loop["filters"] or loop["retired_curate_stats"]:
            record["curate_stats"] = curate_summary()
        if live is None and (args.go_on_cooled or args.decay_over is not None):
            # the cooled copy is the run from here on, at its rates again; a planned run was not changed by its scoring
            with torch.no_grad():
                for value, parameter in zip(average, dense):
                    value.copy_(parameter)
        elif live is None:
            load(checkpoint)  # back to the uncooled run
            start_streams()
        else:
            with torch.no_grad():
                for parameter, value in zip(dense, live):
                    parameter.copy_(value)
        model.train()
        state["last_eval"] = state["seconds"]
        with open(os.path.join(point, "scores.jsonl"), "a") as file:
            file.write(json.dumps(record) + "\n")
        write(record)
        print(json.dumps(record), flush=True)
        gc.collect()
        return checkpoint_now()

    stop = []  # SIGTERM ends the run after the current update, with a checkpoint
    signal.signal(signal.SIGTERM, lambda *_: stop.append(True))
    stop_at = state["seconds"] + args.hours * 3600 if args.hours is not None else math.inf  # 0: measure and stop
    if args.until is not None:
        stop_at = min(stop_at, args.until * 3600)
    last_save, losses, mixed_losses, tokens_since, seconds_since = time.time(), [], [], 0, 0.0
    weight_sums = torch.zeros(1 + len(parts))
    full_window = min(length, max(model.windows))
    gc.collect()
    gc.freeze()
    gc.disable()
    while True:
        due = next_point(args.eval_at, args.eval_every, state["last_eval"])
        if state["seconds"] >= min(due, stop_at):
            last_save = measure()
            if state["seconds"] >= stop_at:
                stop_record = dict(event="stop", step=state["step"], hours=round(state["seconds"] / 3600, 4))
                if loop["filters"] or loop["retired_curate_stats"]:
                    stop_record["curate_stats"] = curate_summary()
                write(stop_record)
                log.close()
                return
        target_phase = schedule.phase_for(run_progress(state["seconds"]))
        if target_phase != loop["phase"]:
            activate_phase(target_phase, emit=True)
        attn_window = None
        if args.skyladder_start > 0:
            attn_window = skyladder_window(
                run_progress(state["seconds"]), args.skyladder_start, full_window, args.skyladder_full
            )
            model.attention_window = None if attn_window >= full_window else attn_window
        scale = planned_scale(state["seconds"], args.decay_over, args.cooldown_shape)
        total, mixed_total, weights, elapsed = update(scale)
        with torch.no_grad():
            torch._foreach_lerp_(average, [p.detach() for p in dense], 1 - args.average)
        losses.append(total)
        mixed_losses.append(mixed_total)
        weight_sums += weights
        tokens_since += batch * length * accumulation
        seconds_since += elapsed
        if state["step"] % args.log_steps == 0:
            record = dict(event="train", step=state["step"], hours=round(state["seconds"] / 3600, 4),
                          tokens=state["step"] * batch * length * accumulation,
                          loss=round(sum(losses) / len(losses), 4), tokens_per_second=round(tokens_since / seconds_since),
                          rss_mb=resident_mb())
            if args.decay_over is not None:
                record["rates"] = round(scale, 4)  # the share of the run's rates at this update
            if attn_window is not None:
                record["attn_window"] = attn_window
            if loop.get("deep_share") is not None:  # the share of the last update's tokens that went on
                record["deep_share"] = round(loop["deep_share"], 4)
            if tables:
                record["table_rows_used"] = [int((table.sums > 0).sum()) for table in tables.values()]
            if parts:
                record["mixed_loss"] = round(sum(mixed_losses) / len(mixed_losses), 4)
                record["weights"] = dict(zip(["model"] + gate.names,
                                             [round(w, 4) for w in (weight_sums / len(losses)).tolist()]))
            if loop["filters"] or loop["retired_curate_stats"]:
                record["curate_stats"] = curate_summary()
            write(record)
            losses, mixed_losses, tokens_since, seconds_since = [], [], 0, 0.0
            weight_sums = torch.zeros(1 + len(parts))
        if state["step"] % 5000 == 0:
            gc.collect()
        if stop:
            checkpoint_now()
            stop_record = dict(event="stop", step=state["step"], hours=round(state["seconds"] / 3600, 4))
            if loop["filters"] or loop["retired_curate_stats"]:
                stop_record["curate_stats"] = curate_summary()
            write(stop_record)
            log.close()
            return
        if time.time() - last_save >= args.checkpoint_minutes * 60:
            last_save = checkpoint_now()


if __name__ == "__main__":
    main()
