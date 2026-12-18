"""Train a model on the allowed data for as long as wanted, and measure it now and then.

--model ours trains the line's own model (gpt.py: the short-run loop's best recipe, commit ec63ff0, with optional
n-gram tables and parts); --model hybrid, the same with the loop's later best model (7b4429f: gated causal
convolutions between the attention layers); --model hybrid-pairs, with its best model after that (dfc078c: narrower
layers, hashed tables of token pairs in the input, rows of 1,024 and 16,384 tokens per update; give it --width 256)
and the loop's later findings that gained on it here (--findings layers, muon-beta2, inputs and memory, which it takes
by itself).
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

--parts adds parts that predict beside the model, mixed by a gate (parts.py), and can join a run that has been
going without them. The model learns from its own loss, so that it stands without its parts; with --mixture-loss it
learns, for that share, from the mixture's loss instead, which asks little of it where a part already predicts the
token.

    python learn.py --out runs/main --parts cache
"""
import argparse
import copy
import dataclasses
import gc
import json
import math
import os
import platform
import resource
import shutil
import signal
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

import olmes_measure
import torch

from count_table import CountTable, DEFAULT_COUNT_OUTPUT_MAX_WEIGHT
from corpus_index_server import open_corpus_index
from gpt import GPT, GPTConfig, SPARSE, current_names
from evaluation import SELECTION
from olmes import RC_SUITES, SUITES
from olmes import evaluate as evaluate_olmes
from parts import PARTS, Gate, Mixture, mix, part_outputs
from process_spread import ProcessSpread, partition_microbatches
from stream import best_fit_rows, held_out, mixture, packed_rows, source, source_paths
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
}


# What cpu-language-model-autoresearch found after dfc078c, the commit that hybrid-pairs follows, by the commit that
# adopted each there. --findings takes them by name or by group; each changes the model's training here.
FINDINGS = {
    "muon-beta2": "030f949: Muon averages its second moments over more updates, beta2 0.95 instead of 0.80",
    "attention-local": "1b14440: each query, key and value channel mixed with its two earlier positions'",
    "attention-norm": "18e5029: the attention's output normalized before its projection",
    "mlp-norm": "5010a03: a SiLU-gated MLP's hidden products normalized before its projection",
    "mlp-shift": "14a959c: an MLP's input mixed with the position before's, by a learned share of each channel",
    "branch-tanh": "b89f71a: each branch reads a learned tanh(a x) * w + b instead of its input normalized",
    "head-slope": "bb1dd86: the head's in-group logits below zero scaled by a learned slope",
    "spelling-groups": "55715f6: tokens spelled alike but for case, accents and spaces read the pair tables' same rows",
    "spelling-trigrams": "93f2b44: the mean of 4,096 learned rows of byte trigrams of each token's spelling joins its "
                         "embedding",
    "gated-states": "ede4d6d and d99c2e4: recurrent states that the input opens and closes through a low-rank gate "
                    "(gpt.GatedMemory) in place of the gated convolutions",
}
FINDING_GROUPS = {"optimizer": ["muon-beta2"],
                  "layers": ["attention-local", "attention-norm", "mlp-norm", "mlp-shift", "branch-tanh", "head-slope"],
                  "inputs": ["spelling-groups", "spelling-trigrams"],
                  "memory": ["gated-states"]}
# the findings that are the model's, with the GPTConfig field that each sets and its value, or what makes the value
# from the recipe's; the others are its training's
MODEL_FINDINGS = {**{name: (name.replace("-", "_"), True) for name in FINDING_GROUPS["layers"]},
                  "spelling-groups": ("spelling_groups", True), "spelling-trigrams": ("spelling_trigrams", 4096),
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


def set_rates(optimizer, gate_optimizer, gate_lr, rate, weight_decay):
    """Give the optimizers their learning rates at `rate` of their peak (the recipe's rates and the gate's), and Muon
    its weight decay."""
    for group in optimizer.param_groups:
        group["lr"] = group["initial_lr"] * rate
        if group["kind"] == "muon":
            group["weight_decay"] = weight_decay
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


_PAIR_HASH_MULTIPLIERS = (1_000_003, 1_000_033)


def _is_prime(n):
    if n < 2:
        return False
    if n < 4:
        return True
    if n % 2 == 0 or n % 3 == 0:
        return False
    d = 5
    while d * d <= n:
        if n % d == 0 or n % (d + 2) == 0:
            return False
        d += 6
    return True


def scaled_pair_buckets(buckets, scale):
    """Scale each pair table's rows by `scale` to distinct primes avoiding pair_rows's hash multipliers."""
    if scale == 1:
        return tuple(buckets)
    used = set(_PAIR_HASH_MULTIPLIERS)
    scaled = []
    for b in buckets:
        n = max(2, b * scale)
        if n > 2 and n % 2 == 0:
            n += 1
        while not _is_prime(n) or n in used:
            n += 2 if n > 2 else 1
        used.add(n)
        scaled.append(n)
    return tuple(scaled)


def build(name, vocab, args, bos=0):
    recipe = RECIPES[name]
    count_output = bool(getattr(args, "count_output", False))
    raw_count_out_max_weight = getattr(args, "count_output_max_weight", None)
    count_output_max_weight = (DEFAULT_COUNT_OUTPUT_MAX_WEIGHT if raw_count_out_max_weight is None
                               else raw_count_out_max_weight)
    raw_mlp_hidden = getattr(args, "mlp_hidden", None)
    raw_pair_scale = getattr(args, "pair_scale", 1)
    if raw_pair_scale is None:
        raw_pair_scale = 1
    if isinstance(raw_pair_scale, bool) or not isinstance(raw_pair_scale, int) or raw_pair_scale < 1:
        raise ValueError("--pair-scale must be an integer >= 1")
    if raw_count_out_max_weight is not None and not count_output:
        raise ValueError("--count-output-max-weight requires --count-output")
    # heads of 128 dimensions of the model's width (or as wide as the recipe says), one head below that
    heads = max(1, args.width // recipe.get("head_width", 128))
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
    if raw_pair_scale > 1:
        buckets = architecture.get("pair_buckets", ())
        if not buckets:
            raise ValueError("--pair-scale requires a recipe with pair tables")
        if args.width % (len(buckets) * raw_pair_scale):
            raise ValueError(
                f"--pair-scale {raw_pair_scale} does not divide width {args.width} across {len(buckets)} pair tables"
            )
        architecture["pair_buckets"] = scaled_pair_buckets(buckets, raw_pair_scale)
        architecture["pair_dim"] = args.width // (len(buckets) * raw_pair_scale)
    if args.window_pattern:
        architecture.update(window_pattern=args.window_pattern, long_window=args.long_window)
    # windows shorter than a row are attended in chunks of 128 queries above the recipe's row length
    return GPT(GPTConfig(sequence_len=EVAL_LENGTH, vocab_size=vocab, train_length=recipe["length"],
                         n_layer=args.layers, n_embd=args.width, n_head=heads, n_kv_head=heads,
                         count_table=bool(getattr(args, "count_table", None)),
                         count_output=count_output,
                         count_output_max_weight=count_output_max_weight,
                         **architecture))


def parse_mix(entries):
    """["fineweb-edu:2", "finemath-4plus:1"] -> [("fineweb-edu", 2), ("finemath-4plus", 1)]"""
    mix_ = []
    for entry in entries:
        name, _, weight = entry.partition(":")
        mix_.append((name, int(weight or 1)))
    return mix_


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


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="runs/main")
    parser.add_argument("--data", default="data")
    parser.add_argument("--model", choices=sorted(RECIPES), default="ours")
    parser.add_argument("--layers", type=int, default=4, help="the line's model's layers")
    parser.add_argument("--width", type=int, default=128, help="the line's model's width")
    parser.add_argument("--mlp-hidden", type=int, default=None,
                        help="SwiGLU MLP hidden width override (default: recipe's)")
    parser.add_argument("--pair-scale", type=int, default=1,
                        help="divide per-table pair width by this factor and multiply each pair table's rows by it "
                             "(rounded up to distinct primes), projecting back to --width")
    parser.add_argument("--length", type=int, default=None,
                        help="tokens per training row (default: the recipe's), with as many tokens per update")
    parser.add_argument("--window-pattern", default=None,
                        help="each layer's attention window, repeated: S = the recipe's short one, L = --long-window")
    parser.add_argument("--long-window", type=int, default=0, help="the L layers' window (0: everything read)")
    parser.add_argument("--mix", nargs="+", default=["fineweb-edu:2", "finemath-4plus:1", "common-pile:1"],
                        help="training sources and their weights; fineweb-edu rows are packed best-fit")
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
    parser.add_argument("--processes", type=int, default=1,
                        help="learn an update's microbatches across this many worker processes with shared memory")
    parser.add_argument("--findings", nargs="*", default=[], metavar="NAME",
                        help="what cpu-language-model-autoresearch found, by name or group: " +
                             "; ".join(f"{name} ({description})" for name, description in FINDINGS.items()) +
                             "; groups: " + "; ".join(f"{group}: {' '.join(names)}"
                                                      for group, names in FINDING_GROUPS.items()) +
                             "; " + "; ".join(f"--model {name} takes {' '.join(recipe['findings'])} by itself"
                                              for name, recipe in RECIPES.items() if recipe.get("findings")))
    args = parser.parse_args()
    findings = recipe_findings(args.model, args.findings)
    arch_recipe = RECIPES[args.model]
    architecture = arch_recipe.get("architecture", lambda width: {})(args.width)
    for finding in findings:
        if finding in MODEL_FINDINGS:
            field, value = MODEL_FINDINGS[finding]
            architecture[field] = value(architecture.get(field, getattr(GPTConfig, field))) if callable(value) \
                else value
    if args.mlp_hidden is not None:
        if args.mlp_hidden < 1:
            parser.error("--mlp-hidden must be at least 1")
        if architecture.get("mlp", GPTConfig.mlp) != "swiglu":
            parser.error("--mlp-hidden requires a SwiGLU MLP recipe")
    if args.pair_scale < 1:
        parser.error("--pair-scale must be at least 1")
    if args.pair_scale > 1:
        buckets = architecture.get("pair_buckets", ())
        if not buckets:
            parser.error("--pair-scale requires a recipe with pair tables")
        if args.width % (len(buckets) * args.pair_scale):
            parser.error(
                f"--pair-scale {args.pair_scale} does not divide width {args.width} across {len(buckets)} pair tables"
            )
    if args.count_table_mmap and not args.count_table:
        parser.error("--count-table-mmap requires --count-table")
    if args.count_output_max_weight is not None and not args.count_output:
        parser.error("--count-output-max-weight requires --count-output")
    if args.count_output and not args.count_table:
        parser.error("--count-output requires --count-table")
    if args.count_output_max_weight is not None and (
        not math.isfinite(args.count_output_max_weight) or not (0.0 <= args.count_output_max_weight < 1.0)
    ):
        parser.error("--count-output-max-weight must be finite and in [0.0, 1.0)")
    if args.decay_over is not None and args.cooldown:
        parser.error("--decay-over plans the run's own fall; --cooldown cools a copy of a run at its rates")
    if args.decay_over is not None and (not math.isfinite(args.decay_over) or args.decay_over <= 0):
        parser.error("--decay-over must be finite and > 0")
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.processes < 1:
        parser.error("--processes must be at least 1")
    if args.processes > 1 and args.workers > 1:
        parser.error("--processes and --workers > 1 cannot be used together")
    if args.processes > 1 and (args.parts or args.corpus_indexes):
        parser.error("--processes learns the model alone, without parts")
    recipe = RECIPES[args.model]
    batch, length, accumulation = recipe["batch"], recipe["length"], recipe["accumulation"]
    if args.length:  # the same tokens per microbatch in rows of another length
        if batch * length % args.length:
            parser.error(f"rows of {args.length} do not divide {batch * length} tokens per microbatch")
        batch, length = batch * length // args.length, args.length
    if args.processes > 1:
        try:
            partition_microbatches(accumulation, batch, args.processes)
        except ValueError as error:
            parser.error(str(error))
    mix_spec = parse_mix(args.mix)
    os.makedirs(args.out, exist_ok=True)
    selection = args.selection or os.path.join(args.data, SELECTION)
    olmes_measure.check(selection)  # its name and every file, before hours of training lead to its scoring
    for name in dict.fromkeys(name for name, _ in mix_spec):
        if not source_paths(args.data, name):
            raise FileNotFoundError(f"source {name!r} has no files under {args.data}")
    named = os.path.basename(os.path.normpath(selection))
    torch.manual_seed(42)

    tokenizer = Tokenizer.load(os.path.join(args.data, "tokenizer"))
    model = build(args.model, tokenizer.vocab, args, tokenizer.bos)
    model.init_weights()
    if hasattr(model, "configure"):  # prepare the vocabulary features before weights are loaded
        model.configure(tokenizer)
    if args.count_table:
        model.count = CountTable(args.count_table, mmap=args.count_table_mmap)
        if model.count.bos != tokenizer.bos or model.count.vocab != tokenizer.vocab:
            raise ValueError(f"COUNT table (vocab={model.count.vocab}, bos={model.count.bos}) "
                             f"does not match tokenizer (vocab={tokenizer.vocab}, bos={tokenizer.bos})")
    learning = dict(recipe["learning"])
    if "muon-beta2" in findings:
        learning["muon_beta2"] = 0.95
    optimizer = model.setup_optimizer(**learning)
    parts = [PARTS[name](tokenizer.vocab, tokenizer.bos) for name in args.parts]
    parts += [open_corpus_index(entry, tokenizer.vocab, tokenizer.bos) for entry in args.corpus_indexes]
    gate = Gate(model.config.n_embd, parts)
    gate_optimizer = torch.optim.AdamW(gate.parameters(), lr=args.gate_lr, weight_decay=0.0) if parts else None
    dense = model.dense_parameters()
    average = [parameter.detach().clone() for parameter in dense]
    state = dict(step=0, seconds=0.0, consumed={}, last_eval=-1.0)
    checkpoint = os.path.join(args.out, "checkpoint.pt")
    log = open(os.path.join(args.out, "log.jsonl"), "a")

    def write(record):
        log.write(json.dumps(record) + "\n")
        log.flush()

    def save(path):
        torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), average=average, state=state,
                        gate=gate.state_dict(),
                        part_states={part.name: part.state_dict() for part in parts if hasattr(part, "state_dict")}),
                   path + ".part")
        os.replace(path + ".part", path)

    def load(path):
        saved = torch.load(path, weights_only=False, mmap=True)  # mapped, so a large table is not held twice
        missing, unexpected = model.load_state_dict(current_names(saved["model"]), strict=False)
        if missing or unexpected:
            raise RuntimeError(f"the checkpoint does not fit the model: {missing} {unexpected}")
        # copied: the optimizer would keep the mapped tensors, and with them the file, whose room on the disk a
        # later checkpoint that replaces it could then not have
        optimizer.load_state_dict(copy.deepcopy(saved["optimizer"]))
        gate.load_state_dict(saved.get("gate", {}), strict=False)  # parts new to the checkpoint start near zero
        for part in parts:
            if part.name in saved.get("part_states", {}):
                part.load_state_dict(saved["part_states"][part.name])
        average[:] = [value.clone() for value in saved["average"]]
        state.clear()
        state.update(saved["state"])
        if "last_eval" not in state:  # checkpoints from before measurement schedules
            state["last_eval"] = state.get("next_eval", 3600.0) - 3600.0

    if os.path.exists(checkpoint):
        load(checkpoint)
        print(f"resumed at step {state['step']} after {state['seconds'] / 3600:.2f} h", flush=True)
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

    if args.workers > 1 and parts:
        raise ValueError("--workers learns the model alone, without parts")
    processors = torch.get_num_threads()
    pool = ThreadPoolExecutor(args.workers) if args.workers > 1 else None
    proc_pool = (ProcessSpread(model, args.processes, accumulation, batch, length, count_table_dir=args.count_table)
                 if args.processes > 1 else None)
    loop = {}

    def start_streams():
        streams, loaders = {}, {}
        for name, _ in mix_spec:
            if name in streams:
                continue
            stream = source(args.data, name, state["consumed"].get(name, 0))
            loader = (best_fit_rows if name == "fineweb-edu" else packed_rows)(stream, tokenizer, batch, length)
            streams[name] = stream
            loaders[name] = loader
        loop["streams"] = streams
        loop["batches"] = mixture(*[loaders[name] for name, weight in mix_spec for _ in range(weight)])

    try:
        start_streams()
    except BaseException:
        if proc_pool is not None:
            proc_pool.close()
        if pool is not None:
            pool.shutdown(wait=True)
        if not log.closed:
            log.close()
        raise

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
        set_rates(optimizer, gate_optimizer, args.gate_lr, args.rate * scale,
                  recipe["learning"]["weight_decay"] * scale)
        for group in optimizer.param_groups:
            if group["kind"] == "muon":
                group["momentum"] = recipe["momentum"](state["step"])
        total = mixed_total = 0.0
        weights = torch.zeros(1 + len(parts))
        if proc_pool is not None:
            total = proc_pool([next(loop["batches"]) for _ in range(accumulation)])
        elif pool:
            total = spread(model, [next(loop["batches"]) for _ in range(accumulation)], pool,
                           max(1, processors // args.workers))
            torch.set_num_threads(processors)  # the threads set it for the whole process
        else:
            for _ in range(accumulation):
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
        optimizer.step()
        with torch.no_grad():
            for parameter, value in held:
                parameter.copy_(value)
        if gate_optimizer:
            gate_optimizer.step()
            gate.zero_grad(set_to_none=True)
        model.zero_grad(set_to_none=True)
        if not math.isfinite(total):
            raise RuntimeError(f"the loss became {total} at step {state['step']}")
        state["step"] += 1
        elapsed = time.time() - start
        state["seconds"] += elapsed
        return total, mixed_total, weights, elapsed

    def measure():
        """Score the run at this point (unless --points-only), keep the point, and go on from where it stood."""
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
        model.eval()
        predictor = Mixture(model, parts, gate) if parts else model
        save_scored(point, model, parts, gate, shared=live is not None, kind=args.model, hours=hours,
                    cooldown=args.cooldown, count_table=args.count_table, findings=findings)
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
    gc.collect()
    gc.freeze()
    gc.disable()
    try:
        while True:
            due = next_point(args.eval_at, args.eval_every, state["last_eval"])
            if state["seconds"] >= min(due, stop_at):
                last_save = measure()
                if state["seconds"] >= stop_at:
                    write(dict(event="stop", step=state["step"], hours=round(state["seconds"] / 3600, 4)))
                    return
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
                if parts:
                    record["mixed_loss"] = round(sum(mixed_losses) / len(mixed_losses), 4)
                    record["weights"] = dict(zip(["model"] + gate.names,
                                                 [round(w, 4) for w in (weight_sums / len(losses)).tolist()]))
                write(record)
                losses, mixed_losses, tokens_since, seconds_since = [], [], 0, 0.0
                weight_sums = torch.zeros(1 + len(parts))
            if state["step"] % 5000 == 0:
                gc.collect()
            if stop:
                checkpoint_now()
                write(dict(event="stop", step=state["step"], hours=round(state["seconds"] / 3600, 4)))
                return
            if time.time() - last_save >= args.checkpoint_minutes * 60:
                last_save = checkpoint_now()
    finally:
        if proc_pool is not None:
            proc_pool.close()
        if pool is not None:
            pool.shutdown(wait=True)
        if not log.closed:
            log.close()


if __name__ == "__main__":
    main()
