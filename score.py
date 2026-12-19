"""Score a measured point of a run again, on the line's OLMES selection (evaluation.py) or another one.

A point is a directory that learn.py keeps under its run's points/: scored.pt holds the weights it scored (cooled down
or averaged), the model's kind and settings, and its parts; averaged weights take their n-gram tables and the parts'
states from the point's checkpoint.pt, which holds the same ones. The tasks' scores go to a file next to it, named
after the selection and the parts used, so that an interrupted scoring resumes, and the result is added to the
point's scores.jsonl.

    python score.py runs/main/points/00004.000h                 # bits per byte on the BPB suites
    python score.py runs/main/points/00004.000h --rc            # accuracy on qa_rc
    python score.py runs/main/points/00004.000h --model-alone   # the model without its parts
    python score.py runs/main/points/00004.000h --parts cache   # with only some of its parts
    python score.py runs/main/points/00004.000h --context 256   # reading at most 256 tokens before each answer token
    python score.py runs/main/points/00004.000h --online 0.1 --continuous-caches 5 10 20   # mixing that keeps learning
    python score.py runs/main/points/00004.000h --online 0.3 --corpus-indexes runs/web runs/code   # with corpus indexes
    python score.py runs/stories/points/00016.000h --text TinyStoriesV2-GPT4-valid.txt   # bits per byte on whole stories
"""
import argparse
import itertools
import json
import math
import os
import time

import olmes_measure
import torch

from count_table import CountTable
from corpus_index_server import open_corpus_index
from gpt import GPT, GPTConfig
from in_context_cache import (
    DEFAULT_CAL_POWER,
    DEFAULT_INIT_BIAS,
    DEFAULT_MAX_ORDER,
    DEFAULT_ONLINE_RATE,
    DEFAULT_POSTHOC_MAX_WEIGHT,
    GateTable,
    InContextCachePredictor,
)
from learn import EVAL_LENGTH, load_scored, score, score_rc
from evaluation import SELECTION
from parts import PARTS, Gate, Mixture, OnlineMixture
from stream import read_stories
from tokenizer import Tokenizer


@torch.no_grad()
def text_bits_per_byte(predictor, tokenizer, path, documents=2000, context=EVAL_LENGTH):
    """Bits per byte over the first `documents` whole documents of a file that separates them with <|endoftext|>
    (TinyStories' form): each document read after a BOS and closed by one, every target scored once with at most
    `context` tokens of its own document before it, and the closing token counting one byte."""
    nats, size = 0.0, 0
    for text in itertools.islice(read_stories(path), documents):
        ids = [tokenizer.bos, *tokenizer.encode([text])[0], tokenizer.bos]
        target = 1
        while target < len(ids):
            stop = min(len(ids), target + context)
            start = max(0, stop - 1 - context)
            losses = predictor(torch.tensor([ids[start:stop - 1]]), torch.tensor([ids[start + 1:stop]]),
                               reduction="none")
            nats += losses[target - 1 - start:].double().sum().item()
            target = stop
        size += len(text.encode("utf-8")) + 1
    return nats / (math.log(2) * size)


def point_parts(names, vocab, bos, corpus_indexes=()):
    """The parts of these names: those that PARTS builds, and corpus indexes, which must be given (`corpus_indexes`,
    each under its name). A corpus index that is not given is left out, as a part that failed would be."""
    given = {corpus_index.name: corpus_index for corpus_index in corpus_indexes}
    return [PARTS[name](vocab, bos) if name in PARTS else given[name] for name in names
            if name in PARTS or name in given]


def load_point(point, data="data", names=None, corpus_indexes=(), count_table=None):
    """A measured point's scored weights as (saved, model, parts, gate, tokenizer), with the parts `names` (all of the
    point's by default; [] for the model alone), their states and the gate's weights. The point's parts that are
    corpus indexes are taken from `corpus_indexes` (point_parts). The model is set to predict, not to learn: what it
    reads moves nothing in it. A model that reads a corpus index's suggestions or a COUNT table opens the one it
    learned with (or `count_table` if overridden)."""
    saved = load_scored(point)
    config = dict(saved["config"])
    config["pair_buckets"] = tuple(config.get("pair_buckets", ()))
    model = GPT(GPTConfig(**config))
    model.load_state_dict(saved["model"])
    model.eval()
    tokenizer = Tokenizer.load(os.path.join(data, "tokenizer"))
    if config.get("count_table"):
        table_path = count_table or saved.get("count_table")
        if not table_path:
            raise ValueError("a point with count_table requires a COUNT table directory (--count-table)")
        model.count = CountTable(table_path)
        if model.count.bos != tokenizer.bos or model.count.vocab != tokenizer.vocab:
            raise ValueError(f"COUNT table (vocab={model.count.vocab}, bos={model.count.bos}) "
                             f"does not match tokenizer (vocab={tokenizer.vocab}, bos={tokenizer.bos})")
    names = saved["parts"] if names is None else [name for name in saved["parts"] if name in names]
    parts = point_parts(names, tokenizer.vocab, tokenizer.bos, corpus_indexes)
    for part in parts:
        if part.name in saved.get("part_states", {}):
            part.load_state_dict(saved["part_states"][part.name])
    gate = Gate(model.config.n_embd, parts)
    gate.load_state_dict(saved["gate"], strict=False)
    return saved, model, parts, gate, tokenizer


def predictor_of(point, data="data", names=None, online=0.0, continuous_caches=(), continuous_cache_prior=0.1,
                 corpus_indexes=(), corpus_index_prior=0.05, corpus_index_lowest=1, corpus_index_discount=0.75,
                 count_table=None, in_context_cache=False, in_context_cache_order=None,
                 in_context_cache_max_weight=None,
                 in_context_cache_rate=None, in_context_cache_bias=None, in_context_cache_cal=None):
    """A measured point's model as score.py scores it and write.py writes with it: with its parts `names` (all of the
    point's by default; [] for the model alone), and, when `online`, `continuous_caches` or corpus indexes that are
    not its parts are asked, those mixed in beside it under the mixing that goes on learning (parts.OnlineMixture).
    When `in_context_cache` is set, wraps the predictor in an InContextCachePredictor.
    `corpus_indexes` are directories, or NAME@HOST:PORT for what a server keeps. (saved, predictor, parts, tokenizer,
    the corpus indexes mixed in beside it)."""
    tokenizer = Tokenizer.load(os.path.join(data, "tokenizer"))
    opened = [open_corpus_index(entry, tokenizer.vocab, tokenizer.bos, lowest=corpus_index_lowest,
                                discount=corpus_index_discount) for entry in corpus_indexes]
    saved, model, parts, gate, tokenizer = load_point(point, data, names, opened, count_table=count_table)
    beside = [corpus_index for corpus_index in opened if corpus_index.name not in [part.name for part in parts]]
    predictor = Mixture(model, parts, gate) if parts else model
    if online or continuous_caches or beside:
        predictor = OnlineMixture(Mixture(model, parts, gate), online, continuous_caches, continuous_cache_prior,
                                  corpus_indexes=beside, corpus_index_prior=corpus_index_prior)
    if (
        in_context_cache_order is not None
        or in_context_cache_max_weight is not None
        or in_context_cache_rate is not None
        or in_context_cache_bias is not None
        or in_context_cache_cal is not None
    ) and not in_context_cache:
        raise ValueError(
            "in_context_cache_order, in_context_cache_max_weight, in_context_cache_rate, "
            "in_context_cache_bias, and in_context_cache_cal require in_context_cache"
        )
    if in_context_cache:
        gate_table = GateTable(
            max_order=DEFAULT_MAX_ORDER if in_context_cache_order is None else in_context_cache_order,
            max_weight=(
                DEFAULT_POSTHOC_MAX_WEIGHT
                if in_context_cache_max_weight is None
                else in_context_cache_max_weight
            ),
            rate=in_context_cache_rate,
            init_bias=in_context_cache_bias,
            cal_power=0.0 if in_context_cache_cal is None else in_context_cache_cal,
        )
        predictor = InContextCachePredictor(
            predictor,
            bos=tokenizer.bos,
            gate_table=gate_table,
            max_context=model.config.sequence_len,
        ).eval()
    return saved, predictor, parts, tokenizer, beside


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("point")
    parser.add_argument("--selection", default=None, help=f"default: data/{SELECTION}")
    parser.add_argument("--rc", action="store_true", help="score accuracy on qa_rc instead of the BPB suites")
    parser.add_argument("--text", default=None, metavar="FILE",
                        help="score bits per byte over whole documents of FILE, which separates them with "
                             "<|endoftext|> as TinyStories' files do, instead of the OLMES selection")
    parser.add_argument("--documents", type=int, default=2000, help="for --text: how many of its documents")
    parser.add_argument("--data", default="data")
    parser.add_argument("--model-alone", action="store_true", help="score the model without its parts")
    parser.add_argument("--parts", nargs="*", default=None, help="score with only these of its parts")
    parser.add_argument("--context", type=int, default=EVAL_LENGTH,
                        help="the most tokens read before each answer token (shorter ones leave out val_bpb)")
    parser.add_argument("--online", type=float, default=0.0,
                        help="mix with weights that go on learning at this rate while they read (parts.OnlineMixture)")
    parser.add_argument("--continuous-caches", type=float, nargs="*", default=[],
                        help="mix in a continuous cache of each of these sharpnesses (parts.continuous_cache)")
    parser.add_argument("--continuous-cache-prior", type=float, default=0.1,
                        help="a continuous cache's weight at a row's start")
    parser.add_argument("--corpus-indexes", nargs="+", default=[], metavar="DIRECTORY",
                        help="corpus indexes (corpus_index.py), or those that a server keeps, as NAME@HOST:PORT "
                             "(corpus_index_server.py): one that the point learned beside, by its name, is the "
                             "point's part again, and the others' predictions are mixed in at a prior weight")
    parser.add_argument("--corpus-index-prior", type=float, default=0.05,
                        help="a corpus index's weight at a row's start")
    parser.add_argument("--corpus-index-lowest", type=int, default=1,
                        help="the lowest order at which a corpus index predicts")
    parser.add_argument("--corpus-index-discount", type=float, default=0.75, help="the corpus indexes' discount")
    parser.add_argument("--count-table", default=None, metavar="DIRECTORY",
                        help="override the COUNT table directory recorded in the point")
    parser.add_argument("--in-context-cache", action="store_true",
                        help="mix predictions with causal in-context higher-order suffix continuations")
    parser.add_argument("--in-context-cache-order", type=int, default=None,
                        help=f"longest in-context suffix length tracked per document (default: {DEFAULT_MAX_ORDER})")
    parser.add_argument("--in-context-cache-max-weight", type=float, default=None,
                        help=f"upper bound on the in-context cache mixture weight (default: {DEFAULT_POSTHOC_MAX_WEIGHT:g})")
    parser.add_argument("--in-context-cache-rate", type=float, default=None,
                        help=f"online log-odds learning rate for in-context cache; 0 for static "
                             f"(default: {DEFAULT_ONLINE_RATE:g})")
    parser.add_argument("--in-context-cache-bias", type=float, default=None,
                        help=f"initial log-odds bias for in-context cache at each document start "
                             f"(default: {DEFAULT_INIT_BIAS:g})")
    parser.add_argument("--in-context-cache-cal", type=float, nargs="?", const=DEFAULT_CAL_POWER, default=None,
                        help=f"causal per-document residual calibration power; omit value for {DEFAULT_CAL_POWER:g}, "
                             f"0 disables (default: 0)")
    args = parser.parse_args()
    if (
        args.in_context_cache_order is not None
        or args.in_context_cache_max_weight is not None
        or args.in_context_cache_rate is not None
        or args.in_context_cache_bias is not None
        or args.in_context_cache_cal is not None
    ) and not args.in_context_cache:
        parser.error(
            "--in-context-cache-order, --in-context-cache-max-weight, --in-context-cache-rate, "
            "--in-context-cache-bias, and --in-context-cache-cal require --in-context-cache"
        )
    saved, predictor, parts, tokenizer, corpus_indexes = predictor_of(
        args.point, args.data, [] if args.model_alone else args.parts, args.online, args.continuous_caches,
        args.continuous_cache_prior, args.corpus_indexes, args.corpus_index_prior, args.corpus_index_lowest,
        args.corpus_index_discount, count_table=args.count_table,
        in_context_cache=args.in_context_cache, in_context_cache_order=args.in_context_cache_order,
        in_context_cache_max_weight=args.in_context_cache_max_weight,
        in_context_cache_rate=args.in_context_cache_rate,
        in_context_cache_bias=args.in_context_cache_bias,
        in_context_cache_cal=args.in_context_cache_cal)
    names, indexed = [part.name for part in parts], {}
    if corpus_indexes:
        indexed = dict(corpus_indexes=[corpus_index.name for corpus_index in corpus_indexes],
                       corpus_index_prior=args.corpus_index_prior, corpus_index_lowest=args.corpus_index_lowest,
                       corpus_index_discount=args.corpus_index_discount)
    ic_pred = predictor if isinstance(predictor, InContextCachePredictor) else None
    ic_meta, ic_suffix = {}, ""
    if ic_pred is not None:
        gt = ic_pred.gate_table
        ic_hash = gt.fingerprint()
        ic_meta = dict(in_context_cache=True, in_context_cache_order=gt.max_order,
                       in_context_cache_max_weight=gt.max_weight, in_context_cache_rate=gt.rate,
                       in_context_cache_bias=gt.init_bias, in_context_cache_hash=ic_hash)
        if gt.cal_power > 0.0:
            ic_meta["in_context_cache_cal"] = gt.cal_power
        ic_suffix = f"-in-context-cache{gt.max_order}-w{gt.max_weight:g}-{ic_hash}"
    caches ="-".join(f"{sharpness:g}" for sharpness in args.continuous_caches)
    online = ((f"-online{args.online:g}" if args.online else "")
              + (f"-continuous-caches{caches}-prior{args.continuous_cache_prior:g}" if args.continuous_caches else "")
              + ("-{}-prior{corpus_index_prior:g}-{corpus_index_lowest}-{corpus_index_discount:g}".format(
                  "-".join(indexed["corpus_indexes"]), **indexed) if corpus_indexes else ""))
    start = time.time()
    if args.text:
        bits = text_bits_per_byte(predictor, tokenizer, args.text, args.documents, args.context)
        record = dict(event="text", hours=round(saved["hours"], 3), model=saved["kind"], text=os.path.basename(args.text),
                      documents=args.documents, context=args.context, online=args.online,
                      continuous_caches=args.continuous_caches, **indexed, **ic_meta,
                      bits_per_byte=round(bits, 4), seconds=round(time.time() - start, 1))
        with open(os.path.join(args.point, "scores.jsonl"), "a") as file:
            file.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)
        return
    selection = args.selection or os.path.join(args.data, SELECTION)
    olmes_measure.check(selection)
    named = os.path.basename(os.path.normpath(selection))
    # the same file of task scores as learn.py's for the same parts, which holds BPB and accuracy tasks alike
    scores = (named + ("-model-alone" if not parts else "" if names == saved["parts"] else "-" + "-".join(names))
              + online + ic_suffix
              + ("" if args.context == EVAL_LENGTH else f"-context{args.context}") + ".jsonl")
    if args.rc:
        scorer = lambda *a: score_rc(*a, context=args.context)
    else:
        scorer = lambda *a: score(a[0], a[1], args.data, *a[2:], context=args.context)
    result = scorer(predictor, tokenizer, selection, os.path.join(args.point, scores))
    record = dict(event="score", hours=round(saved["hours"], 3), model=saved["kind"], parts=[p.name for p in parts],
                  cooldown=saved["cooldown"], selection=named, context=args.context, online=args.online,
                  continuous_caches=args.continuous_caches,
                  **({"continuous_cache_prior": args.continuous_cache_prior} if args.continuous_caches else {}),
                  **indexed, **ic_meta, **result, seconds=round(time.time() - start, 1))
    with open(os.path.join(args.point, "scores.jsonl"), "a") as file:
        file.write(json.dumps(record) + "\n")
    print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
