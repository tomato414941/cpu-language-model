"""Train the line's model without end: it keeps learning until it is stopped, and resumes from its checkpoint when it
is started again.

It starts from the recipe of cpu-language-model-autoresearch's best run (commit ec63ff0): the model and optimizer of
gpt.py, and batches taken in turn from FineWeb-Edu, FineWeb-Edu, FineMath 4+ and Common Pile's educational code. The
learning rates stay at their peak instead of falling over a 10-minute budget. Now and then it scores a moving average
of its weights on the fixed OLMES subset and on FineWeb-Edu's held-out shard.

    python learn.py --out runs/main
"""
import argparse
import copy
import gc
import json
import math
import os
import resource
import signal
import time

import torch

from gpt import GPT, GPTConfig
from olmes import evaluate as evaluate_olmes
from stream import best_fit_rows, held_out, mixture, packed_rows, source
from tokenizer import Tokenizer

RECIPE = dict(embedding_lr=0.3, unembedding_lr=0.008, matrix_lr=0.08, scalar_lr=0.5, weight_decay=0.2,
              adam_betas=(0.8, 0.95))
MUON_MOMENTUM = 0.85
BATCH, LENGTH, ACCUMULATION = 16, 256, 2   # 8,192 tokens per update
EVAL_LENGTH = 2048                         # the longest input read when scoring
SOURCES = ("fineweb-edu", "finemath-4plus", "common-pile")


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


def evaluate(model, average, tokenizer, args, state):
    reader = copy.deepcopy(model)
    with torch.no_grad():
        for parameter, value in zip(reader.parameters(), average):
            parameter.copy_(value)
    reader.eval()
    start = time.time()
    os.makedirs(os.path.join(args.out, "olmes"), exist_ok=True)
    scores = evaluate_olmes(reader, tokenizer.encode, tokenizer.bos, EVAL_LENGTH,
                            os.path.join(args.data, "olmes-subset"),
                            scores=os.path.join(args.out, "olmes", f"{state['step']}.jsonl"))
    record = dict(event="eval", step=state["step"], hours=round(state["seconds"] / 3600, 3),
                  tokens=state["step"] * BATCH * LENGTH * ACCUMULATION, **scores,
                  val_bpb=held_out_bpb(reader, tokenizer, args.data), seconds=round(time.time() - start, 1),
                  peak_rss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024))
    return record


def save(path, model, optimizer, average, state):
    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), average=average, state=state),
               path + ".part")
    os.replace(path + ".part", path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="runs/main")
    parser.add_argument("--data", default="data")
    parser.add_argument("--first-eval-minutes", type=float, default=10)
    parser.add_argument("--eval-hours", type=float, default=1)
    parser.add_argument("--checkpoint-minutes", type=float, default=30)
    parser.add_argument("--average", type=float, default=0.998, help="decay per update of the weights' moving average")
    parser.add_argument("--log-steps", type=int, default=200)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(42)

    tokenizer = Tokenizer.load(os.path.join(args.data, "tokenizer"))
    model = GPT(GPTConfig(sequence_len=EVAL_LENGTH, vocab_size=tokenizer.vocab, train_length=LENGTH))
    model.init_weights()
    optimizer = model.setup_optimizer(**RECIPE)
    for group in optimizer.param_groups:
        if group["kind"] == "muon":
            group["momentum"] = MUON_MOMENTUM
    average = [parameter.detach().clone() for parameter in model.parameters()]
    state = dict(step=0, seconds=0.0, consumed={name: 0 for name in SOURCES}, next_eval=args.first_eval_minutes * 60)
    checkpoint = os.path.join(args.out, "checkpoint.pt")
    if os.path.exists(checkpoint):
        saved = torch.load(checkpoint, weights_only=False)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        average, state = saved["average"], saved["state"]
        print(f"resumed at step {state['step']} after {state['seconds'] / 3600:.2f} h", flush=True)

    streams = {name: source(args.data, name, state["consumed"][name]) for name in SOURCES}
    fineweb = best_fit_rows(streams["fineweb-edu"], tokenizer, BATCH, LENGTH)
    batches = mixture(fineweb, fineweb, packed_rows(streams["finemath-4plus"], tokenizer, BATCH, LENGTH),
                      packed_rows(streams["common-pile"], tokenizer, BATCH, LENGTH))
    parameters = list(model.parameters())
    log = open(os.path.join(args.out, "log.jsonl"), "a")
    print(f"{sum(p.numel() for p in parameters):,} parameters; "
          f"{model.estimate_flops(LENGTH):.3e} FLOPs per token", flush=True)

    def write(record):
        log.write(json.dumps(record) + "\n")
        log.flush()

    def checkpoint_now():
        state["consumed"] = {name: stream.consumed for name, stream in streams.items()}
        save(checkpoint, model, optimizer, average, state)
        return time.time()

    stop = []  # SIGTERM ends the run after the current update, with a checkpoint
    signal.signal(signal.SIGTERM, lambda *_: stop.append(True))
    last_save, losses, tokens_since, seconds_since = time.time(), [], 0, 0.0
    gc.collect()
    gc.freeze()
    gc.disable()
    while True:
        if state["seconds"] >= state["next_eval"]:
            checkpoint_now()  # an interrupted evaluation resumes at this step, from the task scores already written
            record = evaluate(model, average, tokenizer, args, state)
            write(record)
            print(json.dumps(record), flush=True)
            hour = args.eval_hours * 3600
            state["next_eval"] = (math.floor(state["seconds"] / hour) + 1) * hour
            last_save = checkpoint_now()
            gc.collect()
        start = time.time()
        total = 0.0
        for _ in range(ACCUMULATION):
            x, y = next(batches)
            loss = model(x, y) / ACCUMULATION
            loss.backward()
            total += loss.item()
        optimizer.step()
        model.zero_grad(set_to_none=True)
        with torch.no_grad():
            torch._foreach_lerp_(average, [p.detach() for p in parameters], 1 - args.average)
        if not math.isfinite(total):
            raise RuntimeError(f"the loss became {total} at step {state['step']}")
        elapsed = time.time() - start
        state["step"] += 1
        state["seconds"] += elapsed
        losses.append(total)
        tokens_since += BATCH * LENGTH * ACCUMULATION
        seconds_since += elapsed
        if state["step"] % args.log_steps == 0:
            write(dict(event="train", step=state["step"], hours=round(state["seconds"] / 3600, 4),
                       tokens=state["step"] * BATCH * LENGTH * ACCUMULATION, loss=round(sum(losses) / len(losses), 4),
                       tokens_per_second=round(tokens_since / seconds_since)))
            losses, tokens_since, seconds_since = [], 0, 0.0
        if state["step"] % 5000 == 0:
            gc.collect()
        if stop:
            checkpoint_now()
            write(dict(event="stop", step=state["step"], hours=round(state["seconds"] / 3600, 4)))
            return
        if time.time() - last_save >= args.checkpoint_minutes * 60:
            last_save = checkpoint_now()


if __name__ == "__main__":
    main()
