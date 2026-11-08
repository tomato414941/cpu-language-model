"""Train the line's model without end: it keeps learning until it is stopped, and resumes from its checkpoint when it
is started again.

It started from the recipe of cpu-language-model-autoresearch's best run (commit ec63ff0): the model and optimizer of
gpt.py, and batches taken in turn from FineWeb-Edu, FineWeb-Edu, FineMath 4+ and Common Pile's educational code. The
learning rates stay at their peak instead of falling over a 10-minute budget. Now and then it scores a moving average
of its dense weights on the fixed OLMES subset and on FineWeb-Edu's held-out shard.

--ngram-orders adds hashed n-gram tables to the input, the CPU-shaped part: each update reads and writes only the rows
the batch used, with one Adagrad accumulator per row. Resuming a checkpoint without tables adds them at zero, which
leaves the model's predictions unchanged.

--parts adds parts that predict beside the GPT, mixed by a gate (parts.py). The GPT keeps learning from its own loss
alone, and the gate learns from the mixture's, so parts can be added and removed while the model keeps learning; the
scores are then the mixture's.

    python learn.py --out runs/main
    python learn.py --out runs/table --ngram-orders 2 3 --hours 1   # train one more hour, score and stop
"""
import argparse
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
from parts import PARTS, Gate, Mixture, mix, part_outputs
from stream import best_fit_rows, held_out, mixture, packed_rows, source
from tokenizer import Tokenizer

RECIPE = dict(embedding_lr=0.3, unembedding_lr=0.008, matrix_lr=0.08, scalar_lr=0.5, weight_decay=0.2,
              adam_betas=(0.8, 0.95))
MUON_MOMENTUM = 0.85
BATCH, LENGTH, ACCUMULATION = 16, 256, 2   # 8,192 tokens per update
EVAL_LENGTH = 2048                         # the longest input read when scoring
SOURCES = ("fineweb-edu", "finemath-4plus", "common-pile")


class RowAdagrad:
    """Adagrad with one accumulator per row, for a table with sparse gradients. A step reads and writes only the rows
    that the batch used, so it costs the same whatever the table's size, and the state is one number per row."""

    def __init__(self, weight, lr, eps=1e-8):
        self.weight, self.lr, self.eps = weight, lr, eps
        self.sums = torch.zeros(weight.shape[0])

    @torch.no_grad()
    def step(self):
        grad = self.weight.grad.coalesce()
        rows, values = grad.indices()[0], grad.values()
        self.sums.index_add_(0, rows, values.square().mean(1))
        self.weight.index_add_(0, rows, values * (-self.lr / (self.sums[rows].sqrt() + self.eps))[:, None])
        self.weight.grad = None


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


def evaluate(model, dense, average, parts, gate, tokenizer, args, state):
    """Score the model (with its parts, if any) with the moving average in place of the GPT's dense weights; the tables
    and the gate are read as they are. With --eval-core, the GPT alone is scored too."""
    live = [p.detach().clone() for p in dense]
    with torch.no_grad():
        for parameter, value in zip(dense, average):
            parameter.copy_(value)
    model.eval()
    start = time.time()
    record = dict(event="eval", step=state["step"], hours=round(state["seconds"] / 3600, 3),
                  tokens=state["step"] * BATCH * LENGTH * ACCUMULATION, parts=[part.name for part in parts])
    readers = [("", Mixture(model, parts, gate) if parts else model)]
    if parts and args.eval_core:
        readers.append(("core_", model))
    try:
        os.makedirs(os.path.join(args.out, "olmes"), exist_ok=True)
        for prefix, reader in readers:
            scores = evaluate_olmes(reader, tokenizer.encode, tokenizer.bos, EVAL_LENGTH,
                                    os.path.join(args.data, "olmes-subset"),
                                    scores=os.path.join(args.out, "olmes", f"{state['step']}{'-' + prefix[:-1] if prefix else ''}.jsonl"),
                                    batch_tokens=4096 if reader is not model else 8192)
            record.update({prefix + name: value for name, value in scores.items()})
            record[prefix + "val_bpb"] = held_out_bpb(reader, tokenizer, args.data)
    finally:
        with torch.no_grad():
            for parameter, value in zip(dense, live):
                parameter.copy_(value)
        model.train()
    record.update(seconds=round(time.time() - start, 1),
                  peak_rss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024))
    return record


def save(path, model, optimizer, tables, gate, average, state):
    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), average=average, state=state,
                    table_sums=[table.sums for table in tables], gate=gate.state_dict()), path + ".part")
    os.replace(path + ".part", path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="runs/main")
    parser.add_argument("--data", default="data")
    parser.add_argument("--first-eval-minutes", type=float, default=10)
    parser.add_argument("--eval-hours", type=float, default=1)
    parser.add_argument("--hours", type=float, default=None, help="train this many more hours, score and stop")
    parser.add_argument("--checkpoint-minutes", type=float, default=30)
    parser.add_argument("--average", type=float, default=0.998, help="decay per update of the weights' moving average")
    parser.add_argument("--ngram-orders", type=int, nargs="*", default=[])
    parser.add_argument("--ngram-rows", type=int, default=1 << 19)
    parser.add_argument("--ngram-lr", type=float, default=0.01)
    parser.add_argument("--parts", nargs="*", default=[], choices=sorted(PARTS))
    parser.add_argument("--gate-lr", type=float, default=1e-3)
    parser.add_argument("--eval-core", action="store_true", help="also score the GPT without its parts")
    parser.add_argument("--log-steps", type=int, default=200)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(42)

    tokenizer = Tokenizer.load(os.path.join(args.data, "tokenizer"))
    model = GPT(GPTConfig(sequence_len=EVAL_LENGTH, vocab_size=tokenizer.vocab, train_length=LENGTH,
                          ngram_orders=tuple(args.ngram_orders), ngram_rows=args.ngram_rows if args.ngram_orders else 0))
    model.init_weights()
    optimizer = model.setup_optimizer(**RECIPE)
    for group in optimizer.param_groups:
        if group["kind"] == "muon":
            group["momentum"] = MUON_MOMENTUM
    tables = [RowAdagrad(table.weight, args.ngram_lr) for table in model.ngrams]
    parts = [PARTS[name](tokenizer.vocab, tokenizer.bos) for name in args.parts]
    gate = Gate(model.config.n_embd, parts)
    gate_optimizer = torch.optim.AdamW(gate.parameters(), lr=args.gate_lr, weight_decay=0.0) if parts else None
    dense = model.dense_parameters()
    average = [parameter.detach().clone() for parameter in dense]
    state = dict(step=0, seconds=0.0, consumed={name: 0 for name in SOURCES}, next_eval=args.first_eval_minutes * 60)
    checkpoint = os.path.join(args.out, "checkpoint.pt")
    if os.path.exists(checkpoint):
        saved = torch.load(checkpoint, weights_only=False, mmap=True)  # mapped, so a large table is not held twice
        missing, unexpected = model.load_state_dict(saved["model"], strict=False)
        if unexpected or any(not name.startswith("ngrams.") for name in missing):
            raise RuntimeError(f"the checkpoint does not fit the model: {missing} {unexpected}")
        optimizer.load_state_dict(saved["optimizer"])
        for table, sums in zip(tables, saved.get("table_sums", [])):
            table.sums = sums.clone()
        gate.load_state_dict(saved.get("gate", {}), strict=False)  # parts new to the checkpoint start near zero
        average, state = [value.clone() for value in saved["average"]], saved["state"]
        del saved
        print(f"resumed at step {state['step']} after {state['seconds'] / 3600:.2f} h"
              + (f", with new tables {missing}" if missing else ""), flush=True)
    stop_at = math.inf
    if args.hours:  # one score, at the end
        stop_at = state["next_eval"] = state["seconds"] + args.hours * 3600

    streams = {name: source(args.data, name, state["consumed"][name]) for name in SOURCES}
    fineweb = best_fit_rows(streams["fineweb-edu"], tokenizer, BATCH, LENGTH)
    batches = mixture(fineweb, fineweb, packed_rows(streams["finemath-4plus"], tokenizer, BATCH, LENGTH),
                      packed_rows(streams["common-pile"], tokenizer, BATCH, LENGTH))
    log = open(os.path.join(args.out, "log.jsonl"), "a")
    print(f"{sum(p.numel() for p in dense):,} dense parameters, "
          f"{sum(table.weight.numel() for table in model.ngrams):,} in n-gram tables; "
          f"{model.estimate_flops(LENGTH):.3e} FLOPs per token", flush=True)

    def write(record):
        log.write(json.dumps(record) + "\n")
        log.flush()

    def checkpoint_now():
        state["consumed"] = {name: stream.consumed for name, stream in streams.items()}
        save(checkpoint, model, optimizer, tables, gate, average, state)
        return time.time()

    stop = []  # SIGTERM ends the run after the current update, with a checkpoint
    signal.signal(signal.SIGTERM, lambda *_: stop.append(True))
    last_save, losses, mixed_losses, tokens_since, seconds_since = time.time(), [], [], 0, 0.0
    weight_sums, weight_count = torch.zeros(1 + len(parts)), 0
    gc.collect()
    gc.freeze()
    gc.disable()
    while True:
        finished = state["seconds"] >= stop_at
        if state["seconds"] >= state["next_eval"] or finished:
            checkpoint_now()  # an interrupted evaluation resumes at this step, from the task scores already written
            record = evaluate(model, dense, average, parts, gate, tokenizer, args, state)
            write(record)
            print(json.dumps(record), flush=True)
            hour = args.eval_hours * 3600
            state["next_eval"] = (math.floor(state["seconds"] / hour) + 1) * hour
            last_save = checkpoint_now()
            gc.collect()
            if finished:
                write(dict(event="stop", step=state["step"], hours=round(state["seconds"] / 3600, 4)))
                return
        start = time.time()
        total = mixed_total = 0.0
        for _ in range(ACCUMULATION):
            x, y = next(batches)
            if not parts:
                loss = model(x, y) / ACCUMULATION
                loss.backward()
                total += loss.item()
                continue
            losses, hidden = model(x, y, reduction="none", hidden=True)
            loss = losses.mean() / ACCUMULATION  # the GPT learns from its own loss alone
            loss.backward()
            total += loss.item()
            with torch.no_grad():
                outputs = part_outputs(parts, x, y)
            weights = gate(hidden.detach(), [feature for _, feature in outputs])
            mixed = -mix(weights, [-losses.detach().view(y.shape)] + [lp for lp, _ in outputs]).mean() / ACCUMULATION
            mixed.backward()  # only the gate learns from the mixture
            mixed_total += mixed.item()
            weight_sums += weights.detach().exp().mean((0, 1))
            weight_count += 1
        optimizer.step()
        for table in tables:
            table.step()
        if parts:
            gate_optimizer.step()
            gate.zero_grad(set_to_none=True)
            mixed_losses.append(mixed_total)
        model.zero_grad(set_to_none=True)
        with torch.no_grad():
            torch._foreach_lerp_(average, [p.detach() for p in dense], 1 - args.average)
        if not math.isfinite(total):
            raise RuntimeError(f"the loss became {total} at step {state['step']}")
        elapsed = time.time() - start
        state["step"] += 1
        state["seconds"] += elapsed
        losses.append(total)
        tokens_since += BATCH * LENGTH * ACCUMULATION
        seconds_since += elapsed
        if state["step"] % args.log_steps == 0:
            record = dict(event="train", step=state["step"], hours=round(state["seconds"] / 3600, 4),
                          tokens=state["step"] * BATCH * LENGTH * ACCUMULATION,
                          loss=round(sum(losses) / len(losses), 4), tokens_per_second=round(tokens_since / seconds_since))
            if tables:
                record["table_rows_used"] = [int((table.sums > 0).sum()) for table in tables]
            if parts:
                record["mixed_loss"] = round(sum(mixed_losses) / len(mixed_losses), 4)
                record["weights"] = dict(zip(["gpt"] + gate.names,
                                             [round(w, 4) for w in (weight_sums / weight_count).tolist()]))
            write(record)
            losses, mixed_losses, tokens_since, seconds_since = [], [], 0, 0.0
            weight_sums, weight_count = torch.zeros(1 + len(parts)), 0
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
