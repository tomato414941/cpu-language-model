"""Train a language model on TinyStories for a fixed CPU-time budget and report bits per byte on the validation
stories.

--kind dense     a plain Transformer.
--kind residual  a count-based n-gram model plus a Transformer that learns its residual: the network's logits are
                 added to the n-gram log-probabilities over the whole vocabulary, so where the counts already predict
                 well the network has little to learn. The counting time is part of the budget.
--kind table     a Transformer plus a large table looked up by the pair of the token before and the token at each
                 position, and added to every block's input. Only the rows that a batch used are updated, with one
                 Adagrad accumulator per row instead of Adam, so a step costs the same whatever the table's size.
"""
import argparse
import itertools
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from model import Transformer
from ngram import NGram
from prepare import EOT, FILES, stories


def load_stories(path, tokenizer, limit=None):
    """Validation stories as token tensors ([end-of-text] + story + [end-of-text]) and their sizes in bytes
    (UTF-8 bytes plus one for the closing token)."""
    eot = tokenizer.token_to_id(EOT)
    texts = list(itertools.islice(stories(path), limit))
    sequences = [torch.tensor([eot] + e.ids + [eot]) for e in tokenizer.encode_batch(texts)]
    return sequences, [len(text.encode("utf-8")) + 1 for text in texts]


def ngram_bits_per_byte(ngram, sequences, sizes):
    """Bits per byte of the n-gram model alone over whole stories."""
    tokens = torch.cat(sequences)
    starts = torch.tensor([0] + [len(s) for s in sequences]).cumsum(0)
    positions = torch.cat([torch.arange(a + 1, b) for a, b in zip(starts[:-1].tolist(), starts[1:].tolist())])
    no = torch.zeros(1 << 20, dtype=torch.bool)
    bits = -sum(ngram.query(tokens, chunk, no[:len(chunk)]).double().sum().item() for chunk in positions.split(1 << 20))
    return bits / math.log(2) / sum(sizes)


def prior(ngram, tokens, positions, leave_one_out):
    return ngram.distribution(tokens, positions, leave_one_out).clamp_min(1e-30).log()


@torch.no_grad()
def evaluate(model, sequences, sizes, length, ngram=None, batch=16):
    """Bits per byte over whole stories. Every target token, the closing end-of-text token included, is scored once
    with up to `length` tokens of context from its own story."""
    was_training = model.training
    model.eval()
    tokens = torch.cat(sequences)
    starts = torch.tensor([0] + [len(s) for s in sequences]).cumsum(0)
    windows = []
    for k, sequence in enumerate(sequences):
        begin, scored = 0, 1
        while True:
            end = min(begin + length, len(sequence) - 1)
            windows.append((k, begin, end, scored))
            if end == len(sequence) - 1:
                break
            scored, begin = end + 1, end - length // 2
    windows.sort(key=lambda window: window[2] - window[1])
    bits = 0.0
    for i in range(0, len(windows), batch):
        group = windows[i:i + batch]
        width = max(end - begin for _, begin, end, _ in group)
        inputs = torch.zeros(len(group), width, dtype=torch.long)
        targets = torch.zeros(len(group), width, dtype=torch.long)
        index = torch.ones(len(group), width, dtype=torch.long)  # padding points at a real target, then is masked
        mask = torch.zeros(len(group), width, dtype=torch.bool)
        previous = torch.full((len(group),), model.embed.num_embeddings)  # none before a story's first token
        for row, (k, begin, end, scored) in enumerate(group):
            span = torch.arange(begin + 1, end + 1)
            inputs[row, :end - begin] = sequences[k][begin:end]
            targets[row, :end - begin] = sequences[k][begin + 1:end + 1]
            index[row, :end - begin] = starts[k] + span
            mask[row, :end - begin] = span >= scored
            if begin > 0:
                previous[row] = sequences[k][begin - 1]
        extra = None
        if ngram is not None:
            flat = index.flatten()
            extra = prior(ngram, tokens, flat, torch.zeros(len(flat), dtype=torch.bool)).view(*index.shape, -1)
        logits = model(inputs, extra, previous)
        logp = -F.cross_entropy(logits.flatten(0, 1), targets.flatten(), reduction="none").view_as(targets)
        bits -= logp[mask].sum().item() / math.log(2)
    model.train(was_training)
    return bits / sum(sizes)


def sample(train, count, length, lookback, generator):
    """Random windows of the training stream: rows of lookback + length + 1 tokens and the stream position of each
    row's first input token."""
    offsets = torch.randint(lookback + 1, len(train) - length - 1, (count,), generator=generator)
    rows = [torch.from_numpy(train[o - lookback:o + length + 1].astype(np.int64)) for o in offsets.tolist()]
    return torch.stack(rows), offsets


def learning_rate(peak, fraction, warmup=0.01):
    if fraction < warmup:
        return peak * fraction / warmup
    return peak * (0.1 + 0.45 * (1 + math.cos(math.pi * (fraction - warmup) / (1 - warmup))))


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


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kind", choices=["dense", "residual", "table"], required=True)
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", required=True)
    parser.add_argument("--hours", type=float, default=24.0)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--heads", type=int, default=5)
    parser.add_argument("--length", type=int, default=512)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--order", type=int, default=4)
    parser.add_argument("--count-tokens", type=int, default=100_000_000)
    parser.add_argument("--table-rows", type=int, default=1 << 19)
    parser.add_argument("--table-lr", type=float, default=0.01)
    parser.add_argument("--eval-hours", type=float, default=1.0)
    parser.add_argument("--probe-stories", type=int, default=1000)
    parser.add_argument("--valid-stories", type=int, default=None)
    parser.add_argument("--checkpoint-minutes", type=float, default=60.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(os.cpu_count())
    os.makedirs(args.out, exist_ok=True)
    tokenizer = Tokenizer.from_file(os.path.join(args.data, "tokenizer.json"))
    vocab, eot = tokenizer.get_vocab_size(), tokenizer.token_to_id(EOT)
    train = np.memmap(os.path.join(args.data, "train.bin"), dtype=np.int16, mode="r")
    valid, sizes = load_stories(os.path.join(args.data, FILES["valid"]), tokenizer, args.valid_stories)
    probe = valid[:args.probe_stories], sizes[:args.probe_stories]

    def log(**fields):
        print(json.dumps(fields), flush=True)
        with open(os.path.join(args.out, "log.jsonl"), "a") as file:
            file.write(json.dumps(fields) + "\n")

    clock, ngram, lookback, count_end = 0.0, None, 0, 0
    if args.kind == "residual":
        began = time.perf_counter()
        ngram = NGram(args.order, vocab, eot)
        count_end = min(len(train), args.count_tokens)
        ngram.build(lambda a, b: torch.from_numpy(train[a:b].astype(np.int64)), count_end)
        clock = time.perf_counter() - began
        lookback = args.order - 1
        log(event="counted", seconds=round(clock, 1), sizes=ngram.sizes(), discount=ngram.discount,
            probe_ngram_bpb=ngram_bits_per_byte(ngram, *probe))

    if args.kind == "table":
        lookback = 1  # the token before each row, for the table's first pair

    model = Transformer(vocab, args.width, args.depth, args.heads, args.length, prior=ngram is not None,
                        table_rows=args.table_rows if args.kind == "table" else 0, eot=eot)
    table = model.table.weight if model.table is not None else None
    dense = [p for p in model.parameters() if p is not table]
    decay = [p for p in dense if p.dim() == 2]
    rest = [p for p in dense if p.dim() != 2]
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": rest, "weight_decay": 0.0}],
                                  lr=args.lr, betas=(0.9, 0.95))
    table_optimizer = RowAdagrad(table, args.table_lr) if table is not None else None
    generator = torch.Generator().manual_seed(args.seed)
    step, seen = 0, 0
    checkpoint_path = os.path.join(args.out, "checkpoint.pt")
    if os.path.exists(checkpoint_path):
        # Mapped from the file rather than read into memory, so a large table is not held twice while it is copied.
        state = torch.load(checkpoint_path, weights_only=False, mmap=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if table_optimizer is not None:
            table_optimizer.sums = state["table_sums"].clone()
        generator.set_state(state["generator"])
        clock, step, seen = state["clock"], state["step"], state["seen"]
        log(event="resumed", clock_hours=clock / 3600, step=step)
    log(event="start", args=vars(args), parameters=sum(p.numel() for p in model.parameters()),
        table_parameters=table.numel() if table is not None else 0, vocab=vocab)

    budget = args.hours * 3600
    next_eval = (math.floor(clock / (args.eval_hours * 3600)) + 1) * args.eval_hours * 3600
    last_checkpoint, recent, recent_ngram, recent_time = time.time(), [], [], 0.0
    while clock < budget:
        began = time.perf_counter()
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(args.lr, clock / budget)
        rows, offsets = sample(train, args.batch, args.length, lookback, generator)
        inputs, targets = rows[:, lookback:lookback + args.length], rows[:, lookback + 1:]
        extra = None
        if ngram is not None:
            span = torch.arange(args.length)
            positions = (torch.arange(args.batch)[:, None] * rows.shape[1] + lookback + 1 + span).flatten()
            counted = ((offsets[:, None] + 1 + span) < count_end).flatten()
            extra = prior(ngram, rows.flatten(), positions, counted).view(*targets.shape, -1)
            recent_ngram.append(-extra.gather(-1, targets[..., None]).mean().item() / math.log(2))
        previous = rows[:, lookback - 1] if table is not None else None
        logits = model(inputs, extra, previous)
        loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(dense, 1.0)
        optimizer.step()
        if table_optimizer is not None:
            table_optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        elapsed = time.perf_counter() - began
        clock, step, seen = clock + elapsed, step + 1, seen + targets.numel()
        recent.append(loss.item() / math.log(2))
        recent_time += elapsed
        if step % 100 == 0:
            fields = dict(event="train", step=step, clock_hours=round(clock / 3600, 3), tokens=seen,
                          bits_per_token=round(sum(recent) / len(recent), 4),
                          tokens_per_second=round(len(recent) * targets.numel() / recent_time))
            if recent_ngram:
                fields.update(ngram_bits_per_token=round(sum(recent_ngram) / len(recent_ngram), 4),
                              prior_weight=round(model.prior_weight.item(), 3))
            if table is not None:
                fields.update(table_weight=[round(w, 3) for w in model.table_weight.tolist()])
            log(**fields)
            recent, recent_ngram, recent_time = [], [], 0.0
        if clock >= next_eval or clock >= budget:
            fields = dict(event="probe", clock_hours=round(clock / 3600, 3), tokens=seen,
                          bpb=evaluate(model, *probe, args.length, ngram))
            if table_optimizer is not None:
                fields.update(table_rows_used=int((table_optimizer.sums > 0).sum()))
            log(**fields)
            next_eval += args.eval_hours * 3600
        if time.time() - last_checkpoint >= args.checkpoint_minutes * 60:
            torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), generator=generator.get_state(),
                            table_sums=table_optimizer.sums if table_optimizer is not None else None,
                            clock=clock, step=step, seen=seen), checkpoint_path + ".part")
            os.replace(checkpoint_path + ".part", checkpoint_path)
            last_checkpoint = time.time()

    bpb = evaluate(model, valid, sizes, args.length, ngram)
    result = dict(kind=args.kind, bits_per_byte=bpb, hours=clock / 3600, steps=step, tokens=seen,
                  parameters=sum(p.numel() for p in model.parameters()), args=vars(args))
    if ngram is not None:
        result["ngram_bits_per_byte"] = ngram_bits_per_byte(ngram, valid, sizes)
    if table_optimizer is not None:
        result["table_rows_used"] = int((table_optimizer.sums > 0).sum())
    log(event="result", **result)
    torch.save(model.state_dict(), os.path.join(args.out, "model.pt"))
    with open(os.path.join(args.out, "result.json"), "w") as file:
        json.dump(result, file, indent=2)


if __name__ == "__main__":
    main()
