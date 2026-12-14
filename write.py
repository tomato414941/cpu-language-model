"""Write text with a measured point's model: continue a prompt one token at a time, each drawn from what score.py
scores with the same options (score.predictor_of): the model and its parts, and with --online, --continuous-caches,
--corpus-indexes, post-hoc --in-context-cache / --in-context-cache-gates, or --alpha-table, those mixed in beside it.
Adaptive post-hoc mixtures (parts.OnlineMixture, post-hoc InContextCachePredictor, and AlphaMemoryPredictor) learn from
and remember the prompt alone, not the tokens they write, avoiding repetition loops; built-in GPT(in_context_cache=True)
is part of the trained model itself and reads the full generated context just like attention and convolutions. Nothing
is predicted beforehand: each corpus index is read here, held in this process's memory or asked of the server that keeps
it, so the time and the memory that it reports at the end are those of all that it mixes. It stops at the end of a
document (a BOS token) or after --tokens tokens. A model that can (GPT.steps), alone or mixed with corpus indexes beside
it and no continuous caches, reads each token once and keeps what each position computed for the next (its attention's
keys and values, its convolutions' running sums: a KV cache), which gives the same log-probabilities as reading the whole
row again for each token; --recompute reads the row again, as before.

    python write.py runs/main/points/00016.000h "The history of the city"
    python write.py POINT "PROMPT" --online 0.3 --continuous-caches 5 10 20   # with the caches, as the line scores
    python write.py POINT "PROMPT" --data data-v2x16k --online 0.3 --continuous-caches 5 10 20 \
        --corpus-indexes runs/web --corpus-index-prior 0.1 --temperature 0.8
"""
import argparse
import json
import math
import resource
import sys
import time

import torch

from alpha_table import (
    ALPHA_CHANNELS,
    AlphaMemoryPredictor,
    DEFAULT_ALPHA_PRIOR,
    DEFAULT_ALPHA_RATE,
    DEFAULT_ALPHA_WEIGHTS,
    IncrementalAlphaState,
)
from gpt import GPT
from in_context_cache import (
    DEFAULT_INIT_BIAS,
    DEFAULT_MAX_ORDER,
    DEFAULT_ONLINE_RATE,
    DEFAULT_POSTHOC_MAX_WEIGHT,
    InContextCachePredictor,
    IncrementalInContextState,
)
from learn import EVAL_LENGTH
from parts import Mixture, OnlineMixture, mix
from score import predictor_of


def _uses_following(predictor):
    return isinstance(predictor, (OnlineMixture, InContextCachePredictor, AlphaMemoryPredictor))


class Reader:
    """A predictor that reads a row one token at a time (GPT.step), keeping what each position computed for the next,
    and gives what the predictor gives at the last position of the row read whole: a GPT that steps, a Mixture of one
    without parts, or an OnlineMixture of that with corpus indexes beside it and no continuous caches, optionally
    wrapped in an InContextCachePredictor and/or AlphaMemoryPredictor (Reader.of gives None for any other). A corpus
    index is asked about the last position alone, with the tokens it reads before it."""

    def __init__(self, model, online=None, in_context=None, alpha=None):
        self.model, self.online, self.cache, self.read, self.bias = model, online, {}, [], None
        self.in_context = in_context
        self.ic_state = (IncrementalInContextState(in_context.gate_table, in_context.bos)
                         if in_context is not None else None)
        self.alpha = alpha
        self.alpha_state = (IncrementalAlphaState(alpha.alpha_vocab, alpha.table, alpha.gate)
                            if alpha is not None else None)

    @classmethod
    def of(cls, predictor):
        alpha = predictor if isinstance(predictor, AlphaMemoryPredictor) else None
        after_alpha = alpha.base if alpha is not None else predictor
        in_context = after_alpha if isinstance(after_alpha, InContextCachePredictor) else None
        inner = in_context.base if in_context is not None else after_alpha
        online = inner if isinstance(inner, OnlineMixture) else None
        mixture = online.mixture if online is not None else inner
        model = mixture.model if isinstance(mixture, Mixture) and not mixture.parts else mixture
        if not isinstance(model, GPT) or not model.steps() or (online is not None and online.sharpness):
            return None
        return cls(model, online, in_context, alpha)

    def next(self, token, following=-1, need_logits=True):
        """The log-probabilities (vocab,) of the token after `token`, which is read at the row's next position;
        `following`, the token known to come next (-1 if none), teaches the online mixing as OnlineMixture and
        AlphaMemoryPredictor learn from the tokens that they are told follow. When `need_logits=False` and no online
        mixture needs per-step probabilities, updates all caches without evaluating the full-vocabulary head and
        returns None."""
        self.read.append(token)
        ic_online = self.in_context is not None and self.in_context.gate_table.rate > 0.0 and following >= 0
        alpha_online = self.alpha is not None and self.alpha.gate.rate > 0.0 and following >= 0
        needs_step_logits = (self.online is not None) or ic_online or alpha_online
        if not needs_step_logits and not need_logits:
            self.model.step(token, self.cache, logits=False)
            if self.ic_state is not None:
                self.ic_state.advance(token, following)
            if self.alpha_state is not None:
                self.alpha_state.advance(token)
            return None
        if not need_logits and self.online is None and (ic_online or alpha_online):
            target_lp, _ = self.model.step(token, self.cache, logits=False, target=following)
            if self.ic_state is not None:
                target_lp = self.ic_state.step_target(token, following, target_lp)
            if self.alpha_state is not None:
                if alpha_online:
                    self.alpha_state.step_target(token, following, target_lp)
                else:
                    self.alpha_state.advance(token)
            return None
        own, hidden = self.model.step(token, self.cache)
        if self.online is None:
            log_probs = own
        else:
            online = self.online
            parts_lp = [own] + [index.log_probs(torch.tensor([self.read[-(getattr(index, "orders", 64) + 1):]]))[0][0, -1]
                                for index in online.corpus_indexes]
            if not all(torch.isfinite(lp).all() for lp in parts_lp):
                raise RuntimeError("a part failed: the row is to be read whole")
            log_weights = online.mixture.gate(hidden.view(1, 1, -1), [], online.mixture.names)[0, 0]
            priors = [online.corpus_index_prior] * len(online.corpus_indexes)
            if priors:  # the corpus indexes beside the gate, each at its prior weight
                beside = torch.tensor([math.log(prior) if prior > 0 else -math.inf for prior in priors])
                log_weights = torch.cat([log_weights + math.log(1 - sum(priors)), beside])
            log_weights = log_weights - torch.logsumexp(log_weights, -1)
            if self.bias is None:
                self.bias = torch.zeros(len(parts_lp), dtype=torch.float64)
            weights = torch.log_softmax(log_weights.double() + self.bias, -1)
            if following >= 0:  # as online_log_weights moves the bias after a position whose next token is known
                share = torch.softmax(weights + torch.stack([lp[following] for lp in parts_lp]).double(), -1)
                self.bias = self.bias + online.rate * (share - weights.exp())
            log_probs = mix(weights.float().view(1, 1, -1), [lp.view(1, 1, -1) for lp in parts_lp])[0, 0]
        if self.ic_state is not None:
            log_probs = self.ic_state.step_mix(token, following, log_probs, need_logits=(need_logits or alpha_online))
        if self.alpha_state is not None:
            log_probs = self.alpha_state.step_mix(token, following, log_probs, need_logits=need_logits)
        return log_probs


@torch.no_grad()
def write_steps(predictor, prompt, tokens, context=EVAL_LENGTH, temperature=1.0, top_k=0, generator=None, cached=True):
    """Yield `(token, log_probs)` for each drawn token after `prompt`, where `log_probs` is the predictor's `(vocab,)`
    float32 next-token log-probability vector before `temperature` or `top_k` sampling."""
    read, given = list(prompt), len(prompt)
    reader = Reader.of(predictor) if cached and given <= context else None
    unread = list(read)  # the tokens that the reader has yet to read
    for _ in range(tokens):
        if reader is not None and len(read) > context:
            reader = None
        if reader is not None:
            try:
                last_i = len(unread) - 1
                for i, token in enumerate(unread):
                    at = len(reader.read)
                    log_probs = reader.next(
                        token,
                        read[at + 1] if at + 1 < given else -1,
                        need_logits=(i == last_i),
                    )
            except RuntimeError:  # a part failed: read whole, as the mixing then leaves it out
                reader = None
            unread = []
        if reader is None:
            x = torch.tensor([read[-context:]])
            if _uses_following(predictor):
                start, following = len(read) - x.shape[1], torch.full_like(x, -1)
                known = max(0, min(x.shape[1] - 1, given - 1 - start))  # the positions followed by a prompt's token
                following[0, :known] = x[0, 1:known + 1]
                log_probs = predictor(x, following=following)[0, -1].float()
            else:
                log_probs = predictor(x)[0, -1].float()
        if torch.isnan(log_probs).any() or torch.isposinf(log_probs).any() or not torch.isfinite(log_probs).any():
            raise ValueError("predictor returned non-finite log-probabilities")
        if temperature <= 0:
            token = int(log_probs.argmax())
        else:
            logits = log_probs / temperature
            if top_k:
                k = min(top_k, logits.shape[-1])
                top_vals, top_idx = logits.topk(k)
                masked = torch.full_like(logits, float("-inf"))
                masked.scatter_(-1, top_idx, top_vals)
                logits = masked
            token = int(torch.multinomial(torch.softmax(logits, -1), 1, generator=generator))
        read.append(token)
        unread.append(token)
        yield token, log_probs


@torch.no_grad()
def write(predictor, prompt, tokens, context=EVAL_LENGTH, temperature=1.0, top_k=0, generator=None, cached=True):
    """The tokens that `predictor` draws one after another after `prompt` (token ids), each from its log-probabilities
    of the next token given at most `context` tokens before it: at `temperature` (0: always the likeliest one), and
    only among the `top_k` likeliest if that is given. Adaptive post-hoc mixtures (parts.OnlineMixture and post-hoc
    InContextCachePredictor) learn from and remember the prompt's tokens alone: taught by the tokens they drew
    themselves, their caches and mixer would count each of their choices as right, and repeat them. Built-in
    GPT(in_context_cache=True) reads the full generated context like attention and convolutions. With `cached`, a
    predictor that can (Reader.of) reads each token once while the row is no longer than `context`; the rest read the
    row again for each token."""
    for token, _ in write_steps(predictor, prompt, tokens, context, temperature, top_k, generator, cached):
        yield token


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("point")
    parser.add_argument("prompt")
    parser.add_argument("--data", default="data", help="the data directory whose tokenizer the point learned with")
    parser.add_argument("--tokens", type=int, default=200, help="the most tokens to write")
    parser.add_argument("--temperature", type=float, default=1.0, help="0 writes the likeliest token each time")
    parser.add_argument("--top-k", type=int, default=0, help="draw only among so many likeliest tokens")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--context", type=int, default=EVAL_LENGTH, help="the most tokens read before each token")
    parser.add_argument("--model-alone", action="store_true", help="write with the model without its parts")
    parser.add_argument("--online", type=float, default=0.0,
                        help="mix with weights that go on learning at this rate while they read (parts.OnlineMixture)")
    parser.add_argument("--continuous-caches", type=float, nargs="*", default=[],
                        help="mix in a continuous cache of each of these sharpnesses (parts.continuous_cache)")
    parser.add_argument("--continuous-cache-prior", type=float, default=0.1,
                        help="a continuous cache's weight at the start")
    parser.add_argument("--corpus-indexes", nargs="+", default=[], metavar="DIRECTORY",
                        help="corpus indexes (corpus_index.py), or those that a server keeps, as NAME@HOST:PORT")
    parser.add_argument("--corpus-index-prior", type=float, default=0.05, help="a corpus index's weight at the start")
    parser.add_argument("--corpus-index-lowest", type=int, default=1,
                        help="the lowest order at which a corpus index predicts")
    parser.add_argument("--corpus-index-discount", type=float, default=0.75, help="the corpus indexes' discount")
    parser.add_argument("--count-table", default=None, metavar="DIRECTORY",
                        help="override the COUNT table directory recorded in the point")
    parser.add_argument("--in-context-cache", action="store_true",
                        help="mix predictions with causal in-context higher-order suffix continuations")
    parser.add_argument("--in-context-cache-order", type=int, default=None,
                        help=f"longest in-context suffix length tracked per document (default: {DEFAULT_MAX_ORDER}, "
                             "or the gates file's value)")
    parser.add_argument("--in-context-cache-max-weight", type=float, default=None,
                        help=f"upper bound on the in-context cache mixture weight (default: {DEFAULT_POSTHOC_MAX_WEIGHT:g}, "
                             "or the gates file's value)")
    parser.add_argument("--in-context-cache-rate", type=float, default=None,
                        help=f"online log-odds learning rate for in-context cache; 0 for static "
                             f"(default: {DEFAULT_ONLINE_RATE:g}, or the gates file's value)")
    parser.add_argument("--in-context-cache-bias", type=float, default=None,
                        help=f"initial log-odds bias for in-context cache at each document start "
                             f"(default: {DEFAULT_INIT_BIAS:g}, or the gates file's value)")
    parser.add_argument("--in-context-cache-gates", default=None, metavar="FILE",
                        help="JSON file of fitted in-context cache gate weights (enables --in-context-cache)")
    parser.add_argument("--alpha-table", default=None, metavar="DIRECTORY",
                        help="directory of a compact 5-order alpha-normalized memory table (alpha_table.py)")
    parser.add_argument("--alpha-prior", type=float, default=None,
                        help=f"initial alpha memory gate weight at each document start (default: {DEFAULT_ALPHA_PRIOR:g})")
    parser.add_argument("--alpha-rate", type=float, default=None,
                        help=f"online log-odds learning rate for alpha memory gate; 0 for static (default: {DEFAULT_ALPHA_RATE:g})")
    parser.add_argument("--alpha-weights", type=float, nargs="+", default=None, metavar="FLOAT",
                        help=f"{ALPHA_CHANNELS} per-channel alpha memory mixture weights (default: {list(DEFAULT_ALPHA_WEIGHTS)})")
    parser.add_argument("--recompute", action="store_true",
                        help="read the whole row again for each token instead of keeping each position's computation")
    args = parser.parse_args()
    if (
        args.in_context_cache_order is not None
        or args.in_context_cache_max_weight is not None
        or args.in_context_cache_rate is not None
        or args.in_context_cache_bias is not None
    ) and not (args.in_context_cache or args.in_context_cache_gates):
        parser.error(
            "--in-context-cache-order, --in-context-cache-max-weight, --in-context-cache-rate, "
            "and --in-context-cache-bias require --in-context-cache or --in-context-cache-gates"
        )
    if (args.alpha_prior is not None or args.alpha_rate is not None or args.alpha_weights is not None) and not args.alpha_table:
        parser.error("--alpha-prior, --alpha-rate, and --alpha-weights require --alpha-table")
    if args.alpha_weights is not None and len(args.alpha_weights) != ALPHA_CHANNELS:
        parser.error(f"--alpha-weights expects exactly {ALPHA_CHANNELS} floats, got {len(args.alpha_weights)}")
    start = time.time()
    _, predictor, _, tokenizer, _ = predictor_of(
        args.point, args.data, [] if args.model_alone else None, args.online, args.continuous_caches,
        args.continuous_cache_prior, args.corpus_indexes, args.corpus_index_prior, args.corpus_index_lowest,
        args.corpus_index_discount, count_table=args.count_table,
        in_context_cache=args.in_context_cache, in_context_cache_order=args.in_context_cache_order,
        in_context_cache_max_weight=args.in_context_cache_max_weight,
        in_context_cache_gates=args.in_context_cache_gates,
        in_context_cache_rate=args.in_context_cache_rate,
        in_context_cache_bias=args.in_context_cache_bias,
        alpha_table=args.alpha_table, alpha_prior=args.alpha_prior,
        alpha_rate=args.alpha_rate, alpha_weights=args.alpha_weights)
    loaded = time.time()
    written = []
    for token in write(predictor, tokenizer.encode([args.prompt], bos=True)[0], args.tokens, args.context,
                       args.temperature, args.top_k, torch.Generator().manual_seed(args.seed), not args.recompute):
        if token == tokenizer.bos:
            break
        written.append(token)
    end = time.time()
    print(args.prompt + tokenizer.decode(written), flush=True)
    print(json.dumps(dict(tokens=len(written), seconds_to_load=round(loaded - start, 1),
                          seconds_to_write=round(end - loaded, 1),
                          tokens_per_second=round(len(written) / max(end - loaded, 1e-9), 2),
                          peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024)),
          file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
