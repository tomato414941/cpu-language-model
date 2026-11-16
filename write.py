"""Write text with a measured point's model: continue a prompt one token at a time, each drawn from what score.py
scores with the same options (score.predictor_of): the model and its parts, and with --online, --continuous-caches
or --corpus-indexes, those mixed in beside it under the mixing that goes on learning as it reads
(parts.OnlineMixture), which learns from and remembers the prompt alone, not the tokens it writes. Nothing is
predicted beforehand: each corpus index is read here, held in this process's memory or asked of the server that
keeps it, so the time and the memory that it reports at the end are those of all that it mixes. It stops at the end
of a document (a BOS token) or after --tokens tokens.

    python write.py runs/main/points/00016.000h "The history of the city"
    python write.py POINT "PROMPT" --online 0.3 --continuous-caches 5 10 20   # with the caches, as the line scores
    python write.py POINT "PROMPT" --data data-v2x16k --online 0.3 --continuous-caches 5 10 20 \
        --corpus-indexes runs/web --corpus-index-prior 0.1 --temperature 0.8
"""
import argparse
import json
import resource
import sys
import time

import torch

from learn import EVAL_LENGTH
from parts import OnlineMixture
from score import predictor_of


@torch.no_grad()
def write(predictor, prompt, tokens, context=EVAL_LENGTH, temperature=1.0, top_k=0, generator=None):
    """The tokens that `predictor` draws one after another after `prompt` (token ids), each from its log-probabilities
    of the next token given at most `context` tokens before it: at `temperature` (0: always the likeliest one), and
    only among the `top_k` likeliest if that is given. A mixing that goes on learning (parts.OnlineMixture) learns
    from and remembers the prompt's tokens alone: taught by the tokens it drew itself, its caches and its mixer would
    count each of its choices as right, and it would repeat them."""
    read, given = list(prompt), len(prompt)
    for _ in range(tokens):
        x = torch.tensor([read[-context:]])
        if isinstance(predictor, OnlineMixture):
            start, following = len(read) - x.shape[1], torch.full_like(x, -1)
            known = max(0, min(x.shape[1] - 1, given - 1 - start))  # the positions followed by a prompt's token
            following[0, :known] = x[0, 1:known + 1]
            log_probs = predictor(x, following=following)[0, -1].float()
        else:
            log_probs = predictor(x)[0, -1].float()
        if temperature <= 0:
            token = int(log_probs.argmax())
        else:
            logits = log_probs / temperature
            if top_k:
                logits = logits.masked_fill(logits < logits.topk(top_k).values[-1], float("-inf"))
            token = int(torch.multinomial(torch.softmax(logits, -1), 1, generator=generator))
        read.append(token)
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
    args = parser.parse_args()
    start = time.time()
    _, predictor, _, tokenizer, _ = predictor_of(
        args.point, args.data, [] if args.model_alone else None, args.online, args.continuous_caches,
        args.continuous_cache_prior, args.corpus_indexes, args.corpus_index_prior, args.corpus_index_lowest,
        args.corpus_index_discount)
    loaded = time.time()
    written = []
    for token in write(predictor, tokenizer.encode([args.prompt], bos=True)[0], args.tokens, args.context,
                       args.temperature, args.top_k, torch.Generator().manual_seed(args.seed)):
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
