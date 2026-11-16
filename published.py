"""A published model of Hugging Face, measured as the line's points are: bits per byte over the whole stories of a text
file (score.text_bits_per_byte, as score.py --text measures a point) and stories written from prompts (write.write, as
write.py writes), to set the line's models beside models trained elsewhere, such as TinyStories' models, trained on
GPUs. It needs the dependency group `reference` (uv sync --group reference) and prints a JSON line for each model:

    python published.py roneneldan/TinyStories-33M --tokenizer EleutherAI/gpt-neo-125M \\
        --text data/tinystories/TinyStoriesV2-GPT4-valid.txt --prompts "Once upon a time"
"""
import argparse
import json
import time

import torch
import torch.nn.functional as F

from score import EVAL_LENGTH, text_bits_per_byte
from write import write


class Published:
    """A causal language model of transformers, called as the line's models are: with targets, the loss of each
    position in nats (reduction="none", flat) or their mean; without, the log-probabilities of each next token."""

    def __init__(self, model):
        self.model = model.float().eval()

    @torch.no_grad()
    def __call__(self, idx, targets=None, reduction="mean"):
        logits = self.model(idx).logits.float()
        if targets is None:
            return torch.log_softmax(logits, -1)
        return F.cross_entropy(logits.flatten(0, 1), targets.flatten(), reduction=reduction)


class PublishedTokenizer:
    """A tokenizer of transformers, used as the line's is: its end-of-text token is the BOS that opens and closes a
    document."""

    def __init__(self, tokenizer):
        self.tokenizer, self.bos = tokenizer, tokenizer.eos_token_id

    def encode(self, texts, bos=False):
        rows = [self.tokenizer.encode(text, add_special_tokens=False) for text in texts]
        return [[self.bos, *row] for row in rows] if bos else rows

    def decode(self, ids):
        return self.tokenizer.decode(ids)


def stories(predictor, tokenizer, prompts, tokens=200, temperature=0.8, seed=0):
    """Each prompt continued until a BOS or `tokens` tokens, as write.py continues it."""
    written = []
    for prompt in prompts:
        ids = []
        for token in write(predictor, tokenizer.encode([prompt], bos=True)[0], tokens, EVAL_LENGTH, temperature,
                           generator=torch.Generator().manual_seed(seed)):
            if token == tokenizer.bos:
                break
            ids.append(token)
        written.append(prompt + tokenizer.decode(ids))
    return written


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", nargs="+", help="the models' repositories on Hugging Face")
    parser.add_argument("--tokenizer", default=None, help="the tokenizer's repository (default: each model's own)")
    parser.add_argument("--text", required=True, help="a text file that separates its documents with <|endoftext|>")
    parser.add_argument("--documents", type=int, default=2000, help="how many of its first documents to measure")
    parser.add_argument("--prompts", nargs="*", default=[])
    parser.add_argument("--tokens", type=int, default=200, help="the most tokens to write from each prompt")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    for name in args.models:
        start = time.time()
        model = AutoModelForCausalLM.from_pretrained(name)
        predictor = Published(model)
        tokenizer = PublishedTokenizer(AutoTokenizer.from_pretrained(args.tokenizer or name))
        bits = text_bits_per_byte(predictor, tokenizer, args.text, args.documents)
        measured = time.time()
        written = stories(predictor, tokenizer, args.prompts, args.tokens, args.temperature, args.seed)
        print(json.dumps(dict(model=name, revision=getattr(model.config, "_commit_hash", None),
                              parameters=sum(parameter.numel() for parameter in model.parameters()),
                              text=args.text, documents=args.documents, bits_per_byte=bits,
                              seconds_to_measure=round(measured - start, 1),
                              seconds_to_write=round(time.time() - measured, 1), written=written)), flush=True)


if __name__ == "__main__":
    main()
