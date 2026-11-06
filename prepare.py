"""Download TinyStories (the GPT-4 stories), train a byte-level BPE tokenizer and write the training tokens.

Writes into --data: the two text files, tokenizer.json, and train.bin (int16 token ids; every story is preceded by
the end-of-text token, and the file also ends with one).
"""
import argparse
import itertools
import os
import urllib.request

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SOURCE = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/"
FILES = {"train": "TinyStoriesV2-GPT4-train.txt", "valid": "TinyStoriesV2-GPT4-valid.txt"}
EOT = "<|endoftext|>"


def download(data, name):
    path = os.path.join(data, name)
    if not os.path.exists(path):
        urllib.request.urlretrieve(SOURCE + name, path + ".part")
        os.replace(path + ".part", path)
    return path


def stories(path, block=1 << 24):
    """Yield the stories of a TinyStories text file (stripped of surrounding whitespace), reading it in blocks."""
    rest = ""
    with open(path, encoding="utf-8") as file:
        while chunk := file.read(block):
            parts = (rest + chunk).split(EOT)
            rest = parts.pop()
            for part in parts:
                if part.strip():
                    yield part.strip()
    if rest.strip():
        yield rest.strip()


def train_tokenizer(path, vocab, sample):
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab, special_tokens=[EOT],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tokenizer.train_from_iterator(itertools.islice(stories(path), sample), trainer)
    return tokenizer


def encode(tokenizer, path, out, batch=20000):
    eot = tokenizer.token_to_id(EOT)
    with open(out, "wb") as file:
        np.array([eot], dtype=np.int16).tofile(file)
        texts = stories(path)
        while chunk := list(itertools.islice(texts, batch)):
            ids = itertools.chain.from_iterable(e.ids + [eot] for e in tokenizer.encode_batch(chunk))
            np.fromiter(ids, dtype=np.int16).tofile(file)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data")
    parser.add_argument("--vocab", type=int, default=4096)
    parser.add_argument("--tokenizer-stories", type=int, default=300_000)
    args = parser.parse_args()
    os.makedirs(args.data, exist_ok=True)
    paths = {split: download(args.data, name) for split, name in FILES.items()}
    tokenizer_path = os.path.join(args.data, "tokenizer.json")
    if os.path.exists(tokenizer_path):
        tokenizer = Tokenizer.from_file(tokenizer_path)
    else:
        tokenizer = train_tokenizer(paths["train"], args.vocab, args.tokenizer_stories)
        tokenizer.save(tokenizer_path)
    out = os.path.join(args.data, "train.bin")
    if not os.path.exists(out):
        encode(tokenizer, paths["train"], out + ".part")
        os.replace(out + ".part", out)
    texts = list(itertools.islice(stories(paths["valid"]), 2000))
    ids = sum(len(e.ids) for e in tokenizer.encode_batch(texts))
    size = sum(len(text.encode("utf-8")) for text in texts)
    print(f"train tokens {os.path.getsize(out) // 2:,}; validation bytes per token {size / ids:.2f}")


if __name__ == "__main__":
    main()
