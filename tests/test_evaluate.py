import math

import torch

from model import Transformer
from train import evaluate


def test_a_uniform_model_scores_log2_vocabulary_bits_for_every_target():
    torch.manual_seed(0)
    vocab = 32
    model = Transformer(vocab, 16, 1, 2, length=8)
    torch.nn.init.zeros_(model.embed.weight)  # the tied output weights make every logit 0
    sequences = [torch.cat([torch.tensor([0]), torch.randint(1, vocab, (n,)), torch.tensor([0])]) for n in (3, 9, 20)]
    sizes = [5, 7, 11]
    targets = sum(len(sequence) - 1 for sequence in sequences)
    assert abs(evaluate(model, sequences, sizes, 8) - math.log2(vocab) * targets / sum(sizes)) < 1e-4
