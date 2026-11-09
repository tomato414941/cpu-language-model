import math

import numpy as np
import torch

from gpt import GPT, GPTConfig
from mixing import document_memory, evidence_mixer, gate_mixer, online_mixer, record, score_recording
from olmes import evaluate
from parts import PARTS, Gate, Mixture
from test_olmes import make_selection

SUITES = {"test:bpb": "bpb"}


def encode(texts):
    return [[byte % 63 + 1 for byte in text.encode("utf-8")] for text in texts]


def small_mixture():
    torch.manual_seed(0)
    model = GPT(GPTConfig(sequence_len=64, vocab_size=64, n_layer=2, n_embd=32, short_window=8, train_length=16,
                          head_group=16))
    model.init_weights()
    parts = [PARTS[name](64, 0) for name in ("cache", "match")]
    gate = Gate(32, parts)
    with torch.no_grad():  # a model and a gate as after training, so that every reader matters
        for block in model.transformer.h:
            block.attn.c_proj.weight.normal_(0, 0.1)
            block.mlp.c_proj.weight.normal_(0, 0.1)
        for logit in gate.logits.values():
            logit.weight.normal_(0, 0.5)
            logit.bias.fill_(-1.0)
    return Mixture(model.eval(), parts, gate)


def test_the_gates_mixing_of_a_recording_scores_the_questions_as_the_mixture_does(tmp_path):
    selection = make_selection(tmp_path)
    mixture = small_mixture()
    for context in (16, 6):  # whole rows, and rows read in several windows
        expected = evaluate(mixture, encode, 0, context, selection, suites=SUITES, batch_tokens=40)
        recording = record(mixture, encode, 0, selection, context=context, batch_tokens=40, suites=SUITES,
                           sharpness=(5.0,))  # a reader that the gate does not weigh, at no prior weight
        got, = score_recording(recording, selection, gate_mixer, suites=SUITES)
        assert abs(got["bpb"] - expected["bpb"]) < 1e-5


def test_online_mixers_move_weight_to_the_reader_that_keeps_being_right():
    steps = 50
    log_probs = np.log(np.tile([0.01, 0.5], (1, steps, 1)))  # the gate's favourite reader keeps being wrong
    log_weights = np.log(np.tile([0.9, 0.1], (1, steps, 1)))
    valid = np.ones((1, steps), bool)
    gate = gate_mixer(log_probs, log_weights, valid)
    for mixer in (online_mixer(0.3), evidence_mixer(0.3, 1.0)):
        mixed = mixer(log_probs, log_weights, valid)
        assert np.isclose(mixed[0, 0], gate[0, 0])  # nothing read yet
        assert mixed[0, -1] > gate[0, -1] + 1.0


def test_a_document_memory_gives_a_target_the_weight_of_the_earlier_positions_like_this_one_that_it_followed():
    torch.manual_seed(0)
    hidden = torch.randn(1, 6, 8)
    hidden[0, 5] = hidden[0, 2]
    targets = torch.tensor([[1, 2, 7, 3, 4, 7]])
    log_p = document_memory(hidden, targets, sharpness=50.0, vocab=10, floor=0.01)
    assert math.isclose(log_p[0, 0].item(), math.log(0.01 / 10), rel_tol=1e-6)  # nothing read before it
    assert log_p[0, 5].exp().item() > 0.9  # its twin at position 2 was followed by the same token
    assert log_p[0, 3].exp().item() < 0.01  # no earlier position was followed by its target
