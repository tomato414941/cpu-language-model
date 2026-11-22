# The loop's findings at 16 hours

`cpu-language-model-autoresearch` (the loop) keeps a change when it gains in a one-hour run. Do its changes still gain when a model learns for 16 hours, in its own model and in the line's?

## In the loop's own model

Run on 2026-11-20 and 21. The loop's `train.py` at b89f71a and at 55279f6, which keeps four changes adopted after it, learned for 16 hours side by side on a 4-vCPU OVHcloud VPS, two processors each, each measured by the loop's own evaluation (the mean rate of its eleven categories).

| training | 55279f6 against b89f71a |
|---|---|
| 1 hour (four processors, the loop's results) | +2.40% |
| 16 hours (two processors each) | +3.24% |

At 16 hours 55279f6 is better in every category, most in stem_qa (+7.1%), code (+5.8%) and math (+4.4%), though it read 2.3% fewer tokens (347M against 355M).

## In the line's model

Run on 2026-11-21 and 22. The loop's findings after dfc078c, the commit that hybrid-pairs follows, in the four groups that `learn.py --findings` takes: optimizer (Muon's beta2 0.95, PCGrad between the sources' gradients, Lookahead), layers (six changes within the layers), inputs (tokens spelled alike reading the same rows, byte trigrams of the spelling) and memory (input-gated recurrent states in place of the convolutions). Each run is hybrid-pairs at width 384 with 8 layers, 16 hours, rate 0.25 of the recipe falling to zero over the 16 hours, the 16,384-token tokenizer, three runs at once, two processors each, against the run without findings on the same machine: two rented 16 GB servers (Hetzner cpx42) for the groups one by one, an 8-vCPU server for the groups together.

Gains are the evaluation's measure, knowledge-en-part-2, on the selection: with the caches, the model alone, and as it writes (the model alone with a corpus index's saved predictions beside it at prior 0.1, the same for every run; [writing](writing.md)).

| findings | tokens | peak memory | with the caches | model alone | as it writes |
|---|---|---|---|---|---|
| none (first server) | 150M | 3.7 GB | base | base | base |
| optimizer | 148M | 4.4 GB | -1.51% | -1.75% | -1.53% |
| layers | 138M | 4.4 GB | +0.16% | +0.38% | +0.49% |
| none (second server) | 150M | 3.8 GB | base | base | base |
| inputs | 148M | 3.8 GB | -0.16% | -0.24% | -0.22% |
| memory | 153M | 3.7 GB | -0.89% | -0.96% | -0.96% |
| none (8-vCPU server) | 149M | 3.8 GB | base | base | base |
| all four | 131M | 5.1 GB | -0.02% | +0.23% | +0.59% |
| all but layers | 147M | 4.3 GB | -0.10% | -0.07% | +0.05% |

On the reserve: optimizer -1.55%, -1.72%, -1.46%; layers +0.01%, +0.26%, +0.44%; inputs -0.38%, -0.52%, -0.48%; memory -1.06%, -1.19%, -1.15%; all four -0.16%, +0.06%, +0.51%; all but layers -0.21%, -0.24%, -0.07%. The two runs without findings on the two rented servers differ by +0.04%, +0.03% and +0.03% (+0.13%, +0.16% and +0.17% on the reserve).

The layers gain alone in math (+1.3%), code (+1.5%), gen_qa (+0.9%) and news (+1.0%) and lose a little in stem_qa (-0.5%) and nonstem_qa (-0.3%). The optimizer loses in every category, most in stem_qa (-6.2%); the recurrent states lose most in stem_qa (-2.4%), nonstem_qa (-2.1%) and math (-1.9%).

## Findings

- The loop's four changes from b89f71a to 55279f6 gain more at 16 hours than at one hour in its own model: for these, the one-hour runs chose changes that help a long training.
- In the line's model only the changes within the layers gain, by 0.16% to 0.49% (0.01% to 0.44% on the reserve), though they read 8% fewer tokens and take 0.7 GB more memory. The optimizer's changes lose 1.46% to 1.75%, the recurrent states 0.89% to 1.19%, the input changes 0.16% to 0.52%.
- Together, the four groups gain less with the caches and alone than the layers by themselves and more as it writes, though this compares runs against different runs without findings; without the layers, the other three gain next to nothing. Since 4d8358b hybrid-pairs takes the changes within the layers by itself, and none of the others.
