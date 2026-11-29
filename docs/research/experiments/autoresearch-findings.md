# The loop's findings at 16 hours

The loop keeps a change when it gains in a one-hour run. Do its changes still gain when a model learns for 16 hours, in its own model and in the line's?

## In the loop's own model

Run on 2026-11-20 and 21. The loop's `train.py` at b89f71a and at 55279f6, which keeps four changes adopted after it, learned for 16 hours side by side on a 4-vCPU OVHcloud VPS, two processors each. Each was measured by the loop's own evaluation, the mean rate of its eleven categories.

| training | 55279f6 against b89f71a |
|---|---|
| 1 hour (four processors, the loop's results) | +2.40% |
| 16 hours (two processors each) | +3.24% |

At 16 hours, 55279f6 is better in every category, most in stem_qa (+7.1%), code (+5.8%) and math (+4.4%), though it read 2.3% fewer tokens (347M against 355M).

## In the line's model

Run on 2026-11-21 and 22. The loop's findings after dfc078c, the commit that hybrid-pairs follows, fall in the four groups that `learn.py --findings` takes:

- optimizer: Muon's beta2 0.95, PCGrad between the sources' gradients, and Lookahead.
- layers: six changes within the layers.
- inputs: tokens spelled alike reading the same rows, and byte trigrams of the spelling.
- memory: input-gated recurrent states in place of the convolutions.

Each run is hybrid-pairs at width 384 with 8 layers and v2x16k, learned for 16 hours at rate 0.25 of the recipe falling to zero over the 16 hours. Three runs learned at once, two processors each, and each is compared with the run without findings on the same machine. The groups one by one ran on two rented 16 GB servers (Hetzner cpx42), and the groups together on an 8-vCPU server.

Gains are the evaluation's on the selection ([terms](../README.md#terms)), with the caches, for the model alone, and in the form that writes. The form that writes uses the same corpus index's saved predictions for every run, at prior 0.1 ([writing](writing.md)).

| findings | tokens | peak memory | with the caches | model alone | the form that writes |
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

The reserve's gains, in the same three columns:

| findings | with the caches | model alone | the form that writes |
|---|---|---|---|
| optimizer | -1.55% | -1.72% | -1.46% |
| layers | +0.01% | +0.26% | +0.44% |
| inputs | -0.38% | -0.52% | -0.48% |
| memory | -1.06% | -1.19% | -1.15% |
| all four | -0.16% | +0.06% | +0.51% |
| all but layers | -0.21% | -0.24% | -0.07% |

The two runs without findings on the two rented servers differ by +0.04%, +0.03% and +0.03% (+0.13%, +0.16% and +0.17% on the reserve).

The layers gain alone in math (+1.3%), code (+1.5%), gen_qa (+0.9%) and news (+1.0%), and lose a little in stem_qa (-0.5%) and nonstem_qa (-0.3%). The optimizer loses in every category, most in stem_qa (-6.2%). The recurrent states lose most in stem_qa (-2.4%), nonstem_qa (-2.1%) and math (-1.9%).

## The optimizer's changes one by one

Run on 2026-11-25 and 26 on the 8-vCPU server, two processors for each run. Each change learned in the same way as above, beside a run without findings. PCGrad between the sources' gradients (`source-projection`) and Lookahead (`lookahead`) learned at once with their run without findings. Muon's beta2 (`muon-beta2`) learned after them, beside a run without findings of its own.

| finding | tokens | peak memory | with the caches | model alone | the form that writes |
|---|---|---|---|---|---|
| none (first) | 134M | 4.3 GB | base | base | base |
| source-projection | 133M | 4.4 GB | -0.09% | -0.17% | -0.10% |
| lookahead | 134M | 4.9 GB | -2.68% | -3.09% | -2.79% |
| none (second) | 131M | 4.4 GB | base | base | base |
| muon-beta2 | 132M | 4.4 GB | +0.21% | +0.18% | +0.18% |

On the reserve, in the same three columns, source-projection gains -0.10%, -0.18% and -0.19%, lookahead -2.59%, -3.02% and -2.76%, and muon-beta2 -0.06%, -0.07% and -0.11%.

The model alone with Lookahead loses in every category, most in stem_qa (-7.6%), nonstem_qa (-6.2%) and code (-4.7%). With source-projection, it loses most in stem_qa (-1.3%) and gains in code (+0.7%) and news (+0.5%). With Muon's beta2, it gains most in stem_qa (+1.1%).

## The input changes one by one

Run on 2026-11-26 and 27 on the 8-vCPU server, two processors for each run. Each change learned in the same way as above, at once with a run without findings of its own. Here hybrid-pairs is as `learn.py` had it then, with the changes within the layers and Muon's beta2, and each change is added to that.

| finding | tokens | peak memory | with the caches | model alone | the form that writes |
|---|---|---|---|---|---|
| none | 134M | 4.4 GB | base | base | base |
| spelling-groups | 134M | 4.4 GB | +0.18% | +0.21% | +0.14% |
| spelling-trigrams | 132M | 4.4 GB | +0.49% | +0.42% | +0.40% |

On the reserve, in the same three columns, spelling-groups gains +0.32%, +0.34% and +0.28%, and spelling-trigrams +0.59%, +0.53% and +0.48%.

The model alone with spelling-groups gains most in nonstem_qa (+1.2%), code (+1.0%) and news (+0.9%), and loses in stem_qa (-0.5%). With spelling-trigrams, it gains most in nonstem_qa (+2.6%), gen_qa (+0.9%) and news (+0.5%), and loses a little in posts (-0.2%).

## The recurrent states and the output order

Run on 2026-11-27 and 28 on the 8-vCPU server, two processors for each run. Here hybrid-pairs is as `learn.py` had it then, with the changes within the layers, Muon's beta2 and the two input changes. The recurrent states (`gated-states`) learned at once with a run without findings. The output order by spelling (`output-spelling`, the loop's d97bc55) started two and a half hours after them and is compared with the same run without findings.

| finding | tokens | peak memory | with the caches | model alone | the form that writes |
|---|---|---|---|---|---|
| none | 131M | 4.5 GB | base | base | base |
| gated-states | 133M | 4.4 GB | +0.17% | +0.12% | +0.15% |
| output-spelling | 131M | 4.3 GB | -0.06% | -0.34% | -0.36% |

On the reserve, in the same three columns, gated-states gains +0.18%, +0.15% and +0.22%, and output-spelling -0.07%, -0.30% and -0.36%.

The model alone with gated-states gains most in gen_qa (+1.6%) and loses in stem_qa (-0.6%). With output-spelling, it gains in code (+1.5%) and loses most in stem_qa (-4.2%) and nonstem_qa (-0.8%).

The run without findings here has the two input changes, and the one of the section above has neither. Over that one it gains +0.64%, +0.82% and +0.76% (+0.74%, +0.88% and +0.80% on the reserve), most in nonstem_qa (+2.6%), math (+1.3%) and news (+1.3%). The two runs learned on different days.

## The order of the data

Run on 2026-11-28 and 29 on the 8-vCPU server, two processors for each run. Here hybrid-pairs is as `learn.py` has it at 75fa6c5, with the recurrent states too. Two changes learned at once with a run without them: each source's batches regrouped eight at a time (`interleaved-rows`, the loop's 4c46465), and the line's mixture given twice, the second time with the two math sources swapped (counterbalanced, the loop's 5a89a8b, given as `--mix`). The gated-states run of the section above has the same settings as the run without changes here. It learned a day earlier and is scored against that run as a second run of the same settings.

| change | tokens | peak memory | with the caches | model alone | the form that writes |
|---|---|---|---|---|---|
| none | 134M | 4.5 GB | base | base | base |
| interleaved-rows | 134M | 4.5 GB | -0.01% | -0.12% | -0.09% |
| counterbalanced | 133M | 4.4 GB | +0.06% | -0.02% | +0.04% |
| none, a day earlier | 133M | 4.4 GB | +0.11% | +0.07% | +0.11% |

On the reserve, in the same three columns, interleaved-rows gains -0.13%, -0.26% and -0.26%, counterbalanced -0.04%, -0.18% and -0.20%, and the earlier run +0.04%, -0.04% and -0.02%.

The model alone with interleaved-rows loses most in nonstem_qa (-1.3%). With the counterbalanced mixture, it gains in gen_qa (+0.8%) and nonstem_qa (+0.5%) and loses in math (-0.6%) and news (-0.5%). The earlier run of the same settings differs by as much: +0.8% in gen_qa and -0.4% in math.

## Findings

- The loop's four changes from b89f71a to 55279f6 gain more at 16 hours than at one hour in its own model. For these, the one-hour runs chose changes that help a long training.
- In the line's model, only the changes within the layers gain, by 0.16% to 0.49% (0.01% to 0.44% on the reserve), though they read 8% fewer tokens and take 0.7 GB more memory. The optimizer's changes lose 1.46% to 1.75%, the recurrent states 0.89% to 1.19%, and the input changes 0.16% to 0.52%.
- Of the optimizer's changes, only Muon's beta2 gains, by 0.18% to 0.21% (-0.06% to -0.11% on the reserve). Lookahead alone loses 2.6% to 3.1%, more than the three together did on the rented servers. PCGrad between the sources' gradients loses 0.1% to 0.2%.
- Together, the four groups gain less than the layers do with the caches and for the model alone, and more in the form that writes. This compares runs against different runs without findings. Without the layers, the other three gain next to nothing.
- Added to the changes within the layers and Muon's beta2, both input changes gain: tokens spelled alike reading the same rows by 0.14% to 0.21% (0.28% to 0.34% on the reserve), and byte trigrams of the spelling by 0.40% to 0.49% (0.48% to 0.59%). As a group, without those, they lost on the rented servers. Together, they gain 0.64% to 0.82% (0.74% to 0.88%) over a run of another day without them.
- Added to all of these, the recurrent states gain 0.12% to 0.17% (0.15% to 0.22% on the reserve), where they lost 0.89% to 1.19% on the rented servers without them. A change that loses with one recipe can gain with a later one.
- The output order by spelling loses 0.06% to 0.36% (0.07% to 0.36%). It gains in code and loses in stem_qa.
- Neither change to the order of the data gains. Regrouping each source's batches loses 0.01% to 0.12% (0.13% to 0.26% on the reserve). The counterbalanced mixture moves by -0.02% to +0.06% (-0.04% to -0.20%), less than a second run of the same settings does.
- Two runs of the same settings a day apart differ by 0.07% to 0.11% (-0.04% to +0.04% on the reserve), and by up to 0.8% in one category. The gains of Muon's beta2, of tokens spelled alike reading the same rows and of the recurrent states are of that size.
- hybrid-pairs takes the changes within the layers, Muon's beta2, the two input changes and the recurrent states by itself (`learn.py`), and none of the others.
