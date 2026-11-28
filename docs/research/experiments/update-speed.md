# The speed of an update

How fast does the line's model learn on a CPU, where does an update's time go, and what do more processors add?

## One run alone

Measured on 2026-11-28 on the 8-vCPU server (AMD EPYC of the Zen 2 generation) with nothing else running. hybrid-pairs as `learn.py` has it at 75fa6c5, at width 384 with 8 layers and v2x16k, learned from the line's mixture with the recipe's updates: four microbatches of 4 rows of 1,024 tokens. Each figure is the mean of 6 to 8 updates after two that are not counted. The same setting measured twice differed by 3% to 6%.

| processors | tokens a second | for each processor |
|---|---|---|
| 1 | 1,361 | 1,361 |
| 2 | 2,327 | 1,164 |
| 4 | 3,113 | 778 |
| 8 | 4,885 | 611 |

- Three runs at once on two processors each read 2,131 to 2,271 tokens a second, 6,605 together.
- On two processors the backward pass takes 62% of an update's time, the forward pass 32%, the optimizers 5% and reading the data under 1%. By operation, matrix products take 47% and attention 20%. Elementwise operations take most of the rest.
- By the model's own count of 4.2e7 FLOPs a token, training on two processors does 98 GFLOP/s. The product of two matrices of 1,024 by 1,024 did 118 to 182 GFLOP/s on the same two processors.

## One larger microbatch

The same tokens an update in one microbatch of 16 rows, or two of 8. For the timing, a microbatch's rows came from one source. A run would put the four sources' rows together.

| processors | four of 4 rows | one of 16 rows |
|---|---|---|
| 2 | 2,327 | 2,450 |
| 4 | 3,113 | 3,279 |
| 8 | 4,885 | 6,482 |

One microbatch of 16 rows peaked at 6.8 GB of memory, where a run with four of 4 peaks at 4.4 GB. Two of 8 rows read 5,792 tokens a second on 8 processors and peaked at 5.7 GB.

## torch.compile

The compiled model gives the same loss, and the same gradients to within 3e-5 of each weight's largest, apart from one scalar whose gradient is near zero.

| setting | not compiled | compiled |
|---|---|---|
| 2 processors | 2,327 | 2,298 |
| 8 processors | 4,885 | 3,330 |
| three runs at once, 2 processors each | 2,131 to 2,271 | 2,136 to 2,641 |

## Findings

- On two processors, training runs at half to four fifths of the speed of a plain matrix product. No large factor is left in the arithmetic itself.
- Processors beyond two add less. A run on 8 reads 2.1 times what it reads on 2, so runs of two processors each use a machine best, as the experiments do.
- For one run on 8 processors, one microbatch of 16 rows reads a third more than four of 4, for 2.4 GB more memory. On 2 or 4 processors it reads 5% more, which is within what two measurements differ by.
- torch.compile shows no gain that these short measurements can tell from their own scatter, and reads a third less on 8 processors. The line does not use it.
