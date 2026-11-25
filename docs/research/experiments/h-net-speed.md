# H-Net's outer layers on CPUs

Run on 2026-11-25. An H-Net reads bytes: its outer layers run on every byte, and its main model on the chunks between them. If the outer layers are the line's own convolution blocks, how much do they add to the line's training time a token?

A training step, forward and backward, of the line's model (hybrid-pairs at width 384 with 8 layers, four rows of 1,024 tokens) was timed on two processors of an 8-vCPU server (AMD EPYC-Rome). It was compared with a step of outer layers that read the same rows as bytes, without the chunking. The outer layers are a byte embedding, the line's convolution blocks and a byte head. A block holds convolutions and a SwiGLU MLP half as wide as the block, with shared decay rates. A token of the 16,384-token tokenizer holds 3.51 bytes of the line's mixture, from 2.74 in the Common Pile's code to 4.49 in news. That count reads 200 documents of each source, each weighed by the rows it fills. So a row of 1,024 tokens is about 3,600 bytes.

| outer layers | time a token, against the line's model | text read a second, with the line's model inside |
|---|---|---|
| width 128, 2 blocks | 0.11, 0.12 | 0.90, 0.89 |
| width 128, 4 blocks | 0.20, 0.22 | 0.83, 0.82 |
| width 192, 2 blocks | 0.18, 0.19 | 0.85, 0.84 |
| width 192, 4 blocks | 0.34, 0.32 | 0.75, 0.76 |
| width 256, 2 blocks | 0.27, 0.26 | 0.79, 0.80 |
| width 256, 4 blocks | 0.52, 0.48 | 0.66, 0.68 |

Each pair of figures is one run on processors 0 and 1 and one on processors 4 and 5, where the line's model read 2,305 and 2,127 tokens a second. The second run counted the bytes on 50 documents of each source. The blocks count both sides: 2 blocks is one before the main model and one after it.

## Findings

- Outer layers made of the line's convolutions are cheap on a CPU. One block on each side at width 128 adds 11% to 12% to a token's training time, so the H-Net reads about 90% of the text that the line's model reads in the same time. Two blocks on each side at width 256 add about half. The earlier estimate of about twice the line's computation was for four Mamba-2 blocks of width 256 on each side.
- Not measured: the chunking, which is the boundary predictor and the smoothing. Nor what the main model saves when chunks replace its token embeddings, pair tables and head. Nor whether outer layers this small can reproduce a trained model, as Bolmo's first stage asks.
