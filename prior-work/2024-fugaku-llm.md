# Fugaku-LLM: a large language model trained on the supercomputer Fugaku

- Authors: Tokyo Institute of Technology, Tohoku University, Fujitsu, RIKEN, Nagoya University, CyberAgent, Kotoba Technologies
- Published: press release, May 2024
- Link: https://www.fujitsu.com/global/about/resources/news/press-releases/2024/0510-01.html
- Hardware: the CPUs of Fugaku (Fujitsu A64FX), no GPUs

## Method

Megatron-DeepSpeed was ported to Fugaku, the dense matrix multiplication library was tuned for Transformers, and three kinds of parallelism were combined with faster collective communication on Fugaku's interconnect.

## Findings

- Matrix multiplication became 6 times faster and communication 3 times faster.
- A 13-billion-parameter model was trained from scratch on 380 billion tokens using 13,824 nodes, about 60% of the data in Japanese.
- It scores 5.5 on average on the Japanese MT-Bench.

## Relevance here

Shows that CPU-only training of a dense Transformer works at scale, with the GPU recipe on a supercomputer. It does not show a CPU-shaped method or a cost advantage over GPUs.
