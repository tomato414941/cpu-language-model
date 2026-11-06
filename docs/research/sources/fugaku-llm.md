# Fugaku-LLM

Tokyo Institute of Technology, Tohoku University, Fujitsu, RIKEN, Nagoya University, CyberAgent and Kotoba Technologies, Release of "Fugaku-LLM" – a large language model trained on the supercomputer "Fugaku" (press release, 2024-05-10): https://www.fujitsu.com/global/about/resources/news/press-releases/2024/0510-01.html

- Fugaku uses CPUs made by Fujitsu instead of GPUs. The release presents training on it as important while GPUs are in short supply.
- Megatron-DeepSpeed was ported to Fugaku, the dense matrix multiplication library was made faster for Transformers, three kinds of parallelization were combined, and collective communication on the Tofu interconnect D was made faster. Matrix multiplication became 6 times faster and communication 3 times faster.
- A 13-billion-parameter model was trained from scratch on 380 billion tokens with 13,824 nodes. About 60% of the data is Japanese, with English, mathematics and code.
- It averages 5.5 on the Japanese MT-Bench, the highest among open models trained on original data produced in Japan.

Read: the press release only.
