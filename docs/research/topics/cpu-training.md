# Training on CPUs

What is known about training language models on CPUs alone: the stance the line takes, what others have trained on CPUs, the sizes and data a CPU budget allows, and what the line has found. The project's aim is in the [README](../../../README.md).

## The stance

- [The Hardware Lottery](../sources/hardware-lottery.md): an idea often wins because it suits the available hardware and software. This project therefore shapes the model and the learning rules around what CPUs do cheaply, instead of running models shaped for GPUs on CPUs.

## Training done on CPUs

- [fastText](../sources/fasttext.md): a simple text classifier, often as accurate as deep classifiers, trains on more than a billion words in under ten minutes on a multicore CPU. It classifies text rather than modelling language.
- [SLIDE](../sources/slide.md): with randomized algorithms that cut the computation, a 44-core CPU trained more than 3.5 times faster than TensorFlow on a V100. The networks were large fully connected recommendation models, not language models.
- [Fugaku-LLM](../sources/fugaku-llm.md): a 13-billion-parameter language model trained from scratch on CPUs alone, by porting GPU-era software (Megatron-DeepSpeed) to 13,824 nodes. It shows that CPU-only training works at scale, not that it costs less than GPUs or that a method shaped for CPUs helps.
- None of the works read trains a language model on CPUs alone and compares it with training on GPUs.

## Size and data for a CPU budget

- [Chinchilla](https://github.com/tomato414941/language-model/blob/main/docs/research/sources/chinchilla.md): for a fixed compute budget, parameters and training tokens should grow equally, about 20 tokens per parameter ([`language-model`'s topic](https://github.com/tomato414941/language-model/blob/main/docs/research/topics/compute-optimal-size.md)). A CPU-time budget fixes the compute and so the compute-optimal size. The rule was fitted on models from 70 million parameters up, larger than the models here.
- [TinyStories](../sources/tinystories.md): models under 10 million parameters trained on it write coherent stories, so runs that fit a small CPU give readable results. The project's first experiment used TinyStories V2 (the GPT-4 stories); the line has since learned from general text (FineWeb-Edu, math, code and reading sets) and is judged by the shared evaluation.

## What the line has found

- The line's model (hybrid-pairs at width 256: 8.3M dense parameters and 67M in hashed tables) mixes attention with convolutions, as in [`language-model-research`'s topic](https://github.com/tomato414941/language-model-research/blob/main/docs/research/topics/hybrid-attention.md), and reads 7,700 to 9,500 tokens a second on 2 vCPUs, about 90 GFLOP/s.
- Learning longer keeps paying: 1.5% to 1.9% a doubling from 8 to 64 hours at width 256, 2.1% to 2.2% from 16 to 32 hours at width 384 with 8 layers, 1.8% to 2.05% from 32 to 64 hours at widths 384 and 448, and 1.45% to 1.5% from 64 to 128 hours at width 384 with 8 layers, where each doubling has gained less than the one before ([training-length](../experiments/training-length.md)).
- A little more computation a token pays from 4 hours on, where it lost at one hour, and pays more the longer the training: 6 layers instead of 4 gain 0.2% at 4 hours and 1% at 16 hours, 8 layers instead of 6 gain 0.6 to 0.75% at 16 hours and 1.5 to 1.6% at 32 hours, as much as width 320 instead of 256 at 32 hours, and at 16 hours width 384 with 6 layers gains another 1.5% and 8 layers at that width another 1.2%, while width 512 gains next to nothing. At 32 hours, width 384 with 8 layers is 2.2 to 2.5% better than every smaller model of 32 hours and than 6 layers learned for 64; beyond it, 10 layers add 0.3%, no more than two runs of one recipe differ, and width 448 loses; at 64 hours the same holds, and width 384 with 8 layers is 4.2% better than 6 layers at width 256 of 64 hours. Product-key memory layers do not pay at 4 or 32 hours ([model-size](../experiments/model-size.md)).
- A 16,384-token tokenizer helps ([tokenizers](tokenizers.md)).
- What runs is what counts. The model writes grammatical-looking text without sense; the continuous caches, a gain in the evaluation, harm writing; a corpus index must sit in memory to answer fast, so only what fits one machine's memory can run ([writing](../experiments/writing.md), [corpus-index-serving](../experiments/corpus-index-serving.md)). Kept from token to token, the model writes about 330 tokens a second on 8 vCPUs, and about 150 with one corpus index of 1.6B tokens.
- An estimate: a model of GPT-2 small's size (124M parameters) trained on about 10B tokens needs about 7.4e18 FLOPs, about 1,450 times a 16-hour run of the line on 2 vCPUs, or about 8 months on one 8-core machine. General text with sense is out of this project's reach; a narrow domain such as TinyStories is within it. Back on TinyStories, 4 hours on two processors reach the published 8M model, trained on GPUs, and write grammatical stories that lose track of who is who ([stories](../experiments/stories.md)).
