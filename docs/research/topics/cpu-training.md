# Training on CPUs

How far training on CPUs alone can go, and what lets it compete with training on GPUs: the aim of this project.

## The stance

- [The Hardware Lottery](../sources/hardware-lottery.md): an idea often wins because it suits the available hardware and software. This project therefore shapes the model and the learning rules around what CPUs do cheaply, instead of running models shaped for GPUs on CPUs.

## Training done on CPUs

- [fastText](../sources/fasttext.md): a simple text classifier, often as accurate as deep classifiers, trains on more than a billion words in under ten minutes on a multicore CPU. It classifies text rather than modelling language.
- [SLIDE](../sources/slide.md): with randomized algorithms that cut the computation, a 44-core CPU trained more than 3.5 times faster than TensorFlow on a V100. The networks were large fully connected recommendation models, not language models.
- [Fugaku-LLM](../sources/fugaku-llm.md): a 13-billion-parameter language model trained from scratch on CPUs alone, by porting GPU-era software (Megatron-DeepSpeed) to 13,824 nodes. It shows that CPU-only training works at scale, not that it costs less than GPUs or that a method shaped for CPUs helps.
- None of the works read trains a language model on CPUs alone and compares it with training on GPUs. That comparison is the new part of this project.

## Size and data for a CPU budget

- [Chinchilla](https://github.com/tomato414941/language-model/blob/main/docs/research/sources/chinchilla.md): for a fixed compute budget, parameters and training tokens should grow equally, about 20 tokens per parameter ([`language-model`'s topic](https://github.com/tomato414941/language-model/blob/main/docs/research/topics/compute-optimal-size.md)). A CPU-time budget fixes the compute and so the compute-optimal size. The rule was fitted on models from 70 million parameters up, larger than the models here.
- [TinyStories](../sources/tinystories.md): models under 10 million parameters trained on it write coherent stories, so runs that fit a small CPU give readable results. The first experiment uses TinyStories V2 (the GPT-4 stories).
