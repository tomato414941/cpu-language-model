# Training on CPUs

What is known about training language models on CPUs alone: the stance the line takes, what others have trained on CPUs, the sizes and data a CPU budget allows, and what the line has found. The project's aim is in the [README](../../../README.md).

## The stance

- [The Hardware Lottery](../sources/hardware-lottery.md): an idea often wins because it suits the available hardware and software. The line therefore shapes its model and its learning rules around what CPUs do cheaply. It does not run models shaped for GPUs on CPUs.

## Training done on CPUs

- [fastText](../sources/fasttext.md): a simple text classifier, often as accurate as deep classifiers, trains on more than a billion words in under ten minutes on a multicore CPU. It classifies text and does not model language.
- [SLIDE](../sources/slide.md): with randomized algorithms that cut the computation, a 44-core CPU trained more than 3.5 times faster than TensorFlow on a V100. The networks were large fully connected recommendation models, not language models.
- [Fugaku-LLM](../sources/fugaku-llm.md): a 13-billion-parameter language model was trained from scratch on CPUs alone, by porting GPU-era software (Megatron-DeepSpeed) to 13,824 nodes. It shows that CPU-only training works at scale. It does not show that it costs less than GPUs, or that a method shaped for CPUs helps.
- None of the works read trains a language model on CPUs alone and compares it with training on GPUs.

## Size and data for a CPU budget

- [Chinchilla](https://github.com/tomato414941/language-model/blob/main/docs/research/sources/chinchilla.md): for a fixed compute budget, parameters and training tokens should grow equally, about 20 tokens per parameter ([`language-model`'s topic](https://github.com/tomato414941/language-model/blob/main/docs/research/topics/compute-optimal-size.md)). A CPU-time budget fixes the compute and so the compute-optimal size. The rule was fitted on models from 70 million parameters up, larger than the models here.
- [TinyStories](../sources/tinystories.md): models under 10 million parameters trained on it write coherent stories, so runs that fit a small CPU give readable results. The line's first experiment used TinyStories V2, the stories that GPT-4 wrote. The line has since learned from general text (FineWeb-Edu, math, code and reading sets) and is judged by the evaluation.

## What the line has found

- The line's model is hybrid-pairs. It mixed attention with convolutions, as in [`language-model-research`'s topic](https://github.com/tomato414941/language-model-research/blob/main/docs/research/topics/hybrid-attention.md), and reads hashed tables of token pairs ([tables](tables.md)). At width 384 with 8 layers it had 35.9M dense parameters and 101M in tables, and read about 3,200 tokens a second on two processors of an 8-vCPU server ([training-length](../experiments/training-length.md)).
- Of the loop's findings, the changes within the layers, Muon's beta2, the two changes from tokens' spelling and gated recurrent states in place of the convolutions gain at 16 hours, each by 0.1% to 0.5%, and the model takes them. A change that loses with one recipe can gain with a later one. Two runs of the same settings differ by about 0.1%, as much as the smallest of these gains. With them the model has 37.5M dense parameters and reads about 2,300 tokens a second on the same two processors ([autoresearch-findings](../experiments/autoresearch-findings.md)).
- On two processors, training runs at half to four fifths of the speed of a plain matrix product. Processors beyond two add less, so runs of two processors each use a machine best. A run alone on 4 or 8 processors reads 1.3 to 1.4 times as much when its microbatches are learned at once on threads, with the same gradients ([update-speed](../experiments/update-speed.md)).
- Learning longer keeps paying, but each doubling of the time gains less than the one before ([training-length](../experiments/training-length.md)).
- The longer the training, the larger the best model. At 32 hours, width 384 with 8 layers is 2.2% to 2.5% better than every smaller model. Beyond it, width 448 loses at 32 and 64 hours, while 10 layers add 0.2% to 0.4% at 32 and 64 hours and pull clearly ahead at 128 hours (+0.6% to +0.8% across selection and reserve for 24% more computation a token) ([model-size](../experiments/model-size.md)).
- Product-key memory layers do not pay at 4 or 32 hours ([model-size](../experiments/model-size.md)).
- A 16,384-token tokenizer helps ([tokenizers](tokenizers.md)).
- What runs is what counts. The model writes grammatical-looking text without sense. The continuous caches gain in the evaluation but harm writing. A corpus index answers fast only from memory, so only the slices that fit one machine's memory can run ([writing](../experiments/writing.md), [corpus-index-serving](../experiments/corpus-index-serving.md)).
- A model of GPT-2 small's size (124M parameters) trained on about 10B tokens needs about 7.4e18 FLOPs. That is about 1,450 times a 16-hour run of the line on 2 vCPUs, or about 8 months on one 8-core machine. On TinyStories, 4 hours on two processors reach the published 8M model, which was trained on GPUs ([stories](../experiments/stories.md)).
- On 12,042 shared English documents, a model trained for one hour on an RTX 5090 uses 13.5% fewer bits than the 128-hour CPU model with its corpus index. The widest gap is on code, at 37.6% fewer bits per byte of the correct answer across 19 tasks. The RTX model leads on all 19 ([GPU comparison](../experiments/gpu-comparison.md)).
