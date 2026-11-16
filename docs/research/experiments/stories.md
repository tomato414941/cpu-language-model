# Stories

Can a model trained on CPUs alone write coherent stories, and where does it stand beside TinyStories' published models, which were trained on GPUs? The data is TinyStories V2 (the GPT-4 stories). The measure is bits per byte over the first 2,000 validation stories (`score.py --text`, as the first experiment measured), and stories written from four prompts at temperature 0.8 (`write.py`).

## At 4 hours

Run on 2026-11-16. Six runs at once on one 12-vCPU server, two processors each, 4 hours, rate 0.25 of the recipe falling from the start, the line's model (hybrid-pairs: at width 256, 8.3M dense parameters and 67M in hashed tables), width 256 with 4 layers unless the row says otherwise:

| run | tokens read | bits per byte |
|---|---|---|
| the line's tokenizer (8,192 tokens made on FineWeb-Edu) | 146M | 0.545 |
| a tokenizer of 4,096 tokens made on the training stories | 146M | 0.528 |
| a tokenizer of 8,192 tokens made on the training stories | 145M | 0.523 |
| width 384 | 83M | 0.536 |
| width 512 | 53M | 0.535 |
| rate 0.5 | 145M | 0.545 |

The tokenizers made on the stories are trained by `tokenizer.py --source tinystories`.

## The published models

TinyStories' models (GPT-Neo, trained on GPUs on the first TinyStories, whose stories GPT-3.5 and GPT-4 wrote), measured the same way by `published.py` with the tokenizer of EleutherAI/gpt-neo-125M:

| model | parameters, with the embedding | bits per byte |
|---|---|---|
| TinyStories-1M | 3.7M | 0.803 |
| TinyStories-3M | 8.3M | 0.646 |
| TinyStories-8M | 19.7M | 0.538 |
| TinyStories-28M | 52.0M | 0.464 |
| TinyStories-33M | 68.5M | 0.473 |

Revisions: 1M 77f1b168, 3M cfaf26ec, 8M 8612e3b1, 28M 52dabea9, 33M 2ad0a164; the tokenizer 21def018.

## Findings

- In 4 hours on two processors, the line's model reaches the published 8M model (0.523 to 0.545 against 0.538), short of the 28M and 33M models (0.464 and 0.473). How much computation the published models took is not recorded here.
- A tokenizer made on the stories gains 3% to 4%. A wider model gains even at 4 hours (width 512: 1.9%, though it reads a third as many tokens). Doubling the rate changes nothing.
- The line's models write grammatical stories that stay on their subject but lose track of who is who ("The little bird saw the bird"); the published 8M to 33M models keep their stories consistent.
- The published models learned from stories that GPT-3.5 also wrote, and the measure reads GPT-4 stories alone, as the line's models learned from; this may favour the line's models.
