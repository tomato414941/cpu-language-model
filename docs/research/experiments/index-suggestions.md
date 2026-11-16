# Learning beside a corpus index

Run on 2026-11-14. Does the model gain from reading, while it learns, what a corpus index suggests as the next token (`learn.py --index-suggestions`), rather than only having the index mixed in after training?

From the line's 8-hour point, two hours more with the rates falling to zero, with and without the suggestions, the v1 tokenizer. The evaluation's measure on the selection:

- The model alone: +0.09% with the suggestions (math and code a little better, questions a little worse).
- Beside 11 corpus index groups at 0.025 each: -0.02%.

Learning with the index adds nothing on top of mixing it in: not adopted.
