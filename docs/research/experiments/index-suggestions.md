# Learning beside a corpus index

Run on 2026-11-14. Does the model gain from reading, while it learns, what a corpus index suggests as the next token (`learn.py --index-suggestions`), rather than only having the index mixed in after training?

From the line's 8-hour point with v1, two copies learned two hours more with the rates falling to zero, one with the suggestions and one without. Gains are the evaluation's on the selection ([terms](../README.md#terms)):

- The model alone: +0.09% with the suggestions (math and code a little better, questions a little worse).
- Beside 11 corpus index groups at 0.025 each: -0.03%.

Learning with the index adds nothing on top of mixing it in, so it is not adopted.
