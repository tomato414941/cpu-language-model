# Field copies

Run on 2026-11-14. How much does a copy of the line's model gain on one field when it goes on learning from that field's data alone?

Two copies of the line's 16-hour run (width 256, v1, rate 0.25) each started from the run's 8-hour checkpoint. Each went on to 16 hours on one field's data, its rates falling to zero there. One field was math (FineMath 4+ and InfiWebMath 4+), and the other was code (the Common Pile's filtered Stack v2 education set). Bits per byte on the selection, with the continuous caches:

| | math | code | encyclopedia |
|---|---|---|---|
| the 16-hour run | 1.2276 | 1.5011 | 1.6801 |
| the math copy | 1.1146 | 1.4831 | 1.8342 |
| the code copy | 1.3603 | 1.4309 | 1.8426 |

- A copy gains much on its own field (math 9% fewer bits, code 5%) and loses on the fields it stopped reading.
- Mixed, the two copies gain 2.65% on the math copy alone (2.58% on the reserve), by the evaluation ([terms](../README.md#terms)). Each covers the other's field.

What it costs to run: each copy is a whole model, so a mixture of copies multiplies the computation a token by their number.
