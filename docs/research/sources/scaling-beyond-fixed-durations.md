# Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations

Hägele, Bakouch, Kosson, Ben Allal, Von Werra, Jaggi (arXiv 2405.18392, 2024-05).

- A constant learning rate followed by a cooldown to zero matches a cosine schedule at every training length, on models of about 120M to 210M parameters.
- The gain of a longer cooldown levels off near 20% of the training; for long runs about 5% is nearly as good.
- A cooldown shaped as one minus the square root of its progress beats a linear one.
- Since the constant phase does not depend on the planned length, one run can be cooled at several points to measure several lengths, which makes scaling experiments cheaper.

Read: the paper's text (2026-11-13).
