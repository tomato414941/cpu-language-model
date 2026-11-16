# Learning-rate schedule

How the line's rates should fall over a run.

- The line's runs plan their length and lower the rates in a straight line from the first update to zero at the planned end (`learn.py --decay-over`), at a quarter of the one-hour recipe's rates.
- [Straight to Zero](https://github.com/tomato414941/language-model/blob/main/docs/research/sources/straight-to-zero.md): with enough tokens a parameter, a straight line to zero beats other shapes and lower ends.
- [Power Scheduler](../sources/power-scheduler.md): the best constant rate falls as the training lengthens. The line agrees: at 8 hours rate 1.0 of the recipe was 1.7% worse than 0.5, and at 16 hours 0.25 and 0.5 were the same ([training-length](../experiments/training-length.md)).
- A run without a planned end can keep a constant rate and cool copies of itself: a decay over the last 10% to 20% matches a planned schedule ([Scaling beyond fixed durations](../sources/scaling-beyond-fixed-durations.md), [MiniCPM](../sources/minicpm.md), [IMU-1](https://github.com/tomato414941/language-model/blob/main/docs/research/sources/imu-1.md), where 20% matched cosine and 10% or 30% did worse), a decay shaped as one minus the square root beats a linear one, and going on at the high rate from a cooled copy is slightly better than going back ([WSD river valley](../sources/wsd-river-valley.md)).
- Lowering the rate all the way wastes data that comes best-last ([Luo et al.](https://github.com/tomato414941/language-model/blob/main/docs/research/sources/luo-curriculum-lr-decay.md)). The field copies read their field at the end and decay to zero ([field-copies](../experiments/field-copies.md)); whether a higher final rate serves them better is not measured.

Whether to use: planned runs falling to zero, as now, when the length is known; a constant rate with cooled copies when a run must go on.
