# SLIDE

Chen, Medini, Farwell, Gobriel, Tai, Shrivastava, SLIDE: In Defense of Smart Algorithms over Hardware Acceleration for Large-Scale Deep Learning Systems (MLSys 2020, arXiv 1903.03129, 2019-03).

- Blends randomized algorithms with multi-core parallelism and workload optimization. Using only a CPU, it cuts the computation of both training and inference.
- On industry-scale recommendation datasets with large fully connected networks, training on a 44-core CPU is more than 3.5 times faster than TensorFlow on a Tesla V100 at any accuracy level (1 hour against 3.5 hours).
- On the same CPU, it is more than 10 times faster than TensorFlow.

Read: the abstract only.
