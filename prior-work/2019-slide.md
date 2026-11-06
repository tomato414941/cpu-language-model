# SLIDE: In Defense of Smart Algorithms over Hardware Acceleration for Large-Scale Deep Learning Systems

- Authors: Beidi Chen, Tharun Medini, James Farwell, Sameh Gobriel, Charlie Tai, Anshumali Shrivastava
- Published: MLSys 2020 (arXiv, March 2019)
- Link: https://arxiv.org/abs/1903.03129
- Hardware: a 44-core CPU, compared with TensorFlow on a Tesla V100 GPU

## Method

For each input, locality-sensitive hashing selects the few neurons likely to have large activations, and only those are computed and updated. Many cores train in parallel.

## Findings

- On industry-scale recommendation datasets with large fully connected networks, training on the 44-core CPU is more than 3.5 times faster than TensorFlow on a Tesla V100 at any accuracy level (1 hour vs 3.5 hours).
- On the same CPU, SLIDE is over 10 times faster than TensorFlow.

## Relevance here

Shows that a CPU can beat a GPU when the algorithm turns dense computation into sparse, hash-selected work. The gain comes from very wide layers; it is not a language model.
