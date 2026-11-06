# Product key memory

Lample, Sablayrolles, Ranzato, Denoyer, Jégou, Large Memory Layers with Product Keys (NeurIPS 2019, arXiv 1907.05242, 2019-07).

- A structured memory that plugs into a neural network. It adds up to a billion parameters with negligible computational overhead, which gives a better trade-off between accuracy and computation in both training and testing.
- Its design and access pattern rest on product keys, which allow fast and exact nearest-neighbour search.
- Language modelling on up to 30 billion words: a Transformer with the memory and only 12 layers beats a 24-layer baseline and is twice as fast at inference.

Read: the abstract only.
