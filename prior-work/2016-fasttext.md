# Bag of Tricks for Efficient Text Classification (fastText)

- Authors: Armand Joulin, Edouard Grave, Piotr Bojanowski, Tomas Mikolov
- Published: EACL 2017 (arXiv, July 2016)
- Link: https://arxiv.org/abs/1607.01759
- Hardware: a standard multicore CPU

## Method

A linear text classifier over averaged word and n-gram embeddings. The n-grams are hashed into a fixed number of buckets, and a hierarchical softmax handles many classes.

## Findings

- Often on par with deep learning classifiers in accuracy, and many orders of magnitude faster to train and evaluate.
- Trains on more than one billion words in less than ten minutes on a standard multicore CPU, and classifies half a million sentences among 312K classes in less than a minute.

## Relevance here

Evidence that a model built from hashed n-gram tables and little computation trains fast on CPUs. It is the shape of model this project looks for, though it classifies text instead of modelling language.
