# Serving corpus indexes

Run on 2026-11-15. Can a server (`corpus_index_server.py`) keep corpus index slices, take in new ones while it answers, and give the same predictions as the slices scored offline? And what does it need to answer fast?

The server ran on one 8-vCPU server with 16 GB of memory and started with an empty group. Three FineWeb-Edu slices of 1.6B tokens (27 GB in all) were built into the group while it served. The v1 4-hour run's selection positions were predicted through the server after the first slice and after all three. They were compared with the slices scored offline and read as one (`mixing.as_one`).

- The served predictions equal the offline ones: they are at most 3.8e-06 apart, with the same scores in every category. The three slices gained 3.70% at 0.1 and the first alone 2.92%, by knowledge-en-1. The predictions were not kept, so these gains were not scored again by the evaluation.
- One slice in memory answered the 11.3M positions in about 2 minutes, about 89,000 positions a second.
- The three slices did not fit in memory. The server read 3.8 TB from disk in an hour and answered about 1,060 positions a second. It took 9,577 seconds, against 305 seconds for the three slices read in turn from memory, about 30 times slower.

A corpus index takes 6 bytes a token, a 2-byte token and its 4-byte place in the suffix array. That is 9.6 GB for 1.6B tokens. To answer at memory speed, all of it must fit in memory. So the 60 slices of the evaluation's best configuration (96B tokens) would need about 580 GB, and 500B tokens about 3 TB. Neither can run on this project's machines. Writing with one slice mapped into memory held 4.0 to 4.6 GB, because only the pages read come in ([writing](writing.md)).
