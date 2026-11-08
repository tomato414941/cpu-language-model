#!/bin/sh
# Build the native kernels for any x86-64 CPU with AVX2 and FMA (x86-64-v3), the servers' and this machine's level.
set -e
cd "$(dirname "$0")"
gcc -O3 -march=x86-64-v3 -shared -fPIC -o libcpulm.so match.c ngram.c -lm
