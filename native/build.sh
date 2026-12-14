#!/bin/sh
# Build the native kernels for any x86-64 CPU with AVX2 and FMA (x86-64-v3), the servers' and this machine's level.
# corpus_index.c sorts suffixes with libsais (Apache-2.0), fetched at a pinned commit and checked against its SHA-256.
set -e
cd "$(dirname "$0")"
commit=ce90878d784b5ff7d019300535675e4a2e22aae0  # libsais v2.10.4
fetch() {  # NAME PATH SHA256
    mkdir -p libsais
    [ -f "libsais/$1" ] || curl -fsSL -o "libsais/$1" "https://raw.githubusercontent.com/IlyaGrebnov/libsais/$commit/$2"
    echo "$3  libsais/$1" | sha256sum -c --quiet
}
fetch libsais16.h include/libsais16.h 7a1521f44366afb49ca4b6e0e95e3666225c6db2e2979cf6f50cb9467dc83fa7
fetch libsais16.c src/libsais16.c e6ba7e0d418411e8692b4aed702b939ff76c88b140efe9efe2cdb407f4c23f5d
gcc -O3 -march=x86-64-v3 -shared -fPIC -fopenmp -Ilibsais -o libcpulm.so match.c ngram.c corpus_index.c count_lookup.c syntax.c context_cache.c alpha_memory.c ops.c libsais/libsais16.c -lm
