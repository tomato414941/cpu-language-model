"""CPU-only document quality filtering, bounded-memory deduplication, and shard auditing.

This module has no PyTorch dependency and implements general-purpose per-document quality checks
paired with a fixed-memory Bloom deduplicator.

    python curation.py audit --data data --sources fineweb-edu finemath-4plus --documents 5000 --preset basic
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import re
import struct
import time
import zlib
from dataclasses import dataclass, field

_NON_ALNUM_RE = re.compile(r"[\W_]+")
DEFAULT_BLOOM_BITS = 1 << 24  # 2 MiB per source


@dataclass(frozen=True)
class QualityRule:
    """Pure per-document CPU quality thresholds.

    Thresholds set to their boundary defaults (min_* = 0 / 0.0, max_* = 1.0) disable the check.
    """

    min_chars: int = 0
    min_alnum_ratio: float = 0.0
    max_repeated_line_ratio: float = 1.0
    max_repeated_4gram_ratio: float = 1.0
    min_zlib_ratio: float = 0.0
    max_zlib_ratio: float = 1.0
    min_4gram_words: int = 16
    min_zlib_bytes: int = 256
    zlib_prefix_bytes: int = 8192

    def __post_init__(self) -> None:
        if self.min_chars < 0:
            raise ValueError("min_chars must be >= 0")
        for name in (
            "min_alnum_ratio",
            "max_repeated_line_ratio",
            "max_repeated_4gram_ratio",
            "min_zlib_ratio",
            "max_zlib_ratio",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or not (0.0 <= value <= 1.0):
                raise ValueError(f"{name} must be finite and in [0.0, 1.0]")
        if self.min_zlib_ratio > 0.0 and self.max_zlib_ratio < 1.0 and self.min_zlib_ratio > self.max_zlib_ratio:
            raise ValueError("min_zlib_ratio must not exceed max_zlib_ratio")
        if self.min_4gram_words < 4:
            raise ValueError("min_4gram_words must be >= 4")
        if self.min_zlib_bytes < 0:
            raise ValueError("min_zlib_bytes must be >= 0")
        if self.zlib_prefix_bytes <= 0:
            raise ValueError("zlib_prefix_bytes must be > 0")


PRESETS: dict[str, QualityRule] = {
    "basic": QualityRule(
        min_chars=64,
        min_alnum_ratio=0.25,
        max_repeated_line_ratio=0.50,
        max_repeated_4gram_ratio=0.35,
        min_zlib_ratio=0.12,
        max_zlib_ratio=0.88,
    ),
    "strict": QualityRule(
        min_chars=128,
        min_alnum_ratio=0.32,
        max_repeated_line_ratio=0.35,
        max_repeated_4gram_ratio=0.25,
        min_zlib_ratio=0.18,
        max_zlib_ratio=0.82,
    ),
}


@dataclass
class FilterStats:
    """Cumulative document filtering counters."""

    seen: int = 0
    kept: int = 0
    dropped: dict[str, int] = field(default_factory=dict)

    @property
    def keep_rate(self) -> float:
        return self.kept / self.seen if self.seen else 0.0

    def to_dict(self) -> dict[str, object]:
        return {
            "seen": self.seen,
            "kept": self.kept,
            "keep_rate": round(self.keep_rate, 4),
            "dropped": dict(self.dropped),
        }


def rejection_reason(text: str, rule: QualityRule) -> str | None:
    """Return the first failing quality reason for `text` under `rule`, or None if kept."""
    if rule.min_chars > 0 and len(text.strip()) < rule.min_chars:
        return "too_short"

    if rule.min_alnum_ratio > 0.0:
        total = len(text)
        if total == 0:
            return "low_alnum"
        alnum = len(_NON_ALNUM_RE.sub("", text))
        if (alnum / total) < rule.min_alnum_ratio:
            return "low_alnum"

    if rule.max_repeated_line_ratio < 1.0:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if len(lines) >= 2:
            repeated = len(lines) - len(set(lines))
            if (repeated / len(lines)) > rule.max_repeated_line_ratio:
                return "repeated_lines"

    if rule.max_repeated_4gram_ratio < 1.0:
        words = text.lower().split()
        if len(words) >= rule.min_4gram_words:
            total_grams = len(words) - 3
            unique_grams = len(set(zip(words, words[1:], words[2:], words[3:])))
            if ((total_grams - unique_grams) / total_grams) > rule.max_repeated_4gram_ratio:
                return "repeated_ngrams"

    if rule.min_zlib_ratio > 0.0 or rule.max_zlib_ratio < 1.0:
        raw = text[:rule.zlib_prefix_bytes].encode("utf-8")[:rule.zlib_prefix_bytes]
        if raw:
            ratio = len(zlib.compress(raw, level=1)) / len(raw)
            if rule.min_zlib_ratio > 0.0 and ratio < rule.min_zlib_ratio:
                return "compression"
            if rule.max_zlib_ratio < 1.0 and len(raw) >= rule.min_zlib_bytes and ratio > rule.max_zlib_ratio:
                return "compression"

    return None


class BloomDeduplicator:
    """Fixed-memory deterministic Bloom filter over whitespace-normalized lowercased documents."""

    def __init__(self, bits: int = DEFAULT_BLOOM_BITS, k: int = 4) -> None:
        if isinstance(bits, bool) or not isinstance(bits, int) or bits < 8 or (bits & (bits - 1)) != 0:
            raise ValueError("bits must be a power of two >= 8")
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError("k must be an integer >= 1")
        self.bits = bits
        self.k = k
        self._mask = bits - 1
        self._array = bytearray(bits >> 3)

    @property
    def memory_bytes(self) -> int:
        return len(self._array)

    @staticmethod
    def _digest_pair(text: str) -> tuple[int, int]:
        normalized = " ".join(text.lower().split()).encode("utf-8")
        digest = hashlib.blake2b(normalized, digest_size=16).digest()
        h1, h2 = struct.unpack("<QQ", digest)
        return h1, h2 | 1

    def __contains__(self, text: str) -> bool:
        h1, step = self._digest_pair(text)
        array = self._array
        mask = self._mask
        for i in range(self.k):
            pos = (h1 + i * step) & mask
            if not (array[pos >> 3] & (1 << (pos & 7))):
                return False
        return True

    def seen_or_add(self, text: str) -> bool:
        """Return True if `text` was likely seen before; otherwise insert it and return False."""
        h1, step = self._digest_pair(text)
        array = self._array
        mask = self._mask
        seen = True
        for i in range(self.k):
            pos = (h1 + i * step) & mask
            byte_index = pos >> 3
            flag = 1 << (pos & 7)
            if not (array[byte_index] & flag):
                seen = False
                array[byte_index] |= flag
        return seen

    def clear(self) -> None:
        self._array = bytearray(self.bits >> 3)


class DocumentFilter:
    """Stateful per-stream filter combining a QualityRule, optional BloomDeduplicator, and FilterStats."""

    def __init__(
        self,
        rule: QualityRule | None = None,
        deduplicator: BloomDeduplicator | None = None,
    ) -> None:
        self.rule = rule
        self.deduplicator = deduplicator
        self.stats = FilterStats()

    @classmethod
    def from_preset(
        cls,
        name: str,
        *,
        deduplicate: bool = True,
        bits: int = DEFAULT_BLOOM_BITS,
        k: int = 4,
    ) -> "DocumentFilter":
        if name not in PRESETS:
            raise ValueError(f"unknown curation preset {name!r}; expected one of {sorted(PRESETS)}")
        return cls(rule=PRESETS[name], deduplicator=BloomDeduplicator(bits=bits, k=k) if deduplicate else None)

    def reject(self, text: str) -> str | None:
        """Evaluate `text`, update stats, and return the rejection reason or None if kept."""
        self.stats.seen += 1
        if self.rule is not None:
            reason = rejection_reason(text, self.rule)
            if reason is not None:
                self.stats.dropped[reason] = self.stats.dropped.get(reason, 0) + 1
                return reason
        if self.deduplicator is not None and self.deduplicator.seen_or_add(text):
            self.stats.dropped["duplicate"] = self.stats.dropped.get("duplicate", 0) + 1
            return "duplicate"
        self.stats.kept += 1
        return None

    def filter(self, text: str) -> bool:
        """Return True to keep `text`, False to drop it."""
        return self.reject(text) is None

    __call__ = filter

    def reset_epoch(self) -> None:
        """Reset per-epoch deduplication state when an endless document stream wraps around."""
        if self.deduplicator is not None:
            self.deduplicator.clear()


def audit_source(
    data: str,
    name: str,
    documents: int,
    preset: str = "basic",
    samples: int = 0,
    sample_chars: int = 200,
    workers: int = 0,
) -> dict[str, object]:
    """Audit the first `documents` overlap-excluded documents of `name` under `preset`."""
    if documents <= 0:
        raise ValueError("documents must be > 0")
    if samples < 0:
        raise ValueError("samples must be >= 0")
    import stream  # lazy import so curation.py keeps zero PyTorch dependency at import time

    doc_filter = DocumentFilter.from_preset(preset)
    collected: dict[str, list[str]] = {}
    start = time.perf_counter()
    for text in itertools.islice(stream.source(data, name, workers=workers).once(), documents):
        reason = doc_filter.reject(text)
        if reason is not None and samples > 0:
            bucket = collected.setdefault(reason, [])
            if len(bucket) < samples:
                bucket.append(text[:sample_chars])
    elapsed = max(time.perf_counter() - start, 1e-9)
    report: dict[str, object] = {
        "source": name,
        "preset": preset,
        **doc_filter.stats.to_dict(),
        "docs_per_sec": round(doc_filter.stats.seen / elapsed, 1),
    }
    if samples > 0:
        report["samples"] = collected
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest="command", required=True)
    audit = subparsers.add_parser("audit", help="measure curation drop rates on overlap-excluded sources")
    audit.add_argument("--data", default="data", help="data directory containing sources and overlap artifact")
    audit.add_argument("--sources", nargs="+", required=True, help="source names to audit")
    audit.add_argument("--documents", type=int, default=10_000, help="documents to audit per source")
    audit.add_argument("--preset", choices=sorted(PRESETS), default="basic", help="curation preset")
    audit.add_argument("--samples", type=int, default=0, help="truncated rejected snippets to include per reason")
    audit.add_argument("--workers", type=int, default=0, help="overlap-check worker processes (0: in-process)")
    args = parser.parse_args(argv)
    if args.documents <= 0:
        parser.error("--documents must be > 0")
    if args.samples < 0:
        parser.error("--samples must be >= 0")
    if args.workers < 0:
        parser.error("--workers must be >= 0")
    for name in args.sources:
        report = audit_source(args.data, name, args.documents, args.preset, args.samples, workers=args.workers)
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
