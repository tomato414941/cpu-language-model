import json
import math
import random
import subprocess
import sys

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import curation
from curation import (
    PRESETS,
    BloomDeduplicator,
    DocumentFilter,
    FilterStats,
    QualityRule,
    audit_documents,
    audit_source,
    rejection_reason,
)
from helpers import QUESTION, told


VALID_PROSE = (
    "Photosynthesis is the biological process by which plants, algae, and certain bacteria "
    "convert sunlight into chemical energy stored in carbohydrates. Inside chloroplasts, "
    "chlorophyll absorbs red and blue wavelengths to drive water splitting and carbon fixation."
)

VALID_PYTHON = '''def binary_search(items, target):
    lo, hi = 0, len(items) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if items[mid] == target:
            return mid
        if items[mid] < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1
'''

VALID_C = '''#include <stdio.h>

int gcd(int a, int b) {
    while (b != 0) {
        int tmp = a % b;
        a = b;
        b = tmp;
    }
    return a;
}

int main(void) {
    for (int i = 1; i <= 10; i++) {
        printf("%d\\n", gcd(i * 12, 18));
    }
    return 0;
}
'''

VALID_LATEX_MATH = r'''\begin{theorem}
For every continuous function $f: [a, b] \to \mathbb{R}$ differentiable on $(a, b)$,
there exists $c \in (a, b)$ such that
\[
f'(c) = \frac{f(b) - f(a)}{b - a}.
\]
\end{theorem}
\begin{proof}
Apply Rolle's theorem to $g(x) = f(x) - \frac{f(b) - f(a)}{b - a}(x - a)$ on $[a, b]$.
\end{proof}
'''

VALID_MATH_EXERCISES = "\n".join([
    "1. Find the derivative of the function f(x) = x^2 + 3x",
    "2. Find the derivative of the function f(x) = 2x^3 - 5x + 1",
    "3. Find the derivative of the function f(x) = sin(x) + cos(x)",
    "4. Find the derivative of the function f(x) = e^(2x) - ln(x)",
    "5. Find the derivative of the function f(x) = (x^2 + 1) / (x - 3)",
    "6. Find the derivative of the function f(x) = sqrt(4x + 7)",
    "7. Find the derivative of the function f(x) = x^4 - 6x^2 + 9",
    "8. Find the derivative of the function f(x) = tan(3x) + sec(x)",
    "9. Find the derivative of the function f(x) = x * e^(-x)",
    "10. Find the derivative of the function f(x) = ln(x^2 + 4)",
])

VALID_MULTI_BLOCK_LATEX = r'''\begin{proof}
Let $A$ be a symmetric positive-definite matrix of dimension $n \times n$ and let $b \in \mathbb{R}^n$.
Consider the quadratic objective function
\[
J(x) = \frac{1}{2} x^\top A x - b^\top x.
\]
Computing the gradient with respect to $x$ yields the linear optimality condition
\[
\nabla J(x) = A x - b = 0.
\]
Since $A$ admits a Cholesky factorization $A = L L^\top$ with lower triangular $L$, we rewrite the system as
\[
L y = b, \qquad L^\top x = y.
\]
Evaluating the objective at any perturbed vector $x^* + h$ gives the exact expansion
\[
J(x^* + h) = J(x^*) + \frac{1}{2} h^\top A h.
\]
Because $A$ is strictly positive-definite, every nonzero displacement $h$ satisfies
\[
h^\top A h = \| L^\top h \|_2^2 > 0.
\]
Therefore $x^* = A^{-1} b$ is the unique global minimizer satisfying
\[
J(x^*) = -\frac{1}{2} b^\top A^{-1} b.
\]
\end{proof}
'''

VALID_PLAY_DIALOGUE = '''HAMLET.
The air bites shrewdly; it is very cold outside the battlements tonight.
HORATIO.
It is a nipping and an eager air that blows across the harbor walls.
HAMLET.
What hour now do the sentinels call from the eastern watchtower?
HORATIO.
I think it lacks of twelve, though the bells have not yet sounded.
HAMLET.
No, it is struck already; listen to the trumpets and the kettle-drums below.
HORATIO.
Indeed, I heard it not; then it draws near the season wherein the spirit walked.
HAMLET.
What does this mean, my lord, that the king keeps wassail through the night?
HORATIO.
It is a custom more honored in the breach than the observance across this realm.
'''

VALID_ALLMAN_CSHARP = '''using System;
using System.Collections.Generic;

namespace Geometry
{
    public sealed class Polygon
    {
        private readonly List<double> _sides;

        public Polygon(IEnumerable<double> sides)
        {
            _sides = new List<double>(sides);
        }

        public double Perimeter()
        {
            double total = 0.0;
            foreach (double side in _sides)
            {
                if (side > 0.0)
                {
                    total += side;
                }
            }
            return total;
        }
    }
}
'''

VALID_JAPANESE = (
    "光合成は植物や藻類および一部の細菌が太陽光のエネルギーを利用して二酸化炭素と水から有機物を合成する重要な生命活動である。"
    "葉緑体に含まれるクロロフィルは赤色光と青色光を効率よく吸収し、電子伝達系を通じて化学エネルギーを蓄え、カルビン回路で糖を生成する。"
    "この過程で放出される酸素は地球上の好気性生物の呼吸を支えている。"
)

VALID_RUSSIAN = (
    "Фотосинтез представляет собой фундаментальный биохимический процесс, в ходе которого растения, водоросли и некоторые "
    "бактерии преобразуют энергию солнечного света в химическую энергию органических соединений. Внутри хлоропластов "
    "пигмент хлорофилл поглощает излучение синей и красной областей спектра, обеспечивая синтез углеводов и выделение кислорода."
)


def test_importing_curation_does_not_import_torch():
    result = subprocess.run(
        [sys.executable, "-c", "import sys, curation; assert 'torch' not in sys.modules"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("preset_name", sorted(PRESETS))
@pytest.mark.parametrize(
    "text",
    [
        VALID_PROSE,
        VALID_PYTHON,
        VALID_C,
        VALID_LATEX_MATH,
        VALID_MATH_EXERCISES,
        VALID_MULTI_BLOCK_LATEX,
        VALID_PLAY_DIALOGUE,
        VALID_ALLMAN_CSHARP,
        VALID_JAPANESE,
        VALID_RUSSIAN,
    ],
    ids=[
        "prose",
        "python",
        "c",
        "latex-math",
        "math-exercises",
        "multi-block-latex",
        "play-dialogue",
        "allman-csharp",
        "japanese",
        "russian",
    ],
)
def test_presets_keep_valid_prose_code_math_and_multilingual_text(preset_name, text):
    assert len(VALID_JAPANESE.encode("utf-8")) >= 300
    assert len(VALID_RUSSIAN.encode("utf-8")) >= 300
    assert rejection_reason(text, PRESETS[preset_name]) is None


def _high_entropy_utf8(seed: int, length: int) -> str:
    rng = random.Random(seed)
    ranges = ((0x30, 0x7A), (0x00C0, 0x07FF), (0x0800, 0xD7FF), (0x10000, 0x10FFFF))
    chars = []
    while len(chars) < length:
        lo, hi = rng.choice(ranges)
        ch = chr(rng.randint(lo, hi))
        if ch.isalnum():
            chars.append(ch)
    return "".join(chars)


@pytest.mark.parametrize("preset_name", sorted(PRESETS))
def test_presets_drop_each_junk_category_with_expected_reason(preset_name):
    rule = PRESETS[preset_name]
    random_noise = _high_entropy_utf8(12345, 700)

    assert rejection_reason("", rule) == "too_short"
    assert rejection_reason("   \n\t  ", rule) == "too_short"
    assert rejection_reason("short stub", rule) == "too_short"
    assert rejection_reason("====----****####||||++++~~~~!!!!" * 10, rule) == "low_alnum"
    assert rejection_reason("Click here to subscribe to our newsletter\n" * 12, rule) == "repeated_lines"
    assert rejection_reason("buy the best widget online right now " * 12, rule) == "repeated_ngrams"
    assert rejection_reason("a" * 500, rule) == "compression"
    assert rejection_reason(random_noise, rule) == "compression"


def test_quality_rule_bounds_min_zlib_bytes_and_max_inspect_chars():
    short_noise = _high_entropy_utf8(7, 200)
    long_noise = _high_entropy_utf8(7, 700)
    assert 256 < len(short_noise.encode("utf-8")) < 1024
    assert len(long_noise.encode("utf-8")) >= 1024

    assert QualityRule().min_zlib_bytes == 1024
    assert rejection_reason(short_noise, PRESETS["basic"]) is None
    assert rejection_reason(long_noise, PRESETS["basic"]) == "compression"

    clean_prefix = "\n".join(
        f"Record {i} from observatory {i * 7 + 1} measured signal {i * 13 + 3} at altitude {i * 17 + 5} "
        f"with sensor {i * 23 + 7} reading {i * 29 + 11} under protocol {i * 31 + 13}."
        for i in range(600)
    )
    huge_doc = clean_prefix + "\n" + ("====----****####||||" * 100_000)
    assert len(clean_prefix) > QualityRule().max_inspect_chars
    assert rejection_reason(huge_doc, PRESETS["basic"]) is None

    assert rejection_reason("", QualityRule()) is None
    assert rejection_reason("a" * 500, QualityRule(min_zlib_ratio=0.0, max_zlib_ratio=1.0)) is None
    assert rejection_reason(long_noise, QualityRule(min_zlib_ratio=0.1, max_zlib_ratio=1.0)) is None
    assert rejection_reason("a" * 500, QualityRule(min_zlib_ratio=0.0, max_zlib_ratio=0.9)) is None

    for kwargs in (
        dict(min_chars=-1),
        dict(min_alnum_ratio=-0.1),
        dict(min_alnum_ratio=1.1),
        dict(max_repeated_line_ratio=1.5),
        dict(max_repeated_ngram_ratio=-0.2),
        dict(ngram_size=0),
        dict(ngram_size=True),
        dict(ngram_size=8, min_ngram_words=7),
        dict(min_ngram_words=False),
        dict(min_zlib_ratio=0.6, max_zlib_ratio=0.4),
        dict(min_zlib_bytes=-1),
        dict(zlib_prefix_bytes=0),
        dict(max_inspect_chars=0),
    ):
        with pytest.raises(ValueError):
            QualityRule(**kwargs)


def test_bloom_deduplicator_catches_normalized_duplicates_tracks_fp_rate_and_handles_large_docs():
    first = BloomDeduplicator(bits=1 << 16, k=4)
    second = BloomDeduplicator(bits=1 << 16, k=4)
    initial_bytes = first.memory_bytes
    assert initial_bytes == (1 << 16) // 8
    assert first.items_added == 0
    assert first.estimated_fp_rate == 0.0

    assert not first.seen_or_add("Hello   World!\nSecond line.")
    assert first.items_added == 1
    assert first.seen_or_add("  HELLO\tWorld!\n\nsecond line. ")
    assert first.items_added == 1
    assert not first.seen_or_add("A completely distinct document about orbital mechanics.")
    assert first.items_added == 2
    expected_fp = (1.0 - math.exp(-4 * 2 / (1 << 16))) ** 4
    assert first.estimated_fp_rate == pytest.approx(expected_fp)

    boundary_base = ("alpha " * 10922) + "boundaryword" + ("   \n\t  ") + ("omega " * 10922)
    boundary_variant = "  " + ("ALPHA\t" * 10922) + "BOUNDARYWORD " + ("OMEGA\n" * 10922) + "  "
    assert len(boundary_base) > 131_072
    assert not first.seen_or_add(boundary_base)
    assert first.seen_or_add(boundary_variant)

    sequence = [f"Document number {i % 200} with text body {i % 200}" for i in range(600)]
    results_a = [first.seen_or_add(doc) for doc in sequence]
    second.seen_or_add("Hello World! Second line.")
    second.seen_or_add("A completely distinct document about orbital mechanics.")
    second.seen_or_add(boundary_base)
    results_b = [second.seen_or_add(doc) for doc in sequence]
    assert results_a == results_b
    assert first.memory_bytes == initial_bytes

    first.clear()
    assert first.items_added == 0
    assert first.estimated_fp_rate == 0.0
    assert not first.seen_or_add("Hello World! Second line.")

    for bad_bits in (0, 4, 12, -16, True):
        with pytest.raises(ValueError):
            BloomDeduplicator(bits=bad_bits)
    for bad_k in (0, -1, False):
        with pytest.raises(ValueError):
            BloomDeduplicator(bits=64, k=bad_k)


def test_document_filter_tracks_stats_summary_and_skips_dedup_for_quality_rejected_docs():
    dedup = BloomDeduplicator(bits=1 << 10, k=4)
    flt = DocumentFilter(rule=PRESETS["basic"], deduplicator=dedup)
    assert flt.filter(VALID_PROSE) is True
    assert flt.filter(VALID_PROSE.upper()) is False
    assert flt.filter("tiny") is False
    assert flt.filter("====----****####" * 10) is False

    assert flt.stats == FilterStats(seen=4, kept=1, dropped={"duplicate": 1, "too_short": 1, "low_alnum": 1})
    assert flt.stats.keep_rate == pytest.approx(0.25)
    assert dedup.items_added == 1
    assert flt.summary() == {
        "seen": 4,
        "kept": 1,
        "keep_rate": 0.25,
        "dropped": {"duplicate": 1, "too_short": 1, "low_alnum": 1},
        "bloom_fp_rate": round(dedup.estimated_fp_rate, 6),
    }

    relaxed = DocumentFilter(rule=QualityRule(), deduplicator=dedup)
    assert relaxed.filter("tiny") is True
    assert relaxed.filter(VALID_PROSE) is False

    no_dedup = DocumentFilter.from_preset("basic", deduplicate=False)
    assert no_dedup.filter(VALID_PROSE) is True
    assert "bloom_fp_rate" not in no_dedup.summary()

    with pytest.raises(ValueError):
        DocumentFilter.from_preset("no-such-preset")


def test_audit_documents_and_audit_source_report_rates_fp_and_exclude_eval_overlap(tmp_path, monkeypatch, capsys):
    overlap_doc = f"Leaked question: {QUESTION} {VALID_PROSE}"
    clean_docs = [
        VALID_PROSE,
        VALID_PROSE.lower(),
        VALID_PYTHON,
        "too short",
        "====----****####||||++++~~~~" * 10,
        "Subscribe now to get updates\n" * 10,
    ]
    pure_report = audit_documents(clean_docs, preset="basic", samples=2)
    assert pure_report["preset"] == "basic"
    assert pure_report["seen"] == 6
    assert pure_report["kept"] == 2
    assert pure_report["dropped"] == {"duplicate": 1, "too_short": 1, "low_alnum": 1, "repeated_lines": 1}
    assert pure_report["bloom_fp_rate"] >= 0.0
    assert pure_report["docs_per_sec"] > 0
    assert pure_report["filter_docs_per_sec"] > 0
    assert set(pure_report["samples"]) == {"duplicate", "too_short", "low_alnum", "repeated_lines"}

    (tmp_path / "finemath-4plus").mkdir()
    pq.write_table(pa.table({"text": [overlap_doc, *clean_docs]}), tmp_path / "finemath-4plus" / "train-0.parquet")
    told(tmp_path, monkeypatch, [QUESTION])

    report = audit_source(str(tmp_path), "finemath-4plus", documents=100, preset="basic", samples=2)
    assert report["source"] == "finemath-4plus"
    assert report["preset"] == "basic"
    assert report["seen"] == 6
    assert report["kept"] == 2
    assert report["dropped"] == {"duplicate": 1, "too_short": 1, "low_alnum": 1, "repeated_lines": 1}
    assert report["bloom_fp_rate"] >= 0.0
    assert report["docs_per_sec"] > 0
    assert report["filter_docs_per_sec"] > 0
    assert set(report["samples"]) == {"duplicate", "too_short", "low_alnum", "repeated_lines"}
    assert all(QUESTION not in snippet for snippets in report["samples"].values() for snippet in snippets)

    curation.main([
        "audit",
        "--data", str(tmp_path),
        "--sources", "finemath-4plus",
        "--documents", "100",
        "--preset", "basic",
        "--samples", "1",
    ])
    parsed = json.loads(capsys.readouterr().out.strip())
    assert parsed["seen"] == 6 and parsed["kept"] == 2 and "samples" in parsed
    assert parsed["filter_docs_per_sec"] > 0 and "bloom_fp_rate" in parsed

    with pytest.raises(SystemExit) as exc:
        curation.main(["audit", "--data", str(tmp_path), "--sources", "finemath-4plus", "--documents", "0"])
    assert exc.value.code == 2
    assert "--documents" in capsys.readouterr().err
