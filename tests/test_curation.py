import gc
import json
import random
import subprocess
import sys

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

import curation
import learn
from curation import PRESETS, BloomDeduplicator, DocumentFilter, FilterStats, QualityRule, audit_source, rejection_reason
from helpers import PARAGRAPH, QUESTION, told
from learn import MixSchedule
from stream import Documents, source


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
    [VALID_PROSE, VALID_PYTHON, VALID_C, VALID_LATEX_MATH],
    ids=["prose", "python", "c", "latex-math"],
)
def test_presets_keep_valid_prose_code_and_math(preset_name, text):
    assert rejection_reason(text, PRESETS[preset_name]) is None


@pytest.mark.parametrize("preset_name", sorted(PRESETS))
def test_presets_drop_each_junk_category_with_expected_reason(preset_name):
    rule = PRESETS[preset_name]
    rng = random.Random(12345)
    random_noise = "".join(chr(rng.randint(33, 126)) for _ in range(512))

    assert rejection_reason("", rule) == "too_short"
    assert rejection_reason("   \n\t  ", rule) == "too_short"
    assert rejection_reason("short stub", rule) == "too_short"
    assert rejection_reason("====----****####||||++++~~~~!!!!" * 10, rule) == "low_alnum"
    assert rejection_reason("Click here to subscribe to our newsletter\n" * 12, rule) == "repeated_lines"
    assert rejection_reason("buy the best widget online right now " * 12, rule) == "repeated_ngrams"
    assert rejection_reason("a" * 500, rule) == "compression"
    assert rejection_reason(random_noise, rule) == "compression"


def test_quality_rule_boundary_defaults_disable_checks_and_invalid_values_raise():
    rng = random.Random(7)
    random_noise = "".join(chr(rng.randint(33, 126)) for _ in range(512))

    assert rejection_reason("", QualityRule()) is None
    assert rejection_reason("a" * 500, QualityRule(min_zlib_ratio=0.0, max_zlib_ratio=1.0)) is None
    assert rejection_reason(random_noise, QualityRule(min_zlib_ratio=0.1, max_zlib_ratio=1.0)) is None
    assert rejection_reason("a" * 500, QualityRule(min_zlib_ratio=0.0, max_zlib_ratio=0.9)) is None

    for kwargs in (
        dict(min_chars=-1),
        dict(min_alnum_ratio=-0.1),
        dict(min_alnum_ratio=1.1),
        dict(max_repeated_line_ratio=1.5),
        dict(max_repeated_4gram_ratio=-0.2),
        dict(min_zlib_ratio=0.6, max_zlib_ratio=0.4),
        dict(min_4gram_words=3),
        dict(min_zlib_bytes=-1),
        dict(zlib_prefix_bytes=0),
    ):
        with pytest.raises(ValueError):
            QualityRule(**kwargs)


def test_bloom_deduplicator_catches_normalized_duplicates_is_bounded_and_deterministic():
    first = BloomDeduplicator(bits=1 << 16, k=4)
    second = BloomDeduplicator(bits=1 << 16, k=4)
    initial_bytes = first.memory_bytes
    assert initial_bytes == (1 << 16) // 8

    assert not first.seen_or_add("Hello   World!\nSecond line.")
    assert "  hello world! second   line. " in first
    assert first.seen_or_add("  HELLO\tWorld!\n\nsecond line. ")
    assert not first.seen_or_add("A completely distinct document about orbital mechanics.")

    sequence = [f"Document number {i % 200} with text body {i % 200}" for i in range(600)]
    results_a = [first.seen_or_add(doc) for doc in sequence]
    # replay on a fresh instance from the same prefix
    second.seen_or_add("Hello World! Second line.")
    second.seen_or_add("A completely distinct document about orbital mechanics.")
    results_b = [second.seen_or_add(doc) for doc in sequence]
    assert results_a == results_b
    assert first.memory_bytes == initial_bytes

    for bad_bits in (0, 4, 12, -16, True):
        with pytest.raises(ValueError):
            BloomDeduplicator(bits=bad_bits)
    for bad_k in (0, -1, False):
        with pytest.raises(ValueError):
            BloomDeduplicator(bits=64, k=bad_k)


def test_document_filter_tracks_stats_and_skips_dedup_for_quality_rejected_docs():
    flt = DocumentFilter.from_preset("basic", bits=1 << 16)
    assert flt.filter(VALID_PROSE) is True
    assert flt.filter(VALID_PROSE.upper()) is False
    assert flt.filter("tiny") is False
    assert flt.filter("====----****####" * 10) is False

    assert flt.stats == FilterStats(seen=4, kept=1, dropped={"duplicate": 1, "too_short": 1, "low_alnum": 1})
    assert flt.stats.keep_rate == pytest.approx(0.25)
    assert "tiny" not in flt.deduplicator

    with pytest.raises(ValueError):
        DocumentFilter.from_preset("no-such-preset")


def test_documents_runs_leave_out_before_keep_and_replays_deterministically(tmp_path, monkeypatch):
    clean_a = f"First clean document: {VALID_PROSE}"
    clean_b = f"Second clean document: {VALID_PYTHON}"
    clean_c = f"Third clean document: {VALID_C}"
    overlap_q = f"Question copied verbatim: {QUESTION} {VALID_PROSE}"
    overlap_p = f"quoted\n{PARAGRAPH}\n{VALID_PROSE}"
    texts = [clean_a, overlap_q, "tiny", clean_a, clean_b, overlap_p, clean_c]

    (tmp_path / "finemath-4plus").mkdir()
    pq.write_table(pa.table({"text": texts}), tmp_path / "finemath-4plus" / "train-0.parquet")
    told(tmp_path, monkeypatch, [QUESTION], [PARAGRAPH])

    # Single-process (many=False): keep must never see overlapping documents
    seen_single = []
    stream_single = source(tmp_path, "finemath-4plus", keep=lambda text: (seen_single.append(text), True)[1])
    assert list(stream_single.once()) == [clean_a, "tiny", clean_a, clean_b, clean_c]
    assert overlap_q not in seen_single and overlap_p not in seen_single

    # Multi-process / batched (many=True): keep must still never see overlapping documents
    seen_many = []
    stream_many = source(tmp_path, "finemath-4plus", workers=2, keep=lambda text: (seen_many.append(text), True)[1])
    assert list(stream_many.once()) == [clean_a, "tiny", clean_a, clean_b, clean_c]
    assert overlap_q not in seen_many and overlap_p not in seen_many

    # Full run with DocumentFilter + epoch wraparound + deterministic resume via skip
    full = source(tmp_path, "finemath-4plus", keep=DocumentFilter.from_preset("basic", bits=1 << 14))
    taken = full.take(5)
    assert taken == [clean_a, clean_b, clean_c, clean_a, clean_b]
    assert full.consumed == 5

    resumed = source(tmp_path, "finemath-4plus", skip=2, keep=DocumentFilter.from_preset("basic", bits=1 << 14))
    assert resumed.consumed == 2
    assert resumed.take(3) == taken[2:]
    assert resumed.consumed == 5

    # Rejecting every document raises rather than looping forever
    empty = Documents(["file"], lambda _: iter(["tiny", "also tiny"]), keep=DocumentFilter.from_preset("basic"))
    with pytest.raises(RuntimeError):
        next(empty)


def test_curation_audit_excludes_eval_overlap_and_prints_json_summary(tmp_path, monkeypatch, capsys):
    overlap_doc = f"Leaked question: {QUESTION} {VALID_PROSE}"
    docs = [
        overlap_doc,
        VALID_PROSE,
        VALID_PROSE.lower(),
        VALID_PYTHON,
        "too short",
        "====----****####||||++++~~~~" * 10,
        "Subscribe now to get updates\n" * 10,
    ]
    (tmp_path / "finemath-4plus").mkdir()
    pq.write_table(pa.table({"text": docs}), tmp_path / "finemath-4plus" / "train-0.parquet")
    told(tmp_path, monkeypatch, [QUESTION])

    report = audit_source(str(tmp_path), "finemath-4plus", documents=100, preset="basic", samples=2)
    assert report["source"] == "finemath-4plus"
    assert report["preset"] == "basic"
    assert report["seen"] == 6  # overlap_doc was excluded before curation
    assert report["kept"] == 2
    assert report["dropped"] == {"duplicate": 1, "too_short": 1, "low_alnum": 1, "repeated_lines": 1}
    assert report["docs_per_sec"] > 0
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

    with pytest.raises(SystemExit):
        curation.main(["audit", "--data", str(tmp_path), "--sources", "finemath-4plus", "--documents", "0"])


def test_mix_schedule_phase_transitions_and_validation():
    single = MixSchedule.build([("fineweb-edu", 2), ("common-pile", 1)])
    assert [single.phase_for(p) for p in (-0.1, 0.0, 0.5, 1.0, 1.5)] == [0, 0, 0, 0, 0]
    assert single.all_sources() == ["fineweb-edu", "common-pile"]

    two = MixSchedule.build(
        [("fineweb-edu", 2), ("finemath-4plus", 1)],
        [("finemath-4plus", 2), ("common-pile", 3)],
        final_mix_share=0.25,
    )
    assert two.phase_for(0.0) == 0
    assert two.phase_for(0.749999) == 0
    assert two.phase_for(0.75) == 1
    assert two.phase_for(1.0) == 1
    assert two.mix_for(0) == (("fineweb-edu", 2), ("finemath-4plus", 1))
    assert two.mix_for(1) == (("finemath-4plus", 2), ("common-pile", 3))
    assert two.all_sources() == ["fineweb-edu", "finemath-4plus", "common-pile"]

    for bad_call in (
        lambda: MixSchedule(()),
        lambda: MixSchedule(((0.2, (("a", 1),)),)),
        lambda: MixSchedule(((0.0, (("a", 1),)), (0.5, (("b", 1),)), (0.5, (("c", 1),)))),
        lambda: MixSchedule(((0.0, (("a", 0),)),)),
        lambda: MixSchedule.build([("a", 1)], None, 0.2),
        lambda: MixSchedule.build([("a", 1)], [("b", 1)], 0.0),
        lambda: MixSchedule.build([("a", 1)], [("b", 1)], 1.0),
        lambda: MixSchedule.build([("a", 1)], [("b", 1)], -0.1),
    ):
        with pytest.raises(ValueError):
            bad_call()


@pytest.mark.parametrize(
    "flags",
    [
        ["--final-mix", "finemath-4plus:1"],
        ["--final-mix", "finemath-4plus:1", "--final-mix-share", "0.2"],
        ["--final-mix", "finemath-4plus:1", "--decay-over", "10"],
        ["--final-mix", "finemath-4plus:1", "--decay-over", "10", "--final-mix-share", "0"],
        ["--final-mix", "finemath-4plus:1", "--decay-over", "10", "--final-mix-share", "1.0"],
        ["--final-mix", "finemath-4plus:1", "--decay-over", "10", "--final-mix-share", "-0.1"],
        ["--final-mix", "finemath-4plus:1", "--decay-over", "0", "--final-mix-share", "0.2"],
        ["--final-mix-share", "0.2"],
        ["--final-mix-share", "0.2", "--decay-over", "10"],
        ["--final-mix-share", "-0.2"],
        ["--curate", "invalid"],
    ],
)
def test_learn_cli_rejects_invalid_curation_and_final_mix_flags(flags, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("learn.py accepted invalid flags and began the run")

    monkeypatch.setattr(sys, "argv", ["learn.py", *flags])
    monkeypatch.setattr(learn.os, "makedirs", refuse)
    with pytest.raises(SystemExit):
        learn.main()


class _ByteTokenizer:
    vocab = 512
    bos = 0
    token_bytes = [0] + [1] * 511

    def encode(self, texts, bos=False):
        return [([0] if bos else []) + [(b % 511) + 1 for b in text.encode("utf-8")] for text in texts]


def test_learn_end_to_end_curate_mix_switch_and_phase1_resume(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "run"

    def make_source(name, docs):
        directory = data_dir / name
        directory.mkdir(parents=True)
        pq.write_table(pa.table({"text": docs}), directory / "train-0.parquet")

    make_source(
        "finemath-4plus",
        [
            f"Leaked {QUESTION} {VALID_PROSE}",
            "tiny",
            f"Math one: {VALID_LATEX_MATH}",
            f"Math one: {VALID_LATEX_MATH}",
            f"Math two: {VALID_PROSE}",
            f"Math three: {VALID_PYTHON}",
        ],
    )
    make_source(
        "infiwebmath-4plus",
        [
            "====----****####||||" * 10,
            f"Shared one: {VALID_PROSE}",
            f"Shared two: {VALID_C}",
            f"Shared three: {VALID_LATEX_MATH}",
        ],
    )
    make_source(
        "cosmopedia-v2",
        [
            "Repeated nav link line\n" * 12,
            f"Late one: {VALID_PYTHON}",
            f"Late two: {VALID_C}",
            f"Late three: {VALID_PROSE}",
        ],
    )
    told(data_dir, monkeypatch, [QUESTION])

    tiny_recipe = {
        **learn.RECIPES["ours"],
        "batch": 1,
        "length": 16,
        "accumulation": 2,
    }
    monkeypatch.setitem(learn.RECIPES, "ours", tiny_recipe)
    monkeypatch.setattr(learn.Tokenizer, "load", lambda path: _ByteTokenizer())
    monkeypatch.setattr(learn.olmes_measure, "check", lambda selection: None)

    clock = {"now": 1_000.0}

    def fake_time():
        clock["now"] += 900.0  # each update() calls time() twice -> +0.25h per update
        return clock["now"]

    monkeypatch.setattr(learn.time, "time", fake_time)

    opened = []
    real_source = learn.source

    def tracked_source(data, name, skip=0, whole=False, workers=0, keep=None):
        opened.append((name, skip))
        return real_source(data, name, skip=skip, whole=whole, workers=workers, keep=keep)

    monkeypatch.setattr(learn, "source", tracked_source)

    base_argv = [
        "learn.py",
        "--out", str(out_dir),
        "--data", str(data_dir),
        "--model", "ours",
        "--layers", "1",
        "--width", "32",
        "--mix", "finemath-4plus:1", "infiwebmath-4plus:1",
        "--final-mix", "infiwebmath-4plus:1", "cosmopedia-v2:1",
        "--final-mix-share", "0.5",
        "--decay-over", "2.0",
        "--curate", "basic",
        "--eval-at", "100",
        "--log-steps", "1",
        "--checkpoint-minutes", "100000",
        "--points-only",
    ]

    # Run 1: 0.0h -> 1.5h (phase 0 for 4 steps [0..1.0h], switch at 1.0h, phase 1 for 2 steps [1.0..1.5h])
    monkeypatch.setattr(sys, "argv", [*base_argv, "--until", "1.5"])
    try:
        learn.main()
    finally:
        gc.enable()

    assert opened == [("finemath-4plus", 0), ("infiwebmath-4plus", 0), ("cosmopedia-v2", 0)]
    events = [json.loads(line) for line in (out_dir / "log.jsonl").read_text().splitlines()]
    switches = [e for e in events if e["event"] == "mix_switch"]
    assert len(switches) == 1
    assert switches[0] == {
        "event": "mix_switch",
        "step": 4,
        "hours": 1.0,
        "phase": 1,
        "mix": ["infiwebmath-4plus:1", "cosmopedia-v2:1"],
    }
    stops = [e for e in events if e["event"] == "stop"]
    assert len(stops) == 1 and "curate_stats" in stops[0]
    assert set(stops[0]["curate_stats"]) == {"finemath-4plus", "infiwebmath-4plus", "cosmopedia-v2"}
    assert stops[0]["curate_stats"]["finemath-4plus"] == {
        "seen": 2,  # overlap doc was excluded before curation saw it
        "kept": 1,
        "keep_rate": 0.5,
        "dropped": {"too_short": 1},
    }
    assert stops[0]["curate_stats"]["infiwebmath-4plus"]["dropped"].get("low_alnum", 0) >= 1
    assert stops[0]["curate_stats"]["cosmopedia-v2"]["dropped"].get("repeated_lines", 0) >= 1

    saved_before_resume = torch.load(out_dir / "checkpoint.pt", weights_only=False)
    consumed_phase1_start = dict(saved_before_resume["state"]["consumed"])
    assert set(consumed_phase1_start) == {"finemath-4plus", "infiwebmath-4plus", "cosmopedia-v2"}
    assert all(count > 0 for count in consumed_phase1_start.values())

    # Run 2: resume from 1.5h -> 2.0h (already in phase 1 -> must NOT open finemath-4plus or emit mix_switch)
    opened.clear()
    monkeypatch.setattr(sys, "argv", [*base_argv, "--until", "2.0"])
    try:
        learn.main()
    finally:
        gc.enable()

    assert opened == [
        ("infiwebmath-4plus", consumed_phase1_start["infiwebmath-4plus"]),
        ("cosmopedia-v2", consumed_phase1_start["cosmopedia-v2"]),
    ]
    events_after = [json.loads(line) for line in (out_dir / "log.jsonl").read_text().splitlines()]
    assert len([e for e in events_after if e["event"] == "mix_switch"]) == 1

    saved_after_resume = torch.load(out_dir / "checkpoint.pt", weights_only=False)
    consumed_final = saved_after_resume["state"]["consumed"]
    assert consumed_final["finemath-4plus"] == consumed_phase1_start["finemath-4plus"]
    assert consumed_final["infiwebmath-4plus"] >= consumed_phase1_start["infiwebmath-4plus"]
    assert consumed_final["cosmopedia-v2"] >= consumed_phase1_start["cosmopedia-v2"]
