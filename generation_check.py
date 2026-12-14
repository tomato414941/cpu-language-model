"""Closed-loop generation soundness check on multi-domain held-out prefixes.

Samples continuations from the exact next-token distribution `q` scored by score.py (`temperature=1.0`, `top_k=0` by
default) on deterministic held-out prefixes from Paloma (`evaluation.TEXT`) or a `--text` file, and pairs each
continuation `y` against the exact byte-length-matched real human continuation `x` on the same prefix:

  - Primary metric (`zlib_ratio`): raw DEFLATE (`wbits=-15`, 32 KiB window, no framing header) compressibility ratio of
    `y` divided by the strictly equal-byte-length human continuation `x` from the same document. Catches repeated
    phrases, periodic loops within the continuation, and counter templates as `<< 1.0`, and off-manifold noise as
    `>> 1.0`, self-calibrated per domain without n-gram thresholds.
  - Secondary metrics (zero extra model passes during generation): closed-loop `self_bpb` (equal-weight first-half vs
    second-half `self_bpb_late_ratio`, and `self_vs_human_bpb` against paired human BPB under the exact same adaptation
    policy), open-loop `human_bpb` (using a trailing `context`-token sliding window matching `write.py` when
    `prefix_tokens + tokens > context`), `max_logprob_norm_err`, `zero_prob_targets`, `non_finite_steps`, `eos_rate`,
    `zero_byte_rate`, `mean_tokens_ratio`, `tokens_per_second`, and `peak_rss_mb`.

    python generation_check.py runs/main/points/00004.000h --data data-v2x16k
    python generation_check.py POINT --data data-v2x16k --in-context-cache --samples-out samples.jsonl
    python generation_check.py POINT --text TinyStoriesV2-GPT4-valid.txt --prompts 16 --tokens 128
"""
from __future__ import annotations

import argparse
import contextlib
from dataclasses import dataclass
import hashlib
import json
import math
import os
import resource
import sys
import time
from typing import Any, Iterator, Sequence
import zlib

import torch
from language_model_evaluation import definition, paloma

from alpha_table import (
    ALPHA_CHANNELS,
    AlphaMemoryPredictor,
    DEFAULT_ALPHA_PRIOR,
    DEFAULT_ALPHA_RATE,
    DEFAULT_ALPHA_WEIGHTS,
)
import evaluation
from in_context_cache import (
    DEFAULT_INIT_BIAS,
    DEFAULT_MAX_ORDER,
    DEFAULT_ONLINE_RATE,
    DEFAULT_POSTHOC_MAX_WEIGHT,
    InContextCachePredictor,
)
from learn import EVAL_LENGTH
from score import predictor_of
from stream import read_stories
from write import _uses_following, write_steps

DEFAULT_PROMPTS = 20
DEFAULT_PREFIX_TOKENS = 128
DEFAULT_GEN_TOKENS = 256
DEFLATE_LEVEL = 6
DEFLATE_RAW_WBITS = -15


@dataclass(frozen=True)
class Prompt:
    """A held-out prefix paired with its ground-truth continuation."""

    prompt_id: str
    category: str
    source: str
    prefix_ids: tuple[int, ...]
    human_ids: tuple[int, ...]
    human_rest_bytes: bytes


def deflate_bits(data: bytes, level: int = DEFLATE_LEVEL) -> int:
    """Compressed size in bits of `data` under raw DEFLATE (32 KiB window, no zlib/gzip framing)."""
    if not data:
        return 0
    compressor = zlib.compressobj(level=level, method=zlib.DEFLATED, wbits=DEFLATE_RAW_WBITS)
    return len(compressor.compress(data) + compressor.flush()) * 8


def deflate_bpb(data: bytes, level: int = DEFLATE_LEVEL) -> float:
    """Raw DEFLATE bits per raw byte of `data` (0.0 for empty bytes)."""
    if not data:
        return 0.0
    return deflate_bits(data, level=level) / len(data)


def token_bytes_of(tokenizer: Any, token_id: int) -> bytes:
    """Exact UTF-8 byte sequence represented by `token_id`, empty for special tokens."""
    token_bytes = getattr(tokenizer, "token_bytes", None)
    if token_bytes is not None and token_bytes[token_id] == 0:
        return b""
    encoding = getattr(tokenizer, "encoding", None)
    if encoding is not None:
        return encoding.decode_single_token_bytes(token_id)
    if token_id == tokenizer.bos:
        return b""
    return tokenizer.decode([token_id]).encode("utf-8")


def _validate_selection_args(prompts: int, prefix_tokens: int, tokens: int) -> None:
    if prompts < 1:
        raise ValueError(f"prompts must be >= 1, got {prompts}")
    if prefix_tokens < 0:
        raise ValueError(f"prefix_tokens must be >= 0, got {prefix_tokens}")
    if tokens < 1:
        raise ValueError(f"tokens must be >= 1, got {tokens}")


def _build_prompt(
    prompt_id: str,
    category: str,
    source: str,
    doc_ids: Sequence[int],
    tokenizer: Any,
    prefix_tokens: int,
    tokens: int,
) -> Prompt:
    prefix_ids = (tokenizer.bos, *doc_ids[:prefix_tokens])
    human_ids = tuple(doc_ids[prefix_tokens : prefix_tokens + tokens])
    rest_end = prefix_tokens + max(tokens * 8, tokens + 4096)
    rest_ids = doc_ids[prefix_tokens:rest_end]
    human_rest_bytes = b"".join(token_bytes_of(tokenizer, tid) for tid in rest_ids)
    return Prompt(
        prompt_id=prompt_id,
        category=category,
        source=source,
        prefix_ids=prefix_ids,
        human_ids=human_ids,
        human_rest_bytes=human_rest_bytes,
    )


def _encode_if_min_tokens(doc: str, tokenizer: Any, min_tokens: int) -> list[int] | None:
    if getattr(tokenizer, "encoding", None) is not None and len(doc.encode("utf-8")) < min_tokens:
        return None
    ids = tokenizer.encode([doc])[0]
    return ids if len(ids) >= min_tokens else None


def _doc_fingerprint(doc: str) -> bytes:
    return hashlib.sha256(doc.encode("utf-8")).digest()


def _eligible_subdomain_docs(
    paths: Sequence[os.PathLike[str] | str],
    tokenizer: Any,
    min_tokens: int,
    seen_docs: set[bytes],
) -> Iterator[list[int]]:
    for doc in paloma.documents(paths):
        ids = _encode_if_min_tokens(doc, tokenizer, min_tokens)
        if ids is None:
            continue
        digest = _doc_fingerprint(doc)
        if digest in seen_docs:
            continue
        seen_docs.add(digest)
        yield ids


def _member_prompt_iter(
    category: str,
    matched_subdomains: Sequence[tuple[str, str, Sequence[os.PathLike[str] | str]]],
    tokenizer: Any,
    prefix_tokens: int,
    tokens: int,
    seen_docs: set[bytes],
) -> Iterator[Prompt]:
    min_tokens = prefix_tokens + tokens
    sub_iters = [
        (f"{src}/{dom}", _eligible_subdomain_docs(paths, tokenizer, min_tokens, seen_docs))
        for src, dom, paths in matched_subdomains
    ]
    taken = 0
    active = list(sub_iters)
    while active:
        next_active = []
        for sub_name, doc_iter in active:
            doc_ids = next(doc_iter, None)
            if doc_ids is None:
                continue
            taken += 1
            yield _build_prompt(
                prompt_id=f"{category}:{sub_name}#{taken}",
                category=category,
                source=sub_name,
                doc_ids=doc_ids,
                tokenizer=tokenizer,
                prefix_tokens=prefix_tokens,
                tokens=tokens,
            )
            next_active.append((sub_name, doc_iter))
        active = next_active


def select_paloma_prompts(
    artifact: str | os.PathLike[str],
    tokenizer: Any,
    prompts: int = DEFAULT_PROMPTS,
    prefix_tokens: int = DEFAULT_PREFIX_TOKENS,
    tokens: int = DEFAULT_GEN_TOKENS,
) -> list[Prompt]:
    """Deterministically select `prompts` unique held-out prompts stratified across Paloma categories and members."""
    _validate_selection_args(prompts, prefix_tokens, tokens)
    files = paloma.files(artifact)
    cat_members = definition.members(evaluation.DEFINITION)
    seen_docs: set[bytes] = set()

    cat_queues: list[list[Iterator[Prompt]]] = []
    for category, members in cat_members.items():
        member_iters: list[Iterator[Prompt]] = []
        for member in members:
            src, _, one = member.partition("/")
            matched = [
                (s, d, paths)
                for (s, d), paths in files.items()
                if s == src and one in ("", d)
            ]
            if matched:
                member_iters.append(
                    _member_prompt_iter(category, matched, tokenizer, prefix_tokens, tokens, seen_docs)
                )
        if member_iters:
            cat_queues.append(member_iters)

    selected: list[Prompt] = []
    active_cats = [q for q in cat_queues if q]
    while len(selected) < prompts and active_cats:
        next_cats = []
        for member_queue in active_cats:
            if len(selected) >= prompts:
                break
            found: Prompt | None = None
            while member_queue and found is None:
                member_iter = member_queue.pop(0)
                found = next(member_iter, None)
                if found is not None:
                    member_queue.append(member_iter)
            if found is not None:
                selected.append(found)
                next_cats.append(member_queue)
        active_cats = next_cats

    if len(selected) < prompts:
        raise ValueError(
            f"found only {len(selected)} unique Paloma documents with >= {prefix_tokens + tokens} tokens, need {prompts}"
        )
    return selected


def select_text_prompts(
    path: str | os.PathLike[str],
    tokenizer: Any,
    prompts: int = DEFAULT_PROMPTS,
    prefix_tokens: int = DEFAULT_PREFIX_TOKENS,
    tokens: int = DEFAULT_GEN_TOKENS,
) -> list[Prompt]:
    """Deterministically select the first `prompts` unique eligible documents from a `<|endoftext|>`-separated file."""
    _validate_selection_args(prompts, prefix_tokens, tokens)
    min_tokens = prefix_tokens + tokens
    source_name = os.path.basename(os.fspath(path))
    selected: list[Prompt] = []
    seen_docs: set[bytes] = set()
    for doc in read_stories(path):
        ids = _encode_if_min_tokens(doc, tokenizer, min_tokens)
        if ids is None:
            continue
        digest = _doc_fingerprint(doc)
        if digest in seen_docs:
            continue
        seen_docs.add(digest)
        selected.append(
            _build_prompt(
                prompt_id=f"text:{source_name}#{len(selected) + 1}",
                category="text",
                source=source_name,
                doc_ids=ids,
                tokenizer=tokenizer,
                prefix_tokens=prefix_tokens,
                tokens=tokens,
            )
        )
        if len(selected) >= prompts:
            break
    if len(selected) < prompts:
        raise ValueError(
            f"found only {len(selected)} unique documents in {source_name} with >= {min_tokens} tokens, need {prompts}"
        )
    return selected


def _step_nll_and_diagnostics(log_probs: torch.Tensor, target: int) -> tuple[float, float, bool, bool]:
    if torch.isnan(log_probs).any() or torch.isposinf(log_probs).any():
        return float("inf"), float("inf"), False, True
    lse = float(torch.logsumexp(log_probs.double(), dim=-1).item())
    if not math.isfinite(lse):
        return float("inf"), float("inf"), False, True
    norm_err = abs(lse)
    lp_target = float(log_probs[target].item())
    if math.isinf(lp_target) and lp_target < 0:
        return float("inf"), norm_err, True, False
    if not math.isfinite(lp_target):
        return float("inf"), norm_err, False, True
    return -(lp_target - lse), norm_err, False, False


def _call_predictor(predictor: Any, x: torch.Tensor, start: int, n_prefix: int, prompt_only_following: bool) -> torch.Tensor:
    if prompt_only_following and _uses_following(predictor):
        following = torch.full_like(x, -1)
        known = max(0, min(x.shape[1] - 1, n_prefix - 1 - start))
        following[0, :known] = x[0, 1 : known + 1]
        return predictor(x, following=following)[0].float()
    return predictor(x)[0].float()


@torch.no_grad()
def _score_open_loop(
    predictor: Any,
    prefix_ids: Sequence[int],
    target_ids: Sequence[int],
    context: int = EVAL_LENGTH,
    *,
    prompt_only_following: bool = False,
) -> tuple[list[float], float, int, int]:
    if not prefix_ids:
        raise ValueError("prefix_ids must be non-empty")
    if not target_ids:
        return [], 0.0, 0, 0
    full = [*prefix_ids, *target_ids]
    n_prefix = len(prefix_ids)
    nlls: list[float] = []
    max_norm_err = 0.0
    zero_prob_targets = 0
    non_finite_steps = 0

    batched_end = min(len(full), context + 1)
    if n_prefix < batched_end:
        x = torch.tensor([full[: batched_end - 1]], dtype=torch.long)
        log_probs = _call_predictor(predictor, x, 0, n_prefix, prompt_only_following)
        for t_idx in range(n_prefix, batched_end):
            nll, err, is_zero, is_nf = _step_nll_and_diagnostics(log_probs[t_idx - 1], full[t_idx])
            nlls.append(nll)
            max_norm_err = max(max_norm_err, err)
            zero_prob_targets += int(is_zero)
            non_finite_steps += int(is_nf)

    for t_idx in range(max(n_prefix, batched_end), len(full)):
        start = t_idx - context
        x = torch.tensor([full[start:t_idx]], dtype=torch.long)
        log_probs = _call_predictor(predictor, x, start, n_prefix, prompt_only_following)[-1]
        nll, err, is_zero, is_nf = _step_nll_and_diagnostics(log_probs, full[t_idx])
        nlls.append(nll)
        max_norm_err = max(max_norm_err, err)
        zero_prob_targets += int(is_zero)
        non_finite_steps += int(is_nf)

    return nlls, max_norm_err, zero_prob_targets, non_finite_steps


def _bpb(nats: float, n_bytes: int) -> float | None:
    if n_bytes <= 0 or not math.isfinite(nats):
        return None
    return nats / (math.log(2) * n_bytes)


def _ratio(num: float | None, den: float | None) -> float | None:
    if num is None or den is None or not math.isfinite(num) or not math.isfinite(den) or den <= 0.0:
        return None
    return num / den


def _half_bpbs(nlls: Sequence[float], tok_bytes: Sequence[bytes]) -> tuple[float | None, float | None]:
    if len(nlls) < 2:
        return None, None
    mid = len(nlls) // 2
    first_bytes = sum(len(b) for b in tok_bytes[:mid])
    second_bytes = sum(len(b) for b in tok_bytes[mid:])
    first = _bpb(sum(nlls[:mid]), first_bytes)
    second = _bpb(sum(nlls[mid:]), second_bytes)
    if first is None or second is None:
        return None, None
    return first, second


def _weighted_half_summary(
    records: Sequence[dict[str, Any]],
    first_key: str,
    second_key: str,
    weight_key: str,
) -> tuple[float | None, float | None, float | None]:
    weight_sum = 0.0
    first_sum = 0.0
    second_sum = 0.0
    for r in records:
        f_val = r[first_key]
        s_val = r[second_key]
        w = r[weight_key]
        if f_val is not None and s_val is not None and w > 0:
            weight_sum += w
            first_sum += w * f_val
            second_sum += w * s_val
    if weight_sum <= 0.0:
        return None, None, None
    first_avg = first_sum / weight_sum
    second_avg = second_sum / weight_sum
    return first_avg, second_avg, _ratio(second_avg, first_avg)


def _aggregate_records(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    gen_tokens = sum(r["gen_tokens"] for r in records)
    gen_bytes = sum(r["gen_bytes"] for r in records)
    human_bytes = sum(r["human_bytes"] for r in records)
    eos_rate = sum(1 for r in records if r["hit_eos"]) / n if n else 0.0
    zero_byte_rate = sum(1 for r in records if r["gen_bytes"] == 0) / n if n else 0.0
    mean_tokens_ratio = sum(r["gen_tokens"] / r["max_tokens"] for r in records) / n if n else 0.0

    paired_gen_bits = 0
    paired_human_bits = 0
    paired_matched_bytes = 0
    zlib_paired_prompts = 0
    zlib_truncated_prompts = 0
    gen_full_bits = 0
    gen_full_bytes = 0
    human_full_bits = 0
    human_full_bytes = 0
    prompt_ratios: list[float] = []

    human_nats = 0.0
    human_prompt_only_nats = 0.0
    gen_nats = 0.0

    paired_bpb_self_nats = 0.0
    paired_bpb_self_bytes = 0
    paired_bpb_human_nats = 0.0
    paired_bpb_human_bytes = 0

    max_norm_err = 0.0
    zero_prob_targets = 0
    non_finite_steps = 0

    for r in records:
        max_norm_err = max(max_norm_err, r["max_logprob_norm_err"])
        zero_prob_targets += r["zero_prob_targets"]
        non_finite_steps += r["non_finite_steps"]

        human_nats += r["_human_nats"]
        human_prompt_only_nats += r["_human_paired_nats"]
        human_full_bits += r["_human_deflate_bits"]
        human_full_bytes += r["human_bytes"]

        gen_nats += r["_gen_nats"]
        if r["gen_bytes"] > 0:
            gen_full_bits += r["_gen_deflate_bits"]
            gen_full_bytes += r["gen_bytes"]

        if r["human_matched_bytes"] > 0:
            zlib_paired_prompts += 1
            if r["gen_bytes"] > r["human_matched_bytes"]:
                zlib_truncated_prompts += 1
            paired_gen_bits += r["_gen_matched_deflate_bits"]
            paired_human_bits += r["_human_matched_deflate_bits"]
            paired_matched_bytes += r["human_matched_bytes"]
            if r["zlib_ratio"] is not None:
                prompt_ratios.append(r["zlib_ratio"])

        if r["self_bpb"] is not None and r["human_prompt_only_bpb"] is not None:
            paired_bpb_self_nats += r["_gen_nats"]
            paired_bpb_self_bytes += r["gen_bytes"]
            paired_bpb_human_nats += r["_human_paired_nats"]
            paired_bpb_human_bytes += r["human_bytes"]

    gen_dbpb = gen_full_bits / gen_full_bytes if gen_full_bytes > 0 else None
    gen_matched_dbpb = paired_gen_bits / paired_matched_bytes if paired_matched_bytes > 0 else None
    human_dbpb = human_full_bits / human_full_bytes if human_full_bytes > 0 else None
    human_matched_dbpb = paired_human_bits / paired_matched_bytes if paired_matched_bytes > 0 else None
    zlib_ratio = _ratio(gen_matched_dbpb, human_matched_dbpb)

    human_bpb = _bpb(human_nats, human_bytes)
    human_prompt_only_bpb = _bpb(human_prompt_only_nats, human_bytes)
    _, _, human_late_ratio = _weighted_half_summary(
        records, "_human_first_bpb", "_human_second_bpb", "human_bytes"
    )

    self_bpb = _bpb(gen_nats, gen_bytes)
    self_first_bpb, self_second_bpb, self_late_ratio = _weighted_half_summary(
        records, "self_bpb_first_half", "self_bpb_second_half", "gen_bytes"
    )
    paired_self_bpb = _bpb(paired_bpb_self_nats, paired_bpb_self_bytes)
    paired_human_bpb = _bpb(paired_bpb_human_nats, paired_bpb_human_bytes)

    return {
        "prompts": n,
        "gen_tokens": gen_tokens,
        "gen_bytes": gen_bytes,
        "human_bytes": human_bytes,
        "eos_rate": eos_rate,
        "zero_byte_rate": zero_byte_rate,
        "mean_tokens_ratio": mean_tokens_ratio,
        "zlib_paired_prompts": zlib_paired_prompts,
        "zlib_truncated_prompts": zlib_truncated_prompts,
        "gen_deflate_bpb": gen_dbpb,
        "gen_matched_deflate_bpb": gen_matched_dbpb,
        "human_deflate_bpb": human_dbpb,
        "human_matched_deflate_bpb": human_matched_dbpb,
        "zlib_ratio": zlib_ratio,
        "zlib_ratio_min": min(prompt_ratios) if prompt_ratios else None,
        "zlib_ratio_max": max(prompt_ratios) if prompt_ratios else None,
        "human_bpb": human_bpb,
        "human_prompt_only_bpb": human_prompt_only_bpb,
        "human_bpb_late_ratio": human_late_ratio,
        "self_bpb": self_bpb,
        "self_bpb_first_half": self_first_bpb,
        "self_bpb_second_half": self_second_bpb,
        "self_bpb_late_ratio": self_late_ratio,
        "self_vs_human_bpb": _ratio(paired_self_bpb, paired_human_bpb),
        "max_logprob_norm_err": max_norm_err if math.isfinite(max_norm_err) else None,
        "zero_prob_targets": zero_prob_targets,
        "non_finite_steps": non_finite_steps,
    }


def _strip_internal(record: dict[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in record.items() if not k.startswith("_")}
    if isinstance(out.get("max_logprob_norm_err"), float) and not math.isfinite(out["max_logprob_norm_err"]):
        out["max_logprob_norm_err"] = None
    return out


@torch.no_grad()
def evaluate_prompts(
    predictor: Any,
    tokenizer: Any,
    prompts: Sequence[Prompt],
    *,
    tokens: int = DEFAULT_GEN_TOKENS,
    context: int = EVAL_LENGTH,
    temperature: float = 1.0,
    top_k: int = 0,
    seed: int = 0,
    cached: bool = True,
    keep_samples: bool = False,
) -> dict[str, Any]:
    """Run paired open-loop and closed-loop generation checks over `prompts`."""
    if not prompts:
        raise ValueError("prompts must be non-empty")
    if tokens < 1:
        raise ValueError(f"tokens must be >= 1, got {tokens}")
    if context < 1:
        raise ValueError(f"context must be >= 1, got {context}")
    if temperature < 0.0:
        raise ValueError(f"temperature must be >= 0, got {temperature}")
    if top_k < 0:
        raise ValueError(f"top_k must be >= 0, got {top_k}")
    vocab = getattr(tokenizer, "vocab", None)
    if vocab is not None and top_k > vocab:
        raise ValueError(f"top_k ({top_k}) exceeds vocabulary size ({vocab})")

    start_time = time.time()
    gen_elapsed = 0.0
    raw_records: list[dict[str, Any]] = []
    adaptive = _uses_following(predictor)

    for idx, prompt in enumerate(prompts):
        human_nlls, open_norm_err, open_zero_prob, open_non_finite = _score_open_loop(
            predictor, prompt.prefix_ids, prompt.human_ids, context=context, prompt_only_following=False
        )
        if adaptive:
            human_paired_nlls, paired_norm_err, paired_zero_prob, paired_non_finite = _score_open_loop(
                predictor, prompt.prefix_ids, prompt.human_ids, context=context, prompt_only_following=True
            )
            open_norm_err = max(open_norm_err, paired_norm_err)
            open_zero_prob += paired_zero_prob
            open_non_finite += paired_non_finite
        else:
            human_paired_nlls = human_nlls

        human_tok_bytes = [token_bytes_of(tokenizer, tid) for tid in prompt.human_ids]
        human_bytes_raw = b"".join(human_tok_bytes)
        human_nats = sum(human_nlls)
        human_paired_nats = sum(human_paired_nlls)
        h_first_bpb, h_second_bpb = _half_bpbs(human_nlls, human_tok_bytes)
        human_full_bits = deflate_bits(human_bytes_raw)

        gen_ids: list[int] = []
        gen_nlls: list[float] = []
        gen_tok_bytes: list[bytes] = []
        gen_norm_err = 0.0
        gen_zero_prob = 0
        gen_non_finite = 0
        hit_eos = False

        rng = torch.Generator().manual_seed(seed + idx)
        gen_start = time.time()
        try:
            for tok, log_probs in write_steps(
                predictor,
                prompt.prefix_ids,
                tokens,
                context=context,
                temperature=temperature,
                top_k=top_k,
                generator=rng,
                cached=cached,
            ):
                nll, err, is_zero, is_nf = _step_nll_and_diagnostics(log_probs, tok)
                gen_norm_err = max(gen_norm_err, err)
                gen_zero_prob += int(is_zero)
                gen_non_finite += int(is_nf)
                if tok == tokenizer.bos:
                    hit_eos = True
                    break
                gen_ids.append(tok)
                gen_nlls.append(nll)
                gen_tok_bytes.append(token_bytes_of(tokenizer, tok))
        except ValueError as err:
            if "non-finite" not in str(err):
                raise
            gen_norm_err = float("inf")
            gen_non_finite += 1
        gen_elapsed += time.time() - gen_start

        gen_bytes_raw = b"".join(gen_tok_bytes)
        gen_nats = sum(gen_nlls)
        s_first_bpb, s_second_bpb = _half_bpbs(gen_nlls, gen_tok_bytes)

        matched_len = min(len(gen_bytes_raw), len(prompt.human_rest_bytes))
        gen_matched_raw = gen_bytes_raw[:matched_len]
        human_matched_raw = prompt.human_rest_bytes[:matched_len]
        gen_full_def_bits = deflate_bits(gen_bytes_raw)
        gen_matched_def_bits = deflate_bits(gen_matched_raw)
        human_matched_def_bits = deflate_bits(human_matched_raw)

        g_dbpb = gen_full_def_bits / len(gen_bytes_raw) if gen_bytes_raw else None
        g_matched_dbpb = gen_matched_def_bits / matched_len if matched_len > 0 else None
        h_matched_dbpb = human_matched_def_bits / matched_len if matched_len > 0 else None
        p_zlib_ratio = _ratio(g_matched_dbpb, h_matched_dbpb)

        h_bpb = _bpb(human_nats, len(human_bytes_raw))
        h_prompt_only_bpb = _bpb(human_paired_nats, len(human_bytes_raw))
        s_bpb = _bpb(gen_nats, len(gen_bytes_raw))

        rec: dict[str, Any] = {
            "prompt_id": prompt.prompt_id,
            "category": prompt.category,
            "source": prompt.source,
            "max_tokens": tokens,
            "gen_tokens": len(gen_ids),
            "gen_bytes": len(gen_bytes_raw),
            "human_bytes": len(human_bytes_raw),
            "human_matched_bytes": matched_len,
            "hit_eos": hit_eos,
            "gen_deflate_bpb": g_dbpb,
            "gen_matched_deflate_bpb": g_matched_dbpb,
            "human_deflate_bpb": human_full_bits / len(human_bytes_raw) if human_bytes_raw else None,
            "human_matched_deflate_bpb": h_matched_dbpb,
            "zlib_ratio": p_zlib_ratio,
            "human_bpb": h_bpb,
            "human_prompt_only_bpb": h_prompt_only_bpb,
            "self_bpb": s_bpb,
            "self_bpb_first_half": s_first_bpb,
            "self_bpb_second_half": s_second_bpb,
            "self_bpb_late_ratio": _ratio(s_second_bpb, s_first_bpb),
            "self_vs_human_bpb": _ratio(s_bpb, h_prompt_only_bpb),
            "max_logprob_norm_err": max(open_norm_err, gen_norm_err),
            "zero_prob_targets": open_zero_prob + gen_zero_prob,
            "non_finite_steps": open_non_finite + gen_non_finite,
            "_human_nats": human_nats,
            "_human_paired_nats": human_paired_nats,
            "_human_first_bpb": h_first_bpb,
            "_human_second_bpb": h_second_bpb,
            "_human_deflate_bits": human_full_bits,
            "_gen_nats": gen_nats,
            "_gen_deflate_bits": gen_full_def_bits,
            "_gen_matched_deflate_bits": gen_matched_def_bits,
            "_human_matched_deflate_bits": human_matched_def_bits,
        }
        if keep_samples:
            prefix_body = (
                prompt.prefix_ids[1:]
                if prompt.prefix_ids and prompt.prefix_ids[0] == tokenizer.bos
                else prompt.prefix_ids
            )
            rec["prefix_text"] = b"".join(token_bytes_of(tokenizer, tid) for tid in prefix_body).decode(
                "utf-8", errors="replace"
            )
            rec["human_text"] = human_bytes_raw.decode("utf-8", errors="replace")
            rec["gen_text"] = gen_bytes_raw.decode("utf-8", errors="replace")
            rec["gen_ids"] = list(gen_ids)
        raw_records.append(rec)

    summary = _aggregate_records(raw_records)
    categories_seen = list(dict.fromkeys(r["category"] for r in raw_records))
    by_category = {
        cat: _aggregate_records([r for r in raw_records if r["category"] == cat])
        for cat in categories_seen
    }

    total_elapsed = time.time() - start_time
    total_gen_tokens = summary["gen_tokens"]
    summary["tokens_per_second"] = total_gen_tokens / max(gen_elapsed, 1e-9)
    summary["seconds_generate"] = gen_elapsed
    summary["seconds_total"] = total_elapsed
    summary["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
    summary["temperature"] = temperature
    summary["top_k"] = top_k
    summary["seed"] = seed
    summary["tokens"] = tokens
    summary["context"] = context

    return {
        "summary": summary,
        "by_category": by_category,
        "per_prompt": [_strip_internal(r) for r in raw_records],
    }


def _round_summary(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {
            k: (round(v, 6) if k == "max_logprob_norm_err" and isinstance(v, float) and math.isfinite(v)
                else _round_summary(v))
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [_round_summary(x) for x in obj]
    if isinstance(obj, float):
        return round(obj, 4) if math.isfinite(obj) else None
    return obj


def _check_full_vocab_parts(parts: Sequence[Any], beside: Sequence[Any]) -> None:
    for item in (*parts, *beside):
        if not callable(getattr(item, "log_probs", None)):
            name = getattr(item, "name", type(item).__name__)
            raise ValueError(f"predictor component {name!r} does not implement full-vocabulary log_probs")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("point")
    parser.add_argument("--data", default="data", help="data directory holding tokenizer and Paloma text artifact")
    parser.add_argument("--paloma", default=None, help=f"Paloma artifact directory (default: DATA/{evaluation.TEXT})")
    parser.add_argument("--text", default=None, metavar="FILE",
                        help="use documents from a <|endoftext|>-separated text file instead of Paloma")
    parser.add_argument("--prompts", type=int, default=DEFAULT_PROMPTS, help="number of held-out prefixes")
    parser.add_argument("--prefix-tokens", type=int, default=DEFAULT_PREFIX_TOKENS, help="prefix length in tokens")
    parser.add_argument("--tokens", type=int, default=DEFAULT_GEN_TOKENS, help="max continuation tokens to generate")
    parser.add_argument("--temperature", type=float, default=1.0, help="sampling temperature (1.0 matches BPB)")
    parser.add_argument("--top-k", type=int, default=0, help="top-k truncation (0 disables truncation)")
    parser.add_argument("--seed", type=int, default=0, help="base RNG seed")
    parser.add_argument("--context", type=int, default=EVAL_LENGTH,
                        help="max context window in tokens (uses trailing sliding window matching write.py when exceeded)")
    parser.add_argument("--model-alone", action="store_true", help="evaluate the model without its parts")
    parser.add_argument("--parts", nargs="*", default=None, help="evaluate with only these parts")
    parser.add_argument("--online", type=float, default=0.0,
                        help="online mixture learning rate (parts.OnlineMixture)")
    parser.add_argument("--continuous-caches", type=float, nargs="*", default=[],
                        help="continuous cache sharpnesses (parts.continuous_cache)")
    parser.add_argument("--continuous-cache-prior", type=float, default=0.1,
                        help="continuous cache starting weight")
    parser.add_argument("--corpus-indexes", nargs="+", default=[], metavar="DIRECTORY",
                        help="local corpus index directories (remote NAME@HOST:PORT servers lack full-vocab log_probs)")
    parser.add_argument("--corpus-index-prior", type=float, default=0.05, help="corpus index starting weight")
    parser.add_argument("--corpus-index-lowest", type=int, default=1, help="lowest corpus index order")
    parser.add_argument("--corpus-index-discount", type=float, default=0.75, help="corpus index discount (must be > 0)")
    parser.add_argument("--count-table", default=None, metavar="DIRECTORY",
                        help="override the COUNT table directory recorded in the point")
    parser.add_argument("--in-context-cache", action="store_true",
                        help="mix predictions with causal in-context higher-order suffix continuations")
    parser.add_argument("--in-context-cache-order", type=int, default=None,
                        help=f"longest in-context suffix length (default: {DEFAULT_MAX_ORDER}, or gates file)")
    parser.add_argument("--in-context-cache-max-weight", type=float, default=None,
                        help=f"upper bound on in-context cache weight (default: {DEFAULT_POSTHOC_MAX_WEIGHT:g}, or gates file)")
    parser.add_argument("--in-context-cache-rate", type=float, default=None,
                        help=f"online log-odds learning rate for in-context cache; 0 for static "
                             f"(default: {DEFAULT_ONLINE_RATE:g}, or gates file)")
    parser.add_argument("--in-context-cache-bias", type=float, default=None,
                        help=f"initial log-odds bias for in-context cache at each document start "
                             f"(default: {DEFAULT_INIT_BIAS:g}, or gates file)")
    parser.add_argument("--in-context-cache-gates", default=None, metavar="FILE",
                        help="JSON file of fitted in-context cache gate weights (enables --in-context-cache)")
    parser.add_argument("--alpha-table", default=None, metavar="DIRECTORY",
                        help="directory of a compact 5-order alpha-normalized memory table (alpha_table.py)")
    parser.add_argument("--alpha-prior", type=float, default=None,
                        help=f"initial alpha memory gate weight at each document start (default: {DEFAULT_ALPHA_PRIOR:g})")
    parser.add_argument("--alpha-rate", type=float, default=None,
                        help=f"online log-odds learning rate for alpha memory gate; 0 for static (default: {DEFAULT_ALPHA_RATE:g})")
    parser.add_argument("--alpha-weights", type=float, nargs="+", default=None, metavar="FLOAT",
                        help=f"{ALPHA_CHANNELS} per-channel alpha memory mixture weights (default: {list(DEFAULT_ALPHA_WEIGHTS)})")
    parser.add_argument("--recompute", action="store_true",
                        help="recompute the full prefix at each step instead of KV-caching")
    parser.add_argument("--out", default=None, metavar="FILE",
                        help="write full JSON report (summary, by_category, per_prompt) to FILE")
    parser.add_argument("--samples-out", default=None, metavar="FILE",
                        help="write per-prompt JSONL including decoded prefix, human, and generated text")
    args = parser.parse_args()

    if args.paloma and args.text:
        parser.error("--paloma and --text are mutually exclusive")
    if args.out and args.samples_out and os.path.realpath(args.out) == os.path.realpath(args.samples_out):
        parser.error("--out and --samples-out must be different paths")
    if any("@" in entry for entry in args.corpus_indexes):
        parser.error("remote corpus index servers (NAME@HOST:PORT) do not support full-vocabulary generation")
    if args.corpus_indexes and not (0.0 < args.corpus_index_discount < 1.0):
        parser.error("--corpus-index-discount must be in (0, 1) for finite full-vocabulary log-probabilities")
    if (
        args.in_context_cache_order is not None
        or args.in_context_cache_max_weight is not None
        or args.in_context_cache_rate is not None
        or args.in_context_cache_bias is not None
    ) and not (args.in_context_cache or args.in_context_cache_gates):
        parser.error(
            "--in-context-cache-order, --in-context-cache-max-weight, --in-context-cache-rate, "
            "and --in-context-cache-bias require --in-context-cache or --in-context-cache-gates"
        )
    if (args.alpha_prior is not None or args.alpha_rate is not None or args.alpha_weights is not None) and not args.alpha_table:
        parser.error("--alpha-prior, --alpha-rate, and --alpha-weights require --alpha-table")
    if args.alpha_weights is not None and len(args.alpha_weights) != ALPHA_CHANNELS:
        parser.error(f"--alpha-weights expects exactly {ALPHA_CHANNELS} floats, got {len(args.alpha_weights)}")

    with contextlib.redirect_stdout(sys.stderr):
        load_start = time.time()
        saved, predictor, parts, tokenizer, beside = predictor_of(
            args.point,
            args.data,
            [] if args.model_alone else args.parts,
            args.online,
            args.continuous_caches,
            args.continuous_cache_prior,
            args.corpus_indexes,
            args.corpus_index_prior,
            args.corpus_index_lowest,
            args.corpus_index_discount,
            count_table=args.count_table,
            in_context_cache=args.in_context_cache,
            in_context_cache_order=args.in_context_cache_order,
            in_context_cache_max_weight=args.in_context_cache_max_weight,
            in_context_cache_gates=args.in_context_cache_gates,
            in_context_cache_rate=args.in_context_cache_rate,
            in_context_cache_bias=args.in_context_cache_bias,
            alpha_table=args.alpha_table,
            alpha_prior=args.alpha_prior,
            alpha_rate=args.alpha_rate,
            alpha_weights=args.alpha_weights,
        )
        _check_full_vocab_parts(parts, beside)
        seconds_to_load = time.time() - load_start

        if args.text:
            prompts = select_text_prompts(args.text, tokenizer, args.prompts, args.prefix_tokens, args.tokens)
            prompt_source = os.path.basename(args.text)
        else:
            artifact = args.paloma or os.path.join(args.data, evaluation.TEXT)
            prompts = select_paloma_prompts(artifact, tokenizer, args.prompts, args.prefix_tokens, args.tokens)
            prompt_source = os.path.basename(os.path.normpath(artifact))

        report = evaluate_prompts(
            predictor,
            tokenizer,
            prompts,
            tokens=args.tokens,
            context=args.context,
            temperature=args.temperature,
            top_k=args.top_k,
            seed=args.seed,
            cached=not args.recompute,
            keep_samples=bool(args.samples_out),
        )

    alpha_pred = predictor if isinstance(predictor, AlphaMemoryPredictor) else None
    ic_candidate = alpha_pred.base if alpha_pred is not None else predictor
    ic_pred = ic_candidate if isinstance(ic_candidate, InContextCachePredictor) else None
    ic_meta = {}
    if ic_pred is not None:
        gt = ic_pred.gate_table
        ic_meta = {
            "in_context_cache_order": gt.max_order,
            "in_context_cache_max_weight": gt.max_weight,
            "in_context_cache_rate": gt.rate,
            "in_context_cache_bias": gt.init_bias,
        }
    alpha_meta = {}
    if alpha_pred is not None:
        ag = alpha_pred.gate
        alpha_meta = {
            "alpha_table": os.path.basename(os.path.normpath(args.alpha_table)),
            "alpha_prior": ag.prior,
            "alpha_rate": ag.rate,
        }

    report["meta"] = {
        "point": os.path.basename(os.path.normpath(args.point)),
        "hours": round(saved["hours"], 3),
        "model": saved["kind"],
        "parts": [p.name for p in parts],
        "prompt_source": prompt_source,
        "prefix_tokens": args.prefix_tokens,
        "in_context_cache": ic_pred is not None,
        **ic_meta,
        **alpha_meta,
        "seconds_to_load": round(seconds_to_load, 2),
    }

    if args.samples_out:
        out_dir = os.path.dirname(args.samples_out)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.samples_out, "w", encoding="utf-8") as f:
            for item in report["per_prompt"]:
                f.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")

    if args.out:
        out_dir = os.path.dirname(args.out)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False, allow_nan=False)
            f.write("\n")

    compact = _round_summary(
        {
            "meta": report["meta"],
            "summary": report["summary"],
            "by_category": {
                cat: {
                    "prompts": vals["prompts"],
                    "zlib_ratio": vals["zlib_ratio"],
                    "zlib_ratio_min": vals["zlib_ratio_min"],
                    "human_bpb": vals["human_bpb"],
                    "self_bpb": vals["self_bpb"],
                    "self_bpb_late_ratio": vals["self_bpb_late_ratio"],
                    "eos_rate": vals["eos_rate"],
                }
                for cat, vals in report["by_category"].items()
            },
        }
    )
    print(json.dumps(compact, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
