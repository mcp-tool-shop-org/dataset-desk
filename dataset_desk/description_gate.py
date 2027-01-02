"""Model-free description gate, sibling selector, and blind review-worksheet builder for the dataset desk.

Implements the exact Revision 3 acceptance tests and pinned arithmetic shared with the EmbeddingGemma 2 multimodal
experiment harness (experiments/embeddinggemma-2/design-multimodal.md §2a & §6).

Core acceptance rules (stdlib only; no extra degrees of freedom):
A description fails if:
1. It echoes its prompt:
   - equals the record's generation prompt, or sits inside it;
   - shares a contiguous run of 6 or more words with the prompt;
   - 90% or more of its words appear in the prompt;
   - 80% or more of its content words appear in the prompt;
2. It wraps `canon.subject`: the words of the record's `canon.subject`, when there are 4 or more, appear as a
   contiguous slice of the description's words;
3. It is too short: fewer than 8 words, or fewer than 5 content words;
4. It duplicates another description in the pool: for any pair across the whole pool,
   `"".join(words(a)) == "".join(words(b))`, or a Jaccard of 0.85 or more between the two content-word sets;
5. It is too long for SigLIP2: more than 64 tokens, counted as
   `len(tokenizer(s.lower(), padding=False, truncation=False)["input_ids"])` on the cached
   `siglip2-so400m-patch14-384` tokenizer, special tokens included (computed via a separate function that imports the
   tokenizer lazily; a record whose token count was not computed is marked "unchecked" and cannot be marked as passing).

Pinned arithmetic:
- Words are `re.findall(r"\\w+", s.lower())`.
- A content word is a word not in the committed stopword list (`stopwords.txt`), whose sha256 is exposed by the gate.
- A share is the number of the description's words (counting repeats) that occur anywhere in the prompt, over the
  description's word count; the same for content words.
- Contiguous runs, and the `canon.subject` slice, are matched on these word sequences.
- Pool exact duplicates compare `"".join(words(a)) == "".join(words(b))`; near duplicates compare content-word set
  Jaccard `>= 0.85` across every pair in the pool.
"""

from __future__ import annotations

import bisect
import json
import math
import os
import pathlib
import re
from collections import Counter
from typing import Any, Callable

from dataset_desk.assets import _png_prompt_meta, project_asset, sha256_file  # noqa: F401
from dataset_desk.caption_rules import (  # noqa: F401
    CAPTION_RULES_FILENAME,
    KNOWN_MULTIMODAL_POOLS,
    STOPWORDS,
    STOPWORDS_PATH,
    STOPWORDS_SHA256,
    CaptionRules,
    ClassCaptionRule,
    _as_str_tuple,
    _build_caption_rules,
    _config_display_label,
    _json_line_map,
    coerce_caption_rules,
    load_caption_rules,
    load_stopwords,
    stopwords_sha256,
)
from dataset_desk.compose import (  # noqa: F401
    CAPTION_MANIFEST_FILENAME,
    _SAFE_IMAGE_NAME_RE,
    _join_caption_parts,
    _strip_leading_segments,
    compose_captions,
)
from dataset_desk.errors import DeskError
from dataset_desk.records import (  # noqa: F401
    as_clean_str as _as_clean_str,
    extract_record_fields as _extract_record_fields,
)
from dataset_desk.review_io import (  # noqa: F401
    DRAFTER_RAW_FILENAME,
    KNOWN_AUTHOR_STRATA,
    SEAT_EDITS_FILENAME,
    WORKSHEET_INSTRUCTION,
    _SEAT_NAME_RE,
    _UNESCAPED_PIPE_RE,
    _WS_DRAFTER_RE,
    _count_strata,
    _ensure_out_outside_project,
    _escape_md_cell,
    _hamming_hex,
    _load_cached_review_rows,
    _load_drafter_raw_rows,
    _sha256_file,
    _split_md_table_row,
    draft_flagged_records,
    drafter_writer_id,
    import_worksheet_edits,
    load_seat_edits,
    prompt_sha256,
    write_drafter_raw,
    write_review_files,
)
from dataset_desk.siblings import (  # noqa: F401
    SiblingIndex,
    fallback_hash as _fallback_hash_hex,
    select_siblings,
)

SIDECAR_RECORDS_FILENAME = "sidecar-records.jsonl"
SIDECAR_REPORT_FILENAME = "sidecar-import.json"
SIDECAR_IMAGE_EXT = frozenset({".png", ".jpg", ".jpeg", ".webp"})

# Pinned Revision 3 acceptance thresholds (no extra degrees of freedom)
MIN_WORDS = 8
MIN_CONTENT_WORDS = 5
MIN_CANON_SUBJECT_WORDS = 4
MAX_PROMPT_CONTIGUOUS_RUN = 6
MAX_PROMPT_WORD_SHARE = 0.90
MAX_PROMPT_CONTENT_WORD_SHARE = 0.80
MAX_CONTENT_JACCARD = 0.85
MAX_SIGLIP2_TOKENS = 64

_WORD_RE = re.compile(r"\w+")
_EPS = 1e-12


def words(text: str | None) -> list[str]:
    """Pinned tokenization: re.findall(r'\\w+', s.lower())."""
    if not text:
        return []
    return _WORD_RE.findall(text.lower())


def content_words(text: str | None, stopwords: frozenset[str] = STOPWORDS) -> list[str]:
    """Words (preserving sequence and repeats) not in the frozen stopword list."""
    return [w for w in words(text) if w not in stopwords]


def normalize_text(text: str | None) -> str:
    """Pinned pool exact-duplicate key: ''.join(words(s))."""
    return "".join(words(text))


def word_set(text: str | None) -> set[str]:
    """Distinct words under pinned tokenization."""
    return set(words(text))


def content_word_set(text: str | None, stopwords: frozenset[str] = STOPWORDS) -> set[str]:
    """Distinct content words."""
    return set(content_words(text, stopwords))


def content_jaccard(
    a: str | set[str],
    b: str | set[str],
    stopwords: frozenset[str] = STOPWORDS,
) -> float:
    """Content-word Jaccard similarity in [0.0, 1.0]."""
    ca = content_word_set(a, stopwords) if isinstance(a, str) else a
    cb = content_word_set(b, stopwords) if isinstance(b, str) else b
    if not ca or not cb:
        return 0.0
    return len(ca & cb) / len(ca | cb)


# Alias kept for callers expecting jaccard()
jaccard = content_jaccard


def word_share(desc_words: list[str], prompt_words: list[str]) -> float:
    """Number of description words (counting repeats) that occur anywhere in the prompt, over description word count."""
    if not desc_words or not prompt_words:
        return 0.0
    pset = set(prompt_words)
    return sum(1 for w in desc_words if w in pset) / len(desc_words)


def max_contiguous_run(a: list[str], b: list[str]) -> int:
    """Length of the longest contiguous run of words shared between sequences a and b."""
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    best = 0
    for wa in a:
        curr = [0] * (len(b) + 1)
        for j, wb in enumerate(b):
            if wa == wb:
                c = prev[j] + 1
                curr[j + 1] = c
                if c > best:
                    best = c
        prev = curr
    return best


def contains_word_sequence(haystack: list[str], needle: list[str]) -> bool:
    """Return True if needle (non-empty) appears as a contiguous slice inside haystack."""
    if not needle or len(needle) > len(haystack):
        return False
    n = len(needle)
    return any(haystack[i:i + n] == needle for i in range(len(haystack) - n + 1))


def link_target(path: str, start: str) -> str:
    """A Markdown link target for `path`, seen from a file in `start`: relative when it can be, else a file:// URI.

    On Windows a relative path can't cross drives (a project on E: and --out on C:), so the link falls back to the
    absolute file URI."""
    try:
        return os.path.relpath(path, start).replace("\\", "/").replace(" ", "%20")
    except ValueError:
        return pathlib.Path(os.path.abspath(path)).as_uri()


def wraps_canon_subject(description: str | None, canon_subject: str | None) -> bool:
    """Return True if description contains canon.subject as a contiguous run of words (4+ words)."""
    cw = words(canon_subject)
    if len(cw) < MIN_CANON_SUBJECT_WORDS:
        return False
    dw = words(description)
    if not dw:
        return False
    return contains_word_sequence(dw, cw)


def prompt_echo_stats(
    description: str | None,
    prompt: str | None,
    stopwords: frozenset[str] = STOPWORDS,
) -> dict:
    """Pinned prompt-echo statistics on all words, content words, and contiguous word runs."""
    dw = words(description)
    pw = words(prompt)
    dcw = [w for w in dw if w not in stopwords]
    pcw = [w for w in pw if w not in stopwords]

    equals_prompt = bool(dw and pw and dw == pw)
    inside_prompt = bool(dw and pw and not equals_prompt and contains_word_sequence(pw, dw))
    run = max_contiguous_run(dw, pw)
    all_share = round(word_share(dw, pw), 6)
    c_share = round(word_share(dcw, pcw), 6)

    return {
        "equals_prompt": equals_prompt,
        "inside_prompt": inside_prompt,
        "prompt_contiguous_run": run,
        "prompt_word_share": all_share,
        "prompt_content_word_share": c_share,
    }


def load_siglip2_tokenizer():
    """Lazily load the cached siglip2-so400m-patch14-384 tokenizer."""
    from transformers import AutoTokenizer
    from dataset_desk import backends

    with backends.transformers_warnings_off():  # the same harmless bos/eos config warning as the model's
        return AutoTokenizer.from_pretrained(
            backends.SIGLIP2_REPO,
            revision=backends.SIGLIP2_REVISION,
            local_files_only=True,
        )


def siglip2_token_count(s: str, tokenizer=None) -> int:
    """Pinned SigLIP2 token count: len(tokenizer(s.lower(), padding=False, truncation=False)['input_ids']) on the
    cached siglip2-so400m-patch14-384 tokenizer, special tokens included."""
    if tokenizer is None:
        tokenizer = load_siglip2_tokenizer()
    return len(tokenizer((s or "").lower(), padding=False, truncation=False)["input_ids"])


def siglip2_token_counts(texts: list[str], tokenizer=None) -> list[int]:
    """Compute SigLIP2 token counts for a list of descriptions, lazily importing the SigLIP2 tokenizer when needed."""
    if not texts:
        return []
    if tokenizer is None:
        tokenizer = load_siglip2_tokenizer()
    return [siglip2_token_count(s, tokenizer=tokenizer) for s in texts]


def _connected_components(nodes: list[str], edges: list[tuple[str, str]]) -> list[list[str]]:
    parent = {n: n for n in nodes}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    groups: dict[str, list[str]] = {}
    for n in nodes:
        groups.setdefault(find(n), []).append(n)
    return [g for g in groups.values() if len(g) > 1]


def _resolve_query_source(qt: str, base: dict, *, allow_composed_source: bool) -> str:
    if allow_composed_source and qt:
        return "composed"
    if qt and qt == base["judgment_explanation"]:
        return f"sidecar:{base['sidecar_file']}" if base.get("sidecar_file") else "judgment.explanation"
    if qt and qt == base["canon_subject"]:
        return "canon.subject"
    if not qt:
        return f"sidecar:{base['sidecar_file']}" if base.get("sidecar_file") else "none"
    return "custom"


def _resolve_audit_targets(
    records: list[dict],
    queries: dict[str, str] | None,
    *,
    allow_composed_source: bool,
) -> list[dict]:
    extracted = [_extract_record_fields(r) for r in records]
    if queries is None:
        return [e for e in extracted if e["status"] == "approved"]
    by_id = {e["id"]: e for e in extracted if e.get("id")}
    target_list: list[dict] = []
    for rid, qtext in queries.items():
        base = dict(by_id.get(rid) or {
            "id": rid,
            "asset_path": "",
            "status": "missing",
            "judgment_explanation": "",
            "canon_subject": "",
            "prompt": "",
            "existing_author_kind": None,
            "raw_record": {},
            "record_file": f"records/{rid}.json",
            "sidecar_file": None,
            "record_writer": f"record:records/{rid}.json",
        })
        qt = qtext.strip() if isinstance(qtext, str) else ""
        base["text"] = qt
        base["source"] = _resolve_query_source(qt, base, allow_composed_source=allow_composed_source)
        target_list.append(base)
    return target_list


def _find_exact_duplicate_groups(
    target_list: list[dict],
    *,
    allow_composed_source: bool,
) -> tuple[list[dict], dict[str, list[str]], dict[str, int], dict[str, set[tuple[str, str]]]]:
    by_norm_text: dict[str, list[str]] = {}
    by_norm_jexp: dict[str, list[str]] = {}
    raw_text_for_norm: dict[str, str] = {}
    for e in target_list:
        rid = str(e["id"])
        nt = normalize_text(e["text"])
        if nt:
            by_norm_text.setdefault(nt, []).append(rid)
            raw_text_for_norm.setdefault(nt, e["text"])
        if not allow_composed_source:
            nj = normalize_text(e["judgment_explanation"])
            if nj:
                by_norm_jexp.setdefault(nj, []).append(rid)
                raw_text_for_norm.setdefault(nj, e["judgment_explanation"])

    exact_groups: list[dict] = []
    seen_group_sigs: set[tuple[str, tuple[str, ...]]] = set()
    exact_member_ids: dict[str, list[str]] = {}
    exact_group_sizes: dict[str, int] = {}
    exact_keys: dict[str, set[tuple[str, str]]] = {}

    for label_source, bucket in (("active", by_norm_text), ("judgment.explanation", by_norm_jexp)):
        for norm_val, ids in bucket.items():
            if len(ids) <= 1:
                continue
            sig = (norm_val, tuple(sorted(ids)))
            if sig not in seen_group_sigs:
                seen_group_sigs.add(sig)
                exact_groups.append({
                    "text": raw_text_for_norm[norm_val],
                    "normalized": norm_val,
                    "source": label_source,
                    "count": len(ids),
                    "ids": list(ids),
                })
            for rid in ids:
                exact_member_ids.setdefault(rid, []).append(raw_text_for_norm[norm_val])
                exact_group_sizes[rid] = max(exact_group_sizes.get(rid, 1), len(ids))
                exact_keys.setdefault(rid, set()).add((label_source, norm_val))

    exact_groups.sort(key=lambda g: (-g["count"], g["normalized"]))
    return exact_groups, exact_member_ids, exact_group_sizes, exact_keys


def _build_jaccard_prefix_index(
    ids_ordered: list[str],
    cword_sets: dict[str, set[str]],
    tau: float,
) -> tuple[list[tuple[str, ...]], dict[str, list[int]]]:
    df: Counter[str] = Counter()
    for rid in ids_ordered:
        df.update(cword_sets[rid])
    prefixes: list[tuple[str, ...]] = []
    prefix_postings: dict[str, list[int]] = {}
    for j, rid in enumerate(ids_ordered):
        cw = cword_sets[rid]
        if not cw:
            prefixes.append(())
            continue
        ordered_cw = sorted(cw, key=lambda w: (df[w], w))
        pref_len = max(1, len(ordered_cw) - math.ceil(tau * len(ordered_cw)) + 1)
        pref = tuple(ordered_cw[:pref_len])
        prefixes.append(pref)
        for w in pref:
            prefix_postings.setdefault(w, []).append(j)
    return prefixes, prefix_postings


def _find_near_duplicate_pairs(
    target_list: list[dict],
    stopwords: frozenset[str],
    exact_keys: dict[str, set[tuple[str, str]]],
) -> tuple[list[tuple[str, str, float]], list[list[str]], set[str], dict[str, float | None]]:
    cword_sets = {str(e["id"]): content_word_set(e["text"], stopwords) for e in target_list}
    ids_ordered = [str(e["id"]) for e in target_list]
    max_cjaccard_by_id: dict[str, float | None] = {rid: None for rid in ids_ordered}
    tau = MAX_CONTENT_JACCARD - _EPS
    prefixes, prefix_postings = _build_jaccard_prefix_index(ids_ordered, cword_sets, tau)

    near_pairs: list[tuple[str, str, float]] = []
    near_member_ids: set[str] = set()
    for i, ia in enumerate(ids_ordered):
        ca = cword_sets[ia]
        if not ca:
            continue
        len_a = len(ca)
        min_len_b = math.ceil(tau * len_a)
        max_len_b = math.floor(len_a / tau)
        cand_js = {
            j
            for w in prefixes[i]
            for j in prefix_postings[w][bisect.bisect_right(prefix_postings[w], i):]
            if min_len_b <= len(cword_sets[ids_ordered[j]]) <= max_len_b
        }
        keys_a = exact_keys.get(ia)
        for j in sorted(cand_js):
            ib = ids_ordered[j]
            if keys_a and keys_a & exact_keys.get(ib, set()):
                continue
            cb = cword_sets[ib]
            n_inter = len(ca & cb)
            sim = n_inter / (len_a + len(cb) - n_inter)
            if sim < tau:
                continue
            r_sim = round(sim, 6)
            if max_cjaccard_by_id[ia] is None or r_sim > max_cjaccard_by_id[ia]:
                max_cjaccard_by_id[ia] = r_sim
            if max_cjaccard_by_id[ib] is None or r_sim > max_cjaccard_by_id[ib]:
                max_cjaccard_by_id[ib] = r_sim
            near_pairs.append((ia, ib, round(sim, 4)))
            near_member_ids.add(ia)
            near_member_ids.add(ib)

    near_groups = _connected_components(ids_ordered, [(a, b) for a, b, _ in near_pairs])
    return near_pairs, near_groups, near_member_ids, max_cjaccard_by_id


def _compute_token_counts(
    target_list: list[dict],
    token_counter: Callable[[list[str]], list[int]] | dict[str, int] | None,
) -> dict[str, int]:
    counts_by_id: dict[str, int] = {}
    if callable(token_counter):
        counts = token_counter([e["text"] for e in target_list])
        for e, tc in zip(target_list, counts, strict=True):
            counts_by_id[str(e["id"])] = int(tc)
    elif isinstance(token_counter, dict):
        for e in target_list:
            rid = str(e["id"])
            if rid in token_counter:
                counts_by_id[rid] = int(token_counter[rid])
            elif e["text"] in token_counter:
                counts_by_id[rid] = int(token_counter[e["text"]])
    return counts_by_id


def _check_prompt_echo_flags(echo: dict, flags: list[str], reasons: list[str]) -> None:
    echo_reasons: list[str] = []
    if echo["equals_prompt"]:
        echo_reasons.append("equals generation prompt")
    elif echo["inside_prompt"]:
        echo_reasons.append("sits inside generation prompt")
    if echo["prompt_contiguous_run"] >= MAX_PROMPT_CONTIGUOUS_RUN:
        echo_reasons.append(
            f"shares contiguous run of {echo['prompt_contiguous_run']} >= {MAX_PROMPT_CONTIGUOUS_RUN} words with prompt"
        )
    if echo["prompt_word_share"] >= MAX_PROMPT_WORD_SHARE - _EPS:
        echo_reasons.append(f"prompt word share {echo['prompt_word_share']:.2f} >= {MAX_PROMPT_WORD_SHARE:.2f}")
    if echo["prompt_content_word_share"] >= MAX_PROMPT_CONTENT_WORD_SHARE - _EPS:
        echo_reasons.append(
            f"prompt content-word share {echo['prompt_content_word_share']:.2f} >= {MAX_PROMPT_CONTENT_WORD_SHARE:.2f}"
        )
    if echo_reasons:
        flags.append("prompt_echo")
        reasons.extend(echo_reasons)


def _check_caption_rule_flags(
    e: dict,
    dw: list[str],
    rules: CaptionRules | None,
    flags: list[str],
    reasons: list[str],
) -> str | None:
    if rules is None:
        return None
    rec_class = rules.resolve_class(e["raw_record"], e["asset_path"])
    pref_words = words(rules.prefix)
    if pref_words and dw[:len(pref_words)] != pref_words:
        flags.append("prefix_missing")
        reasons.append(f"missing required prefix {rules.prefix!r}")

    missing_terms = [
        req_term
        for req_term, _term_line in rules.required_terms_for_class(rec_class)
        if words(req_term) and not contains_word_sequence(dw, words(req_term))
    ]
    if rules.backdrop_required:
        b_text, _b_writer = rules.resolve_backdrop(
            e["raw_record"], e["record_file"], record_writer=e["record_writer"]
        )
        bw_req = words(b_text)
        if not bw_req:
            missing_terms.append("<backdrop>")
        elif not contains_word_sequence(dw, bw_req):
            missing_terms.append(b_text)
    if missing_terms:
        flags.append("required_term_missing")
        reasons.append(
            f"missing required term(s) for class {rec_class or 'default'!r}: "
            f"{', '.join(repr(t) for t in missing_terms)}"
        )

    hit_banned = [
        banned
        for banned in rules.banned_words_for_class(rec_class)
        if words(banned) and contains_word_sequence(dw, words(banned))
    ]
    if hit_banned:
        flags.append("banned_word")
        reasons.append(
            f"contains banned word(s) for class {rec_class or 'default'!r}: "
            f"{', '.join(repr(b) for b in hit_banned)}"
        )
    return rec_class


def _evaluate_audit_record(
    e: dict,
    *,
    stopwords: frozenset[str],
    rules: CaptionRules | None,
    exact_member_ids: dict[str, list[str]],
    exact_group_sizes: dict[str, int],
    near_member_ids: set[str],
    max_cjaccard_by_id: dict[str, float | None],
    token_counts_by_id: dict[str, int],
) -> dict[str, Any]:
    rid = str(e["id"])
    flags: list[str] = []
    reasons: list[str] = []
    dup_size = exact_group_sizes.get(rid, 1)
    dw = words(e["text"])
    dcw = content_words(e["text"], stopwords)

    if e["status"] != "approved":
        flags.append("not_approved")
        reasons.append(f"status is {e['status']!r}, not 'approved'")
    if not dw:
        flags.append("empty_description")
        reasons.append("no approved description text")

    is_sidecar_src = isinstance(e["source"], str) and e["source"].startswith("sidecar:")
    if e["source"] not in ("judgment.explanation", "composed") and not is_sidecar_src:
        flags.append("not_current_description")
        if e["source"] == "canon.subject":
            reasons.append("text comes from canon.subject, not judgment.explanation")
        elif e["source"] == "custom":
            reasons.append("query text does not match record's current judgment.explanation")

    echo = prompt_echo_stats(e["text"], e["prompt"], stopwords)
    _check_prompt_echo_flags(echo, flags, reasons)

    wraps_canon = wraps_canon_subject(e["text"], e["canon_subject"])
    if wraps_canon:
        flags.append("wraps_canon_subject")
        reasons.append("contains canon.subject as a contiguous run of words (4+ words)")
    if len(dw) < MIN_WORDS or len(dcw) < MIN_CONTENT_WORDS:
        flags.append("too_short")
        reasons.append(
            f"too short ({len(dw)} words, {len(dcw)} content words; need >= {MIN_WORDS} words and >= {MIN_CONTENT_WORDS} content words)"
        )

    rec_class = _check_caption_rule_flags(e, dw, rules, flags, reasons)
    if rid in exact_member_ids:
        flags.append("exact_duplicate")
        reasons.append(f"exact duplicate description/ruling shared across {dup_size} records")
    if rid in near_member_ids:
        flags.append("near_duplicate")
        reasons.append(
            f"content-word Jaccard {max_cjaccard_by_id[rid]:.2f} >= {MAX_CONTENT_JACCARD:.2f} with another record"
        )

    tc = token_counts_by_id.get(rid)
    token_status = "checked" if tc is not None else "unchecked"
    if tc is not None and tc > MAX_SIGLIP2_TOKENS:
        flags.append("too_long_siglip2")
        reasons.append(f"SigLIP2 token count {tc} > {MAX_SIGLIP2_TOKENS}")

    passed_model_free = len(flags) == 0
    gate_status = "failed" if flags else ("unchecked" if token_status == "unchecked" else "passed")
    is_sidecar = bool(e.get("sidecar_file"))
    valid_strata: tuple[str, ...] = (
        ("sidecar", "captioner_assisted", "captioner_draft_unedited") if is_sidecar else KNOWN_AUTHOR_STRATA
    )
    default_pass_stratum = "sidecar" if is_sidecar else "human"
    author_kind = (
        e["existing_author_kind"]
        if (e["existing_author_kind"] in valid_strata and passed_model_free)
        else (default_pass_stratum if passed_model_free else "captioner_assisted")
    )

    return {
        "id": rid,
        "asset_path": e["asset_path"],
        "record_file": e["record_file"],
        "caption_class": rec_class,
        "status": e["status"],
        "source": e["source"],
        "text": e["text"],
        "judgment_explanation": e["judgment_explanation"],
        "canon_subject": e["canon_subject"],
        "prompt": e["prompt"],
        "word_count": len(dw),
        "content_word_count": len(dcw),
        "equals_prompt": echo["equals_prompt"],
        "inside_prompt": echo["inside_prompt"],
        "prompt_contiguous_run": echo["prompt_contiguous_run"],
        "prompt_word_share": echo["prompt_word_share"],
        "prompt_content_word_share": echo["prompt_content_word_share"],
        "wraps_canon_subject": wraps_canon,
        "max_content_jaccard": max_cjaccard_by_id.get(rid),
        "duplicate_group_size": dup_size,
        "siglip2_tokens": tc,
        "token_status": token_status,
        "flags": flags,
        "reasons": reasons,
        "passed_model_free": passed_model_free,
        "gate_status": gate_status,
        "passed": gate_status == "passed",
        "author_kind": author_kind,
        "draft": "",
        "florence2_draft": "",
        "drafter_id": None,
        "drafter_revision": None,
        "drafter_prompt": None,
        "drafter_prompt_sha256": None,
        "drafter_raw_output": None,
        "drafter_writer": None,
        "seat_edit": None,
        "seat_id": None,
        "writers": [e["record_writer"]] if (is_sidecar or e["text"]) else [],
        "parts": (
            [{"part": "free", "text": e["text"], "writer": e["record_writer"]}]
            if (is_sidecar and e["text"])
            else None
        ),
        "final_caption": None,
    }


def _median_sorted(values: list[float]) -> float:
    if not values:
        return 0.0
    mid = len(values) // 2
    return values[mid] if len(values) % 2 == 1 else 0.5 * (values[mid - 1] + values[mid])


def audit_records(
    records: list[dict],
    queries: dict[str, str] | None = None,
    *,
    token_counter: Callable[[list[str]], list[int]] | dict[str, int] | None = None,
    stopwords: frozenset[str] = STOPWORDS,
    caption_rules: CaptionRules | dict | None = None,
    allow_composed_source: bool = False,
) -> dict:
    """Run Revision 3's acceptance tests (plus optional per-project caption rules) over a project's records.

    When `token_counter` is None, the stdlib acceptance tests run and records without model-free failures are marked
    `gate_status="unchecked"` and `passed=False` (because a record whose SigLIP2 token count was not computed cannot
    be marked as passing).
    """
    rules = coerce_caption_rules(caption_rules)
    target_list = _resolve_audit_targets(records, queries, allow_composed_source=allow_composed_source)
    exact_groups, exact_member_ids, exact_group_sizes, exact_keys = _find_exact_duplicate_groups(
        target_list, allow_composed_source=allow_composed_source
    )
    near_pairs, near_groups, near_member_ids, max_cjaccard_by_id = _find_near_duplicate_pairs(
        target_list, stopwords, exact_keys
    )
    token_counts_by_id = _compute_token_counts(target_list, token_counter)

    rows = [
        _evaluate_audit_record(
            e,
            stopwords=stopwords,
            rules=rules,
            exact_member_ids=exact_member_ids,
            exact_group_sizes=exact_group_sizes,
            near_member_ids=near_member_ids,
            max_cjaccard_by_id=max_cjaccard_by_id,
            token_counts_by_id=token_counts_by_id,
        )
        for e in target_list
    ]

    flagged = [r for r in rows if r["gate_status"] == "failed"]
    passed_rows = [r for r in rows if r["passed"]]
    unchecked_rows = [r for r in rows if r["gate_status"] == "unchecked"]
    passed_mf_rows = [r for r in rows if r["passed_model_free"]]
    median_share = _median_sorted(sorted(r["prompt_word_share"] for r in rows))
    median_c_share = _median_sorted(sorted(r["prompt_content_word_share"] for r in rows))
    max_exact = max((g["count"] for g in exact_groups), default=(1 if rows else 0))

    return {
        "passed_gate": len(rows) > 0 and len(passed_rows) == len(rows),
        "passed_model_free_gate": len(rows) > 0 and len(flagged) == 0,
        "stopwords_sha256": STOPWORDS_SHA256,
        "caption_config": rules.config_label if rules is not None else None,
        "checked": len(rows),
        "total_checked": len(rows),
        "passed_count": len(passed_rows),
        "passed_model_free_count": len(passed_mf_rows),
        "unchecked_count": len(unchecked_rows),
        "flagged_count": len(flagged),
        "strata_counts": _count_strata(rows),
        "max_exact_group": max_exact,
        "median_prompt_word_share": round(median_share, 4),
        "median_prompt_content_word_share": round(median_c_share, 4),
        "jaccard_threshold": MAX_CONTENT_JACCARD,
        "prompt_share_threshold": MAX_PROMPT_WORD_SHARE,
        "prompt_content_share_threshold": MAX_PROMPT_CONTENT_WORD_SHARE,
        "prompt_contiguous_run_threshold": MAX_PROMPT_CONTIGUOUS_RUN,
        "min_words": MIN_WORDS,
        "min_content_words": MIN_CONTENT_WORDS,
        "max_siglip2_tokens": MAX_SIGLIP2_TOKENS,
        "exact_groups": exact_groups,
        "near_groups": near_groups,
        "near_pairs": near_pairs,
        "records": rows,
        "flagged": flagged,
        "queue": flagged,
    }


def _extract_png_prompt_text(path: str) -> str:
    """Extract embedded ComfyUI PNG tEXt `prompt` string when present, returning '' otherwise."""
    if os.path.splitext(path)[1].lower() != ".png":
        return ""
    try:
        from PIL import Image

        with Image.open(path) as im:
            return _png_prompt_meta(im).get("prompt", "")
    except Exception:  # noqa: BLE001
        return ""


def _load_wave_prompts(project: str) -> dict[str, str]:
    out_dir = os.path.join(project, "outputs")
    if not os.path.isdir(out_dir):
        return {}
    prompts: dict[str, str] = {}
    for folder in sorted(os.listdir(out_dir)):
        gen_path = os.path.join(out_dir, folder, "generation.json")
        if not os.path.isfile(gen_path):
            continue
        try:
            with open(gen_path, encoding="utf-8") as f:
                gen = json.load(f)
            if not isinstance(gen, dict):
                continue
            items = gen.get("items")
            if not isinstance(items, list):
                continue
            for item in items:
                if not isinstance(item, dict):
                    continue
                fname = item.get("file")
                p_raw = item.get("prompt")
                p_txt = p_raw.strip() if isinstance(p_raw, str) else ""
                if isinstance(fname, str) and fname and p_txt:
                    prompts[f"outputs/{folder}/{fname}".replace("\\", "/")] = p_txt
        except (OSError, json.JSONDecodeError, UnicodeDecodeError, RecursionError):
            continue
    return prompts


def scan_sidecar_project(project: str, *, defer_png: bool = False) -> dict:
    """Scan `project` for images paired with same-stem `.txt` sidecars.

    - Each `(image, <stem>.txt)` pair becomes an approved record with provenance source `sidecar:<file>` and
      `author_kind: "sidecar"`.
    - Images are enumerated via `desk.enumerate_project_images(..., sidecars=True)` (following symlinks and Windows
      directory junctions).
    - Images without a sidecar are listed in `images_without_sidecar` and are never given invented text.
    - Nothing is written inside `project`.
    """
    abs_proj = os.path.abspath(project)
    if not os.path.isdir(abs_proj):
        raise DeskError("INPUT_BAD_ARGUMENT", f"project folder {project!r} does not exist")
    from . import desk

    outputs_root = os.path.join(abs_proj, "outputs")
    skip_top_outputs = os.path.isdir(outputs_root) and any(
        os.path.isdir(os.path.join(outputs_root, d))
        for d in os.listdir(outputs_root)
        if d not in desk.PRUNED_WALK_DIRS
    )
    wave_prompts = _load_wave_prompts(abs_proj)

    txt_by_dir: dict[str, list[str]] = {}
    for root, dirs, files in desk._walk_followlinks(abs_proj):
        desk.prune_project_walk_dirs(root, dirs, abs_proj)
        if skip_top_outputs and os.path.abspath(root) == os.path.abspath(outputs_root):
            continue
        rel_dir = os.path.relpath(root, abs_proj).replace("\\", "/")
        if rel_dir == ".":
            rel_dir = ""
        txt_files = [fn for fn in files if os.path.splitext(fn)[1].lower() == ".txt"]
        if txt_files:
            txt_by_dir[rel_dir] = txt_files

    raw_pairs: list[tuple[str, str, str, str, str]] = []
    images_without_sidecar: list[str] = []
    paired_rel_txts: set[str] = set()

    for rel_img, full_img, _folder_lbl in desk.enumerate_project_images(abs_proj, sidecars=True):
        rel_dir = os.path.dirname(rel_img)
        img_fn = os.path.basename(rel_img)
        stem = os.path.splitext(img_fn)[0]
        dir_txts = txt_by_dir.get(rel_dir, [])
        txt_exact: dict[str, str] = {}
        txt_lower: dict[str, str] = {}
        for tfn in dir_txts:
            t_stem = os.path.splitext(tfn)[0]
            txt_exact.setdefault(t_stem, tfn)
            txt_lower.setdefault(t_stem.lower(), tfn)
        txt_fn = txt_exact.get(stem) or txt_lower.get(stem.lower())
        if txt_fn is None:
            images_without_sidecar.append(rel_img)
            continue
        rel_txt = f"{rel_dir}/{txt_fn}" if rel_dir else txt_fn
        full_txt = project_asset(abs_proj, rel_txt)
        full_img = project_asset(abs_proj, rel_img)
        paired_rel_txts.add(rel_txt)
        raw_pairs.append((stem, rel_img, full_img, rel_txt, full_txt))

    orphan_sidecars = [
        f"{rel_dir}/{tfn}" if rel_dir else tfn
        for rel_dir in sorted(txt_by_dir)
        for tfn in txt_by_dir[rel_dir]
        if (f"{rel_dir}/{tfn}" if rel_dir else tfn) not in paired_rel_txts
    ]

    stem_counts = Counter(stem for stem, *_rest in raw_pairs)
    records: list[dict] = []
    for stem, rel_img, full_img, rel_txt, full_txt in raw_pairs:
        rid = stem if stem_counts[stem] == 1 else os.path.splitext(rel_img)[0].replace("/", "__")
        with open(full_txt, encoding="utf-8", errors="replace") as f:
            sidecar_text = f.read().strip()
        gen_prompt = wave_prompts.get(rel_img) or ("" if defer_png else _extract_png_prompt_text(full_img))
        records.append({
            "id": rid,
            "asset_path": rel_img,
            "judgment": {"status": "approved", "explanation": sidecar_text},
            "provenance": {"prompt": gen_prompt, "source": f"sidecar:{rel_txt}", "author_kind": "sidecar"},
            "_sidecar_file": rel_txt,
        })

    return {
        "records": records,
        "images_without_sidecar": images_without_sidecar,
        "orphan_sidecars": orphan_sidecars,
        "total_images": len(records) + len(images_without_sidecar),
    }


def format_pool_detection_note(pool_detection: dict | None) -> str:
    """Format a single-line Markdown summary of `pool_detection` with counts and source paths only (never hashes)."""
    if not isinstance(pool_detection, dict):
        return ""
    status = str(pool_detection.get("status") or "off").strip()
    if status == "on":
        pools_map = pool_detection.get("pools")
        counts_map = pool_detection.get("counts") or {}
        pool_names = sorted(
            pools_map.keys()
            if isinstance(pools_map, dict) and pools_map
            else (counts_map.keys() if isinstance(counts_map, dict) and counts_map else KNOWN_MULTIMODAL_POOLS)
        )
        segments: list[str] = []
        for p_name in pool_names:
            p_entry = pools_map.get(p_name) if isinstance(pools_map, dict) else None
            cnt = int(p_entry.get("count", 0)) if isinstance(p_entry, dict) else int(counts_map.get(p_name, 0))
            srcs = p_entry.get("sources") if isinstance(p_entry, dict) else None
            if isinstance(srcs, list) and srcs:
                src_labels = [
                    f"{s.get('via', 'source')}: {s.get('path', '')}".replace("\n", " ").strip()
                    for s in srcs
                    if isinstance(s, dict)
                ]
                segments.append(f"{p_name}: {cnt} ({'; '.join(src_labels)})" if src_labels else f"{p_name}: {cnt}")
            else:
                segments.append(f"{p_name}: {cnt}")
        return f"Pool detection (`pool_detection`): `on` — {', '.join(segments)}."
    warn_txt = str(pool_detection.get("warning") or "warning: renamed-copy detection is off").replace("\n", " ").strip()
    return f"Pool detection (`pool_detection`): `off` — {warn_txt}."


def save_sidecar_import(
    out_dir: str,
    scan_result: dict,
    *,
    pool_detection: dict | None = None,
    strata_counts: dict[str, int] | None = None,
) -> tuple[str, str]:
    """Persist imported sidecar records and missing-sidecar report under `out_dir` (never inside `project`)."""
    os.makedirs(out_dir, exist_ok=True)
    recs = list(scan_result.get("records") or [])
    recs_path = os.path.join(out_dir, SIDECAR_RECORDS_FILENAME)
    with open(recs_path, "w", encoding="utf-8") as f:
        for rec in recs:
            row_doc = {**rec, "pool_detection": pool_detection} if pool_detection is not None else rec
            f.write(json.dumps(row_doc, ensure_ascii=False) + "\n")
    if strata_counts is not None:
        eff_strata = dict(strata_counts)
    elif recs:
        eff_strata = audit_records(recs)["strata_counts"]
    else:
        eff_strata = {s: 0 for s in KNOWN_AUTHOR_STRATA}
    rep_path = os.path.join(out_dir, SIDECAR_REPORT_FILENAME)
    rep_doc: dict[str, Any] = {
        "total_images": int(scan_result.get("total_images", 0)),
        "paired_count": len(recs),
        "images_without_sidecar": list(scan_result.get("images_without_sidecar") or []),
        "orphan_sidecars": list(scan_result.get("orphan_sidecars") or []),
        "strata_counts": eff_strata,
    }
    if pool_detection is not None:
        rep_doc["pool_detection"] = pool_detection
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(rep_doc, f, indent=2, ensure_ascii=False)
        f.write("\n")
    return recs_path, rep_path


def load_sidecar_import(out_dir: str) -> tuple[list[dict], list[str]]:
    """Load cached sidecar records and missing-sidecar paths from `out_dir` when present."""
    recs_path = os.path.join(out_dir, SIDECAR_RECORDS_FILENAME)
    rep_path = os.path.join(out_dir, SIDECAR_REPORT_FILENAME)
    recs: list[dict] = []
    missing: list[str] = []
    if os.path.isfile(recs_path):
        try:
            with open(recs_path, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        try:
                            doc = json.loads(line)
                        except (json.JSONDecodeError, RecursionError):
                            continue
                        if isinstance(doc, dict):
                            recs.append(doc)
        except (OSError, UnicodeDecodeError):
            pass
    if os.path.isfile(rep_path):
        try:
            with open(rep_path, encoding="utf-8") as f:
                rep_doc = json.load(f)
            if isinstance(rep_doc, dict) and isinstance(rep_doc.get("images_without_sidecar"), list):
                missing = [str(p) for p in rep_doc["images_without_sidecar"]]
        except (OSError, json.JSONDecodeError, UnicodeDecodeError, RecursionError):
            missing = []
    return recs, missing


def import_sidecars(
    project: str,
    out_dir: str,
    *,
    caption_rules: CaptionRules | dict | str | None = None,
    drafter=None,
    dhashes: dict[str, str] | None = None,
    image_vecs: dict[str, Any] | None = None,
    token_counter: Callable[[list[str]], list[int]] | dict[str, int] | None = None,
    pool_detection: dict | None = None,
) -> dict:
    """Import `(image, .txt)` sidecar pairs from `project`, run the description gate, and write review files under `out_dir`."""
    _ensure_out_outside_project(project, out_dir)
    from . import desk

    if pool_detection is None:
        pool_detection = desk.check_multimodal_pool(project, "none", images_only=True)
    eff_rules = (
        coerce_caption_rules(caption_rules, project=project)
        if caption_rules is not None
        else load_caption_rules(project=project)
    )
    scan_res = scan_sidecar_project(project)
    audit = audit_records(
        scan_res["records"],
        token_counter=token_counter,
        caption_rules=eff_rules,
    )
    audit["images_without_sidecar"] = list(scan_res["images_without_sidecar"])
    audit["pool_detection"] = pool_detection
    if drafter is not None:
        draft_flagged_records(project, audit, drafter)
    recs_path, rep_path = save_sidecar_import(
        out_dir,
        scan_res,
        pool_detection=pool_detection,
        strata_counts=audit["strata_counts"],
    )
    rev_jsonl, rev_ws = write_review_files(
        project,
        out_dir,
        audit,
        dhashes=dhashes,
        image_vecs=image_vecs,
        pool_detection=pool_detection,
    )
    desk.write_pool_detection_status(out_dir, pool_detection, command="sidecar-import")
    return {
        "total_images": scan_res["total_images"],
        "paired": len(scan_res["records"]),
        "images_without_sidecar": scan_res["images_without_sidecar"],
        "orphan_sidecars": scan_res["orphan_sidecars"],
        "passed_model_free_count": audit["passed_model_free_count"],
        "flagged_count": audit["flagged_count"],
        "strata_counts": audit["strata_counts"],
        "sidecar_records_path": recs_path,
        "sidecar_report_path": rep_path,
        "review_jsonl_path": rev_jsonl,
        "worksheet_path": rev_ws,
        "pool_detection": pool_detection,
        "audit": audit,
    }


def load_project_records(project: str) -> list[dict]:
    """Read every JSON file under <project>/records/ using stdlib only."""
    rdir = os.path.join(project, "records")
    if not os.path.isdir(rdir):
        return []
    out = []
    for name in sorted(os.listdir(rdir)):
        if not name.endswith(".json"):
            continue
        try:
            with open(os.path.join(rdir, name), encoding="utf-8") as f:
                doc = json.load(f)
            if isinstance(doc, dict):
                doc.setdefault("_record_file", f"records/{name}")
                out.append(doc)
        except (OSError, json.JSONDecodeError, UnicodeDecodeError, RecursionError):
            continue
    return out


def audit_project(
    project: str,
    queries: dict[str, str] | None = None,
    *,
    token_counter: Callable[[list[str]], list[int]] | dict[str, int] | None = None,
    caption_rules: CaptionRules | dict | str | None = None,
) -> dict:
    """Audit all approved records (or a query manifest) in a style-dataset-lab project folder."""
    eff_rules = (
        coerce_caption_rules(caption_rules, project=project)
        if caption_rules is not None
        else load_caption_rules(project=project)
    )
    return audit_records(
        load_project_records(project),
        queries=queries,
        token_counter=token_counter,
        caption_rules=eff_rules,
    )
