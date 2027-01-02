"""Training caption composition and lane-3 manifest generation for description_gate."""

from __future__ import annotations

import json
import os
import re
from typing import Any, Callable

from dataset_desk.assets import project_asset, sha256_file
from dataset_desk.caption_rules import (
    CAPTION_RULES_FILENAME,
    CaptionRules,
    coerce_caption_rules,
    load_caption_rules,
)
from dataset_desk.errors import DeskError
from dataset_desk.records import extract_record_fields
from dataset_desk.review_io import (
    _count_strata,
    _ensure_out_outside_project,
    _load_cached_review_rows,
    drafter_writer_id,
    load_seat_edits,
    prompt_sha256,
    write_review_files,
)

CAPTION_MANIFEST_FILENAME = "captions-manifest.json"
_SAFE_IMAGE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def _join_caption_parts(texts: list[str]) -> str:
    cleaned = [t.strip() for t in texts if t and t.strip()]
    if not cleaned:
        return ""
    acc = cleaned[0]
    for nxt in cleaned[1:]:
        if acc.endswith((",", ";", ":", "—", "-")):
            acc = f"{acc} {nxt}"
        else:
            acc = f"{acc}, {nxt}"
    return acc


def _strip_leading_segments(text: str, leading_parts: list[str]) -> str:
    rem = (text or "").strip()
    for part in leading_parts:
        p_clean = (part or "").strip().rstrip(",;:")
        if not p_clean:
            continue
        pat = re.compile(r"^\s*" + re.escape(p_clean) + r"\s*[,;:]?\s*", flags=re.IGNORECASE)
        nxt = pat.sub("", rem, count=1)
        if nxt != rem:
            rem = nxt.strip()
    return rem


def _load_compose_records(
    project: str,
    out_dir: str,
    *,
    sidecars: bool,
    eff_pd: dict,
) -> tuple[list[dict], list[str]]:
    from dataset_desk import description_gate

    raw_recs = description_gate.load_project_records(project) if not sidecars else []
    missing_sidecars: list[str] = []
    if raw_recs:
        return raw_recs, missing_sidecars
    cached_sc_recs, cached_missing = description_gate.load_sidecar_import(out_dir)
    if sidecars or not cached_sc_recs:
        sc_scan = description_gate.scan_sidecar_project(project)
        if sidecars or sc_scan["records"]:
            description_gate.save_sidecar_import(out_dir, sc_scan, pool_detection=eff_pd)
            return sc_scan["records"], sc_scan["images_without_sidecar"]
        return [], []
    return cached_sc_recs, cached_missing


def _prepare_record_parts(
    project: str,
    extracted: list[dict],
    rules: CaptionRules,
) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    seen_img_names: set[str] = set()
    seen_stems: set[str] = set()
    prep_by_id: dict[str, dict[str, Any]] = {}
    existing_composed_by_id: dict[str, str] = {}

    for e in extracted:
        rid = str(e["id"])
        asset_path = e["asset_path"]
        img_abs = project_asset(project, asset_path) if asset_path else ""
        if not asset_path or not os.path.isfile(img_abs):
            raise DeskError("INPUT_BAD_ARGUMENT", f"record {rid!r} missing image file: {asset_path!r}")
        img_name = os.path.basename(asset_path)
        stem, suffix = os.path.splitext(img_name)
        if not _SAFE_IMAGE_NAME_RE.match(img_name) or not suffix or suffix.lower() == ".txt":
            raise DeskError("INPUT_BAD_ARGUMENT", f"record {rid!r} has invalid image filename {img_name!r}")
        if img_name in seen_img_names or stem in seen_stems:
            raise DeskError("INPUT_BAD_ARGUMENT", f"duplicate image filename or caption stem {img_name!r}")
        seen_img_names.add(img_name)
        seen_stems.add(stem)

        leading_parts: list[dict] = [{
            "part": "prefix",
            "text": rules.prefix,
            "writer": f"config:{rules.config_label}:{rules.prefix_line}",
        }]
        leading_texts: list[str] = [rules.prefix]

        rec_class = rules.resolve_class(e["raw_record"], asset_path)
        for req_term, term_line in rules.required_terms_for_class(rec_class):
            leading_parts.append({
                "part": "class",
                "text": req_term,
                "writer": f"config:{rules.config_label}:{term_line}",
            })
            leading_texts.append(req_term)

        b_text, b_writer = rules.resolve_backdrop(
            e["raw_record"], e["record_file"], record_writer=e["record_writer"]
        )
        if b_text and b_writer:
            leading_parts.append({"part": "backdrop", "text": b_text, "writer": b_writer})
            leading_texts.append(b_text)

        existing_free = _strip_leading_segments(e["text"], leading_texts)
        existing_parts_texts = [p["text"] for p in leading_parts] + ([existing_free] if existing_free else [])
        existing_composed_by_id[rid] = _join_caption_parts(existing_parts_texts)
        prep_by_id[rid] = {
            "img_abs": img_abs,
            "img_name": img_name,
            "img_sha": sha256_file(img_abs),
            "leading_parts": leading_parts,
            "leading_texts": leading_texts,
            "existing_free": existing_free,
        }
    return prep_by_id, existing_composed_by_id


def _run_compose_drafter(
    drafter,
    extracted: list[dict],
    prep_by_id: dict[str, dict[str, Any]],
    edits_map: dict[str, dict],
    flagged_ids: set[str],
    *,
    draft_all: bool,
) -> dict[str, dict]:
    if drafter is None:
        return {}
    todo_entries = [
        e
        for e in extracted
        if str(e["id"]) not in edits_map and (draft_all or str(e["id"]) in flagged_ids)
    ]
    if not todo_entries:
        return {}
    todo_paths = [prep_by_id[str(e["id"])]["img_abs"] for e in todo_entries]
    draft_texts = drafter.draft(todo_paths)
    d_id = getattr(drafter, "drafter_id", getattr(drafter, "name", "plain-sight"))
    d_rev = getattr(drafter, "revision", "unknown")
    d_prompt = getattr(drafter, "prompt", None)
    d_psha = prompt_sha256(d_prompt)
    d_writer = drafter_writer_id(d_id, d_rev, d_prompt)
    raw_map = getattr(drafter, "raw_outputs", None) or {}
    last_raw = getattr(drafter, "last_raw_outputs", None)
    live_drafts: dict[str, dict] = {}
    for idx, (e, img_p, dtext) in enumerate(zip(todo_entries, todo_paths, draft_texts, strict=True)):
        raw_out = (
            last_raw[idx]
            if (isinstance(last_raw, list) and idx < len(last_raw))
            else raw_map.get(img_p, dtext or "")
        )
        live_drafts[str(e["id"])] = {
            "draft": (dtext or "").strip(),
            "drafter_id": d_id,
            "drafter_revision": d_rev,
            "drafter_prompt": d_prompt,
            "drafter_prompt_sha256": d_psha,
            "drafter_raw_output": raw_out,
            "drafter_writer": d_writer,
        }
    return live_drafts


def _cached_flagged_draft_info(c_row: dict | None) -> dict[str, Any] | None:
    if not (c_row and c_row.get("drafter_id") and (c_row.get("draft") or c_row.get("florence2_draft"))):
        return None
    c_prompt = c_row.get("drafter_prompt")
    c_id = str(c_row["drafter_id"])
    c_rev = str(c_row.get("drafter_revision") or "unknown")
    return {
        "draft": (c_row.get("draft") or c_row.get("florence2_draft") or "").strip(),
        "drafter_id": c_id,
        "drafter_revision": c_rev,
        "drafter_prompt": c_prompt,
        "drafter_prompt_sha256": c_row.get("drafter_prompt_sha256") or prompt_sha256(c_prompt),
        "drafter_raw_output": c_row.get("drafter_raw_output"),
        "drafter_writer": c_row.get("drafter_writer") or drafter_writer_id(c_id, c_rev, c_prompt),
    }


def _resolve_unedited_free_part(
    e: dict,
    prep: dict[str, Any],
    parts: list[dict],
    *,
    is_flagged: bool,
    draft_all: bool,
    live_di: dict[str, Any] | None,
    cached_flagged_di: dict[str, Any] | None,
    c_row: dict | None,
) -> tuple[str, dict[str, Any] | None, dict[str, Any] | None]:
    free_clean = prep["existing_free"]
    if free_clean:
        parts.append({"part": "free", "text": free_clean, "writer": e["record_writer"]})
    is_sidecar = bool(e.get("sidecar_file"))
    valid_strata: tuple[str, ...] = ("sidecar", "captioner_assisted") if is_sidecar else ("human", "captioner_assisted")
    default_stratum = "sidecar" if is_sidecar else "human"
    stratum = e["existing_author_kind"] if e["existing_author_kind"] in valid_strata else default_stratum
    if is_flagged:
        return stratum, (live_di or cached_flagged_di), None
    if live_di is not None:
        return stratum, None, live_di
    if draft_all and c_row and c_row.get("draft_offer"):
        offer_info = {
            "draft": str(c_row["draft_offer"]).strip(),
            "drafter_id": None,
            "drafter_revision": None,
            "drafter_prompt": None,
            "drafter_prompt_sha256": None,
            "drafter_raw_output": None,
            "drafter_writer": c_row.get("draft_offer_writer"),
        }
        return stratum, None, offer_info
    return stratum, None, None


def _assemble_composed_entry(
    e: dict,
    prep: dict[str, Any],
    *,
    ed: dict | None,
    c_row: dict | None,
    live_di: dict[str, Any] | None,
    is_flagged: bool,
    draft_all: bool,
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    rid = str(e["id"])
    parts = [dict(p) for p in prep["leading_parts"]]
    cached_flagged_di = _cached_flagged_draft_info(c_row)
    item_drafter_writer: str | None = None

    if ed is not None:
        free_clean = _strip_leading_segments(ed["edited_text"], prep["leading_texts"])
        free_part: dict[str, Any] = {"part": "free", "text": free_clean, "writer": f"seat:{ed['seat']}"}
        seen_di = live_di or cached_flagged_di
        eff_draft_writer = (
            (seen_di["drafter_writer"] if seen_di is not None else None)
            or ed.get("draft_writer")
            or (str(c_row["draft_offer_writer"]) if (c_row and c_row.get("draft_offer_writer")) else None)
        )
        eff_draft_text = (
            (seen_di["draft"] if seen_di is not None else None)
            or ed.get("draft_text")
            or (str(c_row["draft_offer"]) if (c_row and c_row.get("draft_offer")) else None)
        )
        if eff_draft_writer or eff_draft_text:
            if eff_draft_writer:
                free_part["draft_writer"] = eff_draft_writer
            stratum = "captioner_assisted"
        else:
            stratum = "human"
        parts.append(free_part)
        item_drafter_writer = eff_draft_writer
        review_draft_info, offer_info = seen_di, None
    else:
        stratum, review_draft_info, offer_info = _resolve_unedited_free_part(
            e,
            prep,
            parts,
            is_flagged=is_flagged,
            draft_all=draft_all,
            live_di=live_di,
            cached_flagged_di=cached_flagged_di,
            c_row=c_row,
        )

    final_caption = _join_caption_parts([p["text"] for p in parts])
    writers = [str(p["writer"]) for p in parts]
    meta_entry = {
        "author_kind": stratum,
        "source": e["record_writer"],
        "original_text": e["text"],
        "writers": writers,
        "parts": parts,
        "final_caption": final_caption,
        "draft_info": review_draft_info,
        "offer_info": offer_info,
        "drafter_writer": item_drafter_writer,
        "draft_text": (
            review_draft_info["draft"]
            if review_draft_info is not None
            else (ed.get("draft_text") if ed is not None else None)
        ),
        "seat_edit": ed["edited_text"] if ed else None,
        "seat_id": ed["seat"] if ed else None,
    }
    manifest_item = {
        "id": rid,
        "image": prep["img_name"],
        "asset_path": e["asset_path"],
        "sha256": prep["img_sha"],
        "caption": final_caption,
        "source": e["record_writer"],
        "author_kind": stratum,
        "gate_status": "unchecked",
        "flags": [],
        "reasons": [],
        "writers": writers,
        "parts": parts,
        "drafter_writer": item_drafter_writer,
    }
    return final_caption, meta_entry, manifest_item


def _apply_composed_audit_row(
    r: dict,
    m: dict[str, Any],
    *,
    is_unedited_flagged: bool,
    base_r: dict | None,
) -> None:
    if is_unedited_flagged and base_r and base_r["flags"]:
        merged_flags = list(r["flags"])
        merged_reasons = list(r["reasons"])
        for flg in base_r["flags"]:
            if flg not in merged_flags:
                merged_flags.append(flg)
        for rsn in base_r["reasons"]:
            if rsn not in merged_reasons:
                merged_reasons.append(rsn)
        r["flags"] = merged_flags
        r["reasons"] = merged_reasons
        r["passed_model_free"] = len(merged_flags) == 0
        r["gate_status"] = "failed" if merged_flags else r["gate_status"]
        r["passed"] = r["gate_status"] == "passed"

    r["original_text"] = m["original_text"]
    r["author_kind"] = m["author_kind"]
    r["writers"] = list(m["writers"])
    r["parts"] = m["parts"]
    r["final_caption"] = m["final_caption"]
    r["seat_edit"] = m["seat_edit"]
    r["seat_id"] = m["seat_id"]
    di = m["draft_info"]
    if di is not None:
        r["draft"] = di["draft"]
        r["florence2_draft"] = di["draft"]
        r["drafter_id"] = di["drafter_id"]
        r["drafter_revision"] = di["drafter_revision"]
        r["drafter_prompt"] = di["drafter_prompt"]
        r["drafter_prompt_sha256"] = di["drafter_prompt_sha256"]
        r["drafter_raw_output"] = di["drafter_raw_output"]
        r["drafter_writer"] = di["drafter_writer"]
        if is_unedited_flagged:
            r["author_kind"] = "captioner_assisted"
            r["caption_stratum"] = "captioner_assisted"
            if di["drafter_writer"] and di["drafter_writer"] not in r["writers"]:
                r["writers"].append(str(di["drafter_writer"]))
    else:
        if m["draft_text"]:
            r["draft"] = m["draft_text"]
            r["florence2_draft"] = m["draft_text"]
        if m["drafter_writer"]:
            r["drafter_writer"] = m["drafter_writer"]

    off = m["offer_info"]
    if off is not None:
        r["draft_offer"] = off["draft"]
        r["draft_offer_writer"] = off["drafter_writer"]
        if off.get("drafter_id"):
            r["_offer_raw"] = {
                "drafter_id": off["drafter_id"],
                "drafter_revision": off["drafter_revision"],
                "drafter_prompt": off["drafter_prompt"],
                "drafter_prompt_sha256": off["drafter_prompt_sha256"],
                "drafter_writer": off["drafter_writer"],
                "raw_output": off["drafter_raw_output"],
                "draft": off["draft"],
            }


def _recompute_composed_audit_summary(audit: dict, manifest_items: list[dict]) -> None:
    audit_rows_by_id = {str(r["id"]): r for r in audit["records"]}
    for it in manifest_items:
        ar = audit_rows_by_id.get(str(it["id"]))
        if ar is not None:
            it["gate_status"] = ar["gate_status"]
            it["flags"] = list(ar["flags"])
            it["reasons"] = list(ar["reasons"])
    audit["flagged"] = [r for r in audit["records"] if r["gate_status"] == "failed"]
    audit["queue"] = audit["flagged"]
    audit["flagged_count"] = len(audit["flagged"])
    audit["passed_model_free_count"] = sum(1 for r in audit["records"] if r["passed_model_free"])
    audit["passed_count"] = sum(1 for r in audit["records"] if r["passed"])
    audit["unchecked_count"] = sum(1 for r in audit["records"] if r["gate_status"] == "unchecked")
    audit["passed_gate"] = len(audit["records"]) > 0 and audit["passed_count"] == len(audit["records"])
    audit["passed_model_free_gate"] = len(audit["records"]) > 0 and audit["flagged_count"] == 0
    audit["strata_counts"] = _count_strata(audit["records"])


def compose_captions(
    project: str,
    out_dir: str,
    *,
    caption_rules: CaptionRules | dict | str | None = None,
    drafter=None,
    draft_all: bool = False,
    seat_edits: dict[str, dict] | None = None,
    dhashes: dict[str, str] | None = None,
    image_vecs: dict[str, Any] | None = None,
    token_counter: Callable[[list[str]], list[int]] | dict[str, int] | None = None,
    manifest_name: str = CAPTION_MANIFEST_FILENAME,
    sidecars: bool = False,
    pool_detection: dict | None = None,
) -> dict:
    """Compose final training captions under `out_dir` (never inside `project`) and emit a lane-3 dataset manifest.

    Each final caption is assembled from:
    1. `prefix` verbatim from project config (`config:<file>:<line>`);
    2. `class` required terms verbatim from project config (`config:<file>:<line>`);
    3. optional `backdrop` slot (`record:<file>`, `sidecar:<file>`, or `config:<file>:<line>`);
    4. free visible-content part from an imported `seat:<name>` edit if one exists, else the existing approved
       record/sidecar description (`record:<file>` or `sidecar:<file>`).

    Drafting rules:
    - By default (`draft_all=False`), `compose` drafts ONLY records flagged by the model-free gate; unflagged records
      keep their text, `writers`, and `author_kind` untouched.
    - Flagged records' drafts go to the review queue (`description-review.jsonl` and `description-worksheet.md`),
      never straight into the training caption until a seat edit is imported.
    - With `draft_all=True` (`--all`), unflagged records are also drafted, and the draft is written beside the
      original solely as `draft_offer` (with `draft_offer_writer`); human and sidecar text is never replaced.
    """
    from dataset_desk import description_gate, desk

    _ensure_out_outside_project(project, out_dir)
    rules = (
        coerce_caption_rules(caption_rules, project=project)
        if caption_rules is not None
        else load_caption_rules(project=project)
    )
    if rules is None or not rules.prefix:
        raise DeskError(
            "INPUT_BAD_ARGUMENT",
            f"compose requires a non-empty 'prefix' in {CAPTION_RULES_FILENAME} or --caption-config <path>",
        )

    eff_pd = (
        pool_detection
        if pool_detection is not None
        else desk.check_multimodal_pool(project, "none", images_only=True)
    )
    raw_recs, missing_sidecars = _load_compose_records(project, out_dir, sidecars=sidecars, eff_pd=eff_pd)
    extracted = [e for e in (extract_record_fields(r) for r in raw_recs) if e["status"] == "approved"]
    if not extracted:
        raise DeskError("INPUT_BAD_ARGUMENT", f"no approved records found in {project!r}")

    edits_map = load_seat_edits(out_dir)
    if seat_edits:
        edits_map.update(seat_edits)
    cached_rev = _load_cached_review_rows(out_dir)
    prep_by_id, existing_composed_by_id = _prepare_record_parts(project, extracted, rules)

    base_audit = description_gate.audit_records(raw_recs, token_counter=token_counter, caption_rules=None)
    base_rows_by_id = {str(r["id"]): r for r in base_audit["records"]}
    existing_comp_audit = description_gate.audit_records(
        raw_recs,
        queries=existing_composed_by_id,
        token_counter=token_counter,
        caption_rules=rules,
        allow_composed_source=True,
    )
    existing_comp_rows_by_id = {str(r["id"]): r for r in existing_comp_audit["records"]}
    flagged_ids = {
        str(e["id"])
        for e in extracted
        if (
            not base_rows_by_id[str(e["id"])]["passed_model_free"]
            or not existing_comp_rows_by_id[str(e["id"])]["passed_model_free"]
        )
    }

    live_drafts = _run_compose_drafter(
        drafter, extracted, prep_by_id, edits_map, flagged_ids, draft_all=draft_all
    )
    composed_by_id: dict[str, str] = {}
    meta_by_id: dict[str, dict] = {}
    manifest_items: list[dict] = []
    for e in extracted:
        rid = str(e["id"])
        final_caption, meta_entry, manifest_item = _assemble_composed_entry(
            e,
            prep_by_id[rid],
            ed=edits_map.get(rid),
            c_row=cached_rev.get(rid),
            live_di=live_drafts.get(rid),
            is_flagged=rid in flagged_ids,
            draft_all=draft_all,
        )
        composed_by_id[rid] = final_caption
        meta_by_id[rid] = meta_entry
        manifest_items.append(manifest_item)

    audit = description_gate.audit_records(
        raw_recs,
        queries=composed_by_id,
        token_counter=token_counter,
        caption_rules=rules,
        allow_composed_source=True,
    )
    audit["pool_detection"] = eff_pd
    if missing_sidecars:
        audit["images_without_sidecar"] = list(missing_sidecars)
    first_d_info = next(
        (
            m["draft_info"] or (m["offer_info"] if (m["offer_info"] and m["offer_info"].get("drafter_id")) else None)
            for m in meta_by_id.values()
            if (m["draft_info"] is not None or (m["offer_info"] and m["offer_info"].get("drafter_id")))
        ),
        None,
    )
    if first_d_info is not None:
        audit["drafter_id"] = first_d_info["drafter_id"]
        audit["drafter_revision"] = first_d_info["drafter_revision"]
        audit["drafter_prompt"] = first_d_info["drafter_prompt"]
        audit["drafter_prompt_sha256"] = first_d_info["drafter_prompt_sha256"]

    for r in audit["records"]:
        rid_str = str(r["id"])
        m = meta_by_id.get(rid_str)
        if m is not None:
            _apply_composed_audit_row(
                r,
                m,
                is_unedited_flagged=(rid_str not in edits_map and rid_str in flagged_ids),
                base_r=base_rows_by_id.get(rid_str),
            )

    _recompute_composed_audit_summary(audit, manifest_items)
    manifest_strata_counts = _count_strata(manifest_items)
    rev_jsonl, rev_ws = write_review_files(
        project,
        out_dir,
        audit,
        dhashes=dhashes,
        image_vecs=image_vecs,
        seat_edits=edits_map,
        pool_detection=eff_pd,
    )

    os.makedirs(out_dir, exist_ok=True)
    manifest_path = os.path.join(out_dir, manifest_name)
    manifest_doc = {
        "pool_detection": eff_pd,
        "strata_counts": manifest_strata_counts,
        "items": manifest_items,
    }
    with open(manifest_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest_doc, f, indent=2, ensure_ascii=False)
        f.write("\n")
    desk.write_pool_detection_status(out_dir, eff_pd, command="compose")

    return {
        "manifest_path": manifest_path,
        "review_jsonl_path": rev_jsonl,
        "worksheet_path": rev_ws,
        "items": manifest_items,
        "strata_counts": manifest_strata_counts,
        "images_without_sidecar": missing_sidecars,
        "pool_detection": eff_pd,
        "audit": audit,
    }
