"""Review worksheet I/O, blind drafting helpers, and seat-edit re-import for description_gate."""

from __future__ import annotations

import hashlib
import json
import os
import re
from typing import Any

from dataset_desk.assets import project_asset
from dataset_desk.errors import DeskError
from dataset_desk.siblings import SiblingIndex, fallback_hash as _fallback_hash_hex

SEAT_EDITS_FILENAME = "seat-edits.jsonl"
DRAFTER_RAW_FILENAME = "drafter-raw.jsonl"
KNOWN_AUTHOR_STRATA: tuple[str, ...] = (
    "human",
    "sidecar",
    "captioner_assisted",
    "captioner_draft_unedited",
)
WORKSHEET_INSTRUCTION = (
    "describe this picture in 15–35 words so a person could pick it out from the siblings shown"
)
_WS_DRAFTER_RE = re.compile(r"^Drafter:\s*`([^`]+)`\s*@\s*`([^`]+)`")
_SEAT_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_UNESCAPED_PIPE_RE = re.compile(r"(?<!\\)\|")


def _count_strata(rows: list[dict]) -> dict[str, int]:
    counts = {s: 0 for s in KNOWN_AUTHOR_STRATA}
    for r in rows:
        ak = r.get("author_kind")
        if isinstance(ak, str):
            counts[ak] = counts.get(ak, 0) + 1
    return counts


def prompt_sha256(prompt: str | None) -> str:
    """Return the 64-hex SHA-256 digest of a drafter prompt string (UTF-8)."""
    return hashlib.sha256((prompt or "").encode("utf-8")).hexdigest()


def drafter_writer_id(drafter_id: str, drafter_rev: str, drafter_prompt: str | None = None) -> str:
    """Format the per-part provenance writer id `drafter:<id>@<rev>:<prompt sha>`."""
    return f"drafter:{drafter_id}@{drafter_rev}:{prompt_sha256(drafter_prompt)}"


def _hamming_hex(a: str, b: str) -> int:
    return (int(a, 16) ^ int(b, 16)).bit_count()


def _escape_md_cell(val: str | None) -> str:
    return (val or "").replace("|", "\\|").replace("\n", " ").strip()


def _ensure_out_outside_project(project: str | None, out_dir: str) -> None:
    if not project:
        return
    abs_proj = os.path.abspath(project)
    abs_out = os.path.abspath(out_dir)
    try:
        inside = os.path.commonpath([abs_proj, abs_out]) == abs_proj
    except ValueError:
        inside = False
    if inside:
        raise DeskError(
            "PERM_OUT_INSIDE_PROJECT",
            "REFUSED: --out is inside the project; the desk never writes into a project",
        )


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _load_jsonl_by_id(out_dir: str, filename: str) -> dict[str, dict]:
    path = os.path.join(out_dir, filename)
    if not os.path.isfile(path):
        return {}
    by_id: dict[str, dict] = {}
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(row, dict) and isinstance(row.get("id"), (str, int)) and row.get("id"):
                        by_id[str(row["id"])] = row
    except (OSError, UnicodeDecodeError):
        return {}
    return by_id


def _load_cached_review_rows(out_dir: str) -> dict[str, dict]:
    return _load_jsonl_by_id(out_dir, "description-review.jsonl")


def _load_drafter_raw_rows(out_dir: str) -> dict[str, dict]:
    return _load_jsonl_by_id(out_dir, DRAFTER_RAW_FILENAME)


def load_seat_edits(out_dir: str) -> dict[str, dict]:
    """Load previously imported seat edits from `<out_dir>/seat-edits.jsonl`."""
    p = os.path.join(out_dir, SEAT_EDITS_FILENAME)
    if not os.path.isfile(p):
        return {}
    by_id: dict[str, dict] = {}
    try:
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except (json.JSONDecodeError, RecursionError):
                    continue
                if (
                    isinstance(row, dict)
                    and isinstance(row.get("id"), (str, int))
                    and row.get("id")
                    and isinstance(row.get("edited_text"), str)
                    and row.get("edited_text")
                    and isinstance(row.get("seat"), str)
                    and row.get("seat")
                ):
                    by_id[str(row["id"])] = row
    except (OSError, UnicodeDecodeError):
        return {}
    return by_id


def _split_md_table_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|") and not stripped.endswith("\\|"):
        stripped = stripped[:-1]
    return [c.replace("\\|", "|").strip() for c in _UNESCAPED_PIPE_RE.split(stripped)]


def draft_flagged_records(
    project: str,
    audit: dict,
    drafter,
    *,
    draft_all: bool = False,
) -> dict:
    """Ask plain-sight (Florence-2), Qwen3-VL, or a test drafter for a blind draft of flagged records.

    Passes ONLY the image file path to the drafter — never the generation prompt, `canon.subject`, or the current text.
    Stores the prompt text, prompt SHA-256, and full raw output with each draft. When `draft_all=True` (`--all`),
    unflagged records are also drafted as side-by-side offers (`draft_offer` / `draft_offer_writer`) without touching
    their caption text, `writers`, or `author_kind`.
    """
    flagged = list(audit.get("flagged") or [])
    offer_rows = (
        [r for r in (audit.get("records") or []) if r.get("passed_model_free") and not r.get("seat_edit")]
        if draft_all
        else []
    )
    targets = flagged + offer_rows
    drafter_id = getattr(drafter, "drafter_id", getattr(drafter, "name", None))
    drafter_rev = getattr(drafter, "revision", None)
    d_prompt = getattr(drafter, "prompt", None)
    d_prompt_sha = prompt_sha256(d_prompt)
    if not targets:
        audit["drafter_id"] = drafter_id
        audit["drafter_revision"] = drafter_rev
        audit["drafter_prompt"] = d_prompt
        audit["drafter_prompt_sha256"] = d_prompt_sha
        return audit

    image_paths = [
        project_asset(project, r["asset_path"]) if r.get("asset_path") else ""
        for r in targets
    ]
    drafts = drafter.draft(image_paths)
    # Re-read drafter_id and revision after lazy _ensure_model() inside draft()
    drafter_id = getattr(drafter, "drafter_id", getattr(drafter, "name", "plain-sight"))
    drafter_rev = getattr(drafter, "revision", "unknown")
    raw_map = getattr(drafter, "raw_outputs", None) or {}
    last_raw = getattr(drafter, "last_raw_outputs", None)
    d_writer = drafter_writer_id(drafter_id, drafter_rev, d_prompt)

    for idx, (r, img_p, dtext) in enumerate(zip(targets, image_paths, drafts, strict=True)):
        clean = (dtext or "").strip()
        raw_out = (
            last_raw[idx]
            if (isinstance(last_raw, list) and idx < len(last_raw))
            else raw_map.get(img_p, dtext or "")
        )
        if not r.get("passed_model_free"):
            r["draft"] = clean
            r["florence2_draft"] = clean
            r["author_kind"] = "captioner_assisted"
            r["caption_stratum"] = "captioner_assisted"
            r["drafter_id"] = drafter_id
            r["drafter_revision"] = drafter_rev
            r["drafter_prompt"] = d_prompt
            r["drafter_prompt_sha256"] = d_prompt_sha
            r["drafter_raw_output"] = raw_out
            r["drafter_writer"] = d_writer
            existing_w = list(r.get("writers") or [])
            if d_writer not in existing_w:
                existing_w.append(d_writer)
            r["writers"] = existing_w
        else:
            r["draft_offer"] = clean
            r["draft_offer_writer"] = d_writer
            r["_offer_raw"] = {
                "drafter_id": drafter_id,
                "drafter_revision": drafter_rev,
                "drafter_prompt": d_prompt,
                "drafter_prompt_sha256": d_prompt_sha,
                "drafter_writer": d_writer,
                "raw_output": raw_out,
                "draft": clean,
            }

    audit["drafter_id"] = drafter_id
    audit["drafter_revision"] = drafter_rev
    audit["drafter_prompt"] = d_prompt
    audit["drafter_prompt_sha256"] = d_prompt_sha
    audit["strata_counts"] = _count_strata(audit.get("records") or [])
    return audit


def write_drafter_raw(
    out_dir: str,
    rows: list[dict],
    *,
    pool_detection: dict | None = None,
) -> str | None:
    """Persist per-image full raw drafter outputs under `<out_dir>/drafter-raw.jsonl` when present."""
    raw_entries: list[dict] = []
    for r in rows:
        if r.get("drafter_id") and (
            r.get("drafter_raw_output") is not None or r.get("draft") or r.get("florence2_draft")
        ):
            raw_entries.append({
                "id": r["id"],
                "asset_path": r.get("asset_path", ""),
                "drafter_id": r.get("drafter_id"),
                "drafter_revision": r.get("drafter_revision"),
                "drafter_prompt": r.get("drafter_prompt"),
                "drafter_prompt_sha256": r.get("drafter_prompt_sha256"),
                "drafter_writer": r.get("drafter_writer"),
                "raw_output": (
                    r["drafter_raw_output"]
                    if r.get("drafter_raw_output") is not None
                    else (r.get("draft") or r.get("florence2_draft") or "")
                ),
                "draft": r.get("draft") or r.get("florence2_draft") or "",
            })
        elif isinstance(r.get("_offer_raw"), dict):
            off = r["_offer_raw"]
            raw_entries.append({
                "id": r["id"],
                "asset_path": r.get("asset_path", ""),
                "drafter_id": off.get("drafter_id"),
                "drafter_revision": off.get("drafter_revision"),
                "drafter_prompt": off.get("drafter_prompt"),
                "drafter_prompt_sha256": off.get("drafter_prompt_sha256"),
                "drafter_writer": off.get("drafter_writer"),
                "raw_output": off.get("raw_output") if off.get("raw_output") is not None else (off.get("draft") or ""),
                "draft": off.get("draft") or "",
            })
    if not raw_entries:
        return None
    os.makedirs(out_dir, exist_ok=True)
    raw_path = os.path.join(out_dir, DRAFTER_RAW_FILENAME)
    with open(raw_path, "w", encoding="utf-8") as f:
        for row_doc in raw_entries:
            if pool_detection is not None:
                row_doc["pool_detection"] = pool_detection
            f.write(json.dumps(row_doc, ensure_ascii=False) + "\n")
    return raw_path


def _build_pool_assets(dh_map: dict[str, str], records: list[dict]) -> list[dict]:
    pool_assets: list[dict] = []
    seen_pool: set[str] = set()
    for path_key, dh_val in sorted(dh_map.items()):
        norm_p = path_key.replace("\\", "/")
        if norm_p not in seen_pool:
            seen_pool.add(norm_p)
            pool_assets.append({"asset_path": norm_p, "dhash": dh_val})
    for r in records:
        ap = (r.get("asset_path") or "").replace("\\", "/")
        if ap and ap not in seen_pool:
            seen_pool.add(ap)
            pool_assets.append({"asset_path": ap, "dhash": dh_map.get(ap) or _fallback_hash_hex(ap)})
    return pool_assets


def _build_review_jsonl_row(
    r: dict,
    *,
    siblings: SiblingIndex,
    edits: dict[str, dict],
    stopwords_sha: str,
    eff_pool_detection: dict | None,
) -> dict[str, Any]:
    sibs = siblings.select(r["asset_path"]) if not r["passed_model_free"] else []
    ed_entry = edits.get(str(r["id"]))
    seat_edit_val = r.get("seat_edit") or (ed_entry["edited_text"] if ed_entry else None)
    seat_id_val = r.get("seat_id") or (ed_entry["seat"] if ed_entry else None)
    ed_draft_text = (ed_entry.get("draft_text") if ed_entry else None) or ""
    ed_draft_writer = ed_entry.get("draft_writer") if ed_entry else None
    draft_val = r.get("draft") or r.get("florence2_draft") or ed_draft_text
    drafter_writer_val = r.get("drafter_writer") or ed_draft_writer
    row_author_kind = r["author_kind"]
    row_writers = r.get("writers")
    if ed_entry is not None and not r.get("final_caption"):
        row_author_kind = (
            "captioner_assisted"
            if (r.get("drafter_id") or ed_draft_writer or ed_draft_text)
            else "human"
        )
        w_list = list(row_writers or [])
        if ed_draft_writer and ed_draft_writer not in w_list:
            w_list.append(str(ed_draft_writer))
        ed_writer = ed_entry.get("writer") or f"seat:{ed_entry['seat']}"
        if not w_list or w_list[-1] != ed_writer:
            w_list.append(str(ed_writer))
        row_writers = w_list

    row_out: dict[str, Any] = {
        "id": r["id"],
        "asset_path": r["asset_path"],
        "caption_class": r.get("caption_class"),
        "status": r["status"],
        "source": r["source"],
        "gate_status": r["gate_status"],
        "passed_model_free": r["passed_model_free"],
        "passed": r["passed"],
        "author_kind": row_author_kind,
        "drafter_id": r["drafter_id"],
        "drafter_revision": r["drafter_revision"],
        "drafter_prompt": r.get("drafter_prompt"),
        "drafter_prompt_sha256": r.get("drafter_prompt_sha256"),
        "drafter_raw_output": r.get("drafter_raw_output"),
        "drafter_writer": drafter_writer_val,
        "draft": draft_val,
        "florence2_draft": r.get("florence2_draft") or draft_val,
        "draft_offer": r.get("draft_offer"),
        "draft_offer_writer": r.get("draft_offer_writer"),
        "seat_edit": seat_edit_val,
        "seat_id": seat_id_val,
        "writers": row_writers,
        "parts": r.get("parts"),
        "final_caption": r.get("final_caption"),
        "siblings": sibs,
        "flags": r["flags"],
        "reasons": r["reasons"],
        "word_count": r["word_count"],
        "content_word_count": r["content_word_count"],
        "prompt_word_share": r["prompt_word_share"],
        "prompt_content_word_share": r["prompt_content_word_share"],
        "prompt_contiguous_run": r["prompt_contiguous_run"],
        "wraps_canon_subject": r["wraps_canon_subject"],
        "max_content_jaccard": r["max_content_jaccard"],
        "duplicate_group_size": r["duplicate_group_size"],
        "siglip2_tokens": r["siglip2_tokens"],
        "stopwords_sha256": stopwords_sha,
        "current_text": r.get("original_text") or r["text"] or r["judgment_explanation"],
        "canon_subject": r["canon_subject"],
        "prompt": r["prompt"],
    }
    if eff_pool_detection is not None:
        row_out["pool_detection"] = eff_pool_detection
    return row_out


def _format_passing_worksheet_section(
    human_rows: list[dict],
    edits: dict[str, dict],
    fmt_link,
) -> list[str]:
    if not human_rows:
        return []
    if any(r.get("draft_offer") for r in human_rows):
        lines = [
            "",
            "## Existing descriptions passing model-free gate "
            "(`author_kind: human | sidecar`; `--all` offers beside originals)",
            "",
            "| id | target image | gate_status | author_kind | original text "
            "| draft_offer | draft_offer_writer | edited text | seat_id |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for r in human_rows:
            orig_clean = _escape_md_cell(r.get("original_text") or r.get("text") or r.get("judgment_explanation"))
            offer_clean = _escape_md_cell(r.get("draft_offer"))
            offer_w_clean = (
                f"`{_escape_md_cell(r.get('draft_offer_writer'))}`" if r.get("draft_offer_writer") else ""
            )
            ed_entry = edits.get(str(r["id"]))
            seat_edit_clean = _escape_md_cell(r.get("seat_edit") or (ed_entry["edited_text"] if ed_entry else ""))
            seat_id_clean = _escape_md_cell(r.get("seat_id") or (ed_entry["seat"] if ed_entry else ""))
            lines.append(
                f"| `{r['id']}` | {fmt_link(r['asset_path'])} | `{r['gate_status']}` | `{r['author_kind']}` | "
                f"{orig_clean} | {offer_clean} | {offer_w_clean} | {seat_edit_clean} | {seat_id_clean} |"
            )
        return lines

    lines = [
        "",
        "## Existing descriptions passing model-free gate (`author_kind: human | sidecar`)",
        "",
        "| id | target image | gate_status | author_kind |",
        "|---|---|---|---|",
    ]
    for r in human_rows:
        lines.append(f"| `{r['id']}` | {fmt_link(r['asset_path'])} | `{r['gate_status']}` | `{r['author_kind']}` |")
    return lines


def write_review_files(
    project: str,
    out_dir: str,
    audit: dict,
    *,
    dhashes: dict[str, str] | None = None,
    image_vecs: dict[str, Any] | None = None,
    seat_edits: dict[str, dict] | None = None,
    pool_detection: dict | None = None,
) -> tuple[str, str]:
    """Write description-review.jsonl and description-worksheet.md under out_dir.

    The blind worksheet shows for every flagged record:
    - the id;
    - the target image;
    - 3 to 5 sibling images from dHash / DINOv2 image-only similarity (never text embeddings in a locked pool);
    - the instruction;
    - author_kind;
    - the drafter's draft;
    - a column for the seat's edited text and seat_id.

    The worksheet NEVER shows the current text, `canon.subject`, the drafter prompt, or the generation prompt.
    """
    from dataset_desk import description_gate

    os.makedirs(out_dir, exist_ok=True)
    eff_pool_detection = pool_detection if pool_detection is not None else audit.get("pool_detection")
    edits = seat_edits if seat_edits is not None else load_seat_edits(out_dir)
    pool_assets = _build_pool_assets(dict(dhashes or {}), audit["records"])

    siblings = SiblingIndex(pool_assets, image_vecs)
    write_drafter_raw(out_dir, audit["records"], pool_detection=eff_pool_detection)

    jsonl_path = os.path.join(out_dir, "description-review.jsonl")
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for r in audit["records"]:
            row_out = _build_review_jsonl_row(
                r,
                siblings=siblings,
                edits=edits,
                stopwords_sha=audit["stopwords_sha256"],
                eff_pool_detection=eff_pool_detection,
            )
            f.write(json.dumps(row_out, ensure_ascii=False) + "\n")

    def _fmt_link(asset: str) -> str:
        if not asset:
            return "(no image path)"
        return f"[{asset}]({description_gate.link_target(project_asset(project, asset), out_dir)})"

    sib_mode = "dHash/DINOv2 image-only" if image_vecs else "dHash"
    ws_path = os.path.join(out_dir, "description-worksheet.md")
    lines = [
        f"# Re-description worksheet: {os.path.basename(os.path.abspath(project))}",
        "",
        f"**Instruction:** {WORKSHEET_INSTRUCTION}",
        "",
        f"Stopwords sha256: `{audit['stopwords_sha256']}`.",
    ]
    if eff_pool_detection is not None:
        lines.append(description_gate.format_pool_detection_note(eff_pool_detection))
    if audit.get("drafter_id"):
        lines.append(f"Drafter: `{audit['drafter_id']}` @ `{audit.get('drafter_revision', 'unknown')}`.")
    lines += [
        "",
        f"| id | target image | sibling images (nearest by {sib_mode}) | instruction | author_kind | Florence-2 draft | edited text | seat_id |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in audit["flagged"]:
        sib_paths = siblings.select(r["asset_path"])
        sib_links = ", ".join(_fmt_link(sp) for sp in sib_paths) if sib_paths else "(none)"
        draft_clean = _escape_md_cell(r.get("draft") or r.get("florence2_draft"))
        ed_entry = edits.get(str(r["id"]))
        seat_edit_clean = _escape_md_cell(r.get("seat_edit") or (ed_entry["edited_text"] if ed_entry else ""))
        seat_id_clean = _escape_md_cell(r.get("seat_id") or (ed_entry["seat"] if ed_entry else ""))
        lines.append(
            f"| `{r['id']}` | {_fmt_link(r['asset_path'])} | {sib_links} | {WORKSHEET_INSTRUCTION} | "
            f"`{r['author_kind']}` | {draft_clean} | {seat_edit_clean} | {seat_id_clean} |"
        )

    human_rows = [r for r in audit["records"] if r["passed_model_free"]]
    lines.extend(_format_passing_worksheet_section(human_rows, edits, _fmt_link))

    missing_sc = list(audit.get("images_without_sidecar") or [])
    if missing_sc:
        lines += ["", "## Images without `.txt` sidecar (reported, never invented)", ""]
        lines.extend(f"- {_fmt_link(rel_img)}" for rel_img in missing_sc)

    with open(ws_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return jsonl_path, ws_path


def _extract_header_drafter_writer(raw_lines: list[str]) -> str | None:
    for line in raw_lines[:20]:
        m_dr = _WS_DRAFTER_RE.match(line.strip())
        if m_dr:
            return drafter_writer_id(m_dr.group(1).strip(), m_dr.group(2).strip(), None)
    return None


def _parse_worksheet_header(lower_cells: list[str]) -> dict[str, int] | None:
    if "id" not in lower_cells or "edited text" not in lower_cells:
        return None
    draft_idx = -1
    for key in ("florence-2 draft", "draft_offer", "draft"):
        if key in lower_cells:
            draft_idx = lower_cells.index(key)
            break
    return {
        "id": lower_cells.index("id"),
        "edit": lower_cells.index("edited text"),
        "seat": lower_cells.index("seat_id") if "seat_id" in lower_cells else -1,
        "offer_writer": lower_cells.index("draft_offer_writer") if "draft_offer_writer" in lower_cells else -1,
        "draft": draft_idx,
    }


def _drafter_writer_from_cached(row: dict | None) -> str | None:
    if not row:
        return None
    if row.get("drafter_writer"):
        return str(row["drafter_writer"])
    if row.get("draft_offer_writer"):
        return str(row["draft_offer_writer"])
    if row.get("drafter_id"):
        return drafter_writer_id(
            str(row["drafter_id"]),
            str(row.get("drafter_revision") or "unknown"),
            row.get("drafter_prompt"),
        )
    return None


def _resolve_seen_draft(
    *,
    ws_draft: str,
    ws_offer_writer: str,
    draft_idx: int,
    rev_row: dict | None,
    raw_row: dict | None,
    prev_ed: dict | None,
    header_drafter_writer: str | None,
) -> tuple[str | None, str | None]:
    rev_draft_writer = ws_offer_writer or _drafter_writer_from_cached(rev_row) or _drafter_writer_from_cached(raw_row)
    if ws_draft:
        writer = (
            rev_draft_writer
            or (str(prev_ed["draft_writer"]) if (prev_ed and prev_ed.get("draft_writer")) else None)
            or header_drafter_writer
            or drafter_writer_id("worksheet", "unknown", None)
        )
        return ws_draft, writer
    if draft_idx < 0 and rev_row:
        cached_text = (rev_row.get("draft") or rev_row.get("florence2_draft") or rev_row.get("draft_offer") or "").strip()
        if cached_text:
            return cached_text, rev_draft_writer
    return None, None


def _parse_worksheet_row(
    cells: list[str],
    cols: dict[str, int],
    *,
    default_seat: str,
    cached_rev: dict[str, dict],
    cached_raw: dict[str, dict],
    merged: dict[str, dict],
    header_drafter_writer: str | None,
    ws_sha: str,
    eff_pd: dict,
) -> dict | None:
    if len(cells) <= max(cols["id"], cols["edit"]):
        return None
    rid = cells[cols["id"]].strip().strip("`").strip()
    edit_text = cells[cols["edit"]].strip()
    if not rid or not edit_text:
        return None
    seat_idx = cols["seat"]
    row_seat = cells[seat_idx].strip().strip("`").strip() if (0 <= seat_idx < len(cells)) else ""
    eff_seat = row_seat or default_seat
    if not eff_seat:
        raise DeskError(
            "INPUT_BAD_ARGUMENT",
            f"edited row {rid!r} has no seat id; pass --seat <name> or fill the seat_id column",
        )
    if not _SEAT_NAME_RE.match(eff_seat):
        raise DeskError("INPUT_BAD_ARGUMENT", f"invalid seat name {eff_seat!r} on row {rid!r}")

    draft_idx = cols["draft"]
    offer_idx = cols["offer_writer"]
    ws_draft = cells[draft_idx].strip() if (0 <= draft_idx < len(cells)) else ""
    ws_offer_writer = cells[offer_idx].strip().strip("`").strip() if (0 <= offer_idx < len(cells)) else ""
    seen_draft_text, seen_draft_writer = _resolve_seen_draft(
        ws_draft=ws_draft,
        ws_offer_writer=ws_offer_writer,
        draft_idx=draft_idx,
        rev_row=cached_rev.get(rid),
        raw_row=cached_raw.get(rid),
        prev_ed=merged.get(rid),
        header_drafter_writer=header_drafter_writer,
    )
    return {
        "id": rid,
        "edited_text": edit_text,
        "seat": eff_seat,
        "writer": f"seat:{eff_seat}",
        "draft_text": seen_draft_text,
        "draft_writer": seen_draft_writer,
        "worksheet_sha256": ws_sha,
        "pool_detection": eff_pd,
    }


def _sync_review_jsonl_with_edits(out_dir: str, merged: dict[str, dict], eff_pd: dict) -> None:
    rev_path = os.path.join(out_dir, "description-review.jsonl")
    if not os.path.isfile(rev_path):
        return
    with open(rev_path, encoding="utf-8") as f:
        updated_rev = [json.loads(line) for line in f if line.strip()]
    for r in updated_rev:
        ed = merged.get(str(r.get("id")))
        r["pool_detection"] = eff_pd
        if ed is None:
            continue
        r["seat_edit"] = ed["edited_text"]
        r["seat_id"] = ed["seat"]
        has_draft = bool(
            r.get("drafter_id") or r.get("draft_offer_writer") or ed.get("draft_writer") or ed.get("draft_text")
        )
        r["author_kind"] = "captioner_assisted" if has_draft else "human"
        if ed.get("draft_text") and not (r.get("draft") or r.get("florence2_draft")):
            r["draft"] = ed["draft_text"]
            r["florence2_draft"] = ed["draft_text"]
        if ed.get("draft_writer") and not r.get("drafter_writer"):
            r["drafter_writer"] = ed["draft_writer"]
        existing_writers = list(r.get("writers") or [])
        if ed.get("draft_writer") and ed["draft_writer"] not in existing_writers:
            existing_writers.append(str(ed["draft_writer"]))
        if not existing_writers or existing_writers[-1] != ed["writer"]:
            existing_writers.append(ed["writer"])
        r["writers"] = existing_writers
    with open(rev_path, "w", encoding="utf-8") as f:
        for r in updated_rev:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def import_worksheet_edits(
    worksheet_path: str,
    out_dir: str,
    *,
    seat: str | None = None,
    project: str | None = None,
    pool_detection: dict | None = None,
) -> dict:
    """Re-import blind worksheet edits under `out_dir` and record each edit with its `seat:<name>` writer id."""
    _ensure_out_outside_project(project, out_dir)
    if not os.path.isfile(worksheet_path):
        raise DeskError("INPUT_BAD_ARGUMENT", f"worksheet file not found: {worksheet_path}")
    default_seat = (seat or "").strip()
    if default_seat and not _SEAT_NAME_RE.match(default_seat):
        raise DeskError("INPUT_BAD_ARGUMENT", f"invalid seat name {default_seat!r}: use letters, digits, '.', '_' or '-'")
    from dataset_desk import desk

    eff_pd = pool_detection
    if eff_pd is None:
        eff_pd = (
            desk.check_multimodal_pool(project, "none", images_only=True)
            if project
            else desk.resolve_pool_detection(emit_warning=True)[0]
        )

    ws_sha = _sha256_file(worksheet_path)
    try:
        with open(worksheet_path, encoding="utf-8") as f:
            raw_lines = f.readlines()
    except (OSError, UnicodeDecodeError) as err:
        raise DeskError("INPUT_BAD_ARGUMENT", f"cannot read worksheet {worksheet_path!r}: {err}", cause=err) from err

    header_drafter_writer = _extract_header_drafter_writer(raw_lines)
    cached_rev = _load_cached_review_rows(out_dir)
    cached_raw = _load_drafter_raw_rows(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    merged = load_seat_edits(out_dir)

    cols: dict[str, int] | None = None
    imported_rows: list[dict] = []
    for line in raw_lines:
        s = line.strip()
        if not s.startswith("|"):
            cols = None
            continue
        cells = _split_md_table_row(s)
        if cols is None:
            cols = _parse_worksheet_header([c.lower() for c in cells])
            continue
        if all(set(c) <= {"-", ":"} for c in cells if c):
            continue
        parsed_row = _parse_worksheet_row(
            cells,
            cols,
            default_seat=default_seat,
            cached_rev=cached_rev,
            cached_raw=cached_raw,
            merged=merged,
            header_drafter_writer=header_drafter_writer,
            ws_sha=ws_sha,
            eff_pd=eff_pd,
        )
        if parsed_row is not None:
            imported_rows.append(parsed_row)

    for row in imported_rows:
        merged[row["id"]] = row
    for existing_row in merged.values():
        existing_row["pool_detection"] = eff_pd

    edits_path = os.path.join(out_dir, SEAT_EDITS_FILENAME)
    with open(edits_path, "w", encoding="utf-8") as f:
        for rid_key in sorted(merged):
            f.write(json.dumps(merged[rid_key], ensure_ascii=False) + "\n")

    _sync_review_jsonl_with_edits(out_dir, merged, eff_pd)
    desk.write_pool_detection_status(out_dir, eff_pd, command="import-edits")
    return {
        "imported": len(imported_rows),
        "total_seat_edits": len(merged),
        "seat_edits_path": edits_path,
        "records": imported_rows,
        "pool_detection": eff_pd,
    }
