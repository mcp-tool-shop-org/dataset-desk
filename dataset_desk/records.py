"""Shared record field extraction, record loading, and wave metadata readers."""

from __future__ import annotations

import json
import os
from typing import Any

from dataset_desk.assets import project_asset


def as_clean_str(val: Any) -> str:
    return val.strip() if isinstance(val, str) else ""


def _extract_failure_modes(judgment: dict) -> list[str]:
    fmodes = judgment.get("failure_modes")
    if isinstance(fmodes, list):
        return [str(m) for m in fmodes if m]
    if judgment.get("failure_mode"):
        return [str(judgment["failure_mode"])]
    return []


def parse_raw_record_fields(raw: dict) -> dict[str, Any]:
    """Extract normalized fields shared by desk record loading and description-gate auditing."""
    canon = raw.get("canon") if isinstance(raw.get("canon"), dict) else {}
    judgment = raw.get("judgment") if isinstance(raw.get("judgment"), dict) else {}
    prov = raw.get("provenance") if isinstance(raw.get("provenance"), dict) else {}
    asset_raw = raw.get("asset_path")
    asset_path = asset_raw.replace("\\", "/") if isinstance(asset_raw, str) else ""
    status = judgment.get("status") if isinstance(judgment.get("status"), str) else None
    j_exp = as_clean_str(judgment.get("explanation"))
    c_subj = as_clean_str(canon.get("subject"))
    raw_prompt = prov.get("prompt")
    raw_ak = prov.get("author_kind") or judgment.get("author_kind")
    raw_aid = prov.get("asset_id")
    raw_rid = prov.get("render_id")
    return {
        "id": raw.get("id"),
        "asset_path": asset_path,
        "status": status,
        "judgment_explanation": j_exp,
        "canon_subject": c_subj,
        "raw_prompt": raw_prompt if isinstance(raw_prompt, str) else None,
        "prompt": as_clean_str(raw_prompt),
        "author_kind": raw_ak if isinstance(raw_ak, str) else None,
        "failure_modes": _extract_failure_modes(judgment),
        "asset_id": raw_aid if isinstance(raw_aid, str) and raw_aid else None,
        "render_id": raw_rid if isinstance(raw_rid, str) and raw_rid else None,
    }


def _resolve_sidecar_file(raw: dict) -> str:
    sc_raw = raw.get("_sidecar_file") or raw.get("sidecar_file")
    sidecar_file = sc_raw.replace("\\", "/") if isinstance(sc_raw, str) else ""
    if not sidecar_file and isinstance(raw.get("provenance"), dict):
        prov_src = raw["provenance"].get("source") or ""
        if isinstance(prov_src, str) and prov_src.startswith("sidecar:"):
            sidecar_file = prov_src[len("sidecar:"):].replace("\\", "/")
    return sidecar_file


def _normalize_record_id(rid_raw: Any) -> str | int | float | None:
    if isinstance(rid_raw, (str, int, float)) and not isinstance(rid_raw, bool):
        return rid_raw
    return str(rid_raw) if rid_raw is not None else None


def extract_record_fields(raw: dict) -> dict[str, Any]:
    """Support both raw style-dataset-lab records/*.json dicts and desk.py Item.record dicts.

    The benchmark and record description is `judgment.explanation` (or `canon.subject` only when `judgment.explanation`
    is absent, which flags `not_current_description` and `wraps_canon_subject`)."""
    if not isinstance(raw, dict):
        raw = {}
    if "judgment" in raw or "canon" in raw or "provenance" in raw:
        parsed = parse_raw_record_fields(raw)
        rid_raw = parsed["id"]
        asset_path = parsed["asset_path"]
        status = parsed["status"]
        j_exp = parsed["judgment_explanation"]
        c_subj = parsed["canon_subject"]
        prompt = parsed["prompt"]
        existing_author_kind = parsed["author_kind"]
    else:
        rid_raw = raw.get("id")
        asset_raw = raw.get("asset_path")
        asset_path = asset_raw.replace("\\", "/") if isinstance(asset_raw, str) else ""
        status = raw.get("status") if isinstance(raw.get("status"), str) else None
        j_exp = as_clean_str(raw.get("judgment_note")) or as_clean_str(raw.get("judgment_explanation"))
        c_subj = as_clean_str(raw.get("canon_subject"))
        if not j_exp and not c_subj:
            j_exp = as_clean_str(raw.get("explanation"))
        prompt = as_clean_str(raw.get("prompt"))
        raw_ak = raw.get("author_kind")
        existing_author_kind = raw_ak if isinstance(raw_ak, str) else None

    rid = _normalize_record_id(rid_raw)
    sidecar_file = _resolve_sidecar_file(raw)

    if sidecar_file:
        text = j_exp if status == "approved" else ""
        source = f"sidecar:{sidecar_file}"
        record_file = sidecar_file
        record_writer = f"sidecar:{sidecar_file}"
    else:
        if j_exp and status == "approved":
            text = j_exp
            source = "judgment.explanation"
        elif c_subj:
            text = c_subj
            source = "canon.subject"
        else:
            text = ""
            source = "none"
        rf_raw = raw.get("_record_file")
        record_file = (
            rf_raw if isinstance(rf_raw, str) and rf_raw else (f"records/{rid}.json" if rid else "records/unknown.json")
        ).replace("\\", "/")
        record_writer = f"record:{record_file}"

    return {
        "id": rid,
        "asset_path": asset_path,
        "status": status,
        "judgment_explanation": j_exp,
        "canon_subject": c_subj,
        "text": text,
        "source": source,
        "prompt": prompt,
        "existing_author_kind": existing_author_kind,
        "raw_record": raw,
        "record_file": record_file,
        "sidecar_file": sidecar_file or None,
        "record_writer": record_writer,
    }


def record_priority(rec: dict) -> tuple[int, str]:
    """Deterministic tie-breaker when byte-identical files have different records: approved beats borderline beats
    rejected beats unrecorded, then lexical id."""
    st = rec.get("status")
    rank = 0 if st == "approved" else (1 if st == "borderline" else (2 if st == "rejected" else 3))
    return (rank, str(rec.get("id") or ""))


def load_records(project: str) -> tuple[dict, list]:
    """asset_path -> the record's id, status, explanation (canon.subject, or judgment.explanation ONLY when status is
    approved), judgment_note, failure_modes, prompt, asset_id and render_id; plus the records that couldn't be read."""
    recs: dict[str, dict] = {}
    problems: list[str] = []
    rdir = os.path.join(project, "records")
    for name in sorted(os.listdir(rdir)) if os.path.isdir(rdir) else []:
        if not name.endswith(".json"):
            continue
        try:
            with open(os.path.join(rdir, name), encoding="utf-8") as f:
                r = json.load(f)
        except (OSError, json.JSONDecodeError, UnicodeDecodeError, RecursionError) as e:
            problems.append(f"{name}: {e}")
            continue
        if not isinstance(r, dict):
            problems.append(f"{name}: expected JSON object, got {type(r).__name__}")
            continue
        parsed = parse_raw_record_fields(r)
        status = parsed["status"]
        subj = parsed["canon_subject"]
        j_exp = parsed["judgment_explanation"]
        # A searchable description is canon.subject, or judgment.explanation only when status is approved.
        # Rejection notes stay in judgment_note for display and are never embedded as search descriptions.
        explanation = subj or (j_exp if status == "approved" else None) or None
        source = "canon.subject" if subj else ("judgment.explanation" if (status == "approved" and j_exp) else "none")
        asset = parsed["asset_path"]
        if asset:
            project_asset(project, asset)
        entry: dict[str, Any] = {
            "id": parsed["id"],
            "status": status,
            "explanation": explanation,
            "judgment_note": j_exp or None,
            "canon_subject": subj or None,
            "source": source,
            "prompt": parsed["raw_prompt"],
            "asset_id": parsed["asset_id"],
            "render_id": parsed["render_id"],
            "recorded": True,
        }
        if parsed["failure_modes"]:
            entry["failure_modes"] = parsed["failure_modes"]
        if asset in recs and recs[asset].get("id") != entry["id"]:
            problems.append(f"{name}: duplicate record for {asset} (already recorded by {recs[asset].get('id')})")
            if record_priority(entry) < record_priority(recs[asset]):
                recs[asset] = entry
        else:
            recs[asset] = entry
    return recs, problems


def _read_json_dict(path: str) -> dict | None:
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
    except (OSError, json.JSONDecodeError, UnicodeDecodeError, RecursionError):
        return None
    return doc if isinstance(doc, dict) else None


def _ingest_wave_generation(folder: str, gen_path: str, wave_meta: dict[str, dict]) -> None:
    gen = _read_json_dict(gen_path)
    if gen is None:
        return
    base_info = {k: gen.get(k) for k in ("wave", "base", "unet", "style_prefix", "loras") if gen.get(k)}
    items_raw = gen.get("items")
    if not isinstance(items_raw, list):
        return
    for item in items_raw:
        if not isinstance(item, dict):
            continue
        fname = item.get("file")
        if not isinstance(fname, str) or not fname:
            continue
        rel = f"outputs/{folder}/{fname}".replace("\\", "/")
        wave_meta[rel] = {
            **base_info,
            "subject_id": item.get("id"),
            "variation": item.get("variation"),
            "seed": item.get("seed"),
            "prompt": item.get("prompt"),
        }


def _ingest_curation_list(folder: str, raw_list: object, status: str, wave_meta: dict[str, dict]) -> None:
    if not isinstance(raw_list, list):
        return
    for c_item in raw_list:
        fname = c_item.get("file") if isinstance(c_item, dict) else c_item
        if not isinstance(fname, str) or not fname:
            continue
        rel = f"outputs/{folder}/{fname}".replace("\\", "/")
        entry = wave_meta.setdefault(rel, {})
        entry["curation_status"] = status
        if isinstance(c_item, dict) and c_item.get("issues"):
            entry["curation_issues"] = c_item["issues"]


def load_wave_metadata(project: str) -> dict[str, dict]:
    """Read outputs/<wave>/generation.json (PIN_PER_STEP receipts written by qwen_generate.py) and
    outputs/<wave>/_curation.json (multi-juror panel verdicts), indexed by project-relative path."""
    wave_meta: dict[str, dict] = {}
    out_dir = os.path.join(project, "outputs")
    if not os.path.isdir(out_dir):
        return wave_meta
    for folder in sorted(os.listdir(out_dir)):
        fdir = os.path.join(out_dir, folder)
        if not os.path.isdir(fdir):
            continue
        _ingest_wave_generation(folder, os.path.join(fdir, "generation.json"), wave_meta)
        cur = _read_json_dict(os.path.join(fdir, "_curation.json"))
        if cur is not None:
            _ingest_curation_list(folder, cur.get("passed"), "passed", wave_meta)
            _ingest_curation_list(folder, cur.get("failed"), "failed", wave_meta)
    return wave_meta
