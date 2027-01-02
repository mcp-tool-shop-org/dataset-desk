"""Markdown report generation and sibling-vector lookup for the dataset desk."""

from __future__ import annotations

import os
from typing import Any

import numpy as np

from dataset_desk import description_gate, registry
from dataset_desk.assets import project_asset
from dataset_desk.pools import (
    _PoolCheckState,
    _check_multimodal_pool_state,
    check_drafter_pool,
    write_pool_detection_status,
)


def _link(project: str, report_dir: str, it) -> str:
    return f"[{it.paths[0]}]({description_gate.link_target(project_asset(project, it.paths[0]), report_dir)})"


def _status_label(it) -> str:
    st = it.status
    modes = (it.record or {}).get("failure_modes") or []
    if st in ("rejected", "borderline") and modes:
        return f"{st}: {', '.join(modes)}"
    return st


def _resolve_sibling_image_vecs(
    project: str,
    out: str,
    items: list | None = None,
    img: np.ndarray | None = None,
    meta: dict | None = None,
    *,
    allow_multimodal_pool: bool = False,
    caption_config: str | None = None,
    pool_manifest: str | None = None,
    locked_pool_dirs: str | list[str] | tuple[str, ...] | dict[str, str] | None = None,
    _pool_state: _PoolCheckState | None = None,
) -> dict[str, np.ndarray] | None:
    """Return DINOv2 image-only vectors for blind worksheet sibling selection when available under `out`."""
    from dataset_desk import desk

    if (
        meta is not None
        and meta.get("backend") == "dinov2"
        and items is not None
        and img is not None
        and img.ndim == 2
        and img.shape[1] > 0
    ):
        _check_multimodal_pool_state(
            project,
            "dinov2",
            images_only=True,
            allow_multimodal_pool=allow_multimodal_pool,
            caption_config=caption_config,
            pool_manifest=pool_manifest,
            locked_pool_dirs=locked_pool_dirs,
            _pool_state=_pool_state,
        )
        return {p.replace("\\", "/"): img[idx] for idx, it in enumerate(items) for p in it.paths}
    dino_dir = desk.cache_dir(out, "dinov2")
    if os.path.isfile(os.path.join(dino_dir, "meta.json")):
        try:
            d_items, d_img, _d_txt, _d_meta = desk.load_cache(out, "dinov2")
        except SystemExit:
            return None
        if d_img.ndim == 2 and d_img.shape[1] > 0:
            _check_multimodal_pool_state(
                project,
                "dinov2",
                images_only=True,
                allow_multimodal_pool=allow_multimodal_pool,
                caption_config=caption_config,
                pool_manifest=pool_manifest,
                locked_pool_dirs=locked_pool_dirs,
                _pool_state=_pool_state,
            )
            return {p.replace("\\", "/"): d_img[idx] for idx, it in enumerate(d_items) for p in it.paths}
    return None


def _run_report_description_audit(
    project: str,
    out: str,
    items: list,
    meta: dict,
    *,
    eff_rules,
    eff_sidecars: bool,
    compose: bool,
    drafter,
    draft_all: bool,
    dhashes: dict[str, str],
    sib_vecs: dict[str, np.ndarray] | None,
    token_counter,
    manifest_name: str,
    pool_state: _PoolCheckState,
) -> tuple[dict, str, str, str | None, dict]:
    if compose:
        comp = description_gate.compose_captions(
            project,
            out,
            caption_rules=eff_rules,
            drafter=drafter,
            draft_all=draft_all,
            dhashes=dhashes,
            image_vecs=sib_vecs,
            token_counter=token_counter,
            manifest_name=manifest_name,
            sidecars=eff_sidecars,
            pool_detection=pool_state.pool_detection,
        )
        if comp["images_without_sidecar"] and not meta.get("images_without_sidecar"):
            meta = {**meta, "images_without_sidecar": comp["images_without_sidecar"]}
        return comp["audit"], comp["review_jsonl_path"], comp["worksheet_path"], comp["manifest_path"], meta

    raw_recs = description_gate.load_project_records(project) if not eff_sidecars else []
    if not raw_recs:
        sc_recs, sc_missing = description_gate.load_sidecar_import(out)
        if sc_recs:
            raw_recs = sc_recs
            if sc_missing and not meta.get("images_without_sidecar"):
                meta = {**meta, "images_without_sidecar": sc_missing}
        elif eff_sidecars:
            sc_scan = description_gate.scan_sidecar_project(project)
            description_gate.save_sidecar_import(out, sc_scan, pool_detection=pool_state.pool_detection)
            raw_recs = sc_scan["records"]
            if sc_scan["images_without_sidecar"] and not meta.get("images_without_sidecar"):
                meta = {**meta, "images_without_sidecar": sc_scan["images_without_sidecar"]}
    if raw_recs:
        desc_audit = description_gate.audit_records(raw_recs, token_counter=token_counter, caption_rules=eff_rules)
    else:
        synth = [
            {
                "id": it.record.get("id") or it.paths[0],
                "asset_path": it.paths[0],
                **({"_sidecar_file": it.record["sidecar_file"]} if it.record.get("sidecar_file") else {}),
                **it.record,
            }
            for it in items
            if it.record and it.record.get("recorded")
        ]
        desc_audit = description_gate.audit_records(synth, token_counter=token_counter, caption_rules=eff_rules)
    desc_audit["pool_detection"] = pool_state.pool_detection
    if meta.get("images_without_sidecar"):
        desc_audit["images_without_sidecar"] = list(meta["images_without_sidecar"])
    if drafter is not None:
        description_gate.draft_flagged_records(project, desc_audit, drafter, draft_all=draft_all)
    rev_jsonl, rev_ws = description_gate.write_review_files(
        project,
        out,
        desc_audit,
        dhashes=dhashes,
        image_vecs=sib_vecs,
        pool_detection=pool_state.pool_detection,
    )
    return desc_audit, rev_jsonl, rev_ws, None, meta


def _render_report_duplicates_and_outliers(
    items: list,
    img: np.ndarray,
    d: dict,
    o: dict,
    *,
    has_vecs: bool,
    link,
) -> list[str]:
    from dataset_desk import desk

    lines = ["## Duplicates", "", f"- **Byte-identical copies:** {len(d['exact'])} images have more than one file."]
    lines += [f"  - {', '.join(it.paths)} ({_status_label(it)})" for it in d["exact"][:20]]
    lines += [f"- **Near-duplicates** (dHash within {d['thresholds']['near_bits']} of 256 bits): {len(d['near'])} pairs."]
    lines += [
        f"  - {link(items[a])} ({_status_label(items[a])}) and {link(items[b])} ({_status_label(items[b])}): {h} bits"
        for a, b, h in d["near"][:20]
    ]
    if has_vecs:
        lines += [
            f"- **Semantic duplicates** (cosine at least {d['thresholds']['semantic_cosine']}, near pairs left out): "
            f"{len(d['semantic'])} pairs in {len(d['semantic_groups'])} groups."
        ]
        lines += [
            f"  - {', '.join(f'{link(items[i])} ({_status_label(items[i])})' for i in g[:6])}"
            for g in d["semantic_groups"][:20]
        ]
        lines += [
            f"- **Each image's cosine to its nearest other image:** "
            f"{', '.join(f'{k} {v}' for k, v in d['top1_percentiles'].items())}. Set the semantic cut against this "
            f"scale, then look at about 30 pairs on each side of it."
        ]
        lines += [
            "", "## Diversity (Vendi score: the effective number of distinct images)", "",
            "| set | images | Vendi |", "|---|---|---|",
        ]
        lines += [f"| {name} | {n} | {v:.1f} |" for name, n, v in desk.diversity(items, img)]

    lines += [
        "", "## Least typical of the approved set", "",
        "Ranked within the approved set (1 = least typical). **Look**: palette, tone and native surface/brushwork "
        "texture against the approved set. Content-atypical but look-typical is most likely an odd subject in the right "
        "look; look-atypical is worth checking for rendering.", "", "| image | content rank | look rank |", "|---|---|---|",
    ]
    rd = sorted(desk.reading(items, img), key=lambda r: min(r["content_rank"] or 10 ** 9, r["look_rank"] or 10 ** 9))
    lines += [
        f"| {link(items[r['item']])} | {r['content_rank'] if r['content_rank'] is not None else '—'} | {r['look_rank']} |"
        for r in rd[:20]
    ]

    if has_vecs:
        lines += ["", "## Unapproved images nearest the approved set", "", "Candidates that already look like canon.", ""]
        lines += [f"- {link(items[i])} ({_status_label(items[i])}): {s:.3f}" for i, s in o["nearest_canon"]]
        lines += ["", "## Unapproved images furthest from the approved set", ""]
        lines += [f"- {link(items[i])} ({_status_label(items[i])}): {s:.3f}" for i, s in o["furthest_from_canon"]]
    return lines


def _render_report_description_section(
    items: list,
    meta: dict,
    desc_audit: dict,
    *,
    rev_jsonl: str,
    rev_ws: str,
    composed_manifest_path: str | None,
    has_vecs: bool,
    eff_images_only: bool,
) -> list[str]:
    from dataset_desk import desk

    lines = [
        "",
        "## Description audit (model-free gate)",
        "",
        f"{desc_audit['total_checked']} approved records checked (`stopwords.txt` sha256 `{desc_audit['stopwords_sha256'][:12]}`): "
        f"**{desc_audit['passed_model_free_count']} passed model-free** "
        f"({desc_audit['passed_count']} token-verified, {desc_audit['unchecked_count']} token-unchecked), "
        f"**{desc_audit['flagged_count']} flagged** (median prompt word share {desc_audit['median_prompt_word_share']:.2f}, "
        f"content-word share {desc_audit['median_prompt_content_word_share']:.2f}). "
        f"Review queue: `{os.path.basename(rev_jsonl)}`; re-description worksheet: `{os.path.basename(rev_ws)}`"
        + (f"; composed manifest: `{os.path.basename(composed_manifest_path)}`." if composed_manifest_path else "."),
    ]
    if desc_audit["exact_groups"]:
        lines += ["", f"- **Exact duplicate descriptions/rulings:** {len(desc_audit['exact_groups'])} group(s)."]
        for g in desc_audit["exact_groups"][:15]:
            lines += [f"  - ×{g['count']} (`{g['source']}`): \"{g['text']}\" ({', '.join(g['ids'][:6])}{'…' if len(g['ids']) > 6 else ''})"]
    if desc_audit["near_groups"]:
        lines += [
            "", f"- **Near-duplicate descriptions** (content-word Jaccard ≥ {desc_audit['jaccard_threshold']:.2f}): "
            f"{len(desc_audit['near_groups'])} group(s).",
        ]
        for g in desc_audit["near_groups"][:15]:
            lines += [f"  - {', '.join(g[:8])}"]
    if has_vecs and not eff_images_only and meta.get("cluster_txt"):
        emb_groups = desk.embedding_description_clusters(items, meta["cluster_txt"])
        lines += [
            "", f"- **Embedding near-duplicate descriptions** (`clustering` prefix, cosine ≥ {desk.DESC_CLUSTER_COSINE:.2f}; "
            f"display only, never gates): {len(emb_groups)} group(s).",
        ]
        for g in emb_groups[:15]:
            lines += [f"  - {', '.join(g[:8])}"]
    if desc_audit["flagged"]:
        lines += ["", "### Flagged descriptions for review", ""]
        for r in desc_audit["flagged"][:30]:
            lines += [
                f"- `{r['id']}` (`{r['source']}`, `author_kind: {r['author_kind']}`, "
                f"flags: {', '.join(r['flags'])} — {'; '.join(r['reasons'])})"
            ]
    return lines


def _render_report_fit_and_coverage(
    items: list,
    img: np.ndarray,
    txt: dict,
    meta: dict,
    c: dict,
    cov: list[dict] | None,
    *,
    eff_images_only: bool,
    link,
) -> list[str]:
    from dataset_desk import desk

    lines: list[str] = []
    if c.get("described"):
        lines += [
            "", "## Do the descriptions find their own images?", "",
            f"{c['described']} approved descriptions searched the pool of {c['pool']} (display only, never gates): "
            f"recall@1 {c['recall_at_1']:.2f} (group recall@1 {c['group_recall_at_1']:.2f}), "
            f"recall@5 {c['recall_at_5']:.2f}, median rank {c['median_rank']:.1f} "
            f"(group median {c['group_median_rank']:.1f}). The worst first:", "",
        ]
        lines += [
            f"- rank {r['rank']:.1f} (group {r['group_rank']:.1f}), cosine {r['cosine']:.3f}: {link(items[r['item']])}: "
            f"\"{items[r['item']].record['explanation']}\""
            for r in c["worst"]
        ]
        sw = desk.swap_check(items, img, txt)
        if sw:
            lines += [
                "", f"**Calibration with swapped descriptions** ({sw['pairs']} pairs, seed {sw['seed']}): a swapped "
                f"pair ranks worse than a true one with probability {sw['auc']:.2f} (0.5 is chance); median rank "
                f"{sw['true_median_rank']:.1f} true against {sw['swapped_median_rank']:.1f} swapped. This measures gross "
                f"mismatches only.",
            ]
    elif eff_images_only:
        reason = "`--backend none` (lite mode)" if meta.get("backend") == "none" else "`--images-only`"
        lines += [
            "", "## Do the descriptions find their own images?", "",
            f"Embedding description fit check skipped ({reason}).",
        ]
    if cov:
        lines += ["", "## Coverage of the subject list", "", "Weakest best match first; these are the likely gaps.", ""]
        for row in cov:
            tops = "; ".join(f"{link(items[i])} {s:.3f}" for i, s in row["top"])
            lines += [f"- **{row['subject']}**: {tops}"]
    return lines


def report(
    project: str,
    out: str,
    items: list,
    img: np.ndarray,
    txt: dict,
    meta: dict,
    cov: list[dict] | None = None,
    images_only: bool = False,
    allow_multimodal_pool: bool = False,
    drafter=None,
    token_counter=None,
    *,
    caption_rules=None,
    compose: bool = False,
    draft_all: bool = False,
    manifest_name: str = description_gate.CAPTION_MANIFEST_FILENAME,
    sidecars: bool = False,
    caption_config: str | None = None,
    pool_manifest: str | None = None,
    locked_pool_dirs: str | list[str] | tuple[str, ...] | dict[str, str] | None = None,
    _pool_state: _PoolCheckState | None = None,
) -> str:
    from dataset_desk import desk

    bname = meta.get("backend", "eg2")
    spec = registry.REGISTRY.get(bname)
    can_text = spec is None or "text" in spec.modalities
    eff_images_only = bool(images_only or meta.get("images_only") or bname == "none" or not can_text)
    pool_state = _check_multimodal_pool_state(
        project,
        bname,
        images_only=eff_images_only,
        allow_multimodal_pool=allow_multimodal_pool,
        caption_config=caption_config,
        pool_manifest=pool_manifest,
        locked_pool_dirs=locked_pool_dirs,
        _pool_state=_pool_state,
    )
    if drafter is not None:
        check_drafter_pool(
            project,
            drafter,
            allow_multimodal_pool=allow_multimodal_pool,
            caption_config=caption_config,
            pool_manifest=pool_manifest,
            locked_pool_dirs=locked_pool_dirs,
            _pool_state=pool_state,
        )
    has_vecs = img.ndim == 2 and img.shape[1] > 0
    d = desk.dupes(items, img, backend=meta.get("backend"))
    o = (
        desk.outliers(items, img)
        if has_vecs
        else {"approved": len(desk.approved_idx(items)), "least_typical": [], "nearest_canon": [], "furthest_from_canon": []}
    )
    c = desk.captions(items, img, txt) if (has_vecs and not eff_images_only) else {"described": 0}
    eff_rules = (
        description_gate.coerce_caption_rules(caption_rules, project=project)
        if caption_rules is not None
        else description_gate.load_caption_rules(project=project, config_path=caption_config)
    )
    eff_sidecars = bool(sidecars or meta.get("sidecars"))
    dhashes = {p: it.dhash for it in items for p in it.paths if it.dhash}
    sib_vecs = _resolve_sibling_image_vecs(
        project,
        out,
        items=items,
        img=img,
        meta=meta,
        allow_multimodal_pool=allow_multimodal_pool,
        caption_config=caption_config,
        pool_manifest=pool_manifest,
        locked_pool_dirs=locked_pool_dirs,
        _pool_state=pool_state,
    )
    desc_audit, rev_jsonl, rev_ws, composed_manifest_path, meta = _run_report_description_audit(
        project,
        out,
        items,
        meta,
        eff_rules=eff_rules,
        eff_sidecars=eff_sidecars,
        compose=compose,
        drafter=drafter,
        draft_all=draft_all,
        dhashes=dhashes,
        sib_vecs=sib_vecs,
        token_counter=token_counter,
        manifest_name=manifest_name,
        pool_state=pool_state,
    )

    lines = [
        f"# Dataset desk: {os.path.basename(os.path.abspath(project))} ({meta['backend']})", "",
        f"{meta['files']} image files, {meta['unique']} unique by content, {meta['records']} records; "
        f"{len(desk.approved_idx(items))} approved. Index: {meta['backend']} @ {meta['revision'][:7]}, "
        f"{meta['dim']} dimensions, look channel {meta.get('look_seconds_per_image', 0.0):.4f} s/image, "
        f"{meta['created']}. Every line below is a prompt to look, not a verdict.", "",
        description_gate.format_pool_detection_note(pool_state.pool_detection), "",
    ]
    missing_sidecars = list(meta.get("images_without_sidecar") or [])
    if meta.get("problems") or meta.get("records_without_image") or missing_sidecars:
        lines += (
            ["## Problems", ""]
            + [f"- {p}" for p in meta.get("problems", [])]
            + [f"- record without an image file: {p}" for p in meta.get("records_without_image", [])]
            + [f"- image without a .txt sidecar: {p}" for p in missing_sidecars]
            + [""]
        )

    def link(it: Any) -> str:
        return _link(project, out, it)

    lines.extend(_render_report_duplicates_and_outliers(items, img, d, o, has_vecs=has_vecs, link=link))
    lines.extend(
        _render_report_description_section(
            items,
            meta,
            desc_audit,
            rev_jsonl=rev_jsonl,
            rev_ws=rev_ws,
            composed_manifest_path=composed_manifest_path,
            has_vecs=has_vecs,
            eff_images_only=eff_images_only,
        )
    )
    lines.extend(
        _render_report_fit_and_coverage(
            items, img, txt, meta, c, cov, eff_images_only=eff_images_only, link=link
        )
    )

    path = os.path.join(out, f"report-{meta['backend']}.md")
    os.makedirs(out, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    write_pool_detection_status(out, pool_state.pool_detection, command="report")
    return path
