"""CLI argument parsing, command routing, and structured error exit handling for dataset-desk."""

from __future__ import annotations

import argparse
import json
import os
import sys

from dataset_desk import __version__, backends, colab as colab_shard, description_gate, registry
from dataset_desk.errors import EXIT_RUNTIME, DeskError
from dataset_desk.pools import (
    MULTIMODAL_POOL,
    POOL_MANIFEST_ENV,
    _check_multimodal_pool_state,
    _check_text_source_pool_state,
    _check_txt_stems_against_pools,
    check_drafter_pool,
    write_pool_detection_status,
)
from dataset_desk.text_ops import (
    _check_not_private_path,
    _check_out_not_inside,
    lineage,
    load_text_cache,
    text_dupes,
    text_index,
    text_search,
)

IMAGE_CMDS = ("scan", "index", "dupes", "search", "coverage", "report")
CAPTION_CMDS = ("compose", "import-edits", "sidecar-import")
TEXT_CMDS = ("text-index", "text-dupes", "text-search", "lineage")
COLAB_CMDS = ("colab-plan", "colab-run", "colab-merge")
ALL_CMDS = [*IMAGE_CMDS, *CAPTION_CMDS, *TEXT_CMDS, *COLAB_CMDS]


def command_task(command: str, task: str | None = None) -> str:
    """Return the task name for a CLI command unless overridden by `--task`."""
    if task:
        return task
    if command == "dupes":
        return "dupes"
    if command == "lineage":
        return "code"
    if command in ("text-index", "text-dupes", "text-search"):
        return "text"
    return "images"


def command_backend(command: str, backend: str | None = None, task: str | None = None) -> str:
    """Resolve the embedder backend for `command`: `--backend` overrides the task's default."""
    return registry.resolve_backend(backend, command_task(command, task))


def lower_priority() -> None:
    if os.name == "nt":
        import ctypes

        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
    else:
        os.nice(10)


def _token_counter():
    """The gate's SigLIP2 token counter over the cached tokenizer, loaded once, offline."""
    try:
        tok = description_gate.load_siglip2_tokenizer()
    except (ImportError, OSError, ValueError) as err:
        raise DeskError(
            "DEP_TOKENIZER_MISSING",
            f"--count-tokens needs the SigLIP2 tokenizer ({backends.SIGLIP2_REPO} at "
            f"{backends.SIGLIP2_REVISION[:7]}) in the local Hugging Face cache",
            cause=err,
        ) from err
    return lambda texts: description_gate.siglip2_token_counts(texts, tokenizer=tok)


def _build_arg_parser(description: str) -> argparse.ArgumentParser:
    all_backends = [*registry.REGISTRY, "none", "fake"]
    ap = argparse.ArgumentParser(
        prog="dataset-desk",
        description=description,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "commands:\n"
            "  scan           scan the project into scan.jsonl and scan-report.json under --out (no embeddings)\n"
            "  index          scan the project and embed its images (and descriptions) into the cache under --out\n"
            "  dupes          exact, near and semantic duplicates, as JSON\n"
            "  search         the nearest images to --text, --image, or both\n"
            "  coverage       the best images for each subject in --subjects\n"
            "  report         the Markdown report: duplicates, outliers, descriptions, coverage\n"
            "  sidecar-import import image + same-stem .txt sidecar pairs into --out and run the description gate\n"
            "  compose        compose final training captions into --out with per-part provenance\n"
            "  import-edits   re-import blind worksheet edits under --out with a seat:<name> writer id\n"
            "  text-index     scan --source or --rnd-data and embed text/code files into <out>/<backend>/text/\n"
            "  text-dupes     text pairs at or above --semantic, as JSON\n"
            "  text-search    the nearest text/code files to --text\n"
            "  lineage        for code files, the nearest same-name versions across runs\n"
            "  colab-plan     build a $0.00 T4/2x-T4 colab-runner v0.4.0 horizontal shard workspace under --out\n"
            "  colab-run      execute a Colab shard workspace via colab-runner shard run (--dry/--local-cpu/--resume)\n"
            "  colab-merge    merge shard_output.jsonl files from shard_* runs into a deduplicated JSONL\n\n"
            "exit codes: 0 ok, 1 user error or refusal, 2 unexpected error"
        ),
    )
    ap.add_argument("command", choices=ALL_CMDS, help="what to do")
    ap.add_argument("--version", action="version", version=f"dataset-desk {__version__}")
    ap.add_argument("--project", help="a style-dataset-lab project folder (read only)")
    ap.add_argument("--source", help="a folder of text and code files (read only)")
    ap.add_argument("--rnd-data", dest="rnd_data", help="an rnd-data checkout folder (reads public rnd-data copies only)")
    ap.add_argument("--task", choices=list(registry.TASK_DEFAULTS),
                    help="task whose default backend to use when --backend is omitted")
    ap.add_argument("--backend", default=None, choices=all_backends,
                    help="embedder backend (defaults to the command/task default in registry.TASK_DEFAULTS)")
    ap.add_argument("--out", help="where the cache and report go (default: desk-out/<name> here)")
    ap.add_argument("--threads", type=int, default=4, help="CPU threads (on a shared machine, half the cores at most)")
    ap.add_argument("--device", default="cpu", help="cpu (default) or a torch device such as cuda; needs --grant")
    ap.add_argument("--grant", help="a GPU grant id from whoever schedules the card; required for any device but cpu")
    ap.add_argument("--vram-budget", type=int, default=backends.DEFAULT_VRAM_BUDGET_MIB,
                    help=f"VRAM ceiling in MiB (default: {backends.DEFAULT_VRAM_BUDGET_MIB})")
    ap.add_argument("--wait", type=float, default=0.0,
                    help="seconds to poll (every 10 s) for free VRAM before refusing with PERM_GPU_BUSY")
    ap.add_argument("--dim", type=int, default=None,
                    help="Matryoshka embedding dimension for eg2/fake (768, 512, 256; 128 refused)")
    ap.add_argument("--vision-tokens", dest="vision_tokens", type=int, default=None,
                    help="vision soft tokens per image for eg2/fake (70, 140, 280, 560, 1120; default: 280)")
    ap.add_argument("--semantic", type=float, default=None,
                    help="cosine threshold override for semantic duplicates (default: DINOv2 two-signal or 0.95 for "
                         "dupes, 0.98 for text-dupes on bge-m3, 0.95 for --task code on eg2)")
    ap.add_argument("--limit", type=int, help="index only the first N unique items (a smoke test)")
    ap.add_argument("--strict", action="store_true", help="halt immediately on an unreadable image file")
    ap.add_argument("--count-tokens", action="store_true",
                    help="report/compose: run the gate's 64-token test with the cached SigLIP2 tokenizer (offline; "
                         "needs the models extra); without it, records that pass the other tests stay 'unchecked'")
    ap.add_argument("--images-only", action="store_true",
                    help="index/report images and model-free gates only; do not embed descriptions")
    ap.add_argument("--allow-multimodal-pool", action="store_true",
                    help="permit description embeddings and arm-model checks on the locked benchmark projects "
                         f"({', '.join(sorted(MULTIMODAL_POOL))}) once its counted run is done")
    ap.add_argument("--draft", default=None, nargs="?", const=registry.DEFAULT_DRAFTER,
                    choices=["none", "fake", "plain-sight", "florence2", "qwen3-vl"],
                    help="report/compose: draft flagged descriptions blind from image pixels into the review queue "
                         "(default drafter: plain-sight; also supports qwen3-vl, fake, none)")
    ap.add_argument("--all", dest="draft_all", action="store_true",
                    help="compose/report: also draft unflagged records as side-by-side offers (draft_offer) without "
                         "replacing human or sidecar text")
    ap.add_argument("--drafter-prompt", dest="drafter_prompt", default=None,
                    help="override the drafter prompt string (defaults to drafter_prompt in caption-rules.json)")
    ap.add_argument("--caption-config", dest="caption_config", default=None,
                    help=f"per-project caption rules JSON (defaults to <project>/{description_gate.CAPTION_RULES_FILENAME} when present)")
    ap.add_argument("--sidecars", action="store_true",
                    help="index/report/compose: read images with same-stem .txt caption sidecars when records/ is absent")
    ap.add_argument("--pool-manifest", dest="pool_manifest", default=None,
                    help=f"local locked-pool image sha256 manifest JSON (or set {POOL_MANIFEST_ENV} / user config)")
    ap.add_argument("--locked-pool-dir", dest="locked_pool_dirs", action="append", default=None,
                    help="locked project folder (<path> or <pool>=<path>, repeatable) to compute locked-pool image sha256s from")
    ap.add_argument("--compose", action="store_true",
                    help="report: also compose final captions and write the lane-3 dataset manifest under --out")
    ap.add_argument("--manifest-name", dest="manifest_name", default=description_gate.CAPTION_MANIFEST_FILENAME,
                    help=f"manifest filename under --out for compose (default: {description_gate.CAPTION_MANIFEST_FILENAME})")
    ap.add_argument("--worksheet", default=None,
                    help="import-edits: path to the edited description-worksheet.md (default: <out>/description-worksheet.md)")
    ap.add_argument("--seat", default=None, help="import-edits: editing seat name recorded as seat:<name>")
    ap.add_argument("--text", help="search/text-search: a query string (combine with --image on eg2/fake)")
    ap.add_argument("--image", help="search: an image file")
    ap.add_argument("--subjects", help="coverage/report: a file with one wanted subject per line")
    ap.add_argument("-k", type=int, default=10, help="search: how many results")
    ap.add_argument("--colab-card", dest="colab_card", default="T4",
                    help="colab-plan/colab-run: Colab accelerator (default: T4 16GB fp16; also L4, A100, G4, V5E1, V6E1, CPU)")
    ap.add_argument("--colab-shape", dest="colab_shape", default=None,
                    help="colab-plan/colab-run: VM memory shape (standard|high-mem; auto-guarded on L4/G4)")
    ap.add_argument("--shards", type=int, default=2,
                    help="colab-plan/colab-run: number of horizontal task shards (default: 2)")
    ap.add_argument("--workers", type=int, default=None,
                    help="colab-plan/colab-run: concurrent Colab VMs (default: card pool ceiling, e.g. 2 on T4)")
    ap.add_argument("--cap", type=float, default=2.5,
                    help="colab-plan/colab-run: hard total Compute Unit cap across all shards (default: 2.5)")
    ap.add_argument("--max-rate", dest="max_rate", type=float, default=None,
                    help="colab-plan/colab-run: optional launch-time max CU/hr rate ceiling")
    ap.add_argument("--wall-s", dest="wall_s", type=int, default=3600,
                    help="colab-plan/colab-run: hard wall-clock limit per shard in seconds (default: 3600)")
    ap.add_argument("--spec", default=None,
                    help="colab-run: path to colab-window.toml (default: <out>/colab-window.toml)")
    ap.add_argument("--dry", action="store_true",
                    help="colab-run: validate shard plan without provisioning Colab VMs ($0.00)")
    ap.add_argument("--local-cpu", dest="local_cpu", action="store_true",
                    help="colab-run: run shard workers locally on CPU at $0.00")
    ap.add_argument("--resume", action="store_true",
                    help="colab-run: resume incomplete shards from existing workspace")
    ap.add_argument("--merged-out", dest="merged_out", default=None,
                    help="colab-merge: destination JSONL path (default: <out>/merged_shards.jsonl)")
    ap.add_argument("--debug", action="store_true", help="show stack traces for unexpected errors")
    return ap


def _run_colab_command(a: argparse.Namespace, ap: argparse.ArgumentParser) -> int:
    if a.command == "colab-plan":
        if not a.project:
            ap.error("colab-plan requires --project")
        eff_out = os.path.abspath(a.out or os.path.join("desk-out", f"{os.path.basename(os.path.abspath(a.project))}-colab"))
        plan = colab_shard.build_colab_shard_workspace(
            a.project,
            eff_out,
            backend=a.backend or "siglip2",
            card=a.colab_card,
            shape=a.colab_shape,
            shards=a.shards,
            workers=a.workers,
            cap=a.cap,
            max_rate=a.max_rate,
            wall_s=a.wall_s,
            limit=a.limit,
        )
        print(json.dumps(plan, indent=2))
        return 0
    if a.command == "colab-run":
        if not a.out and not a.spec:
            ap.error("colab-run requires --out or --spec")
        eff_out = os.path.abspath(a.out or os.path.dirname(os.path.abspath(a.spec)))
        eff_spec = os.path.abspath(a.spec or os.path.join(eff_out, "colab-window.toml"))
        res = colab_shard.run_colab_shard_run(
            eff_spec,
            os.path.join(eff_out, "shards"),
            shards=a.shards,
            workers=a.workers,
            card=a.colab_card,
            shape=a.colab_shape,
            cap=a.cap,
            max_rate=a.max_rate,
            wall_s=a.wall_s,
            dry=a.dry,
            local_cpu=a.local_cpu,
            resume=a.resume,
        )
        print(json.dumps(res, indent=2))
        return 0
    if not a.out:
        ap.error("colab-merge requires --out")
    eff_out = os.path.abspath(a.out)
    shards_dir = os.path.join(eff_out, "shards") if os.path.isdir(os.path.join(eff_out, "shards")) else eff_out
    merged_dest = os.path.abspath(a.merged_out or os.path.join(eff_out, "merged_shards.jsonl"))
    merged = colab_shard.merge_colab_shard_outputs(shards_dir, merged_dest)
    print(json.dumps(merged, indent=2))
    return 0 if merged["ok"] else 1


def _validate_text_command_args(a: argparse.Namespace, backend: str) -> tuple[str | None, str]:
    if a.source and a.rnd_data:
        raise DeskError("INPUT_BAD_ARGUMENT", "pass either --source or --rnd-data, not both")
    src_root = os.path.abspath(a.source or a.rnd_data) if (a.source or a.rnd_data) else None
    if a.command == "text-index" and not src_root:
        raise DeskError("INPUT_BAD_ARGUMENT", "text-index needs either --source <folder> or --rnd-data <checkout>")
    if src_root:
        _check_not_private_path(src_root)
    if not a.out and not src_root:
        raise DeskError("INPUT_BAD_ARGUMENT", f"{a.command} needs --out (or --source / --rnd-data)")
    out = os.path.abspath(a.out or os.path.join("desk-out", os.path.basename(src_root)))
    if src_root:
        _check_out_not_inside(src_root, out)
        _check_out_not_inside(os.path.realpath(src_root), out)
    if backend == "none" and a.command == "text-search":
        raise DeskError("INPUT_BAD_ARGUMENT", "text-search requires an embedding backend, not 'none'")
    if a.command == "text-search" and not a.text:
        raise DeskError("INPUT_BAD_ARGUMENT", "text-search needs --text")
    return src_root, out


def _run_text_command(a: argparse.Namespace, backend: str, make, make_kw: dict) -> int:
    make_kw["text_only"] = True
    src_root, out = _validate_text_command_args(a, backend)
    text_pool_state = _check_text_source_pool_state(
        src_root,
        backend,
        images_only=(backend == "none"),
        allow_multimodal_pool=a.allow_multimodal_pool,
        caption_config=a.caption_config,
        pool_manifest=a.pool_manifest,
        locked_pool_dirs=a.locked_pool_dirs,
    )
    emb = None
    if a.command in ("text-index", "text-search"):
        if backend not in ("fake", "none"):
            from dataset_desk import desk

            desk.lower_priority()
        emb = make(backend, **make_kw)
    if a.command == "text-index":
        text_index(
            out,
            emb,
            source=a.source,
            rnd_data=a.rnd_data,
            limit=a.limit,
            grant=a.grant,
            allow_multimodal_pool=a.allow_multimodal_pool,
            caption_config=a.caption_config,
            pool_manifest=a.pool_manifest,
            locked_pool_dirs=a.locked_pool_dirs,
            _pool_state=text_pool_state,
        )
        return 0

    read_role = "document" if a.command == "text-search" else "symmetric"
    t_items, t_vecs, t_meta = load_text_cache(out, backend, role=read_role, dim=a.dim)
    if src_root is None and not a.allow_multimodal_pool and text_pool_state.pool_stems:
        cached_txt_stems = {
            os.path.splitext(os.path.basename(p))[0].strip().lower()
            for it in t_items
            for p in it.paths
            if os.path.splitext(p)[1].lower() == ".txt"
        }
        cached_txt_stems.discard("")
        _check_txt_stems_against_pools(cached_txt_stems, text_pool_state.pool_stems, os.path.basename(out).lower())
    eff_t_backend = str(t_meta.get("backend") or backend)
    os.makedirs(out, exist_ok=True)
    if a.command == "text-dupes":
        t_task = command_task(a.command, a.task)
        td_doc = text_dupes(t_items, t_vecs, semantic=a.semantic, task=t_task, backend=eff_t_backend)
        with open(os.path.join(out, f"text-dupes-{eff_t_backend}.json"), "w", encoding="utf-8", newline="\n") as f:
            json.dump({**td_doc, "backend": eff_t_backend, "pool_detection": text_pool_state.pool_detection}, f, indent=2)
            f.write("\n")
        write_pool_detection_status(out, text_pool_state.pool_detection, command="text-dupes")
        print(json.dumps(td_doc, indent=1))
    elif a.command == "text-search":
        q_role = "code_query" if command_task(a.command, a.task) == "code" else "query"
        q = emb.texts([a.text], q_role)[0]
        ts_hits = text_search(t_items, t_vecs, q, k=a.k)
        with open(os.path.join(out, f"text-search-{eff_t_backend}.json"), "w", encoding="utf-8", newline="\n") as f:
            json.dump({"backend": eff_t_backend, "hits": ts_hits, "pool_detection": text_pool_state.pool_detection}, f, indent=2)
            f.write("\n")
        write_pool_detection_status(out, text_pool_state.pool_detection, command="text-search")
        for hit in ts_hits:
            label = hit["outcome"] or hit["run_id"] or "unrecorded"
            print(f"{hit['cosine']:.4f}  {label:12s}  {hit['path']}")
    elif a.command == "lineage":
        lin_doc = lineage(t_items, t_vecs, k=a.k)
        with open(os.path.join(out, f"lineage-{eff_t_backend}.json"), "w", encoding="utf-8", newline="\n") as f:
            json.dump({**lin_doc, "backend": eff_t_backend, "pool_detection": text_pool_state.pool_detection}, f, indent=2)
            f.write("\n")
        write_pool_detection_status(out, text_pool_state.pool_detection, command="lineage")
        print(json.dumps(lin_doc, indent=1))
    return 0


def _make_cli_drafter(a: argparse.Namespace, eff_draft: str | None, eff_prompt: str | None):
    if eff_draft not in ("fake", "none", "", None):
        from dataset_desk import desk

        desk.lower_priority()
    return backends.make_drafter(
        eff_draft,
        device=a.device,
        threads=a.threads,
        grant=a.grant,
        prompt=eff_prompt,
        vram_budget=a.vram_budget,
        wait=a.wait,
    )


def _run_model_free_project_command(
    a: argparse.Namespace,
    project: str,
    out: str,
    rules,
    eff_prompt: str | None,
) -> int:
    from dataset_desk import desk

    pool_state = _check_multimodal_pool_state(
        project,
        "none",
        images_only=True,
        allow_multimodal_pool=a.allow_multimodal_pool,
        caption_config=a.caption_config,
        pool_manifest=a.pool_manifest,
        locked_pool_dirs=a.locked_pool_dirs,
    )
    if a.command == "scan":
        _scanned_items, scan_stats = desk.scan(
            project,
            strict=a.strict,
            out=out,
            threads=a.threads,
            sidecars=a.sidecars,
            allow_multimodal_pool=a.allow_multimodal_pool,
            caption_config=a.caption_config,
            pool_manifest=a.pool_manifest,
            locked_pool_dirs=a.locked_pool_dirs,
            _pool_state=pool_state,
        )
        print(json.dumps(scan_stats, indent=1))
        return 0
    if a.command == "import-edits":
        ws_path = os.path.abspath(a.worksheet) if a.worksheet else os.path.join(out, "description-worksheet.md")
        res = description_gate.import_worksheet_edits(
            ws_path, out, seat=a.seat, project=project, pool_detection=pool_state.pool_detection
        )
        print(json.dumps({
            "imported": res["imported"],
            "total_seat_edits": res["total_seat_edits"],
            "seat_edits_path": res["seat_edits_path"],
            "pool_detection": pool_state.pool_detection,
        }, indent=1))
        return 0

    is_compose = a.command == "compose"
    eff_draft = (
        a.draft
        if a.draft is not None
        else (
            (rules.drafter if (rules and rules.drafter is not None) else registry.DEFAULT_DRAFTER)
            if is_compose
            else "none"
        )
    )
    drafter = _make_cli_drafter(a, eff_draft, eff_prompt)
    check_drafter_pool(
        project,
        drafter,
        allow_multimodal_pool=a.allow_multimodal_pool,
        caption_config=a.caption_config,
        pool_manifest=a.pool_manifest,
        locked_pool_dirs=a.locked_pool_dirs,
        _pool_state=pool_state,
    )
    use_sidecars = True if not is_compose else bool(a.sidecars or not os.path.isdir(os.path.join(project, "records")))
    scanned_items, _scan_stats = desk.scan(
        project,
        strict=a.strict,
        out=out,
        threads=a.threads,
        sidecars=use_sidecars,
        allow_multimodal_pool=a.allow_multimodal_pool,
        caption_config=a.caption_config,
        pool_manifest=a.pool_manifest,
        locked_pool_dirs=a.locked_pool_dirs,
        _pool_state=pool_state,
    )
    dhashes = {p: it.dhash for it in scanned_items for p in it.paths if it.dhash}
    sib_vecs = desk._resolve_sibling_image_vecs(
        project,
        out,
        allow_multimodal_pool=a.allow_multimodal_pool,
        caption_config=a.caption_config,
        pool_manifest=a.pool_manifest,
        locked_pool_dirs=a.locked_pool_dirs,
        _pool_state=pool_state,
    )
    if not is_compose:
        imp = description_gate.import_sidecars(
            project,
            out,
            caption_rules=rules,
            drafter=drafter,
            dhashes=dhashes,
            image_vecs=sib_vecs,
            token_counter=_token_counter() if a.count_tokens else None,
            pool_detection=pool_state.pool_detection,
        )
        print(json.dumps({
            "total_images": imp["total_images"],
            "paired": imp["paired"],
            "images_without_sidecar": imp["images_without_sidecar"],
            "orphan_sidecars": imp["orphan_sidecars"],
            "passed_model_free_count": imp["passed_model_free_count"],
            "flagged_count": imp["flagged_count"],
            "strata_counts": imp["strata_counts"],
            "sidecar_records_path": imp["sidecar_records_path"],
            "sidecar_report_path": imp["sidecar_report_path"],
            "review_jsonl_path": imp["review_jsonl_path"],
            "worksheet_path": imp["worksheet_path"],
            "pool_detection": pool_state.pool_detection,
        }, indent=1))
        return 0
    comp = description_gate.compose_captions(
        project,
        out,
        caption_rules=rules,
        drafter=drafter,
        draft_all=a.draft_all,
        dhashes=dhashes,
        image_vecs=sib_vecs,
        token_counter=_token_counter() if a.count_tokens else None,
        manifest_name=a.manifest_name,
        sidecars=a.sidecars,
        pool_detection=pool_state.pool_detection,
    )
    print(comp["manifest_path"])
    return 0


def _run_dupes_cli(a: argparse.Namespace, out: str, backend: str, items, img, meta, pool_state) -> None:
    from dataset_desk import desk

    eff_backend = str(meta.get("backend") or backend)
    d = desk.dupes(items, img, semantic=a.semantic, backend=eff_backend)
    dupes_stdout = {
        "exact": [it.paths for it in d["exact"]],
        "near": [(items[x].paths[0], items[y].paths[0], h) for x, y, h in d["near"]],
        "semantic": [(items[x].paths[0], items[y].paths[0], round(s, 4)) for x, y, s in d["semantic"]],
        "rule": d["rule"],
        "view_pairs_skipped": d["view_pairs_skipped"],
        "thresholds": d["thresholds"],
        "top1_percentiles": d["top1_percentiles"],
    }
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, f"dupes-{eff_backend}.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump({**dupes_stdout, "backend": eff_backend, "pool_detection": pool_state.pool_detection}, f, indent=2)
        f.write("\n")
    write_pool_detection_status(out, pool_state.pool_detection, command="dupes")
    print(json.dumps(dupes_stdout, indent=1))


def _run_search_cli(a: argparse.Namespace, out: str, backend: str, emb, items, img, pool_state) -> None:
    from dataset_desk import desk

    if not a.text and not a.image:
        raise DeskError("INPUT_BAD_ARGUMENT", "search needs --text or --image (or both on eg2/fake for multimodal search)")
    if a.text and a.image:
        if not hasattr(emb, "multimodal"):
            raise DeskError(
                "INPUT_BAD_ARGUMENT",
                f"backend {backend!r} does not support joint --text + --image search; use eg2",
            )
        q = emb.multimodal([{"text": a.text, "images": [a.image]}], role="query")[0]
    elif a.text:
        q = emb.texts([a.text], "query")[0]
    else:
        q = emb.images([a.image])[0]
    hits = desk.search(img, q, a.k)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, f"search-{backend}.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump({
            "backend": backend,
            "hits": [{"cosine": round(float(s), 6), "status": items[i].status, "path": items[i].paths[0]} for i, s in hits],
            "pool_detection": pool_state.pool_detection,
        }, f, indent=2)
        f.write("\n")
    write_pool_detection_status(out, pool_state.pool_detection, command="search")
    for i, s in hits:
        print(f"{s:.4f}  {items[i].status:10s}  {items[i].paths[0]}")


def _run_coverage_cli(out: str, backend: str, emb, items, img, subjects, pool_state) -> None:
    from dataset_desk import desk

    if not subjects:
        raise DeskError("INPUT_BAD_ARGUMENT", "coverage needs --subjects")
    cov_rows = desk.coverage(items, img, subjects, emb.texts(subjects, "query"), k=3)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, f"coverage-{backend}.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump({
            "backend": backend,
            "subjects": [
                {
                    "subject": row["subject"],
                    "top": [{"path": items[i].paths[0], "cosine": round(float(s), 6)} for i, s in row["top"]],
                }
                for row in cov_rows
            ],
            "pool_detection": pool_state.pool_detection,
        }, f, indent=2)
        f.write("\n")
    write_pool_detection_status(out, pool_state.pool_detection, command="coverage")
    for row in cov_rows:
        print(f"{row['subject']}: " + "; ".join(f"{items[i].paths[0]} {s:.3f}" for i, s in row["top"]))


def _run_indexed_project_command(
    a: argparse.Namespace,
    project: str,
    out: str,
    backend: str,
    make,
    make_kw: dict,
    rules,
    eff_prompt: str | None,
) -> int:
    from dataset_desk import desk

    cmd_images_only = (
        True
        if a.command == "dupes"
        else (bool(a.images_only or not a.text) if a.command == "search" else a.images_only)
    )
    pool_state = _check_multimodal_pool_state(
        project,
        backend,
        images_only=cmd_images_only,
        allow_multimodal_pool=a.allow_multimodal_pool,
        caption_config=a.caption_config,
        pool_manifest=a.pool_manifest,
        locked_pool_dirs=a.locked_pool_dirs,
    )
    needs_model = a.command in ("index", "search", "coverage") or (a.command == "report" and a.subjects)
    emb = None
    if needs_model:
        if backend not in ("fake", "none"):
            desk.lower_priority()
        emb = make(backend, **make_kw)
    if a.command == "index":
        desk.index(
            project, out, emb, limit=a.limit, grant=a.grant, strict=a.strict,
            images_only=a.images_only, allow_multimodal_pool=a.allow_multimodal_pool,
            threads=a.threads, sidecars=a.sidecars, caption_config=a.caption_config,
            pool_manifest=a.pool_manifest, locked_pool_dirs=a.locked_pool_dirs,
            _pool_state=pool_state,
        )
        return 0
    items, img, txt, meta = desk.load_cache(out, backend, dim=a.dim, vision_tokens=a.vision_tokens, project=a.project)
    subjects = None
    if a.subjects:
        with open(a.subjects, encoding="utf-8") as f:
            subjects = [s.strip() for s in f if s.strip() and not s.startswith("#")]
    if a.command == "dupes":
        _run_dupes_cli(a, out, backend, items, img, meta, pool_state)
    elif a.command == "search":
        _run_search_cli(a, out, backend, emb, items, img, pool_state)
    elif a.command == "coverage":
        _run_coverage_cli(out, backend, emb, items, img, subjects, pool_state)
    elif a.command == "report":
        cov = desk.coverage(items, img, subjects, emb.texts(subjects, "query")) if (subjects and backend != "none") else None
        eff_draft = (
            a.draft
            if a.draft is not None
            else (
                (rules.drafter if (rules and rules.drafter is not None) else registry.DEFAULT_DRAFTER)
                if (a.compose or a.draft_all)
                else "none"
            )
        )
        drafter = _make_cli_drafter(a, eff_draft, eff_prompt)
        print(desk.report(
            project, out, items, img, txt, meta, cov,
            images_only=a.images_only, allow_multimodal_pool=a.allow_multimodal_pool, drafter=drafter,
            token_counter=_token_counter() if a.count_tokens else None,
            caption_rules=rules, compose=a.compose, draft_all=a.draft_all, manifest_name=a.manifest_name,
            sidecars=a.sidecars, caption_config=a.caption_config,
            pool_manifest=a.pool_manifest, locked_pool_dirs=a.locked_pool_dirs,
            _pool_state=pool_state,
        ))
    return 0


def _build_make_kwargs(a: argparse.Namespace) -> dict:
    make_kw: dict = {"device": a.device, "threads": a.threads, "grant": a.grant}
    if a.vram_budget != backends.DEFAULT_VRAM_BUDGET_MIB:
        make_kw["vram_budget"] = a.vram_budget
    if a.wait:
        make_kw["wait"] = a.wait
    if a.dim is not None:
        make_kw["dim"] = a.dim
    if a.vision_tokens is not None:
        make_kw["vision_tokens"] = a.vision_tokens
    return make_kw


def main(argv: list[str] | None = None, make=backends.make) -> int:
    from dataset_desk import desk

    ap = _build_arg_parser((desk.__doc__ or "").split("\n\n")[0])
    a = ap.parse_args(argv)

    if a.command in COLAB_CMDS:
        return _run_colab_command(a, ap)

    backend = command_backend(a.command, a.backend, a.task)
    backends.check_device(a.device, a.grant)
    backends.validate_embedder_options(backend, dim=a.dim, vision_tokens=a.vision_tokens)
    backends.cap_threads(a.threads)
    make_kw = _build_make_kwargs(a)

    if a.command in TEXT_CMDS:
        return _run_text_command(a, backend, make, make_kw)

    if not a.project:
        ap.error("the following arguments are required: --project")
    project = os.path.abspath(a.project)
    out = os.path.abspath(a.out or os.path.join("desk-out", os.path.basename(project)))
    try:
        out_inside = os.path.commonpath([project, out]) == project
    except ValueError:
        out_inside = False
    if out_inside:
        raise DeskError("PERM_OUT_INSIDE_PROJECT", "REFUSED: --out is inside the project; the desk never writes into a project")

    rules = description_gate.load_caption_rules(project=project, config_path=a.caption_config)
    eff_prompt = a.drafter_prompt if a.drafter_prompt is not None else (rules.drafter_prompt if rules else None)

    if backend == "none" and a.command in ("search", "coverage"):
        raise DeskError(
            "INPUT_BAD_ARGUMENT",
            f"command {a.command!r} requires an embedding backend (eg2, siglip2, or fake), not 'none'",
        )

    if a.command in ("scan", "import-edits", "sidecar-import", "compose"):
        return _run_model_free_project_command(a, project, out, rules, eff_prompt)
    return _run_indexed_project_command(a, project, out, backend, make, make_kw, rules, eff_prompt)


def run(argv: list[str] | None = None) -> int:
    """The console entry point: structured errors, exit codes 0/1/2, and no stack trace unless --debug."""
    from dataset_desk import desk

    args = sys.argv[1:] if argv is None else argv
    debug = "--debug" in args
    try:
        return desk.main(args)
    except DeskError as err:
        print(err.render(), file=sys.stderr)
        return err.exit_code
    except KeyboardInterrupt:
        print("error RUNTIME_INTERRUPTED: interrupted", file=sys.stderr)
        return 130
    except Exception as exc:  # noqa: BLE001 - the CLI boundary turns any failure into the structured shape
        if debug:
            raise
        err = DeskError(
            "RUNTIME_UNEXPECTED",
            "the desk stopped on an unexpected error",
            cause=exc,
            exit_code=EXIT_RUNTIME,
        )
        print(err.render(), file=sys.stderr)
        return err.exit_code
