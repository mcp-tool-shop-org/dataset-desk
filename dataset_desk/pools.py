"""Locked multimodal benchmark pool detection, peeking guards, and project image enumeration."""

from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import dataclass

from dataset_desk import registry
from dataset_desk.assets import LinkedAssetError, project_asset, sha256_file
from dataset_desk.caption_rules import CAPTION_RULES_FILENAME
from dataset_desk.errors import DeskError

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp"}
MULTIMODAL_POOL = frozenset({"rustline", "tallow-fen", "salt-road", "hesperia"})
POOL_MANIFEST_ENV = "DATASET_DESK_POOL_MANIFEST"
POOL_DIRS_ENV = "DATASET_DESK_POOL_DIRS"
USER_CONFIG_ENV = "DATASET_DESK_USER_CONFIG"
POOL_DETECTION_FILENAME = "pool-detection.json"
PROJECT_CONFIG_FILENAMES = (CAPTION_RULES_FILENAME, "project.json", "desk-config.json")
POOL_DETECTION_OFF_WARNING = (
    "warning: renamed-copy detection is off (detection off: no locked-pool sha256 manifest or "
    "--locked-pool-dir configured; set DATASET_DESK_POOL_MANIFEST, user config pool_manifest, or --locked-pool-dir)"
)
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
PRUNED_WALK_DIRS = frozenset({".git", "__pycache__"})


@dataclass
class _PoolCheckState:
    pool_detection: dict
    pool_hashes: dict[str, set[str]] | None
    pool_stems: dict[str, set[str]] | None = None
    stem_warning_emitted: bool = False


def prune_project_walk_dirs(root: str, dirs: list[str], project_root: str) -> None:
    """Shared directory-pruning rule for project image/sidecar walks and sha256 pool hashing.

    Prunes `.git` and `__pycache__` at every depth, and prunes only the top-level `<project>/records` metadata folder
    (`root == project_root`), keeping subdirectories named `records` under `outputs/` (such as `outputs/records/` or
    `outputs/<wave>/records/`) in both the read set and the sha256 hash set.
    """
    is_proj_root = os.path.abspath(root) == os.path.abspath(project_root)
    dirs[:] = [
        d
        for d in dirs
        if d not in PRUNED_WALK_DIRS and not (is_proj_root and d == "records")
    ]


def _walk_followlinks(
    top: str,
    _ancestors: frozenset[str] = frozenset(),
):
    """Walk `top` following symlinks and Windows directory junctions while breaking any directory cycle."""
    try:
        real_top = os.path.normcase(os.path.realpath(top))
    except OSError:
        return
    if real_top in _ancestors:
        return
    next_ancestors = _ancestors | {real_top}
    try:
        entries = list(os.scandir(top))
    except OSError:
        return
    dirs: list[str] = []
    files: list[str] = []
    for entry in entries:
        try:
            if entry.is_dir(follow_symlinks=True):
                dirs.append(entry.name)
            elif entry.is_file(follow_symlinks=True):
                files.append(entry.name)
        except OSError:
            continue
    dirs.sort()
    files.sort()
    yield top, dirs, files
    for d in dirs:
        yield from _walk_followlinks(os.path.join(top, d), next_ancestors)


def enumerate_project_images(
    project: str,
    *,
    sidecars: bool = False,
    include_record_assets: bool = False,
    include_top_outputs: bool = False,
) -> list[tuple[str, str, str]]:
    """Shared enumerator returning `(rel_posix_path, full_path, folder_label)` for every image file read by `scan`
    and every other project/source command, following symlinks and Windows directory junctions."""
    abs_proj = os.path.abspath(project)
    if not os.path.isdir(abs_proj):
        return []
    out_dir = os.path.join(abs_proj, "outputs")
    found: list[tuple[str, str, str]] = []
    seen_rel: set[str] = set()

    if sidecars:
        has_out_subdirs = False
        if os.path.isdir(out_dir):
            try:
                has_out_subdirs = any(
                    os.path.isdir(os.path.join(out_dir, d))
                    for d in os.listdir(out_dir)
                    if d not in PRUNED_WALK_DIRS
                )
            except OSError:
                has_out_subdirs = False
        skip_top_outputs = (not include_top_outputs) and has_out_subdirs
        for root, dirs, files in _walk_followlinks(abs_proj):
            prune_project_walk_dirs(root, dirs, abs_proj)
            if skip_top_outputs and os.path.abspath(root) == os.path.abspath(out_dir):
                continue
            for f in files:
                if os.path.splitext(f)[1].lower() not in IMAGE_EXT:
                    continue
                full = os.path.join(root, f)
                rel = os.path.relpath(full, abs_proj).replace("\\", "/")
                seen_rel.add(rel)
                rel_parts = rel.split("/")
                folder_lbl = (
                    rel_parts[1]
                    if (len(rel_parts) >= 3 and rel_parts[0] == "outputs")
                    else (rel_parts[0] if len(rel_parts) >= 2 else "root")
                )
                found.append((rel, full, folder_lbl))
    else:
        try:
            out_names = sorted(os.listdir(out_dir)) if os.path.isdir(out_dir) else []
        except OSError:
            out_names = []
        out_dirs = [d for d in out_names if os.path.isdir(os.path.join(out_dir, d))]
        prune_project_walk_dirs(out_dir, out_dirs, abs_proj)
        for folder in out_dirs:
            fdir = os.path.join(out_dir, folder)
            for root, dirs, files in _walk_followlinks(fdir):
                prune_project_walk_dirs(root, dirs, abs_proj)
                for f in files:
                    if os.path.splitext(f)[1].lower() not in IMAGE_EXT:
                        continue
                    full = os.path.join(root, f)
                    rel = os.path.relpath(full, abs_proj).replace("\\", "/")
                    seen_rel.add(rel)
                    found.append((rel, full, folder))

    return _record_assets(abs_proj, seen_rel, found) if include_record_assets else found


def _record_assets(abs_proj: str, seen_rel: set[str], found: list[tuple[str, str, str]]) -> list[tuple[str, str, str]]:
    blocked_links: set[str] = set()
    rec_dir = os.path.join(abs_proj, "records")
    if os.path.isdir(rec_dir):
        try:
            rec_files = sorted(os.listdir(rec_dir))
        except OSError:
            rec_files = []
        for rf in rec_files:
            if not rf.endswith(".json"):
                continue
            try:
                with open(os.path.join(rec_dir, rf), encoding="utf-8") as fh:
                    rdoc = json.load(fh)
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(rdoc, dict) and isinstance(rdoc.get("asset_path"), str):
                ap = rdoc["asset_path"].replace("\\", "/").strip()
                if ap:
                    try:
                        full_ap = project_asset(abs_proj, ap)
                    except LinkedAssetError:
                        blocked_links.add(ap)
                        continue
                    if ap not in seen_rel and os.path.isfile(full_ap):
                        seen_rel.add(ap)
                        found.append((ap, full_ap, "records"))
    return [entry for entry in found if entry[0] not in blocked_links]


def _parse_pool_tag_value(raw_tag: object, source_label: str) -> str | None:
    if raw_tag is None:
        return None
    if not isinstance(raw_tag, str):
        raise DeskError("INPUT_BAD_ARGUMENT", f"project config {source_label!r} 'multimodal_pool' must be a string")
    norm = raw_tag.strip().lower()
    if not norm:
        return None
    if norm not in MULTIMODAL_POOL:
        raise DeskError(
            "INPUT_BAD_ARGUMENT",
            f"project config {source_label!r} has unknown 'multimodal_pool' {raw_tag!r}; "
            f"expected one of {sorted(MULTIMODAL_POOL)}",
        )
    return norm


def _resolve_project_pool_tag(project: str, caption_config: str | None = None) -> str | None:
    """Read explicit `multimodal_pool: <name>` tag from `--caption-config`, `caption-rules.json`, or `project.json`."""
    candidates: list[tuple[str, bool]] = []
    if caption_config is not None and caption_config != "":
        candidates.append((os.path.abspath(caption_config), True))
    if project:
        for fn in PROJECT_CONFIG_FILENAMES:
            p = os.path.join(project, fn)
            if all(os.path.abspath(p) != os.path.abspath(existing) for existing, _req in candidates):
                candidates.append((p, False))
    for path, required in candidates:
        if not os.path.isfile(path):
            if required:
                raise DeskError("INPUT_BAD_ARGUMENT", f"caption config file not found: {path}")
            continue
        try:
            with open(path, encoding="utf-8") as f:
                doc = json.load(f)
        except (OSError, json.JSONDecodeError, UnicodeDecodeError, RecursionError) as err:
            raise DeskError("INPUT_BAD_ARGUMENT", f"cannot parse project config {path!r}: {err}", cause=err) from err
        if not isinstance(doc, dict):
            raise DeskError("INPUT_BAD_ARGUMENT", f"project config {path!r} must be a JSON object")
        tag = _parse_pool_tag_value(doc.get("multimodal_pool"), os.path.basename(path))
        if tag is not None:
            return tag
    return None


def _collect_folder_image_shas_and_stems(
    folder: str,
    *,
    include_top_outputs: bool = False,
) -> tuple[set[str], set[str]]:
    """Compute SHA-256 hex digests and lowercased filename stems for every readable project image in `folder`
    (symlinks and Windows directory junctions included via `enumerate_project_images`)."""
    shas: set[str] = set()
    stems: set[str] = set()
    for rel, full, _lbl in enumerate_project_images(
        folder,
        sidecars=True,
        include_record_assets=True,
        include_top_outputs=include_top_outputs,
    ):
        shas.add(sha256_file(full))
        stem = os.path.splitext(os.path.basename(rel))[0].strip().lower()
        if stem:
            stems.add(stem)
    return shas, stems


def _collect_folder_image_shas(folder: str, *, include_top_outputs: bool = False) -> set[str]:
    """Compute SHA-256 hex digests for every readable project image in `folder`, links included."""
    return _collect_folder_image_shas_and_stems(folder, include_top_outputs=include_top_outputs)[0]


def _collect_folder_txt_stems(folder: str) -> set[str]:
    """Collect lowercased stems of `.txt` files inside `folder` (links included)."""
    abs_dir = os.path.abspath(folder)
    if not os.path.isdir(abs_dir):
        return set()
    stems: set[str] = set()
    for _root, dirs, files in _walk_followlinks(abs_dir):
        dirs[:] = [d for d in dirs if d not in (".git", "__pycache__")]
        for fn in files:
            stem, ext = os.path.splitext(fn)
            if ext.lower() == ".txt" and stem.strip():
                stems.add(stem.strip().lower())
    return stems


def _collect_raw_pool_dir_specs(
    specs: str | list[str] | tuple[str, ...] | dict[str, str],
) -> list[str]:
    if isinstance(specs, str):
        return [s.strip() for s in specs.split(os.pathsep) if s.strip()]
    if isinstance(specs, (list, tuple)):
        out: list[str] = []
        for elem in specs:
            if not isinstance(elem, str):
                raise DeskError("INPUT_BAD_ARGUMENT", "locked_pool_dirs entries must be strings")
            if elem.strip():
                out.append(elem.strip())
        return out
    if isinstance(specs, dict):
        out = []
        for k, v in specs.items():
            if not isinstance(k, str) or not isinstance(v, str):
                raise DeskError("INPUT_BAD_ARGUMENT", "locked_pool_dirs mapping keys and values must be strings")
            if v.strip():
                out.append(f"{k.strip()}={v.strip()}")
        return out
    raise DeskError("INPUT_BAD_ARGUMENT", "locked_pool_dirs must be a path, list of paths, or {pool: path} mapping")


def _resolve_pool_dir_spec_item(item: str, base_dir: str | None) -> str:
    if "=" in item:
        p_key, p_dir = item.split("=", 1)
        p_key, p_dir = p_key.strip(), p_dir.strip()
        if not p_key or not p_dir:
            raise DeskError("INPUT_EMPTY_POOL_SOURCE", f"empty pool directory entry {item!r}")
        if base_dir and not os.path.isabs(p_dir):
            p_dir = os.path.normpath(os.path.join(base_dir, p_dir))
        return f"{p_key}={p_dir}"
    p_dir = item
    if base_dir and not os.path.isabs(p_dir):
        p_dir = os.path.normpath(os.path.join(base_dir, p_dir))
    return p_dir


def _normalize_pool_dir_specs(
    specs: str | list[str] | tuple[str, ...] | dict[str, str] | None,
    *,
    base_dir: str | None = None,
) -> list[str]:
    if specs is None:
        return []
    raw_list = _collect_raw_pool_dir_specs(specs)
    return [_resolve_pool_dir_spec_item(item, base_dir) for item in raw_list]


def _extract_hash_and_stem_sets(
    entry: object,
    pool_name: str,
    source_label: str,
) -> tuple[set[str], set[str]]:
    items_raw: object = entry
    stems: set[str] = set()
    if isinstance(entry, dict):
        if "stems" in entry:
            raw_stems = entry["stems"]
            if not isinstance(raw_stems, list) or any(not isinstance(s, str) for s in raw_stems):
                raise DeskError(
                    "INPUT_BAD_ARGUMENT",
                    f"pool manifest {source_label!r} 'stems' for {pool_name!r} must be a list of strings",
                )
            stems.update(s.strip().lower() for s in raw_stems if s.strip())
        if "hashes" in entry:
            items_raw = entry["hashes"]
        elif "sha256" in entry and isinstance(entry["sha256"], list):
            items_raw = entry["sha256"]
        elif "items" in entry:
            items_raw = entry["items"]
        else:
            raise DeskError(
                "INPUT_BAD_ARGUMENT",
                f"pool manifest {source_label!r} entry for {pool_name!r} must be a list of sha256 strings",
            )
    if not isinstance(items_raw, list):
        raise DeskError(
            "INPUT_BAD_ARGUMENT",
            f"pool manifest {source_label!r} entry for {pool_name!r} must be a list of sha256 strings",
        )
    out: set[str] = set()
    for elem in items_raw:
        if isinstance(elem, dict):
            val = elem.get("sha256")
            for k in ("stem", "image", "asset_path", "path"):
                sv = elem.get(k)
                if isinstance(sv, str) and sv.strip():
                    st = (
                        sv.strip().lower()
                        if k == "stem"
                        else os.path.splitext(os.path.basename(sv.strip()))[0].strip().lower()
                    )
                    if st:
                        stems.add(st)
        else:
            val = elem
        if not isinstance(val, str) or not _HEX64_RE.match(val.strip().lower()):
            raise DeskError(
                "INPUT_BAD_ARGUMENT",
                f"pool manifest {source_label!r} has invalid 64-hex sha256 {val!r} under {pool_name!r}",
            )
        out.add(val.strip().lower())
    return out, stems


def _parse_pool_manifest_doc(
    doc: object,
    source_label: str,
    *,
    base_dir: str | None = None,
) -> tuple[dict[str, set[str]], dict[str, set[str]], list[str]]:
    if not isinstance(doc, dict):
        raise DeskError("INPUT_BAD_ARGUMENT", f"pool manifest {source_label!r} must be a JSON object")
    if "pools" in doc:
        if not isinstance(doc["pools"], dict):
            raise DeskError(
                "INPUT_BAD_ARGUMENT",
                f"pool manifest {source_label!r} 'pools' must be a JSON object, got {type(doc['pools']).__name__}",
            )
        pools_raw = doc["pools"]
    else:
        pools_raw = doc
    raw_dirs = doc.get("locked_pool_dirs") if "locked_pool_dirs" in doc else doc.get("pool_dirs")
    has_dir_key = ("locked_pool_dirs" in doc) or ("pool_dirs" in doc)
    extra_dirs = _normalize_pool_dir_specs(raw_dirs, base_dir=base_dir) if raw_dirs is not None else []
    if has_dir_key and not extra_dirs:
        raise DeskError(
            "INPUT_EMPTY_POOL_SOURCE",
            f"pool manifest {source_label!r} configured an empty 'locked_pool_dirs' source",
        )
    hashes_by_pool: dict[str, set[str]] = {}
    stems_by_pool: dict[str, set[str]] = {}
    meta_keys = {"pools", "locked_pool_dirs", "pool_dirs", "version", "description"}
    for key, val in pools_raw.items():
        if pools_raw is doc and key in meta_keys:
            continue
        norm_pool = str(key).strip().lower()
        if norm_pool not in MULTIMODAL_POOL:
            raise DeskError(
                "INPUT_BAD_ARGUMENT",
                f"pool manifest {source_label!r} names unknown locked pool {key!r}; "
                f"expected one of {sorted(MULTIMODAL_POOL)}",
            )
        h_set, s_set = _extract_hash_and_stem_sets(val, norm_pool, source_label)
        if not h_set:
            raise DeskError(
                "INPUT_EMPTY_POOL_SOURCE",
                f"pool manifest {source_label!r} entry for pool {norm_pool!r} yielded 0 image hashes",
            )
        hashes_by_pool[norm_pool] = h_set
        if s_set:
            stems_by_pool[norm_pool] = s_set
    if not hashes_by_pool and not extra_dirs:
        raise DeskError(
            "INPUT_EMPTY_POOL_SOURCE",
            f"pool manifest {source_label!r} configured 0 pool entries and 0 pool directories",
        )
    return hashes_by_pool, stems_by_pool, extra_dirs


def _locate_user_pool_config_path() -> str | None:
    if USER_CONFIG_ENV in os.environ:
        env_val = os.environ[USER_CONFIG_ENV].strip()
        if not env_val:
            return None
        cfg_path = os.path.abspath(os.path.expanduser(env_val))
        if not os.path.isfile(cfg_path):
            raise DeskError("INPUT_BAD_ARGUMENT", f"user config file in {USER_CONFIG_ENV} not found: {cfg_path}")
        return cfg_path
    default_candidates = [os.path.expanduser("~/.config/dataset-desk/config.json")]
    appdata = os.environ.get("APPDATA", "").strip()
    if appdata:
        default_candidates.append(os.path.join(appdata, "dataset-desk", "config.json"))
    for cand in default_candidates:
        if os.path.isfile(cand):
            return os.path.abspath(cand)
    return None


def _parse_user_manifest_path(doc: dict, cfg_path: str, cfg_dir: str) -> str | None:
    if "pool_manifest" not in doc:
        return None
    pm_raw = doc.get("pool_manifest")
    if pm_raw is None:
        raise DeskError(
            "INPUT_EMPTY_POOL_SOURCE",
            f"user config {cfg_path!r} configured an empty 'pool_manifest' source",
        )
    if not isinstance(pm_raw, str):
        raise DeskError("INPUT_BAD_ARGUMENT", f"user config {cfg_path!r} 'pool_manifest' must be a string")
    if not pm_raw.strip():
        raise DeskError(
            "INPUT_EMPTY_POOL_SOURCE",
            f"user config {cfg_path!r} configured an empty 'pool_manifest' source",
        )
    pm_exp = os.path.expanduser(pm_raw.strip())
    return pm_exp if os.path.isabs(pm_exp) else os.path.normpath(os.path.join(cfg_dir, pm_exp))


def _load_user_pool_config() -> tuple[str | None, str | None, list[str]]:
    cfg_path = _locate_user_pool_config_path()
    if cfg_path is None:
        return None, None, []
    try:
        with open(cfg_path, encoding="utf-8") as f:
            doc = json.load(f)
    except (OSError, json.JSONDecodeError, UnicodeDecodeError, RecursionError) as err:
        raise DeskError("INPUT_BAD_ARGUMENT", f"cannot parse user config {cfg_path!r}: {err}", cause=err) from err
    if not isinstance(doc, dict):
        raise DeskError("INPUT_BAD_ARGUMENT", f"user config {cfg_path!r} must be a JSON object")
    cfg_dir = os.path.dirname(cfg_path)
    manifest_path = _parse_user_manifest_path(doc, cfg_path, cfg_dir)
    has_dir_key = ("locked_pool_dirs" in doc) or ("pool_dirs" in doc)
    raw_dirs = doc.get("locked_pool_dirs") if "locked_pool_dirs" in doc else doc.get("pool_dirs")
    dir_specs = _normalize_pool_dir_specs(raw_dirs, base_dir=cfg_dir) if raw_dirs is not None else []
    if has_dir_key and not dir_specs:
        raise DeskError(
            "INPUT_EMPTY_POOL_SOURCE",
            f"user config {cfg_path!r} configured an empty 'locked_pool_dirs' source",
        )
    if not manifest_path and not dir_specs:
        raise DeskError(
            "INPUT_EMPTY_POOL_SOURCE",
            f"user config {cfg_path!r} configured 0 pool manifests and 0 pool directories",
        )
    return cfg_path, manifest_path, dir_specs


def _resolve_manifest_source(
    pool_manifest: str | None,
    user_cfg_path: str | None,
    user_manifest: str | None,
) -> tuple[str | None, str | None, str | None]:
    arg_manifest: str | None = None
    if pool_manifest is not None:
        if not isinstance(pool_manifest, str):
            raise DeskError("INPUT_BAD_ARGUMENT", "--pool-manifest must be a string")
        if not pool_manifest.strip():
            raise DeskError("INPUT_EMPTY_POOL_SOURCE", "--pool-manifest configured an empty manifest path")
        arg_manifest = pool_manifest.strip()
    env_manifest: str | None = None
    if POOL_MANIFEST_ENV in os.environ:
        raw_env_manifest = os.environ[POOL_MANIFEST_ENV].strip()
        if not raw_env_manifest:
            raise DeskError("INPUT_EMPTY_POOL_SOURCE", f"{POOL_MANIFEST_ENV} configured an empty manifest path")
        env_manifest = raw_env_manifest
    if arg_manifest is not None:
        return arg_manifest, "--pool-manifest", None
    if env_manifest is not None:
        return env_manifest, POOL_MANIFEST_ENV, None
    if user_manifest is not None:
        return user_manifest, "user_config", user_cfg_path
    return None, None, None


def _collect_pool_dir_entries(
    locked_pool_dirs: str | list[str] | tuple[str, ...] | dict[str, str] | None,
    user_dirs: list[str],
    user_cfg_path: str | None,
) -> list[tuple[str, str, str | None]]:
    dir_entries: list[tuple[str, str, str | None]] = []
    if locked_pool_dirs is not None:
        norm_arg_dirs = _normalize_pool_dir_specs(locked_pool_dirs)
        if not norm_arg_dirs:
            raise DeskError("INPUT_EMPTY_POOL_SOURCE", "--locked-pool-dir configured 0 pool directories")
        dir_entries.extend((spec, "--locked-pool-dir", None) for spec in norm_arg_dirs)
    if POOL_DIRS_ENV in os.environ:
        norm_env_dirs = _normalize_pool_dir_specs(os.environ[POOL_DIRS_ENV])
        if not norm_env_dirs:
            raise DeskError("INPUT_EMPTY_POOL_SOURCE", f"{POOL_DIRS_ENV} configured 0 pool directories")
        dir_entries.extend((spec, POOL_DIRS_ENV, None) for spec in norm_env_dirs)
    dir_entries.extend((spec, "user_config", user_cfg_path) for spec in user_dirs)
    return dir_entries


def _ingest_pool_manifest(
    eff_manifest: str,
    manifest_via: str,
    manifest_cfg: str | None,
    *,
    pools: dict[str, set[str]],
    pool_stems: dict[str, set[str]],
    pool_sources: dict[str, list[dict]],
    all_sources: list[dict],
    configured_pools: set[str],
    dir_entries: list[tuple[str, str, str | None]],
) -> None:
    abs_m = os.path.abspath(os.path.expanduser(eff_manifest))
    if not os.path.isfile(abs_m):
        raise DeskError("INPUT_BAD_ARGUMENT", f"locked-pool sha256 manifest not found: {abs_m}")
    try:
        with open(abs_m, encoding="utf-8") as f:
            doc = json.load(f)
    except (OSError, json.JSONDecodeError, UnicodeDecodeError, RecursionError) as err:
        raise DeskError("INPUT_BAD_ARGUMENT", f"cannot parse pool manifest {abs_m!r}: {err}", cause=err) from err
    parsed_hashes, parsed_stems, manifest_dirs = _parse_pool_manifest_doc(doc, abs_m, base_dir=os.path.dirname(abs_m))
    for p_name in sorted(parsed_hashes):
        h_set = parsed_hashes[p_name]
        configured_pools.add(p_name)
        pools[p_name].update(h_set)
        if p_name in parsed_stems:
            pool_stems[p_name].update(parsed_stems[p_name])
        src_entry: dict = {"via": manifest_via, "path": abs_m, "count": len(h_set)}
        if manifest_cfg:
            src_entry["config_path"] = manifest_cfg
        pool_sources[p_name].append(src_entry)
        all_sources.append({"pool": p_name, **src_entry})
    for m_spec in manifest_dirs:
        dir_entries.append((m_spec, manifest_via, abs_m))


def _ingest_pool_dir(
    spec: str,
    d_via: str,
    d_cfg: str | None,
    *,
    pools: dict[str, set[str]],
    pool_stems: dict[str, set[str]],
    pool_sources: dict[str, list[dict]],
    all_sources: list[dict],
    configured_pools: set[str],
) -> None:
    explicit_pool: str | None = None
    dir_str = spec
    if "=" in spec:
        raw_pool, dir_str = spec.split("=", 1)
        explicit_pool = raw_pool.strip().lower()
        if explicit_pool not in MULTIMODAL_POOL:
            raise DeskError(
                "INPUT_BAD_ARGUMENT",
                f"unknown locked pool {raw_pool!r} in --locked-pool-dir; expected one of {sorted(MULTIMODAL_POOL)}",
            )
    abs_d = os.path.abspath(os.path.expanduser(dir_str.strip()))
    if not os.path.isdir(abs_d):
        raise DeskError("INPUT_BAD_ARGUMENT", f"locked-pool folder not found: {abs_d}")
    inferred_pool = explicit_pool or _resolve_project_pool_tag(abs_d)
    if inferred_pool is None:
        bname = os.path.basename(os.path.realpath(abs_d)).lower()
        if bname in MULTIMODAL_POOL:
            inferred_pool = bname
    if inferred_pool not in MULTIMODAL_POOL:
        raise DeskError(
            "INPUT_BAD_ARGUMENT",
            f"cannot determine locked pool name for folder {abs_d!r}; pass <pool>=<folder> where <pool> is in "
            f"{sorted(MULTIMODAL_POOL)}",
        )
    folder_shas, folder_stems = _collect_folder_image_shas_and_stems(abs_d)
    if not folder_shas:
        raise DeskError("INPUT_EMPTY_POOL_SOURCE", f"locked-pool folder {abs_d!r} (via {d_via}) yielded 0 image hashes")
    configured_pools.add(inferred_pool)
    pools[inferred_pool].update(folder_shas)
    pool_stems[inferred_pool].update(folder_stems)
    src_entry: dict = {"via": d_via, "path": abs_d, "count": len(folder_shas)}
    if d_cfg:
        src_entry["config_path"] = d_cfg
    pool_sources[inferred_pool].append(src_entry)
    all_sources.append({"pool": inferred_pool, **src_entry})


def _format_stem_check_status(sorted_cfg: list[str], pool_stems: dict[str, set[str]]) -> str:
    missing = [p for p in sorted_cfg if not pool_stems[p]]
    if len(missing) == len(sorted_cfg):
        return "no stems configured"
    if missing:
        return f"no stems configured for {', '.join(missing)}"
    return "on"


def _resolve_pool_detection_with_stems(
    *,
    pool_manifest: str | None = None,
    locked_pool_dirs: str | list[str] | tuple[str, ...] | dict[str, str] | None = None,
    emit_warning: bool = True,
) -> tuple[dict, dict[str, set[str]] | None, dict[str, set[str]] | None]:
    user_cfg_path, user_manifest, user_dirs = _load_user_pool_config()
    eff_manifest, manifest_via, manifest_cfg = _resolve_manifest_source(pool_manifest, user_cfg_path, user_manifest)
    dir_entries = _collect_pool_dir_entries(locked_pool_dirs, user_dirs, user_cfg_path)

    if eff_manifest is None and not dir_entries:
        off_doc = {"status": "off", "warning": POOL_DETECTION_OFF_WARNING}
        if emit_warning:
            print(POOL_DETECTION_OFF_WARNING, file=sys.stderr)
        return off_doc, None, None

    sorted_pools = sorted(MULTIMODAL_POOL)
    pools: dict[str, set[str]] = {p: set() for p in sorted_pools}
    pool_stems: dict[str, set[str]] = {p: set() for p in sorted_pools}
    pool_sources: dict[str, list[dict]] = {p: [] for p in sorted_pools}
    all_sources: list[dict] = []
    configured_pools: set[str] = set()

    if eff_manifest is not None:
        assert manifest_via is not None
        _ingest_pool_manifest(
            eff_manifest,
            manifest_via,
            manifest_cfg,
            pools=pools,
            pool_stems=pool_stems,
            pool_sources=pool_sources,
            all_sources=all_sources,
            configured_pools=configured_pools,
            dir_entries=dir_entries,
        )
    for spec, d_via, d_cfg in dir_entries:
        _ingest_pool_dir(
            spec,
            d_via,
            d_cfg,
            pools=pools,
            pool_stems=pool_stems,
            pool_sources=pool_sources,
            all_sources=all_sources,
            configured_pools=configured_pools,
        )

    if not configured_pools or any(len(pools[p]) == 0 for p in configured_pools):
        raise DeskError("INPUT_EMPTY_POOL_SOURCE", "pool_detection cannot turn on with zero hashes in a configured pool")

    sorted_cfg = sorted(configured_pools)
    on_doc = {
        "status": "on",
        "configured_pools": sorted_cfg,
        "stem_check": _format_stem_check_status(sorted_cfg, pool_stems),
        "pools": {p: {"count": len(pools[p]), "sources": pool_sources[p]} for p in sorted_pools},
        "counts": {p: len(pools[p]) for p in sorted_pools},
        "sources": all_sources,
    }
    return on_doc, pools, pool_stems


def resolve_pool_detection(
    *,
    pool_manifest: str | None = None,
    locked_pool_dirs: str | list[str] | tuple[str, ...] | dict[str, str] | None = None,
    emit_warning: bool = True,
) -> tuple[dict, dict[str, set[str]] | None]:
    """Resolve the run's single `pool_detection` status and locked-pool sha256 sets."""
    pd_doc, pd_hashes, _pd_stems = _resolve_pool_detection_with_stems(
        pool_manifest=pool_manifest,
        locked_pool_dirs=locked_pool_dirs,
        emit_warning=emit_warning,
    )
    return pd_doc, pd_hashes


def _load_locked_pool_hashes(
    *,
    pool_manifest: str | None = None,
    locked_pool_dirs: str | list[str] | tuple[str, ...] | dict[str, str] | None = None,
) -> dict[str, set[str]] | None:
    """Load locked-pool image sha256 sets without printing stderr warnings."""
    return resolve_pool_detection(
        pool_manifest=pool_manifest,
        locked_pool_dirs=locked_pool_dirs,
        emit_warning=False,
    )[1]


def write_pool_detection_status(
    out_dir: str | None,
    pool_detection: dict,
    *,
    command: str | None = None,
) -> str | None:
    """Persist `<out_dir>/pool-detection.json` with `pool_detection` (counts and source paths only, never hashes)."""
    if not out_dir:
        return None
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, POOL_DETECTION_FILENAME)
    doc: dict = {}
    if command:
        doc["command"] = command
    doc["pool_detection"] = pool_detection
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(doc, f, indent=2, ensure_ascii=False)
        f.write("\n")
    return path


def _check_multimodal_pool_state(
    project: str,
    backend: str,
    images_only: bool = False,
    allow_multimodal_pool: bool = False,
    *,
    arm_acceptance: bool = False,
    caption_config: str | None = None,
    pool_manifest: str | None = None,
    locked_pool_dirs: str | list[str] | tuple[str, ...] | dict[str, str] | None = None,
    _include_top_outputs: bool = False,
    _pool_state: _PoolCheckState | None = None,
) -> _PoolCheckState:
    real_project = os.path.realpath(os.path.abspath(project))
    folder_name = os.path.basename(real_project).lower()
    alias_name = os.path.basename(os.path.abspath(project)).lower()
    pool_tag = _resolve_project_pool_tag(project, caption_config=caption_config)
    if not allow_multimodal_pool and folder_name in MULTIMODAL_POOL and pool_tag is not None and pool_tag != folder_name:
        raise DeskError(
            "PERM_LOCKED_POOL",
            f"REFUSED: project folder {folder_name!r} conflicts with multimodal_pool tag {pool_tag!r}",
        )

    state = _pool_state
    if state is None:
        pd_doc, pd_hashes, pd_stems = _resolve_pool_detection_with_stems(
            pool_manifest=pool_manifest,
            locked_pool_dirs=locked_pool_dirs,
            emit_warning=True,
        )
        state = _PoolCheckState(pool_detection=pd_doc, pool_hashes=pd_hashes, pool_stems=pd_stems)

    if allow_multimodal_pool:
        return state

    locked_pool = folder_name if folder_name in MULTIMODAL_POOL else pool_tag
    if locked_pool is None:
        if state.pool_hashes is not None:
            proj_shas = _collect_folder_image_shas(project, include_top_outputs=_include_top_outputs)
            matches = [
                (p_name, len(proj_shas & state.pool_hashes.get(p_name, set())))
                for p_name in sorted(MULTIMODAL_POOL)
            ]
            matches = [(p_name, cnt) for p_name, cnt in matches if cnt > 0]
            if matches:
                matches.sort(key=lambda item: (-item[1], item[0]))
                best_pool, best_count = matches[0]
                img_word = "image" if best_count == 1 else "images"
                shown_name = alias_name if alias_name != folder_name else folder_name
                raise DeskError(
                    "PERM_LOCKED_POOL",
                    f"REFUSED: untagged project {shown_name!r} matches locked multimodal pool {best_pool!r} "
                    f"({best_count} matching {img_word} by sha256) and carries no multimodal_pool tag. "
                    f"Tag the project config with '\"multimodal_pool\": \"{best_pool}\"' so the pool lock applies, "
                    "or pass --allow-multimodal-pool after the counted run.",
                )
        return state

    proj_label = (
        f"{folder_name!r} (multimodal_pool={locked_pool!r})"
        if folder_name != locked_pool
        else f"{locked_pool!r}"
    )
    if arm_acceptance:
        raise DeskError(
            "PERM_LOCKED_POOL",
            f"REFUSED: project {proj_label} is in the multimodal experiment pool {sorted(MULTIMODAL_POOL)}; "
            f"arm-model acceptance step {backend!r} (EmbeddingGemma 2 = arm G, ai-eyes/SigLIP2 = arm S) is forbidden "
            "before the counted run. Only the model-free gate and human edit may accept descriptions unless "
            "--allow-multimodal-pool is passed.",
        )
    spec = registry.REGISTRY.get(backend)
    eff_images_only = bool(images_only or backend == "none" or (spec is not None and "text" not in spec.modalities))
    if not eff_images_only:
        raise DeskError(
            "PERM_LOCKED_POOL",
            f"REFUSED: project {proj_label} is in the multimodal experiment pool {sorted(MULTIMODAL_POOL)}; "
            "description embeddings and fit checks are locked until its counted run. "
            "Pass --images-only (or --backend none) to run without description embeddings, "
            "or --allow-multimodal-pool after the counted run.",
        )
    return state


def _check_txt_stems_against_pools(
    txt_stems: set[str],
    pool_stems: dict[str, set[str]] | None,
    source_label: str,
) -> None:
    if not txt_stems or not pool_stems:
        return
    matches = [
        (p_name, len(txt_stems & pool_stems.get(p_name, set())))
        for p_name in sorted(MULTIMODAL_POOL)
    ]
    matches = [(p_name, cnt) for p_name, cnt in matches if cnt > 0]
    if matches:
        matches.sort(key=lambda item: (-item[1], item[0]))
        best_pool, best_count = matches[0]
        sc_word = "sidecar" if best_count == 1 else "sidecars"
        raise DeskError(
            "PERM_LOCKED_POOL",
            f"REFUSED: text source {source_label!r} contains {best_count} .txt caption {sc_word} whose stem matches "
            f"an image of locked multimodal pool {best_pool!r}; pass --allow-multimodal-pool after the counted run.",
        )


def _record_text_stem_check_status(state: _PoolCheckState, *, emit_warning: bool = True) -> None:
    pd = state.pool_detection
    if pd.get("status") == "on":
        stem_status = pd.get("stem_check")
        if stem_status and stem_status != "on":
            warn_msg = (
                f"warning: .txt caption sidecar stem check skipped ({stem_status}: "
                "hashes-only manifest provides no image stems or paths)"
            )
            pd["warning"] = warn_msg
            if emit_warning and not state.stem_warning_emitted:
                print(warn_msg, file=sys.stderr)
                state.stem_warning_emitted = True
    elif pd.get("status") == "off":
        pd.setdefault("stem_check", "off")


def _check_text_source_pool_state(
    source_root: str | None,
    backend: str,
    *,
    images_only: bool = False,
    allow_multimodal_pool: bool = False,
    caption_config: str | None = None,
    pool_manifest: str | None = None,
    locked_pool_dirs: str | list[str] | tuple[str, ...] | dict[str, str] | None = None,
    _pool_state: _PoolCheckState | None = None,
) -> _PoolCheckState:
    if source_root is None:
        if _pool_state is not None:
            _record_text_stem_check_status(_pool_state, emit_warning=not allow_multimodal_pool)
            return _pool_state
        pd_doc, pd_hashes, pd_stems = _resolve_pool_detection_with_stems(
            pool_manifest=pool_manifest,
            locked_pool_dirs=locked_pool_dirs,
            emit_warning=True,
        )
        state = _PoolCheckState(pool_detection=pd_doc, pool_hashes=pd_hashes, pool_stems=pd_stems)
        _record_text_stem_check_status(state, emit_warning=not allow_multimodal_pool)
        return state

    state = _check_multimodal_pool_state(
        source_root,
        backend,
        images_only=images_only,
        allow_multimodal_pool=allow_multimodal_pool,
        caption_config=caption_config,
        pool_manifest=pool_manifest,
        locked_pool_dirs=locked_pool_dirs,
        _include_top_outputs=True,
        _pool_state=_pool_state,
    )
    _record_text_stem_check_status(state, emit_warning=not allow_multimodal_pool)
    if allow_multimodal_pool:
        return state

    real_src = os.path.realpath(os.path.abspath(source_root))
    folder_name = os.path.basename(real_src).lower()
    pool_tag = _resolve_project_pool_tag(source_root, caption_config=caption_config)
    locked_pool = folder_name if folder_name in MULTIMODAL_POOL else pool_tag
    if locked_pool is None and state.pool_stems:
        txt_stems = _collect_folder_txt_stems(source_root)
        _check_txt_stems_against_pools(
            txt_stems,
            state.pool_stems,
            os.path.basename(os.path.abspath(source_root)).lower(),
        )
    return state


def check_multimodal_pool(
    project: str,
    backend: str,
    images_only: bool = False,
    allow_multimodal_pool: bool = False,
    *,
    arm_acceptance: bool = False,
    caption_config: str | None = None,
    pool_manifest: str | None = None,
    locked_pool_dirs: str | list[str] | tuple[str, ...] | dict[str, str] | None = None,
    _pool_state: _PoolCheckState | None = None,
) -> dict:
    """Enforce the peeking, arm-acceptance, pool-tag, and fail-closed renamed-copy guards on locked benchmark pools,
    returning the run's resolved `pool_detection` status dict (`status: "on"|"off"`)."""
    return _check_multimodal_pool_state(
        project,
        backend,
        images_only=images_only,
        allow_multimodal_pool=allow_multimodal_pool,
        arm_acceptance=arm_acceptance,
        caption_config=caption_config,
        pool_manifest=pool_manifest,
        locked_pool_dirs=locked_pool_dirs,
        _pool_state=_pool_state,
    ).pool_detection


def ai_eyes_verify(
    project: str,
    descriptions: dict[str, str] | list[dict],
    *,
    allow_multimodal_pool: bool = False,
    caption_config: str | None = None,
    pool_manifest: str | None = None,
    locked_pool_dirs: str | list[str] | tuple[str, ...] | dict[str, str] | None = None,
) -> dict:
    """Stub for ai-eyes (SigLIP2, arm S) noun verification (image_contains)."""
    pd = check_multimodal_pool(
        project,
        "ai-eyes (SigLIP2 / arm S image_contains)",
        allow_multimodal_pool=allow_multimodal_pool,
        arm_acceptance=True,
        caption_config=caption_config,
        pool_manifest=pool_manifest,
        locked_pool_dirs=locked_pool_dirs,
    )
    return {"checked": len(descriptions), "backend": "ai-eyes", "status": "stub", "pool_detection": pd}


def eg2_fit_accept(
    project: str,
    descriptions: dict[str, str] | list[dict],
    *,
    allow_multimodal_pool: bool = False,
    caption_config: str | None = None,
    pool_manifest: str | None = None,
    locked_pool_dirs: str | list[str] | tuple[str, ...] | dict[str, str] | None = None,
) -> dict:
    """Stub for any acceptance step driven by EmbeddingGemma 2 (arm G) retrieval rank."""
    pd = check_multimodal_pool(
        project,
        "eg2 (EmbeddingGemma 2 / arm G fit check)",
        allow_multimodal_pool=allow_multimodal_pool,
        arm_acceptance=True,
        caption_config=caption_config,
        pool_manifest=pool_manifest,
        locked_pool_dirs=locked_pool_dirs,
    )
    return {"checked": len(descriptions), "backend": "eg2", "status": "stub", "pool_detection": pd}


def check_drafter_pool(
    project: str,
    drafter,
    *,
    allow_multimodal_pool: bool = False,
    caption_config: str | None = None,
    pool_manifest: str | None = None,
    locked_pool_dirs: str | list[str] | tuple[str, ...] | dict[str, str] | None = None,
    _pool_state: _PoolCheckState | None = None,
) -> dict | None:
    """Verify via `check_multimodal_pool` that `drafter` is a non-arm image-only drafter on locked pools."""
    if drafter is None:
        return _pool_state.pool_detection if _pool_state is not None else None
    dname = str(getattr(drafter, "name", getattr(drafter, "drafter_id", "drafter")))
    is_arm = bool(getattr(drafter, "is_arm_model", True))
    return _check_multimodal_pool_state(
        project,
        dname,
        images_only=True,
        allow_multimodal_pool=allow_multimodal_pool,
        arm_acceptance=is_arm,
        caption_config=caption_config,
        pool_manifest=pool_manifest,
        locked_pool_dirs=locked_pool_dirs,
        _pool_state=_pool_state,
    ).pool_detection
