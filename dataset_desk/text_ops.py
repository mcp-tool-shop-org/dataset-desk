"""Text and code dataset scanning, token-budget chunking, caching, dedup, search, and lineage."""

from __future__ import annotations

import heapq
import json
import os
import pathlib
import re
import time
from dataclasses import asdict, dataclass, field

import numpy as np

from dataset_desk import backends, registry
from dataset_desk.assets import sha256_file
from dataset_desk.errors import DeskError
from dataset_desk.pools import (
    _PoolCheckState,
    _check_text_source_pool_state,
    write_pool_detection_status,
)

TEXT_EXT = frozenset({".md", ".txt", ".json", ".jsonl", ".log", ".out", ".py", ".sh", ".toml", ".yml", ".yaml", ""})
CODE_EXT = frozenset({".py", ".sh", ".toml", ".yml", ".yaml"})
TEXT_CHUNK_CHARS = 6000
TEXT_MAX_CHUNKS = 8
NUL_PROBE_BYTES = 4096
CODE_SEMANTIC = 0.95
TEXT_SEMANTIC = 0.98

_TOKEN_SPAN_RE = re.compile(r"\S{1,6}\s*|\s+")


@dataclass
class TextItem:
    sha256: str
    paths: list[str]
    name: str = ""
    suffix: str = ""
    run_id: str | None = None
    outcome: str | None = None
    occurrences: list[dict] = field(default_factory=list)
    chunks: int = 1


def _has_nul_first_4kb(path: str) -> bool:
    with open(path, "rb") as f:
        return b"\x00" in f.read(NUL_PROBE_BYTES)


class _SpanTokenizer:
    """Deterministic span tokenizer used when an offline/stand-in embedder has no HF tokenizer attached."""

    def spans(self, text: str) -> list[tuple[int, int]]:
        return [m.span() for m in _TOKEN_SPAN_RE.finditer(text)]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(range(len(self.spans(text))))

    def __call__(self, text: str, **_kw) -> dict:
        return {"input_ids": self.encode(text)}


_FALLBACK_TOKENIZER = _SpanTokenizer()


def _resolve_tokenizer(emb=None, tokenizer=None):
    if tokenizer is not None:
        return tokenizer
    if emb is None:
        return _FALLBACK_TOKENIZER
    tok = getattr(emb, "tokenizer", None)
    if tok is not None:
        return tok
    tok = backends._extract_model_tokenizer(getattr(emb, "model", None), getattr(emb, "processor", None))
    if tok is not None:
        return tok
    emb_name = getattr(emb, "name", None)
    if emb_name in ("fake", "none") or type(emb) in (backends.FakeEmbedder, backends.NoneEmbedder):
        return _FALLBACK_TOKENIZER
    raise DeskError(
        "INPUT_BAD_ARGUMENT",
        f"REFUSED: backend {emb_name or type(emb).__name__!r} has no tokenizer for token-counted chunking",
    )


def _encode_token_ids(tok, text: str) -> list:
    if hasattr(tok, "encode"):
        try:
            return list(tok.encode(text, add_special_tokens=False))
        except TypeError:
            return list(tok.encode(text))
    if callable(tok):
        try:
            res = tok(text, add_special_tokens=False, truncation=False, padding=False)
        except TypeError:
            res = tok(text)
        return list(res["input_ids"] if isinstance(res, dict) else res)
    return _FALLBACK_TOKENIZER.encode(text)


def _resolve_chunk_budget(
    emb,
    *,
    max_tokens: int | None,
    prefix: str,
    prefix_tokens: int | None,
    tokenizer,
) -> tuple[object, int]:
    if isinstance(emb, int) and max_tokens is None:
        eff_max_tokens = emb
        emb = None
    elif max_tokens is not None:
        eff_max_tokens = int(max_tokens)
    elif emb is not None and getattr(emb, "max_tokens", 0) > 0:
        eff_max_tokens = int(emb.max_tokens)
    else:
        eff_max_tokens = registry.REGISTRY["bge-m3"].max_tokens

    tok = _resolve_tokenizer(emb, tokenizer)
    if prefix_tokens is not None:
        eff_prefix_tokens = max(0, int(prefix_tokens))
    elif prefix:
        eff_prefix_tokens = len(_encode_token_ids(tok, prefix))
    else:
        eff_prefix_tokens = 0
    return tok, max(1, eff_max_tokens - eff_prefix_tokens - 4)


def _chunk_by_spans(text: str, tok: _SpanTokenizer, chunk_budget: int, max_chunks: int) -> list[str]:
    spans = tok.spans(text)
    if len(spans) <= chunk_budget:
        return [text]
    chunks: list[str] = []
    i = 0
    while i < len(spans) and len(chunks) < max_chunks:
        end_idx = min(i + chunk_budget, len(spans))
        chunks.append(text[spans[i][0]:spans[end_idx - 1][1]])
        i = end_idx
    return chunks


def _chunk_by_codec(text: str, tok, chunk_budget: int, max_chunks: int) -> list[str]:
    ids = _encode_token_ids(tok, text)
    if len(ids) <= chunk_budget:
        return [text]
    chunks: list[str] = []
    i = 0
    while i < len(ids) and len(chunks) < max_chunks:
        sub_ids = ids[i:i + chunk_budget]
        try:
            ch = tok.decode(sub_ids, skip_special_tokens=True)
        except TypeError:
            ch = tok.decode(sub_ids)
        chunks.append(ch)
        i += chunk_budget
    return chunks


def _chunk_by_binary_search(text: str, tok, chunk_budget: int, max_chunks: int) -> list[str]:
    spans = _FALLBACK_TOKENIZER.spans(text)
    if len(_encode_token_ids(tok, text)) <= chunk_budget or not spans:
        return [text]
    chunks: list[str] = []
    i = 0
    while i < len(spans) and len(chunks) < max_chunks:
        lo = i + 1
        hi = min(i + chunk_budget, len(spans))
        best = lo
        while lo <= hi:
            mid = (lo + hi) // 2
            cand = text[spans[i][0]:spans[mid - 1][1]]
            if len(_encode_token_ids(tok, cand)) <= chunk_budget:
                best = mid
                lo = mid + 1
            else:
                hi = mid - 1
        chunks.append(text[spans[i][0]:spans[best - 1][1]])
        i = best
    return chunks


def chunk_text(
    text: str,
    emb=None,
    *,
    max_tokens: int | None = None,
    prefix: str = "",
    prefix_tokens: int | None = None,
    tokenizer=None,
    max_chunks: int = TEXT_MAX_CHUNKS,
) -> list[str]:
    """Split `text` into at most `max_chunks` chunks of at most `max_tokens - prefix_tokens - 4` tokens."""
    if not text:
        return [""]
    tok, chunk_budget = _resolve_chunk_budget(
        emb,
        max_tokens=max_tokens,
        prefix=prefix,
        prefix_tokens=prefix_tokens,
        tokenizer=tokenizer,
    )
    if tok is _FALLBACK_TOKENIZER:
        return _chunk_by_spans(text, _FALLBACK_TOKENIZER, chunk_budget, max_chunks)
    if hasattr(tok, "encode") and hasattr(tok, "decode"):
        return _chunk_by_codec(text, tok, chunk_budget, max_chunks)
    return _chunk_by_binary_search(text, tok, chunk_budget, max_chunks)


def embed_file_chunks(emb, chunks: list[str], role: str = "document", title: str | None = None) -> np.ndarray:
    """Embed a file's chunks and return their unit-normalized mean vector."""
    if not chunks:
        chunks = [""]
    titles = [title] * len(chunks) if (title is not None and role == "document") else None
    vecs = emb.texts(chunks, role, titles=titles) if titles is not None else emb.texts(chunks, role)
    if vecs.ndim != 2 or vecs.shape[1] == 0:
        return np.zeros((0,), np.float32)
    return backends.unit_rows(vecs.mean(axis=0))[0]


def _check_not_private_path(path: str) -> None:
    for candidate in (os.path.abspath(path), os.path.realpath(os.path.abspath(path))):
        parts = [p.lower() for p in pathlib.Path(candidate).parts]
        if "rnd-data-private" in parts or "blobs" in parts:
            raise DeskError("PERM_PRIVATE_SOURCE", f"REFUSED: {path!r} names a private or blob store")


def _check_out_not_inside(source_dir: str, out_dir: str) -> None:
    try:
        inside = os.path.commonpath([os.path.abspath(source_dir), os.path.abspath(out_dir)]) == os.path.abspath(source_dir)
    except ValueError:
        inside = False
    if inside:
        raise DeskError("PERM_OUT_INSIDE_PROJECT", "REFUSED: --out is inside the source folder; the desk never writes into a source")


def scan_text_source(source: str) -> tuple[list[TextItem], dict]:
    """Scan every file under `source` whose suffix is in TEXT_EXT, skipping NUL-containing files, distinct by sha256."""
    _check_not_private_path(source)
    src_abs = os.path.realpath(os.path.abspath(source))
    if not os.path.isdir(src_abs):
        raise DeskError("INPUT_BAD_ARGUMENT", f"source folder {source!r} does not exist")
    by_sha: dict[str, TextItem] = {}
    seen_files = 0
    nul_skipped = 0
    for root, dirs, files in os.walk(src_abs):
        dirs[:] = sorted(d for d in dirs if d != ".git")
        for fname in sorted(files):
            ext = os.path.splitext(fname)[1].lower()
            if ext not in TEXT_EXT:
                continue
            full = os.path.join(root, fname)
            real = os.path.realpath(full)
            try:
                in_root = os.path.commonpath([src_abs, real]) == src_abs
            except ValueError:
                in_root = False
            if not in_root:
                raise DeskError("PERM_PRIVATE_SOURCE", f"REFUSED: path {fname!r} resolves outside source folder")
            if _has_nul_first_4kb(real):
                nul_skipped += 1
                continue
            seen_files += 1
            rel = os.path.relpath(full, src_abs).replace("\\", "/")
            sha = sha256_file(real)
            it = by_sha.get(sha)
            if it is None:
                it = TextItem(sha256=sha, paths=[], name=fname, suffix=ext)
                by_sha[sha] = it
            it.paths.append(rel)
            it.occurrences.append({"path": rel, "run_id": None, "name": fname, "suffix": ext, "outcome": None})
    return list(by_sha.values()), {"files": seen_files, "unique": len(by_sha), "nul_skipped": nul_skipped}


def _read_run_outcome(run_dir: str) -> str | None:
    outcome_path = os.path.join(run_dir, "files", "outcome.json")
    if not os.path.isfile(outcome_path):
        return None
    try:
        with open(outcome_path, encoding="utf-8") as f:
            obj = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(obj, dict):
        return None
    run_sub = obj.get("run")
    if isinstance(run_sub, dict) and run_sub.get("outcome") is not None:
        return str(run_sub["outcome"])
    if obj.get("outcome") is not None:
        return str(obj["outcome"])
    return None


def _resolve_rnd_copy(copy: object, run_id: str, checkout_abs: str, runs_dir: str) -> tuple[str, str] | None:
    if not isinstance(copy, dict):
        return None
    store = str(copy.get("store") or "")
    raw_loc = str(copy.get("location") or "")
    loc = raw_loc.replace("\\", "/")
    if "rnd-data-private" in store.lower() or "private" in store.lower() or "rnd-data-private" in loc.lower():
        raise DeskError(
            "PERM_PRIVATE_SOURCE",
            f"REFUSED: manifest {run_id!r} names private store or path ({store!r}, {raw_loc!r})",
        )
    if os.path.isabs(raw_loc) or os.path.isabs(loc) or ".." in loc.split("/"):
        raise DeskError(
            "PERM_PRIVATE_SOURCE",
            f"REFUSED: manifest {run_id!r} location {raw_loc!r} is outside the checkout",
        )
    if store != "rnd-data":
        return None
    if not loc.startswith("runs/"):
        raise DeskError(
            "PERM_PRIVATE_SOURCE",
            f"REFUSED: manifest {run_id!r} rnd-data copy {raw_loc!r} is outside runs/",
        )
    candidate = os.path.join(checkout_abs, loc)
    real = os.path.realpath(os.path.abspath(candidate))
    try:
        in_runs = os.path.commonpath([runs_dir, real]) == runs_dir
    except ValueError:
        in_runs = False
    if not in_runs:
        raise DeskError(
            "PERM_PRIVATE_SOURCE",
            f"REFUSED: manifest {run_id!r} copy {raw_loc!r} escapes checkout runs/",
        )
    if not os.path.isfile(real):
        raise DeskError(
            "PERM_PRIVATE_SOURCE",
            f"REFUSED: manifest {run_id!r} copy {raw_loc!r} is missing from checkout",
        )
    return loc, real


def _ingest_rnd_run(
    rdir: str,
    run_folder: str,
    checkout_abs: str,
    runs_dir: str,
    by_sha: dict[str, TextItem],
) -> tuple[bool, int, int]:
    mpath = os.path.join(rdir, "manifest.json")
    if not os.path.isfile(mpath):
        return False, 0, 0
    try:
        with open(mpath, encoding="utf-8") as f:
            manifest = json.load(f)
    except (OSError, json.JSONDecodeError) as err:
        raise DeskError("INPUT_BAD_ARGUMENT", f"invalid manifest {mpath}", cause=err) from err
    if not isinstance(manifest, dict):
        return False, 0, 0

    run_id = str(manifest.get("id") or run_folder)
    if "rnd-data-private" in str(manifest.get("source") or "").lower():
        raise DeskError("PERM_PRIVATE_SOURCE", f"REFUSED: manifest {run_id!r} names rnd-data-private")

    outcome = _read_run_outcome(rdir)
    seen_files = 0
    nul_skipped = 0
    for copy in manifest.get("copies") or []:
        resolved = _resolve_rnd_copy(copy, run_id, checkout_abs, runs_dir)
        if resolved is None:
            continue
        loc, real = resolved
        fname = os.path.basename(loc)
        ext = os.path.splitext(fname)[1].lower()
        if ext not in TEXT_EXT:
            continue
        if _has_nul_first_4kb(real):
            nul_skipped += 1
            continue
        seen_files += 1
        sha = sha256_file(real)
        it = by_sha.get(sha)
        if it is None:
            it = TextItem(sha256=sha, paths=[], name=fname, suffix=ext, run_id=run_id, outcome=outcome)
            by_sha[sha] = it
        it.paths.append(loc)
        it.occurrences.append({
            "path": loc,
            "run_id": run_id,
            "name": fname,
            "suffix": ext,
            "outcome": outcome,
        })
    return True, seen_files, nul_skipped


def scan_rnd_data(checkout: str) -> tuple[list[TextItem], dict]:
    """Read rnd-data's public files from runs/*/manifest.json copies whose store is 'rnd-data'."""
    _check_not_private_path(checkout)
    checkout_abs = os.path.realpath(os.path.abspath(checkout))
    runs_dir = os.path.join(checkout_abs, "runs")
    if not os.path.isdir(runs_dir):
        raise DeskError("PERM_PRIVATE_SOURCE", f"REFUSED: {checkout!r} has no runs/ directory")

    by_sha: dict[str, TextItem] = {}
    seen_files = 0
    nul_skipped = 0
    runs_seen = 0

    for run_folder in sorted(os.listdir(runs_dir)):
        rdir = os.path.join(runs_dir, run_folder)
        if not os.path.isdir(rdir):
            continue
        counted, f_cnt, nul_cnt = _ingest_rnd_run(rdir, run_folder, checkout_abs, runs_dir, by_sha)
        if counted:
            runs_seen += 1
            seen_files += f_cnt
            nul_skipped += nul_cnt

    return list(by_sha.values()), {
        "files": seen_files,
        "unique": len(by_sha),
        "runs": runs_seen,
        "nul_skipped": nul_skipped,
    }


def text_cache_dir(
    out: str,
    backend: str,
    dim: int | None = None,
    vision_tokens: int | None = None,
) -> str:
    from dataset_desk import desk

    def_dim = desk._default_dim_for_backend(backend)
    folder = f"{backend}-d{dim}" if (dim is not None and dim > 0 and dim != def_dim) else backend
    return os.path.join(out, folder, "text")


def save_text_cache(
    out: str,
    backend: str,
    items: list[TextItem],
    vecs: np.ndarray,
    meta: dict,
    *,
    symmetric_vecs: np.ndarray | None = None,
    dim: int | None = None,
    vision_tokens: int | None = None,
) -> None:
    d = text_cache_dir(out, backend, dim=dim, vision_tokens=vision_tokens)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "items.jsonl"), "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(asdict(it), ensure_ascii=False) + "\n")
    np.save(os.path.join(d, "texts.npy"), vecs)
    sym_path = os.path.join(d, "texts_symmetric.npy")
    if symmetric_vecs is not None:
        np.save(sym_path, symmetric_vecs)
    elif os.path.isfile(sym_path):
        os.remove(sym_path)
    with open(os.path.join(d, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)


def load_text_cache(
    out: str,
    backend: str,
    *,
    role: str = "document",
    dim: int | None = None,
    vision_tokens: int | None = None,
) -> tuple[list[TextItem], np.ndarray, dict]:
    d = text_cache_dir(out, backend, dim=dim, vision_tokens=vision_tokens)
    try:
        with open(os.path.join(d, "meta.json"), encoding="utf-8") as f:
            meta = json.load(f)
        with open(os.path.join(d, "items.jsonl"), encoding="utf-8") as f:
            items = [TextItem(**json.loads(line)) for line in f if line.strip()]
        sym_path = os.path.join(d, "texts_symmetric.npy")
        needs_symmetric = role == "symmetric" and (
            backend in ("eg2", "fake") or meta.get("role") == "document+symmetric"
        )
        if needs_symmetric:
            if not os.path.isfile(sym_path):
                raise DeskError(
                    "STATE_NO_INDEX",
                    f"no symmetric vectors in {backend} text index under {d}; rerun: dataset-desk text-index --backend {backend}",
                )
            vec_file = sym_path
        elif role == "symmetric" and os.path.isfile(sym_path):
            vec_file = sym_path
        else:
            vec_file = os.path.join(d, "texts.npy")
        vecs = np.load(vec_file)
    except OSError as err:
        raise DeskError(
            "STATE_NO_INDEX",
            f"no {backend} text index under {d}; run: dataset-desk text-index --backend {backend}",
            cause=err,
        ) from err
    return items, vecs, meta


def text_index(
    out: str,
    emb,
    *,
    source: str | None = None,
    rnd_data: str | None = None,
    limit: int | None = None,
    grant: str | None = None,
    allow_multimodal_pool: bool = False,
    caption_config: str | None = None,
    pool_manifest: str | None = None,
    locked_pool_dirs: str | list[str] | tuple[str, ...] | dict[str, str] | None = None,
    _pool_state: _PoolCheckState | None = None,
    log=print,
) -> dict:
    """Embed text/code files from --source or --rnd-data into <out>/<backend>/text/, reusing cached vectors by sha256
    and settings."""
    if bool(source) == bool(rnd_data):
        raise DeskError("INPUT_BAD_ARGUMENT", "text-index needs either --source <folder> or --rnd-data <checkout>")
    raw_source_root = os.path.abspath(source or rnd_data)
    root_dir = os.path.realpath(raw_source_root)
    _check_out_not_inside(root_dir, out)
    pool_state = _check_text_source_pool_state(
        raw_source_root,
        str(getattr(emb, "name", "eg2")),
        images_only=(getattr(emb, "name", None) == "none"),
        allow_multimodal_pool=allow_multimodal_pool,
        caption_config=caption_config,
        pool_manifest=pool_manifest,
        locked_pool_dirs=locked_pool_dirs,
        _pool_state=_pool_state,
    )
    items, stats = scan_text_source(root_dir) if source else scan_rnd_data(root_dir)
    if limit:
        items = items[:limit]

    is_prefix_sensitive = bool(getattr(emb, "has_symmetric_vectors", False) or emb.name in ("eg2", "fake"))
    emb_dim = int(getattr(emb, "dim", 0))
    vtokens = int(getattr(emb, "vision_tokens", 0))
    max_tokens = int(getattr(emb, "max_tokens", 0))
    dtype_name = getattr(emb, "dtype_name", "float32")
    role_meta = "document+symmetric" if is_prefix_sensitive else "document"
    expected_meta = {
        "revision": emb.revision,
        "dim": emb_dim,
        "vision_tokens": vtokens,
        "max_tokens": max_tokens,
        "max_chunks": TEXT_MAX_CHUNKS,
        "role": role_meta,
        "dtype": dtype_name,
    }

    old_vecs: dict[str, np.ndarray] = {}
    old_sym_vecs: dict[str, np.ndarray] = {}
    old_chunks: dict[str, int] = {}
    try:
        o_items, o_vecs, o_meta = load_text_cache(out, emb.name, role="document", dim=emb_dim)
        if all(o_meta.get(k) == v for k, v in expected_meta.items()):
            if is_prefix_sensitive:
                sym_file = os.path.join(text_cache_dir(out, emb.name, dim=emb_dim), "texts_symmetric.npy")
                if os.path.isfile(sym_file):
                    o_sym = np.load(sym_file)
                    old_vecs = dict(zip((it.sha256 for it in o_items), o_vecs, strict=True))
                    old_sym_vecs = dict(zip((it.sha256 for it in o_items), o_sym, strict=True))
                    old_chunks = {it.sha256: it.chunks for it in o_items}
            else:
                old_vecs = dict(zip((it.sha256 for it in o_items), o_vecs, strict=True))
                old_chunks = {it.sha256: it.chunks for it in o_items}
    except SystemExit:
        pass

    t0 = time.time()
    todo = [it for it in items if it.sha256 not in old_vecs]
    for it in items:
        if it.sha256 in old_chunks:
            it.chunks = old_chunks[it.sha256]

    read_chars = (max_tokens or registry.REGISTRY["bge-m3"].max_tokens) * TEXT_MAX_CHUNKS * 6 + 1024
    if todo and emb.name != "none":
        for it in todo:
            full = os.path.join(root_dir, it.paths[0])
            with open(full, encoding="utf-8", errors="replace") as f:
                raw = f.read(read_chars)
            doc_prefix = backends.format_eg2_prefix("document", it.name) if is_prefix_sensitive else ""
            ch_doc = chunk_text(raw, emb, prefix=doc_prefix)
            it.chunks = len(ch_doc)
            old_vecs[it.sha256] = embed_file_chunks(emb, ch_doc, role="document", title=it.name)
            if is_prefix_sensitive:
                sym_prefix = backends.format_eg2_prefix("symmetric")
                ch_sym = chunk_text(raw, emb, prefix=sym_prefix)
                old_sym_vecs[it.sha256] = embed_file_chunks(emb, ch_sym, role="symmetric", title=None)

    t_sec = time.time() - t0
    dim = int(getattr(emb, "dim", 0))
    if items and emb.name != "none" and old_vecs:
        vecs = np.vstack([old_vecs[it.sha256] for it in items])
        dim = int(vecs.shape[1])
        sym_vecs = np.vstack([old_sym_vecs[it.sha256] for it in items]) if is_prefix_sensitive else None
    else:
        vecs = np.zeros((len(items), dim), np.float32)
        sym_vecs = np.zeros((len(items), dim), np.float32) if (is_prefix_sensitive and emb.name != "none") else None

    meta = {
        "backend": emb.name,
        "revision": emb.revision,
        "dim": dim,
        "vision_tokens": vtokens,
        "max_tokens": max_tokens,
        "max_chunks": TEXT_MAX_CHUNKS,
        "role": role_meta,
        "dtype": getattr(emb, "dtype_name", dtype_name),
        "mode": "source" if source else "rnd-data",
        "grant": grant,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "embedded_now": len(todo),
        "text_seconds": round(t_sec, 2),
        "pool_detection": pool_state.pool_detection,
        **stats,
    }
    save_text_cache(out, emb.name, items, vecs, meta, symmetric_vecs=sym_vecs, dim=dim)
    write_pool_detection_status(out, pool_state.pool_detection, command="text-index")
    log(
        f"indexed {len(items)} unique text files ({len(todo)} new, {t_sec:.1f} s) "
        f"with {emb.name}; cache: {text_cache_dir(out, emb.name, dim=dim)}"
    )
    return meta


def text_dupes(
    items: list[TextItem],
    vecs: np.ndarray,
    semantic: float | None = None,
    task: str = "text",
    backend: str | None = None,
) -> dict:
    """Exact and semantic duplicates at or above `semantic`."""
    from dataset_desk import desk

    if task == "code":
        keep = [
            i for i, it in enumerate(items)
            if (it.suffix or os.path.splitext(it.name or (it.paths[0] if it.paths else ""))[1]).lower() in CODE_EXT
        ]
        items = [items[i] for i in keep]
        if vecs.ndim == 2 and len(vecs) > 0:
            vecs = vecs[keep]

    if semantic is not None:
        eff_semantic = float(semantic)
    else:
        calibrated = "eg2" if task == "code" else "bge-m3"
        if backend is not None and backend != calibrated:
            raise DeskError(
                "INPUT_BAD_ARGUMENT",
                f"REFUSED: backend {backend!r} has no calibrated threshold for task {task!r}; pass --semantic",
            )
        eff_semantic = CODE_SEMANTIC if task == "code" else TEXT_SEMANTIC

    exact = [it.paths for it in items if len(it.paths) > 1]
    has_vecs = vecs.ndim == 2 and vecs.shape[1] > 0
    sem_raw = list(desk.pairs_at_least(vecs, eff_semantic)) if has_vecs else []
    pairs = [
        {
            "a": items[a].paths[0],
            "b": items[b].paths[0],
            "cosine": round(s, 4),
            "run_a": items[a].run_id,
            "run_b": items[b].run_id,
            "outcome_a": items[a].outcome,
            "outcome_b": items[b].outcome,
        }
        for a, b, s in sem_raw
    ]
    semantic_tuples = [(items[a].paths[0], items[b].paths[0], round(s, 4)) for a, b, s in sem_raw]
    sem_groups = [
        [items[i].paths[0] for i in g]
        for g in desk.clusters(len(items), [(a, b) for a, b, _ in sem_raw])
    ]
    return {
        "exact": exact,
        "pairs": pairs,
        "semantic": semantic_tuples,
        "semantic_groups": sem_groups,
        "threshold": eff_semantic,
        "top1_percentiles": desk.top1_percentiles(vecs) if has_vecs else {},
    }


def text_search(items: list[TextItem], vecs: np.ndarray, q: np.ndarray, k: int = 10) -> list[dict]:
    """Nearest text/code files to query vector `q`; returns paths, scores, and outcome labels only."""
    from dataset_desk import desk

    hits = desk.search(vecs, q, k=k)
    return [
        {
            "item": i,
            "path": items[i].paths[0],
            "name": items[i].name,
            "suffix": items[i].suffix,
            "run_id": items[i].run_id,
            "outcome": items[i].outcome,
            "cosine": round(score, 4),
        }
        for i, score in hits
    ]


def _lineage_top_k(occs: list[dict], vecs: np.ndarray | None, k: int) -> tuple[list[tuple], bool]:
    """The k best pairs of one file name's occurrences, in bounded memory and bounded Python work."""
    from dataset_desk import desk

    m = len(occs)
    item_indices = np.array([o["item_idx"] for o in occs], dtype=np.int64)
    _, path_rank = np.unique([o["path"] for o in occs], return_inverse=True)
    path_rank = path_rank.reshape(-1).astype(np.int64)
    run_codes: dict = {}
    run_int = np.array(
        [-1 if o["run_id"] is None else run_codes.setdefault(o["run_id"], len(run_codes)) for o in occs],
        dtype=np.int64,
    )
    V_occ = vecs[item_indices] if vecs is not None else None
    col_idx = np.arange(m)
    heap: list[tuple] = []
    any_pair = False
    rows = desk._block_rows(m, 8)
    for i in range(0, m, rows):
        ie = min(m, i + rows)
        if V_occ is not None:
            sims = np.round((V_occ[i:ie] @ V_occ.T).astype(np.float64), 4)
        else:
            sims = np.zeros((ie - i, m), dtype=np.float64)
        sims[item_indices[i:ie, None] == item_indices[None, :]] = 1.0
        blocked = col_idx[None, :] <= col_idx[i:ie, None]
        blocked |= (run_int[i:ie, None] >= 0) & (run_int[i:ie, None] == run_int[None, :])
        blocked |= path_rank[i:ie, None] == path_rank[None, :]
        sims[blocked] = -np.inf
        del blocked
        row_max = sims.max(axis=1)
        for r in np.lexsort((np.arange(ie - i), path_rank[i:ie], -row_max)):
            rmax = row_max[r]
            if rmax == -np.inf:
                continue
            any_pair = True
            a = i + int(r)
            pa = int(path_rank[a])
            row = sims[r]
            if len(heap) < k:
                cols = np.flatnonzero(row > -np.inf)
            else:
                if k < 1:
                    continue
                floor = heap[0][0]
                max_pa_rank = -heap[0][1]
                if rmax < floor or (rmax == floor and pa > max_pa_rank):
                    continue
                cols = np.flatnonzero(row > floor) if pa > max_pa_rank else np.flatnonzero(row >= floor)
            cols = cols[np.lexsort((cols, path_rank[cols], -row[cols]))[:k]]
            for b in cols:
                b = int(b)
                cand = (float(row[b]), -pa, -int(path_rank[b]), -a, -b)
                if len(heap) < k:
                    heapq.heappush(heap, cand)
                elif cand > heap[0]:
                    heapq.heapreplace(heap, cand)
                else:
                    break
    return heap, any_pair


def lineage(items: list[TextItem], vecs: np.ndarray, k: int = 5) -> dict:
    """For code files, find the nearest same-name versions across runs (paths, scores, and labels only)."""
    has_vecs = vecs.ndim == 2 and vecs.shape[1] > 0
    by_name: dict[str, list[dict]] = {}
    for idx, it in enumerate(items):
        occs = it.occurrences or [
            {"path": p, "run_id": it.run_id, "name": os.path.basename(p), "suffix": it.suffix, "outcome": it.outcome}
            for p in it.paths
        ]
        for occ in occs:
            ext = (occ.get("suffix") or os.path.splitext(occ.get("name") or "")[1]).lower()
            if ext not in CODE_EXT:
                continue
            fname = occ.get("name") or os.path.basename(occ["path"])
            by_name.setdefault(fname, []).append({**occ, "item_idx": idx})

    files_out: dict[str, list[dict]] = {}
    all_pairs: list[dict] = []
    for fname in sorted(by_name):
        occs = by_name[fname]
        if len(occs) < 2:
            continue
        heap, any_pair = _lineage_top_k(occs, vecs if has_vecs else None, k)
        if any_pair:
            top_k = [
                {
                    "name": fname,
                    "a": occs[-na]["path"],
                    "b": occs[-nb]["path"],
                    "run_a": occs[-na]["run_id"],
                    "run_b": occs[-nb]["run_id"],
                    "outcome_a": occs[-na]["outcome"],
                    "outcome_b": occs[-nb]["outcome"],
                    "cosine": rcos,
                }
                for rcos, _, _, na, nb in sorted(heap, reverse=True)
            ]
            files_out[fname] = top_k
            all_pairs.extend(top_k)

    all_pairs.sort(key=lambda r: (-r["cosine"], r["name"], r["a"], r["b"]))
    return {"files": files_out, "pairs": all_pairs}
