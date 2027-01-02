"""Shared project asset boundary, digest cache and ComfyUI metadata traversal."""

import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import sqlite3
import stat
from functools import lru_cache

from dataset_desk.errors import DeskError


class LinkedAssetError(DeskError):
    """A linked entry may be omitted during discovery, but never opened."""


def project_asset(project: str, relative: str) -> str:
    """Validate record paths using both path grammars regardless of the current OS."""
    win = PureWindowsPath(relative)
    root = Path(project).resolve()
    path = root
    if win.anchor or not win.parts or ".." in win.parts or ":" in relative or "\x00" in relative:
        raise DeskError("INPUT_BAD_ARGUMENT", f"invalid project asset: {relative!r}")
    for part in win.parts:
        path /= part
        try:
            info = path.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise LinkedAssetError("INPUT_BAD_ARGUMENT", f"linked project asset: {relative!r}")
    if not path.resolve().is_relative_to(root):
        raise DeskError("INPUT_BAD_ARGUMENT", f"asset outside project: {relative!r}")
    return os.path.join(project, win.as_posix())


@lru_cache(maxsize=1)
def _cache(folder: Path) -> sqlite3.Connection:
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    db = sqlite3.connect(folder / "digests.sqlite", timeout=0.1, isolation_level=None)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=NORMAL")
    db.execute("CREATE TABLE IF NOT EXISTS hashes (path TEXT PRIMARY KEY, stamp TEXT, digest TEXT)")
    return db


def _stamp(info: os.stat_result) -> str:
    return repr((info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns))


def sha256_file(path: str) -> str:
    """Only trust a per-user cache outside the supplied dataset. Never cache a changing file."""
    key = hashlib.sha256(os.fsencode(os.path.abspath(path))).hexdigest()
    stamp = _stamp(os.stat(path))
    db = None
    try:
        home = os.environ.get("XDG_CACHE_HOME") or os.environ.get("LOCALAPPDATA") or Path.home() / ".cache"
        db = _cache(Path(home) / "dataset-desk")
        row = db.execute("SELECT digest FROM hashes WHERE path=? AND stamp=?", (key, stamp)).fetchone()
        if row and _stamp(os.stat(path)) == stamp:
            return row[0]
    except (OSError, sqlite3.Error):
        db = None

    with open(path, "rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if db is not None and stamp == _stamp(os.stat(path)) and os.path.samestat(os.stat(path), os.fstat(stream.fileno())):
            try:
                db.execute("INSERT OR REPLACE INTO hashes VALUES (?, ?, ?)", (key, stamp, digest))
            except sqlite3.Error:
                pass
    return digest


def _trace_sampler_text(graph: dict, link) -> str | None:
    """Follow a sampler's positive or negative conditioning link back to its text-encoding node."""
    visited: set[str] = set()
    cur = link
    while isinstance(cur, list) and cur and isinstance(cur[0], (str, int)):
        nid = str(cur[0])
        if nid in visited or nid not in graph:
            break
        visited.add(nid)
        node = graph[nid]
        if not isinstance(node, dict):
            break
        inp = node.get("inputs")
        if not isinstance(inp, dict):
            break
        for key in ("text", "prompt", "text_g", "text_l"):
            val = inp.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
        cur = inp.get("conditioning") or inp.get("conditioning_1") or inp.get("positive")
    return None


_SAMPLER_CLASSES = frozenset({
    "KSampler",
    "KSamplerAdvanced",
    "SamplerCustom",
    "SamplerCustomAdvanced",
    "RandomNoise",
})
_MODEL_LOADER_CLASSES = frozenset({"UNETLoader", "CheckpointLoaderSimple"})
_LORA_LOADER_CLASSES = frozenset({"LoraLoaderModelOnly", "LoraLoader"})
_TEXT_ENCODE_CLASSES = frozenset({"CLIPTextEncode", "TextEncodeQwenImageEditPlus"})


def _apply_sampler_node(graph: dict, inp: dict, meta: dict) -> None:
    seed = inp.get("seed", inp.get("noise_seed"))
    if isinstance(seed, int) and not isinstance(seed, bool):
        meta.setdefault("seed", seed)
    pos_txt = _trace_sampler_text(graph, inp.get("positive"))
    if pos_txt:
        meta.setdefault("prompt", pos_txt)
    neg_txt = _trace_sampler_text(graph, inp.get("negative"))
    if neg_txt:
        meta.setdefault("negative_prompt", neg_txt)


def _apply_lora_node(inp: dict, loras: list[dict]) -> None:
    lname = inp.get("lora_name")
    if not isinstance(lname, str):
        return
    weight = inp.get("strength_model", 1.0)
    if not isinstance(weight, (int, float)) or isinstance(weight, bool):
        weight = 1.0
    loras.append({"name": lname, "weight": weight})


def _apply_prompt_node(graph: dict, node: object, meta: dict, loras: list[dict], fallback_texts: list[str]) -> None:
    if not isinstance(node, dict):
        return
    cls = node.get("class_type")
    inp = node.get("inputs")
    if not isinstance(cls, str) or not isinstance(inp, dict):
        return
    if cls in _SAMPLER_CLASSES:
        _apply_sampler_node(graph, inp, meta)
    elif cls in _MODEL_LOADER_CLASSES:
        name = inp.get("unet_name") or inp.get("ckpt_name")
        if isinstance(name, str):
            meta.setdefault("unet", name)
    elif cls in _LORA_LOADER_CLASSES:
        _apply_lora_node(inp, loras)
    elif cls in _TEXT_ENCODE_CLASSES:
        raw_txt = inp.get("text") if isinstance(inp.get("text"), str) else inp.get("prompt")
        txt = raw_txt.strip() if isinstance(raw_txt, str) else ""
        if txt:
            fallback_texts.append(txt)


def _png_prompt_meta(im) -> dict:
    """Extract seed, positive prompt, negative_prompt, UNET/checkpoint, and LoRA stack from a ComfyUI PNG tEXt
    'prompt' chunk by following the sampler's positive and negative conditioning links."""
    raw = (getattr(im, "info", None) or {}).get("prompt")
    if not raw or not isinstance(raw, str):
        return {}
    try:
        graph = json.loads(raw)
    except (json.JSONDecodeError, RecursionError):
        return {}
    if not isinstance(graph, dict):
        return {}
    meta: dict = {}
    loras: list[dict] = []
    fallback_texts: list[str] = []
    for node in graph.values():
        _apply_prompt_node(graph, node, meta, loras, fallback_texts)
    if "prompt" not in meta and fallback_texts:
        meta["prompt"] = fallback_texts[0]
    if loras:
        meta["loras"] = loras
    return meta
