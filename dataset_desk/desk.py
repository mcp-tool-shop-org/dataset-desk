"""dataset desk (prototype): duplicates, outliers and gaps in image, text and code datasets, and a description gate.

The roles:
- EmbeddingGemma 2 (or SigLIP2) is the index;
- description_gate is the model-free description & prompt-echo gate;
- plain-sight writes captions;
- ai-eyes verifies claims.

This prototype does the index's and gate's jobs:
- exact, near and semantic duplicates;
- search by description, by picture, or by interleaved picture + text;
- outliers from the approved set (content and 30d palette+texture look channel);
- coverage of a subject list with canon exemplars;
- model-free description audit (exact/Jaccard duplicates, prompt echo, source, review worksheet);
- how well each approved record's description finds its own image (with a peeking guard on the multimodal pool);
- a Markdown report, plus a torch-free lite mode (--backend none).

It reads the project and never writes into it. It writes only its own cache, review queue and report under --out.
Models load lazily, on the CPU with capped threads at below-normal priority; a GPU needs --grant.

    dataset-desk index    --project P --backend eg2|siglip2|none [--limit N] [--images-only]
    dataset-desk dupes    --project P --backend eg2
    dataset-desk search   --project P --backend eg2 --text "a squat bog creature" [--image ref.png]
    dataset-desk coverage --project P --backend eg2 --subjects subjects.txt
    dataset-desk report   --project P --backend eg2|siglip2|none [--subjects subjects.txt] [--images-only]
"""

from __future__ import annotations

import concurrent.futures
import functools
import json
import os
import re
import sys
import time
from dataclasses import asdict, dataclass

from dataset_desk import backends  # noqa: E402 — must run before numpy imports so BLAS thread env vars are capped

# Cap thread environment variables before numpy loads its BLAS pool.
backends.cap_threads(backends._argv_threads())

import numpy as np  # noqa: E402
from dataset_desk import __version__, colab as colab_shard, description_gate, registry  # noqa: E402, F401
from dataset_desk.assets import LinkedAssetError, _png_prompt_meta, project_asset, sha256_file  # noqa: E402, F401
from dataset_desk.errors import EXIT_RUNTIME, DeskError  # noqa: E402, F401
from dataset_desk.pools import (  # noqa: E402, F401
    IMAGE_EXT,
    MULTIMODAL_POOL,
    POOL_DETECTION_FILENAME,
    POOL_DETECTION_OFF_WARNING,
    POOL_DIRS_ENV,
    POOL_MANIFEST_ENV,
    PROJECT_CONFIG_FILENAMES,
    PRUNED_WALK_DIRS,
    USER_CONFIG_ENV,
    _HEX64_RE,
    _PoolCheckState,
    _check_multimodal_pool_state,
    _check_text_source_pool_state,
    _check_txt_stems_against_pools,
    _collect_folder_image_shas,
    _collect_folder_image_shas_and_stems,
    _collect_folder_txt_stems,
    _extract_hash_and_stem_sets,
    _load_locked_pool_hashes,
    _load_user_pool_config,
    _normalize_pool_dir_specs,
    _parse_pool_manifest_doc,
    _parse_pool_tag_value,
    _record_assets,
    _record_text_stem_check_status,
    _resolve_pool_detection_with_stems,
    _resolve_project_pool_tag,
    _walk_followlinks,
    ai_eyes_verify,
    check_drafter_pool,
    check_multimodal_pool,
    eg2_fit_accept,
    enumerate_project_images,
    prune_project_walk_dirs,
    resolve_pool_detection,
    write_pool_detection_status,
)
from dataset_desk.records import (  # noqa: E402, F401
    load_records,
    load_wave_metadata,
    record_priority as _record_priority,
)

SCAN_V = 2  # scan.jsonl row schema version (v2 adds dhash_flip)

# Every duplicate threshold below is provisional and named after the calibration rung that measured it.
NEAR_BITS = 26          # provisional (rung 2, recall 0.81): lite flip_hamming threshold (disagree bits of 256)
TWO_SIGNAL_BITS = 44    # provisional (rung 2, recall 0.91, 0.00 cross-project FP): DINOv2 two-signal flip_hamming ceiling
DINOV2_COS_LOW = 0.94   # provisional (rung 2, recall 0.91, 0.00 cross-project FP): DINOv2 two-signal low cosine floor
DINOV2_COS_HIGH = 0.985 # provisional (rung 2, recall 0.91, 0.00 cross-project FP): DINOv2 unconditional cosine floor
SEMANTIC = 0.95         # provisional (rung 1/2): fallback cosine threshold for non-DINOv2 or explicit --semantic runs
DESC_CLUSTER_COSINE = 0.90  # provisional (rung 1): display-only description cluster cosine
SCAN_REPORT_FILENAME = "scan-report.json"


@dataclass
class Item:
    sha256: str
    paths: list           # project-relative, every byte-identical copy
    folders: list
    dhash: str = ""       # 256 bits as 64 hex digits
    dhash_flip: str = ""  # 256 bits as 64 hex digits of the image flipped left-to-right
    record: dict | None = None  # id, status, explanation, judgment_note, failure_modes, prompt of the copy
    palette: list | None = None  # 30 numbers: 24 HSV colour/tone + 6 native surface/brushwork/FFT metrics

    @property
    def status(self) -> str:
        return (self.record or {}).get("status") or "unrecorded"


def dhash(path: str, size: int = 16) -> str:
    """The difference hash: grayscale, 17×16, each pixel against its right neighbour. 256 bits."""
    from PIL import Image

    with Image.open(path) as im:
        return _dhash(im, size)


def dhash_flip(path: str, size: int = 16) -> str:
    """The difference hash of the image flipped left to right, computed from the flipped image itself."""
    from PIL import Image

    with Image.open(path) as im:
        return _dhash_flip(im, size)


def _dhash(im, size: int = 16) -> str:
    from PIL import Image

    g = np.asarray(im.convert("L").resize((size + 1, size), Image.Resampling.LANCZOS), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return f"{int(''.join('1' if b else '0' for b in bits), 2):0{size * size // 4}x}"


def _dhash_flip(im, size: int = 16) -> str:
    from PIL import Image

    return _dhash(im.transpose(Image.Transpose.FLIP_LEFT_RIGHT), size)


def _conv1d_axis0(a: np.ndarray, k: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(a, dtype=np.float32)
    r = len(k) // 2
    p = np.pad(a, ((r, r), (0, 0)), mode="reflect")
    h, w = a.shape
    out = np.empty((h, w), dtype=np.float32)
    strip = 128
    for s in range(0, h, strip):
        e = min(h, s + strip)
        acc = k[0] * p[s:e]
        for i in range(1, len(k)):
            acc = acc + k[i] * p[s + i:e + i]
        out[s:e] = acc
    return out


@functools.lru_cache(maxsize=16)
def _fft_window_and_mask(shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    win = np.hanning(shape[0])[:, None] * np.hanning(shape[1])[None, :]
    cy, cx = (np.array(shape) - 1) / 2.0
    yy, xx = np.ogrid[:shape[0], :shape[1]]
    rad = np.hypot((yy - cy) / max(shape[0] / 2.0, 1.0), (xx - cx) / max(shape[1] / 2.0, 1.0))
    return win, rad > 0.30


def _gauss2d(a: np.ndarray, sigma: float) -> np.ndarray:
    r = max(1, int(round(3.0 * sigma)))
    x = np.arange(-r, r + 1, dtype=np.float32)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    return _conv1d_axis0(_conv1d_axis0(a, k).T, k).T


def _sobel(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p = np.pad(a, 1, mode="reflect")
    s0 = p[:-2] + 2.0 * p[1:-1] + p[2:]
    gx = s0[:, 2:] - s0[:, :-2]
    s1 = p[:, :-2] + 2.0 * p[:, 1:-1] + p[:, 2:]
    gy = s1[2:, :] - s1[:-2, :]
    return gx, gy


def _texture_stats(im) -> list[float]:
    """Six native-resolution surface/brushwork/frequency metrics ported from style-dataset-lab's measure_image.py
    (pure numpy, no scipy dependency), scaled to [0, 1]:
    - hf_ratio: high-frequency residual std relative to luminance std
    - flat_hf:  impasto/tooth surviving inside the flattest 40% of large-scale structure (scaled by 1/32)
    - edge_dens: fraction of strong edges (Sobel > 12)
    - edge_hard: acutance of the top 2% edges surviving a sigma-2 blur (squashed via tanh(x/3))
    - flat_coh:  structure-tensor stroke directionality inside the flat mask
    - band_hi:   radial 2D FFT power fraction above 0.30 Nyquist"""
    from PIL import Image

    rgb_im = im.convert("RGB")
    w, h = rgb_im.size
    if w < 8 or h < 8:
        return [0.0] * 6
    if max(w, h) > 1344:
        scale = 1344.0 / max(w, h)
        rgb_im = rgb_im.resize((max(8, int(round(w * scale))), max(8, int(round(h * scale)))), Image.Resampling.LANCZOS)
    a = np.asarray(rgb_im, dtype=np.float32)
    lum = 0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2]
    lum_std = float(lum.std())
    if lum_std < 1e-6:
        return [0.0] * 6

    hp = lum - _gauss2d(lum, 1.5)
    struct = _gauss2d(lum, 6.0)
    sgx, sgy = _sobel(struct)
    sgrad = np.hypot(sgx, sgy)
    flat = sgrad <= np.percentile(sgrad, 40)

    ex, ey = _sobel(lum)
    egrad = np.hypot(ex, ey) / 4.0
    blur = _gauss2d(lum, 2.0)
    bx, by = _sobel(blur)
    bgrad = np.hypot(bx, by) / 4.0
    strong = egrad >= np.percentile(egrad, 98)
    raw_hard = float(egrad[strong].mean() / max(float(bgrad[strong].mean()), 1e-6)) if strong.any() else 0.0

    hx, hy = _sobel(hp)
    jxx = _gauss2d(hx * hx, 4.0)
    jyy = _gauss2d(hy * hy, 4.0)
    jxy = _gauss2d(hx * hy, 4.0)
    disc = np.sqrt(((jxx - jyy) / 2.0) ** 2 + jxy ** 2)
    tr = (jxx + jyy) / 2.0
    coh = 2.0 * disc / np.maximum(tr * 2.0, 1e-6)

    win, rad_hi = _fft_window_and_mask(lum.shape)
    spec = np.fft.fftshift(np.abs(np.fft.fft2((lum - float(lum.mean())) * win)) ** 2)
    tot = max(float(spec.sum()), 1e-9)

    hf_ratio = min(1.0, float(hp.std()) / max(lum_std, 1e-6))
    flat_hf = min(1.0, float(hp[flat].std()) / 32.0) if flat.any() else 0.0
    edge_dens = float((egrad > 12.0).mean())
    edge_hard = float(np.tanh(raw_hard / 3.0))
    flat_coh = float(coh[flat].mean()) if flat.any() else 0.0
    band_hi = float(spec[rad_hi].sum() / tot)
    return [hf_ratio, flat_hf, edge_dens, edge_hard, flat_coh, band_hi]


def _palette(im) -> list:
    """Colour, tone, and surface-texture statistics (30 bounded numbers in [0, 1]), a channel that sees the look more
    than the subject: a 12-bin hue histogram weighted by saturation, an 8-bin value histogram, the mean and spread of
    saturation and value, and 6 native-resolution surface/brushwork/FFT metrics (ported from measure_image.py).
    General image-text embedders rank mostly by subject (CSD, Somepalli et al. 2024; MegaStyle, Gao et al. 2026),
    so the desk keeps this beside them until a style descriptor is measured on our art."""
    hsv = np.asarray(im.convert("RGB").resize((64, 64)).convert("HSV"), dtype=np.float32) / 255.0
    h, sat, val = hsv[..., 0].ravel(), hsv[..., 1].ravel(), hsv[..., 2].ravel()
    hue = np.histogram(h, bins=12, range=(0, 1), weights=sat)[0]
    hue = hue / max(float(hue.sum()), 1e-6)
    tone = np.histogram(val, bins=8, range=(0, 1))[0] / val.size
    tex = _texture_stats(im)
    vec = np.concatenate([hue, tone, [sat.mean(), sat.std(), val.mean(), val.std()], tex])
    return [round(float(x), 5) for x in vec]


def image_stats(path: str) -> tuple[str, list, dict]:
    from PIL import Image

    with Image.open(path) as im:
        png_meta = _png_prompt_meta(im)
        return _dhash(im), _palette(im), png_meta


def _scan_image_stats(path: str) -> tuple[str, str, list, dict]:
    from PIL import Image

    with Image.open(path) as im:
        png_meta = _png_prompt_meta(im)
        return _dhash(im), _dhash_flip(im), _palette(im), png_meta


def _init_scan_worker() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"


def _scan_worker_one(full_path: str) -> tuple[tuple[str, str, list, dict] | None, str | None, float]:
    t0 = time.perf_counter()
    try:
        return _scan_image_stats(full_path), None, time.perf_counter() - t0
    except Exception as e:  # noqa: BLE001
        return None, str(e), time.perf_counter() - t0


def hamming(a: str, b: str) -> int:
    return (int(a, 16) ^ int(b, 16)).bit_count()


def flip_hamming(a: Item, b: Item) -> int:
    """min(hamming(a.dhash, b.dhash), hamming(a.dhash, b.dhash_flip)), falling back to the plain hash when
    dhash_flip is empty on in-memory test items."""
    d0 = hamming(a.dhash, b.dhash)
    if b.dhash_flip:
        return min(d0, hamming(a.dhash, b.dhash_flip))
    if a.dhash_flip:
        return min(d0, hamming(a.dhash_flip, b.dhash))
    return d0


# ---- many-image paths: vectorised and memory-bounded, with the same results as the per-pair functions above ----

BLOCK_BYTES = 1 << 26   # about 64 MiB: the most any one block of a pairwise computation holds at once
_POP8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
_HAS_BITWISE_COUNT = hasattr(np, "bitwise_count")  # NumPy 2.0+; older NumPy uses the byte table


def _block_rows(n_cols: int, bytes_per_cell: int) -> int:
    """Rows per block so a (rows, n_cols) block of bytes_per_cell-byte cells stays under BLOCK_BYTES."""
    return max(1, BLOCK_BYTES // max(1, n_cols * bytes_per_cell))


def _hash_words(hexes: list[str]) -> np.ndarray:
    """(n, 4) uint64 from 256-bit hex hashes. An empty hash gives a zero row; callers mask it out."""
    out = np.zeros((len(hexes), 4), dtype=np.uint64)
    for i, h in enumerate(hexes):
        if h:
            out[i] = np.frombuffer(int(h, 16).to_bytes(32, "big"), dtype=">u8")
    return out


def _hamming_block(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(len(a), len(b)) Hamming distances between rows of two _hash_words arrays."""
    x = np.bitwise_xor(a[:, None, :], b[None, :, :])
    if _HAS_BITWISE_COUNT:
        return np.bitwise_count(x).sum(axis=2, dtype=np.int32)
    return _POP8[x.view(np.uint8)].sum(axis=2, dtype=np.int32)


def near_pairs_within(items: list[Item], near: int):
    """Yield (a, b, flip_hamming) for a < b with both hashes present and flip_hamming <= near, in (a, b) order:
    the same pairs and order as a loop over flip_hamming, block by block so it scales to many images."""
    n = len(items)
    has = np.array([bool(it.dhash) for it in items])
    has_flip = np.array([bool(it.dhash_flip) for it in items])
    H = _hash_words([it.dhash for it in items])
    F = _hash_words([it.dhash_flip for it in items])
    any_flip = bool(has_flip.any())
    need_row_flip = any_flip and not bool(has_flip.all())
    rows = _block_rows(n, 4 * 8 * 3)
    for i in range(0, n, rows):
        j = min(n, i + rows)
        cols = slice(i, n)  # a < b, so a block of rows only meets columns from its own first row on
        d = _hamming_block(H[i:j], H[cols])
        if any_flip:
            d_bf = _hamming_block(H[i:j], F[cols])
            bf = has_flip[cols][None, :]
            if need_row_flip:
                d_af = _hamming_block(F[i:j], H[cols])
                af = has_flip[i:j][:, None]
                d = np.where(bf, np.minimum(d, d_bf), np.where(af, np.minimum(d, d_af), d))
            else:
                d = np.where(bf, np.minimum(d, d_bf), d)
        r = np.arange(i, j)[:, None]
        c = np.arange(i, n)[None, :]
        ok = (c > r) & has[i:j][:, None] & has[cols][None, :] & (d <= near)
        for ra, cb in zip(*np.nonzero(ok), strict=True):
            yield int(i + ra), int(i + cb), int(d[ra, cb])


_STEM_ASSET_VIEW_RE = re.compile(r"^(.+)__(y-?\d+_e-?\d+(?:_.*)?)$")


def _asset_view(item: Item) -> tuple[str | None, str | None]:
    """Return (asset, view) per field: from the record when present, else parsed from paths[0]'s file stem."""
    rec = item.record or {}
    rec_asset = rec.get("asset_id") or None
    rec_view = rec.get("render_id") or None
    stem_asset, stem_view = None, None
    if item.paths:
        stem = os.path.splitext(os.path.basename(item.paths[0]))[0]
        m = _STEM_ASSET_VIEW_RE.match(stem)
        if m:
            stem_asset, stem_view = m.group(1), m.group(2)
    return (rec_asset or stem_asset, rec_view or stem_view)


def _load_scan_cache(out: str | None) -> dict[str, dict]:
    if not out:
        return {}
    path = os.path.join(out, "scan.jsonl")
    if not os.path.isfile(path):
        return {}
    cache: dict[str, dict] = {}
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    if (
                        isinstance(row, dict)
                        and row.get("scan_v") == SCAN_V
                        and isinstance(row.get("sha256"), str)
                        and row["sha256"]
                        and isinstance(row.get("dhash"), str)
                        and row["dhash"]
                        and isinstance(row.get("dhash_flip"), str)
                        and row["dhash_flip"]
                        and isinstance(row.get("palette"), list)
                        and len(row["palette"]) == 30
                    ):
                        cache[row["sha256"]] = row
    except (OSError, json.JSONDecodeError, UnicodeDecodeError, RecursionError):
        return {}
    return cache


def _save_scan_cache(out: str | None, rows: list[dict]) -> None:
    if not out:
        return
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "scan.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _fill_sidecar_prompts(sidecars: dict, paths: list[str], metadata: dict) -> None:
    for path in paths:
        if path in sidecars and path.lower().endswith(".png"):
            source = sidecars[path]["provenance"]
            source["prompt"] = source.get("prompt") or metadata.get("prompt", "")


def _sidecar_to_record_candidate(sc: dict) -> dict:
    sc_exp = (sc["judgment"].get("explanation") or "").strip() or None
    return {
        "id": sc["id"],
        "status": "approved",
        "explanation": sc_exp,
        "judgment_note": sc_exp,
        "canon_subject": None,
        "source": f"sidecar:{sc['_sidecar_file']}",
        "sidecar_file": sc["_sidecar_file"],
        "author_kind": "sidecar",
        "prompt": sc["provenance"].get("prompt") or None,
        "asset_id": None,
        "render_id": None,
        "recorded": True,
    }


def _merge_scan_record_candidate(it: Item, rel: str, cand: dict, problems: list[str]) -> None:
    if it.record is None or not it.record.get("recorded"):
        merged = dict(it.record or {})
        merged.update({
            k: v for k, v in cand.items()
            if v is not None or k in ("explanation", "asset_id", "render_id")
        })
        it.record = merged
        return
    if it.record.get("id") == cand.get("id"):
        return
    problems.append(f"{rel}: record collision on byte-identical file with record {it.record.get('id')}")
    if _record_priority(cand) >= _record_priority(it.record):
        return
    merged = dict(it.record)
    for k in (
        "id", "status", "explanation", "judgment_note", "canon_subject", "source",
        "sidecar_file", "author_kind", "prompt", "asset_id", "render_id",
        "failure_modes", "recorded",
    ):
        if k in cand:
            merged[k] = cand[k]
        else:
            merged.pop(k, None)
    it.record = merged


def _attach_scan_record_and_wave(
    it: Item,
    rel: str,
    *,
    recs: dict[str, dict],
    sidecar_by_asset: dict[str, dict],
    wave_meta: dict[str, dict],
    problems: list[str],
) -> None:
    cand = recs.get(rel)
    if cand is None and rel in sidecar_by_asset:
        cand = _sidecar_to_record_candidate(sidecar_by_asset[rel])
    if cand is not None:
        _merge_scan_record_candidate(it, rel, cand, problems)
    if rel not in wave_meta:
        return
    w = wave_meta[rel]
    if it.record is None:
        it.record = {"id": w.get("subject_id"), "status": None, "explanation": None,
                     "prompt": w.get("prompt"), "recorded": False}
    for k in ("wave", "base", "unet", "style_prefix", "loras", "seed", "curation_status", "curation_issues"):
        if w.get(k) is not None and not it.record.get(k):
            it.record[k] = w[k]
    if w.get("prompt") and not it.record.get("prompt"):
        it.record["prompt"] = w["prompt"]


def _run_parallel_scan_workers(
    project: str,
    uncached: list[Item],
    threads: int,
) -> dict[str, tuple[tuple[str, str, list, dict] | None, str | None, float]]:
    computed_by_sha: dict[str, tuple[tuple[str, str, list, dict] | None, str | None, float]] = {}
    if threads <= 1 or len(uncached) < 8:
        return computed_by_sha
    paths_to_scan = [project_asset(project, it.paths[0]) for it in uncached]
    main_mod = sys.modules.get("__main__")
    main_file = getattr(main_mod, "__file__", None) if main_mod is not None else None
    strip_main_file = isinstance(main_file, str) and not os.path.isfile(main_file)
    if strip_main_file:
        delattr(main_mod, "__file__")
    try:
        with concurrent.futures.ProcessPoolExecutor(max_workers=threads, initializer=_init_scan_worker) as pool:
            for it, res in zip(uncached, pool.map(_scan_worker_one, paths_to_scan), strict=True):
                computed_by_sha[it.sha256] = res
    finally:
        if strip_main_file and main_mod is not None and main_file is not None:
            main_mod.__file__ = main_file
    return computed_by_sha


def _resolve_scanned_item_stats(
    project: str,
    it: Item,
    *,
    scan_cache: dict[str, dict],
    computed_by_sha: dict[str, tuple[tuple[str, str, list, dict] | None, str | None, float]],
    strict: bool,
    problems: list[str],
) -> tuple[str, str, list, dict, float, bool] | None:
    cached = scan_cache.get(it.sha256)
    if cached is not None:
        return (
            cached["dhash"],
            cached["dhash_flip"],
            cached["palette"],
            cached.get("png_meta") or {},
            float(cached.get("look_seconds") or 0.0),
            False,
        )
    if it.sha256 in computed_by_sha:
        stats_res, err_text, dt = computed_by_sha[it.sha256]
        if err_text is not None:
            if strict:
                _scan_image_stats(project_asset(project, it.paths[0]))
                raise OSError(err_text)
            problems.append(f"{it.paths[0]}: unreadable image ({err_text})")
            return None
        assert stats_res is not None
        dh, dh_flip, pal, png_meta = stats_res
        return dh, dh_flip, pal, png_meta, dt, True

    t0 = time.perf_counter()
    try:
        dh, dh_flip, pal, png_meta = _scan_image_stats(project_asset(project, it.paths[0]))
    except Exception as e:
        if strict:
            raise
        problems.append(f"{it.paths[0]}: unreadable image ({e})")
        return None
    return dh, dh_flip, pal, png_meta, time.perf_counter() - t0, True


def _apply_png_meta_to_item(it: Item, png_meta: dict, sidecar_by_asset: dict[str, dict]) -> None:
    if not png_meta:
        return
    _fill_sidecar_prompts(sidecar_by_asset, it.paths, png_meta)
    if it.record is None:
        it.record = {"id": None, "status": None, "explanation": None,
                     "prompt": png_meta.get("prompt"), "recorded": False}
    for k, v in png_meta.items():
        if v is not None and not it.record.get(k):
            it.record[k] = v


def scan(
    project: str,
    strict: bool = False,
    out: str | None = None,
    threads: int = 1,
    *,
    sidecars: bool = False,
    allow_multimodal_pool: bool = False,
    caption_config: str | None = None,
    pool_manifest: str | None = None,
    locked_pool_dirs: str | list[str] | tuple[str, ...] | dict[str, str] | None = None,
    _pool_state: _PoolCheckState | None = None,
) -> tuple[list[Item], dict]:
    """Every image under outputs/<folder>/ (or across `project` with same-stem `.txt` sidecars when `sidecars=True`),
    merged by content. Files at the top of outputs/ (contact sheets and composites) are left out, as in the multimodal
    design. Joins records/*.json, outputs/<wave>/generation.json, outputs/<wave>/_curation.json, and embedded ComfyUI
    PNG tEXt prompt metadata. Reuses <out>/scan.jsonl across backends and runs so dHash, dhash_flip and the 30d
    native-resolution look channel are computed once per unique sha256."""
    pool_state = _check_multimodal_pool_state(
        project,
        "none",
        images_only=True,
        allow_multimodal_pool=allow_multimodal_pool,
        caption_config=caption_config,
        pool_manifest=pool_manifest,
        locked_pool_dirs=locked_pool_dirs,
        _pool_state=_pool_state,
    )
    recs, problems = load_records(project)
    wave_meta = load_wave_metadata(project)
    scan_cache = _load_scan_cache(out)
    by_sha: dict[str, Item] = {}
    seen: set[str] = set()
    sidecar_scan = description_gate.scan_sidecar_project(project, defer_png=True) if sidecars else None
    sidecar_by_asset = {r["asset_path"]: r for r in sidecar_scan["records"]} if sidecar_scan is not None else {}

    for rel, _full, folder_lbl in enumerate_project_images(project, sidecars=sidecars):
        seen.add(rel)
        sha = sha256_file(project_asset(project, rel))
        it = by_sha.setdefault(sha, Item(sha, [], []))
        it.paths.append(rel)
        it.folders.append(folder_lbl)
        _attach_scan_record_and_wave(
            it, rel, recs=recs, sidecar_by_asset=sidecar_by_asset, wave_meta=wave_meta, problems=problems
        )

    uncached = [it for it in by_sha.values() if it.sha256 not in scan_cache]
    computed_by_sha = _run_parallel_scan_workers(project, uncached, threads)

    valid_items: list[Item] = []
    cache_rows: list[dict] = []
    look_seconds = 0.0
    look_computed_now = 0
    for it in by_sha.values():
        resolved = _resolve_scanned_item_stats(
            project, it, scan_cache=scan_cache, computed_by_sha=computed_by_sha, strict=strict, problems=problems
        )
        if resolved is None:
            continue
        dh, dh_flip, pal, png_meta, dt, computed_now = resolved
        if computed_now:
            look_seconds += dt
            look_computed_now += 1
        it.dhash, it.dhash_flip, it.palette = dh, dh_flip, pal
        _apply_png_meta_to_item(it, png_meta, sidecar_by_asset)
        valid_items.append(it)
        cache_rows.append({
            "scan_v": SCAN_V,
            "sha256": it.sha256,
            "dhash": dh,
            "dhash_flip": dh_flip,
            "palette": pal,
            "png_meta": png_meta,
            "look_seconds": round(dt, 6),
        })

    _save_scan_cache(out, cache_rows)
    if sidecar_scan is not None and out:
        description_gate.save_sidecar_import(out, sidecar_scan, pool_detection=pool_state.pool_detection)
    total_cached_look = sum(r["look_seconds"] for r in cache_rows)
    sec_per_img = (
        look_seconds / look_computed_now
        if look_computed_now
        else (total_cached_look / len(valid_items) if valid_items else 0.0)
    )
    out_stats: dict = {
        "files": len(seen),
        "unique": len(valid_items),
        "records": len(recs) + (len(sidecar_scan["records"]) if sidecar_scan is not None else 0),
        "records_without_image": sorted(set(recs) - seen),
        "look_computed_now": look_computed_now,
        "look_seconds": round(look_seconds, 4),
        "look_seconds_per_image": round(sec_per_img, 6),
        "problems": problems,
        "pool_detection": pool_state.pool_detection,
    }
    if sidecar_scan is not None:
        out_stats["sidecars"] = True
        out_stats["sidecar_pairs"] = len(sidecar_scan["records"])
        out_stats["images_without_sidecar"] = list(sidecar_scan["images_without_sidecar"])
    if out:
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, SCAN_REPORT_FILENAME), "w", encoding="utf-8", newline="\n") as f:
            json.dump(out_stats, f, indent=2, ensure_ascii=False)
            f.write("\n")
        write_pool_detection_status(out, pool_state.pool_detection, command="scan")
    return valid_items, out_stats


# ---- the cache: one folder per backend under --out ------------------------------------------------------------

def _default_dim_for_backend(backend: str) -> int:
    if backend in registry.REGISTRY:
        return registry.REGISTRY[backend].dim
    if backend == "fake":
        return 4
    return 0


def _default_vision_tokens_for_backend(backend: str) -> int:
    if backend == "siglip2":
        return 729
    if backend == "dinov2":
        return 256
    if backend in ("eg2", "fake"):
        return 280
    return 0


def cache_dir(
    out: str,
    backend: str,
    dim: int | None = None,
    vision_tokens: int | None = None,
) -> str:
    parts = [backend]
    def_dim = _default_dim_for_backend(backend)
    if dim is not None and dim > 0 and dim != def_dim:
        parts.append(f"d{dim}")
    def_vt = _default_vision_tokens_for_backend(backend)
    if vision_tokens is not None and vision_tokens > 0 and vision_tokens != def_vt:
        parts.append(f"vt{vision_tokens}")
    return os.path.join(out, "-".join(parts))


def save_cache(
    out: str,
    backend: str,
    items: list[Item],
    img: np.ndarray,
    txt: dict,
    meta: dict,
    cluster_txt: dict | None = None,
    *,
    dim: int | None = None,
    vision_tokens: int | None = None,
) -> None:
    d = cache_dir(out, backend, dim=dim, vision_tokens=vision_tokens)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "items.jsonl"), "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(asdict(it), ensure_ascii=False) + "\n")
    np.save(os.path.join(d, "images.npy"), img)
    vec_dim = int(img.shape[1]) if img.ndim == 2 else 0
    shas = sorted(txt)
    np.save(os.path.join(d, "texts.npy"),
            np.vstack([txt[s] for s in shas]) if shas else np.zeros((0, vec_dim), np.float32))
    cshas = sorted(cluster_txt or {})
    np.save(os.path.join(d, "cluster_texts.npy"),
            np.vstack([cluster_txt[s] for s in cshas]) if cshas else np.zeros((0, vec_dim), np.float32))
    with open(os.path.join(d, "meta.json"), "w", encoding="utf-8") as f:
        json.dump({**meta, "text_shas": shas, "cluster_text_shas": cshas}, f, indent=1)


def load_cache(
    out: str,
    backend: str,
    *,
    dim: int | None = None,
    vision_tokens: int | None = None,
    project: str | None = None,
) -> tuple[list[Item], np.ndarray, dict, dict]:
    d = cache_dir(out, backend, dim=dim, vision_tokens=vision_tokens)
    try:
        with open(os.path.join(d, "meta.json"), encoding="utf-8") as f:
            meta = json.load(f)
        with open(os.path.join(d, "items.jsonl"), encoding="utf-8") as f:
            items = [Item(**json.loads(line)) for line in f]
        img = np.load(os.path.join(d, "images.npy"))
        tv = np.load(os.path.join(d, "texts.npy"))
    except OSError as err:
        proj_arg = f"--project {project} " if project else ""
        raise DeskError(
            "STATE_NO_INDEX",
            f"no {backend} index under {d}; run: dataset-desk index {proj_arg}--backend {backend}",
            cause=err,
        ) from err
    t_shas = meta.pop("text_shas", [])
    c_shas = meta.pop("cluster_text_shas", [])
    c_path = os.path.join(d, "cluster_texts.npy")
    if c_shas and os.path.isfile(c_path):
        ctv = np.load(c_path)
        meta["cluster_txt"] = dict(zip(c_shas, ctv, strict=True))
    return items, img, dict(zip(t_shas, tv, strict=True)), meta


def index(
    project: str,
    out: str,
    emb,
    limit: int | None = None,
    grant: str | None = None,
    strict: bool = False,
    images_only: bool = False,
    allow_multimodal_pool: bool = False,
    log=print,
    threads: int = 1,
    *,
    sidecars: bool = False,
    caption_config: str | None = None,
    pool_manifest: str | None = None,
    locked_pool_dirs: str | list[str] | tuple[str, ...] | dict[str, str] | None = None,
    _pool_state: _PoolCheckState | None = None,
) -> dict:
    """Embed every unique image, and every approved record's description as a search query. Reuses vectors already
    cached for the same backend, revision and settings, and shares scan.jsonl across backends."""
    can_text = "text" in getattr(emb, "modalities", ("text", "image"))
    eff_images_only = bool(images_only or emb.name == "none" or not can_text)
    pool_state = _check_multimodal_pool_state(
        project,
        emb.name,
        images_only=eff_images_only,
        allow_multimodal_pool=allow_multimodal_pool,
        caption_config=caption_config,
        pool_manifest=pool_manifest,
        locked_pool_dirs=locked_pool_dirs,
        _pool_state=_pool_state,
    )
    items, stats = scan(
        project,
        strict=strict,
        out=out,
        threads=threads,
        sidecars=sidecars,
        allow_multimodal_pool=allow_multimodal_pool,
        caption_config=caption_config,
        pool_manifest=pool_manifest,
        locked_pool_dirs=locked_pool_dirs,
        _pool_state=pool_state,
    )
    if limit:
        items = items[:limit]
    old_img, old_txt, old_ctxt = {}, {}, {}
    vtokens = int(getattr(emb, "vision_tokens", 280))
    emb_dim = int(getattr(emb, "dim", 0))
    max_tokens = int(getattr(emb, "max_tokens", 0))
    dtype_name = getattr(emb, "dtype_name", "float32")
    index_role = "query"
    expected_meta = {
        "revision": emb.revision,
        "dim": emb_dim,
        "vision_tokens": vtokens,
        "max_tokens": max_tokens,
        "max_chunks": TEXT_MAX_CHUNKS,
        "role": index_role,
        "dtype": dtype_name,
    }
    try:
        o_items, o_img, o_txt, o_meta = load_cache(out, emb.name, dim=emb_dim, vision_tokens=vtokens)
        if all(o_meta.get(k) == v for k, v in expected_meta.items()):
            old_img = dict(zip((it.sha256 for it in o_items), o_img, strict=True))
            cur_exp = {x.sha256: (x.record or {}).get("explanation") for x in items}
            old_txt = {
                it.sha256: o_txt[it.sha256]
                for it in o_items
                if it.sha256 in o_txt and (it.record or {}).get("explanation") == cur_exp.get(it.sha256)
            }
            o_ctxt = o_meta.get("cluster_txt") or {}
            old_ctxt = {
                it.sha256: o_ctxt[it.sha256]
                for it in o_items
                if it.sha256 in o_ctxt and (it.record or {}).get("explanation") == cur_exp.get(it.sha256)
            }
    except SystemExit:
        pass
    t0 = time.time()
    todo = [it for it in items if it.sha256 not in old_img]
    new = emb.images([project_asset(project, it.paths[0]) for it in todo]) if todo else None
    if new is not None:
        for it, v in zip(todo, new, strict=True):
            old_img[it.sha256] = v
    t_img = time.time() - t0

    described = []
    if not eff_images_only:
        described = [
            it for it in items
            if it.status == "approved" and (it.record or {}).get("explanation") and it.sha256 not in old_txt
        ]
        if described:
            texts_list = [it.record["explanation"] for it in described]
            for it, v in zip(described, emb.texts(texts_list, "query"), strict=True):
                old_txt[it.sha256] = v
            for it, cv in zip(described, emb.texts(texts_list, "clustering"), strict=True):
                old_ctxt[it.sha256] = cv

    dim = int(getattr(emb, "dim", 0))
    img = np.vstack([old_img[it.sha256] for it in items]) if (items and dim > 0) else np.zeros((len(items), dim), np.float32)
    keep = (
        {it.sha256 for it in items if it.status == "approved" and (it.record or {}).get("explanation")}
        if not eff_images_only
        else set()
    )
    txt = {s: v for s, v in old_txt.items() if s in keep}
    cluster_txt = {s: v for s, v in old_ctxt.items() if s in keep}
    final_dim = int(img.shape[1]) if items else dim
    meta = {
        "backend": emb.name,
        "revision": emb.revision,
        "dim": final_dim,
        "vision_tokens": vtokens,
        "max_tokens": max_tokens,
        "max_chunks": TEXT_MAX_CHUNKS,
        "role": index_role,
        "dtype": getattr(emb, "dtype_name", dtype_name),
        "images_only": eff_images_only,
        "project": os.path.abspath(project),
        "grant": grant,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "embedded_now": len(todo),
        "texts_now": len(described),
        "image_seconds": round(t_img, 1),
        "params": getattr(emb, "params", None),
        **{k: v for k, v in stats.items() if k != "problems"},
        "problems": stats["problems"],
        "pool_detection": pool_state.pool_detection,
    }
    save_cache(out, emb.name, items, img, txt, meta, cluster_txt=cluster_txt, dim=final_dim, vision_tokens=vtokens)
    write_pool_detection_status(out, pool_state.pool_detection, command="index")
    log(f"indexed {len(items)} unique images ({len(todo)} new, {t_img:.1f} s) and {len(txt)} descriptions "
        f"with {emb.name}; cache: {cache_dir(out, emb.name, dim=final_dim, vision_tokens=vtokens)}")
    return meta


# ---- the analyses: cache only, except where a query has to be embedded --------------------------------------------

def pairs_at_least(vecs: np.ndarray, thr: float, chunk: int | None = None):
    if vecs.ndim != 2 or vecs.shape[1] == 0:
        return
    rows = _block_rows(len(vecs), vecs.itemsize) if chunk is None else chunk
    for i in range(0, len(vecs), rows):
        sims = vecs[i:i + rows] @ vecs.T
        nz_a, nz_b = np.nonzero(sims >= thr)
        for a, b in zip(nz_a, nz_b, strict=True):
            if i + a < b:
                yield int(i + a), int(b), float(sims[a, b])


def clusters(n: int, pairs) -> list[list[int]]:
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in pairs:
        parent[find(a)] = find(b)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return [g for g in groups.values() if len(g) > 1]


def dupes(
    items: list[Item],
    img: np.ndarray,
    near: int = NEAR_BITS,
    semantic: float | None = None,
    backend: str | None = None,
) -> dict:
    exact = [it for it in items if len(it.paths) > 1]
    has_vecs = img.ndim == 2 and img.shape[1] > 0
    views = [_asset_view(it) for it in items]
    skipped_view_pairs: set[tuple[int, int]] = set()

    def _same_asset_diff_view(a: int, b: int) -> bool:
        aa, va = views[a]
        ab, vb = views[b]
        if aa and ab and aa == ab and va and vb and va != vb:
            skipped_view_pairs.add((min(a, b), max(a, b)))
            return True
        return False

    if backend == "dinov2" and semantic is None:
        rule = "dinov2-two-signal"
        near_pairs: list[tuple[int, int, int]] = []
        sem_pairs: list[tuple[int, int, float]] = []
        if has_vecs:
            for a, b, s in pairs_at_least(img, DINOV2_COS_LOW):
                fh = flip_hamming(items[a], items[b]) if (items[a].dhash and items[b].dhash) else 256
                if (s >= DINOV2_COS_LOW and fh <= TWO_SIGNAL_BITS) or s >= DINOV2_COS_HIGH:
                    if not _same_asset_diff_view(a, b):
                        sem_pairs.append((a, b, s))
        thresholds = {
            "near_bits": TWO_SIGNAL_BITS,
            "semantic_cosine": DINOV2_COS_LOW,
            "dinov2_cos_low": DINOV2_COS_LOW,
            "dinov2_cos_high": DINOV2_COS_HIGH,
            "two_signal_bits": TWO_SIGNAL_BITS,
        }
    else:
        rule = "near+cosine"
        eff_semantic = SEMANTIC if semantic is None else float(semantic)
        near_pairs = [(a, b, h) for a, b, h in near_pairs_within(items, near) if not _same_asset_diff_view(a, b)]
        near_set = {(a, b) for a, b, _ in near_pairs}
        sem_pairs = []
        if has_vecs:
            for a, b, s in pairs_at_least(img, eff_semantic):
                if (a, b) in near_set:
                    continue
                if not _same_asset_diff_view(a, b):
                    sem_pairs.append((a, b, s))
        thresholds = {"near_bits": near, "semantic_cosine": eff_semantic}

    return {
        "exact": exact,
        "near": near_pairs,
        "semantic": sem_pairs,
        "semantic_groups": clusters(len(items), [(a, b) for a, b, _ in sem_pairs]),
        "rule": rule,
        "view_pairs_skipped": len(skipped_view_pairs),
        "thresholds": thresholds,
        "top1_percentiles": top1_percentiles(img) if has_vecs else {},
    }


def top1_percentiles(img: np.ndarray, chunk: int | None = None) -> dict:
    """Each image's cosine to its nearest other image, as percentiles: the scale to set the semantic cut on."""
    if len(img) < 2 or img.ndim != 2 or img.shape[1] == 0:
        return {}
    rows = _block_rows(len(img), img.itemsize) if chunk is None else chunk
    best = []
    for i in range(0, len(img), rows):
        sims = img[i:i + rows] @ img.T
        for r in range(sims.shape[0]):
            sims[r, i + r] = -np.inf
        best.append(sims.max(axis=1))
    b = np.concatenate(best)
    return {f"p{q}": round(float(np.percentile(b, q)), 4) for q in (50, 90, 95, 99)} | {"max": round(float(b.max()), 4)}


def vendi(vecs: np.ndarray) -> float:
    """The Vendi score (Friedman and Dieng 2022): exp of the entropy of the eigenvalues of the cosine-similarity
    matrix over n. It reads as an effective number of distinct images: n for unrelated ones, 1 for copies.
    Uses the dual covariance matrix (d x d) when n > d, avoiding O(n^3) eigendecomposition at 1,000+ images."""
    if len(vecs) == 0 or vecs.ndim != 2 or vecs.shape[1] == 0:
        return 0.0
    n, d = vecs.shape
    gram = (vecs @ vecs.T) / n if n <= d else (vecs.T @ vecs) / n
    lam = np.linalg.eigvalsh(gram)
    lam = lam[lam > 1e-12]
    return float(np.exp(-(lam * np.log(lam)).sum()))


def diversity(items: list[Item], img: np.ndarray) -> list[tuple[str, int, float]]:
    """Vendi for the approved set, and for each folder's images (a folder is usually a wave), by size."""
    if img.ndim != 2 or img.shape[1] == 0:
        return []
    rows = []
    A = approved_idx(items)
    if A:
        rows.append(("approved", len(A), vendi(img[A])))
    folders = {}
    for i, it in enumerate(items):
        folders.setdefault(it.folders[0], []).append(i)
    for f, idx in sorted(folders.items(), key=lambda kv: -len(kv[1])):
        rows.append((f"outputs/{f}", len(idx), vendi(img[idx])))
    return rows


def approved_idx(items: list[Item]) -> list[int]:
    return [i for i, it in enumerate(items) if it.status == "approved"]


def outliers(items: list[Item], img: np.ndarray, k: int = 5, n: int = 15) -> dict:
    """The approved images least like the rest of the approved set (mean cosine to their k nearest), and the
    unapproved images nearest to and furthest from it. A general embedder mostly measures content, so read 'far'
    as an unusual subject or an unusual look, and check by eye."""
    A = approved_idx(items)
    if len(A) < 2 or img.ndim != 2 or img.shape[1] == 0:
        return {"approved": len(A), "least_typical": [], "nearest_canon": [], "furthest_from_canon": []}
    XA = img[A]
    kk = min(k, len(A) - 1)
    rows = _block_rows(len(A), XA.itemsize)
    fit = np.empty(len(A), dtype=XA.dtype)
    for i in range(0, len(A), rows):
        S = XA[i:i + rows] @ XA.T
        r = np.arange(S.shape[0])
        S[r, i + r] = -np.inf
        top = np.sort(np.partition(S, S.shape[1] - kk, axis=1)[:, -kk:], axis=1)
        fit[i:i + S.shape[0]] = top.mean(axis=1)
    least = [(A[i], float(fit[i])) for i in np.argsort(fit)[:n]]
    others = [i for i in range(len(items)) if items[i].status != "approved"]
    best = np.zeros(len(others), dtype=XA.dtype)
    for i in range(0, len(others), rows):
        best[i:i + rows] = (img[others[i:i + rows]] @ XA.T).max(axis=1)
    order = np.argsort(best)
    return {"approved": len(A), "k": kk, "least_typical": least,
            "nearest_canon": [(others[i], float(best[i])) for i in order[::-1][:n]],
            "furthest_from_canon": [(others[i], float(best[i])) for i in order[:n]]}


def look_fit(items: list[Item], k: int = 5) -> dict[int, float]:
    """For each approved image: the mean distance of its look vector (palette + native texture) to its k nearest
    approved neighbours, after standardizing each bounded [0, 1] statistic with a 0.02 spread floor so dead hue bins
    in monochrome/limited-palette projects do not explode. Larger means a less typical look."""
    A = [i for i in approved_idx(items) if items[i].palette]
    if len(A) < 2:
        return {}
    X = np.array([items[i].palette for i in A], dtype=np.float32)
    X = (X - X.mean(axis=0)) / np.maximum(X.std(axis=0), 0.02)
    kk = min(k, len(A) - 1)
    # Euclidean distance as |x|^2 + |y|^2 - 2 x.y, in float64 and block by block: a matrix product instead of an
    # n x n x 30 difference array, so memory stays bounded and many images take seconds, not minutes.
    X64 = X.astype(np.float64)
    sq = (X64 * X64).sum(axis=1)
    rows = _block_rows(len(A), 8)
    fit = np.empty(len(A), dtype=np.float64)
    for i in range(0, len(A), rows):
        D2 = sq[i:i + rows, None] + sq[None, :] - 2.0 * (X64[i:i + rows] @ X64.T)
        D = np.sqrt(np.maximum(D2, 0.0))
        r = np.arange(D.shape[0])
        D[r, i + r] = np.inf
        fit[i:i + D.shape[0]] = np.sort(np.partition(D, kk - 1, axis=1)[:, :kk], axis=1).mean(axis=1)
    return {A[i]: float(v) for i, v in enumerate(fit)}


def reading(items: list[Item], img: np.ndarray, k: int = 5) -> list[dict]:
    """Both channels for each approved image, as ranks within the approved set (1 = least typical). In lite mode
    (--backend none), content_rank is None and look_rank orders the approved set by the 30d look channel."""
    look = look_fit(items, k)
    look_rank = {i: r for r, (i, _) in enumerate(sorted(look.items(), key=lambda kv: -kv[1]), start=1)}
    if img.ndim != 2 or img.shape[1] == 0:
        return [{"item": i, "content_rank": None, "look_rank": r} for i, r in sorted(look_rank.items(), key=lambda kv: kv[1])]
    o = outliers(items, img, k=k, n=len(items))
    content = {i: r for r, (i, _) in enumerate(o["least_typical"], start=1)}
    rows = []
    for i in content:
        rows.append({"item": i, "content_rank": content[i], "look_rank": look_rank.get(i)})
    return rows


_RANK_TIE_EPS = 1e-6


def mid_rank(sims: np.ndarray, own: int) -> float:
    """1 + the images scored above the own image + half the ties, so a tie never follows file order."""
    s = float(sims[own])
    above = int((sims > s + _RANK_TIE_EPS).sum())
    equal = max(0, int((np.abs(sims - s) <= _RANK_TIE_EPS).sum()) - 1)
    return 1.0 + float(above) + 0.5 * float(equal)


def _rank_descriptions(
    img: np.ndarray,
    T: np.ndarray,
    own_idx: list[int] | np.ndarray,
    *,
    second_idx: list[int] | np.ndarray | None = None,
    sibling_groups: list[list[int]] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Rank stacked description vectors T against img in _block_rows blocks.
    Returns (own_ranks, own_cosines, second_ranks, group_ranks)."""
    m = len(T)
    own_ranks = np.empty(m, dtype=np.float64)
    own_cosines = np.empty(m, dtype=np.float64)
    second_ranks = np.empty(m, dtype=np.float64) if second_idx is not None else None
    group_ranks = np.empty(m, dtype=np.float64) if sibling_groups is not None else None
    if m == 0:
        return own_ranks, own_cosines, second_ranks, group_ranks

    rows = _block_rows(len(img), img.itemsize)
    for i in range(0, m, rows):
        S = T[i:i + rows] @ img.T
        for r in range(S.shape[0]):
            k = i + r
            sims = S[r]
            own = int(own_idx[k])
            s = float(sims[own])
            own_cosines[k] = s
            rk = mid_rank(sims, own)
            own_ranks[k] = rk
            if second_ranks is not None and second_idx is not None:
                second_ranks[k] = mid_rank(sims, int(second_idx[k]))
            if group_ranks is not None and sibling_groups is not None:
                sibs = sibling_groups[k]
                if len(sibs) > 1:
                    sib_scores = sims[sibs]
                    above = int((sims > s + _RANK_TIE_EPS).sum()) - int((sib_scores > s + _RANK_TIE_EPS).sum())
                    equal = max(
                        0,
                        (int((np.abs(sims - s) <= _RANK_TIE_EPS).sum()) - 1)
                        - (int((np.abs(sib_scores - s) <= _RANK_TIE_EPS).sum()) - 1),
                    )
                    group_ranks[k] = 1.0 + float(above) + 0.5 * float(equal)
                else:
                    group_ranks[k] = rk
    return own_ranks, own_cosines, second_ranks, group_ranks


def captions(items: list[Item], img: np.ndarray, txt: dict, n: int = 15) -> dict:
    """For every approved record description: the rank of its own image when the description searches the whole pool,
    plus group_rank (masking co-described siblings that share the exact same description text, as in rustline)."""
    if img.ndim != 2 or img.shape[1] == 0:
        return {"described": 0, "pool": len(items), "recall_at_1": None, "recall_at_5": None,
                "median_rank": None, "group_recall_at_1": None, "group_median_rank": None, "worst": []}
    pos = {it.sha256: i for i, it in enumerate(items)}
    norm_desc = {
        i: ((it.record or {}).get("explanation") or "").strip().lower()
        for i, it in enumerate(items)
        if it.status == "approved"
    }
    desc_groups: dict[str, list[int]] = {}
    for i, d in norm_desc.items():
        if d:
            desc_groups.setdefault(d, []).append(i)

    own_idx: list[int] = []
    vecs: list[np.ndarray] = []
    sib_groups: list[list[int]] = []
    for sha, v in txt.items():
        if sha not in pos:
            continue
        i = pos[sha]
        if items[i].status != "approved" or not (items[i].record or {}).get("explanation"):
            continue
        own_idx.append(i)
        vecs.append(v)
        sib_groups.append(desc_groups.get(norm_desc.get(i, ""), [i]))

    if vecs:
        T = np.vstack(vecs)
        own_ranks, own_cosines, _, group_ranks = _rank_descriptions(
            img, T, own_idx, sibling_groups=sib_groups
        )
        assert group_ranks is not None
        rows = [
            {
                "item": own_idx[k],
                "rank": float(own_ranks[k]),
                "group_rank": float(group_ranks[k]),
                "siblings": len(sib_groups[k]),
                "cosine": float(own_cosines[k]),
            }
            for k in range(len(own_idx))
        ]
    else:
        rows = []
    rows.sort(key=lambda r: (-r["group_rank"], -r["rank"]))
    ranks = [r["rank"] for r in rows]
    granks = [r["group_rank"] for r in rows]
    return {"described": len(rows), "pool": len(items),
            "recall_at_1": sum(r <= 1 for r in ranks) / len(ranks) if ranks else None,
            "recall_at_5": sum(r <= 5 for r in ranks) / len(ranks) if ranks else None,
            "median_rank": float(np.median(ranks)) if ranks else None,
            "group_recall_at_1": sum(r <= 1 for r in granks) / len(granks) if granks else None,
            "group_median_rank": float(np.median(granks)) if granks else None,
            "worst": rows[:n]}


def swap_check(items: list[Item], img: np.ndarray, txt: dict, seed: int = 0) -> dict | None:
    """Calibrate the caption check on approved images with known-bad pairs: give each description another approved
    image's description (enforcing that the swapped description text is not identical to the original), and measure
    how often a swapped pair ranks worse than a true one (an AUC; 0.5 is chance)."""
    if img.ndim != 2 or img.shape[1] == 0:
        return None
    pos = {it.sha256: i for i, it in enumerate(items)}
    shas = [
        sh for sh in sorted(txt)
        if sh in pos and items[pos[sh]].status == "approved" and (items[pos[sh]].record or {}).get("explanation")
    ]
    if len(shas) < 3:
        return None
    descs = [((items[pos[sh]].record or {}).get("explanation") or sh).strip().lower() for sh in shas]
    counts: dict[str, int] = {}
    for d in descs:
        counts[d] = counts.get(d, 0) + 1
    if len(counts) < 3:
        return None
    if max(counts.values()) > len(shas) // 2:
        seen_d = set()
        dedup_shas, dedup_descs = [], []
        for sh, d in zip(shas, descs, strict=True):
            if d not in seen_d:
                seen_d.add(d)
                dedup_shas.append(sh)
                dedup_descs.append(d)
        shas, descs = dedup_shas, dedup_descs
        counts = {d: 1 for d in descs}

    rng = np.random.default_rng(seed)
    n = len(shas)
    desc_arr = np.array(descs)
    perm = None
    for _ in range(64):
        cand = rng.permutation(n)
        if not np.any(cand == np.arange(n)) and not np.any(desc_arr[cand] == desc_arr):
            perm = cand
            break
    if perm is None:
        max_c = max(counts.values())
        group_keys = list(counts.keys())
        rng.shuffle(group_keys)
        g_rank = {g: idx for idx, g in enumerate(group_keys)}
        order = sorted(range(n), key=lambda i: (g_rank[descs[i]], float(rng.random())))
        shifted = np.roll(order, max_c)
        perm = np.empty(n, dtype=int)
        for src, dst in zip(order, shifted, strict=True):
            perm[src] = dst

    T = np.vstack([txt[sh] for sh in shas])
    inv_perm = np.argsort(perm)
    own_idx = [pos[sh] for sh in shas]
    second_idx = [pos[shas[int(inv_perm[k])]] for k in range(n)]
    t, _, second_ranks, _ = _rank_descriptions(img, T, own_idx, second_idx=second_idx)
    assert second_ranks is not None
    w = np.empty(n, dtype=np.float64)
    w[inv_perm] = second_ranks
    t_s = np.sort(t)
    left = np.searchsorted(t_s, w, side="left")    # true ranks below each swapped rank
    right = np.searchsorted(t_s, w, side="right")
    auc = float((left.sum() + 0.5 * (right - left).sum()) / (len(w) * len(t)))
    return {"pairs": len(shas), "auc": auc, "true_median_rank": float(np.median(t)),
            "swapped_median_rank": float(np.median(w)), "seed": seed}


def embedding_description_clusters(items: list[Item], cluster_txt: dict, thr: float = DESC_CLUSTER_COSINE) -> list[list[str]]:
    """Display-only near-duplicate description groups using clustering-prefixed text embeddings (excluding exact
    text duplicates already grouped by the model-free gate)."""
    if not cluster_txt:
        return []
    pos = {it.sha256: i for i, it in enumerate(items)}
    shas = [sh for sh in sorted(cluster_txt) if sh in pos and items[pos[sh]].status == "approved"]
    if len(shas) < 2:
        return []
    vecs = np.vstack([cluster_txt[sh] for sh in shas])
    norms = [description_gate.normalize_text((items[pos[sh]].record or {}).get("explanation")) for sh in shas]
    ids = [str((items[pos[sh]].record or {}).get("id") or items[pos[sh]].paths[0]) for sh in shas]
    pairs = []
    for a, b, _ in pairs_at_least(vecs, thr):
        if norms[a] != norms[b]:
            pairs.append((a, b))
    return [[ids[idx] for idx in g] for g in clusters(len(shas), pairs)]


def search(img: np.ndarray, q: np.ndarray, k: int = 10, among: list[int] | None = None) -> list[tuple[int, float]]:
    if img.ndim != 2 or img.shape[1] == 0:
        return []
    idx = among if among is not None else list(range(len(img)))
    if not idx:
        return []
    sims = img[idx] @ q
    return [(idx[i], float(sims[i])) for i in np.argsort(-sims)[:k]]


def coverage(items: list[Item], img: np.ndarray, subjects: list[str], qv: np.ndarray, k: int = 3) -> list[dict]:
    """For each wanted subject, the closest approved images plus canon exemplar metadata (path, cosine, look_rank,
    loras). Weakest best match comes first."""
    A = approved_idx(items)
    has_vecs = img.ndim == 2 and img.shape[1] > 0
    XA = img[A] if (A and has_vecs) else None
    look = look_fit(items)
    look_rank = {i: r for r, (i, _) in enumerate(sorted(look.items(), key=lambda kv: -kv[1]), start=1)}
    rows = []
    for s, q in zip(subjects, qv, strict=True):
        if XA is not None:
            sims = XA @ q
            top = [(A[i], float(sims[i])) for i in np.argsort(-sims)[:k]]
        else:
            top = []
        exemplars = [
            {
                "item": i,
                "path": items[i].paths[0],
                "cosine": round(score, 4),
                "look_rank": look_rank.get(i),
                "loras": (items[i].record or {}).get("loras"),
            }
            for i, score in top
        ]
        rows.append({"subject": s, "top": top, "exemplars": exemplars})
    rows.sort(key=lambda r: r["top"][0][1] if r["top"] else -1.0)
    return rows


# ---- re-exports from focused submodules ------------------------------------------------------------------------

from dataset_desk.cli import (  # noqa: E402, F401
    _token_counter,
    command_backend,
    command_task,
    lower_priority,
    main,
    run,
)
from dataset_desk.reporting import (  # noqa: E402, F401
    _link,
    _resolve_sibling_image_vecs,
    _status_label,
    report,
)
from dataset_desk.text_ops import (  # noqa: E402, F401
    CODE_EXT,
    CODE_SEMANTIC,
    NUL_PROBE_BYTES,
    TEXT_CHUNK_CHARS,
    TEXT_EXT,
    TEXT_MAX_CHUNKS,
    TEXT_SEMANTIC,
    TextItem,
    _FALLBACK_TOKENIZER,
    _TOKEN_SPAN_RE,
    _SpanTokenizer,
    _check_not_private_path,
    _check_out_not_inside,
    _encode_token_ids,
    _has_nul_first_4kb,
    _lineage_top_k,
    _read_run_outcome,
    _resolve_tokenizer,
    chunk_text,
    embed_file_chunks,
    lineage,
    load_text_cache,
    save_text_cache,
    scan_rnd_data,
    scan_text_source,
    text_cache_dir,
    text_dupes,
    text_index,
    text_search,
)

if __name__ == "__main__":
    sys.exit(run())
