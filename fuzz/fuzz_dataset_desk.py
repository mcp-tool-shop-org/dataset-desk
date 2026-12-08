"""Atheris fuzzing harness for dataset-desk CPU-only parsers, schemas, and dataset entrypoints."""

from __future__ import annotations

import json
import os
import sys
import tempfile
from types import SimpleNamespace

try:
    import atheris  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    atheris = None

if atheris is not None:
    with atheris.instrument_imports():
        from PIL import Image

        from dataset_desk import description_gate, desk
        from dataset_desk.errors import DeskError
else:
    from PIL import Image

    from dataset_desk import description_gate, desk
    from dataset_desk.errors import DeskError


def _consume_text(data: bytes) -> str:
    return data.decode("utf-8", errors="replace")


def _fuzz_json_line_map_and_rules(data: bytes) -> None:
    text = _consume_text(data)
    description_gate._json_line_map(text)
    try:
        decoded = json.loads(text)
    except (json.JSONDecodeError, RecursionError):
        return
    try:
        description_gate.coerce_caption_rules(decoded)
    except DeskError:
        pass
    try:
        desk._parse_pool_manifest_doc(decoded, "fuzz.json")
    except DeskError:
        pass


def _fuzz_gate_records_and_text(data: bytes) -> None:
    text = _consume_text(data)
    mid = len(text) // 2
    left, right = text[:mid], text[mid:]

    description_gate.words(text)
    description_gate.content_words(text)
    description_gate.normalize_text(text)
    description_gate.content_jaccard(left, right)
    description_gate.prompt_echo_stats(left, right)
    description_gate.wraps_canon_subject(left, right)

    try:
        decoded = json.loads(text)
    except (json.JSONDecodeError, RecursionError):
        decoded = None

    if isinstance(decoded, list):
        recs = decoded
    elif decoded is not None:
        recs = [decoded]
    else:
        recs = [
            {
                "id": "fuzz-1",
                "asset_path": "outputs/w/fuzz.png",
                "judgment": {"status": "approved", "explanation": left},
                "canon": {"subject": right},
                "provenance": {"prompt": text},
            }
        ]
    try:
        description_gate.audit_records(recs)
    except DeskError:
        pass


def _fuzz_comfy_png_meta(data: bytes) -> None:
    text = _consume_text(data)
    fake_im = SimpleNamespace(info={"prompt": text})
    desk._png_prompt_meta(fake_im)

    with tempfile.TemporaryDirectory() as tmp:
        png_path = os.path.join(tmp, "fuzz.png")
        with open(png_path, "wb") as fh:
            fh.write(data)
        description_gate._extract_png_prompt_text(png_path)


def _fuzz_project_and_cache_loaders(data: bytes) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        proj = os.path.join(tmp, "proj")
        out = os.path.join(tmp, "out")
        rec_dir = os.path.join(proj, "records")
        wave_dir = os.path.join(proj, "outputs", "w1")
        os.makedirs(rec_dir, exist_ok=True)
        os.makedirs(wave_dir, exist_ok=True)
        os.makedirs(out, exist_ok=True)

        with open(os.path.join(rec_dir, "r0.json"), "wb") as fh:
            fh.write(data)
        with open(os.path.join(wave_dir, "generation.json"), "wb") as fh:
            fh.write(data)
        with open(os.path.join(wave_dir, "_curation.json"), "wb") as fh:
            fh.write(data)
        with open(os.path.join(out, "scan.jsonl"), "wb") as fh:
            fh.write(data)
        with open(os.path.join(out, "seat-edits.jsonl"), "wb") as fh:
            fh.write(data)
        with open(os.path.join(out, "description-review.jsonl"), "wb") as fh:
            fh.write(data)
        with open(os.path.join(out, "drafter-raw.jsonl"), "wb") as fh:
            fh.write(data)
        with open(os.path.join(out, "sidecar-records.jsonl"), "wb") as fh:
            fh.write(data)
        with open(os.path.join(out, "sidecar-import.json"), "wb") as fh:
            fh.write(data)

        desk.load_records(proj)
        desk.load_wave_metadata(proj)
        desk._load_scan_cache(out)
        description_gate.load_project_records(proj)
        description_gate._load_wave_prompts(proj)
        description_gate.load_seat_edits(out)
        description_gate._load_cached_review_rows(out)
        description_gate._load_drafter_raw_rows(out)
        description_gate.load_sidecar_import(out)


def _fuzz_worksheet_parser(data: bytes) -> None:
    text = _consume_text(data)
    for line in text.splitlines()[:50]:
        description_gate._split_md_table_row(line)

    with tempfile.TemporaryDirectory() as tmp:
        ws_path = os.path.join(tmp, "description-worksheet.md")
        out_dir = os.path.join(tmp, "out")
        with open(ws_path, "wb") as fh:
            fh.write(data)
        try:
            description_gate.import_worksheet_edits(
                ws_path,
                out_dir,
                seat="fuzz-seat",
                pool_detection={"status": "off", "warning": "fuzz"},
            )
        except DeskError:
            pass


def _fuzz_image_stats_and_views(data: bytes) -> None:
    modes = ("RGB", "RGBA", "L", "P", "LA")
    mode = modes[data[0] % len(modes)]
    w = 1 + (data[1] % 64 if len(data) > 1 else 8)
    h = 1 + (data[2] % 64 if len(data) > 2 else 8)
    payload = data[3:]
    channels = {"RGB": 3, "RGBA": 4, "L": 1, "P": 1, "LA": 2}[mode]
    need = w * h * channels
    buf = (payload * ((need // max(1, len(payload))) + 1))[:need] if payload else bytes(need)
    im = Image.frombytes(mode, (w, h), buf)
    dh = desk._dhash(im)
    dhf = desk._dhash_flip(im)
    pal = desk._palette(im)
    if len(dh) != 64 or len(dhf) != 64 or len(pal) != 30:
        raise AssertionError("unexpected image feature dimensions")

    stem = _consume_text(data[3:40]).replace("/", "_").replace("\\", "_").replace("\x00", "")
    item = desk.Item(sha256="0" * 64, paths=[f"outputs/w/{stem or 'x'}.png"], folders=["w"])
    desk._asset_view(item)


_DISPATCH = (
    _fuzz_json_line_map_and_rules,
    _fuzz_gate_records_and_text,
    _fuzz_comfy_png_meta,
    _fuzz_project_and_cache_loaders,
    _fuzz_worksheet_parser,
    _fuzz_image_stats_and_views,
)


def TestOneInput(data: bytes) -> None:
    """Fuzz CPU-only parsers, config schemas, metadata extractors, and image feature paths."""
    if not data:
        return
    handler = _DISPATCH[data[0] % len(_DISPATCH)]
    handler(data[1:])


def main() -> None:
    if atheris is None:
        raise RuntimeError("atheris is required to run the fuzzer")
    atheris.Setup(sys.argv, TestOneInput)
    atheris.Fuzz()


if __name__ == "__main__":
    main()
