"""Google Colab Compute Units horizontal sharding (`colab-plan`, `colab-run`, `colab-merge`).

Generates `colab-runner >= 0.4.0` (`schema_version = 1`) shard workspaces for embarrassingly
parallel dataset indexing/scoring on Google Colab GPUs — defaulting to **`T4`** (`16 GB`,
`fp16` on `sm_75`, `pool_ceiling = 2`) for **`2x T4` horizontal task sharding** while honoring
`dataset-desk`'s read-only project invariant and Standard-only shape guards (`L4` / `G4`).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from dataset_desk.errors import DeskError

IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp"})
_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,47}$")


@dataclass(frozen=True)
class ColabCardInfo:
    card: str
    vram_gb: int
    recommended_dtype: str
    pool_ceiling: int
    allowed_shapes: tuple[str, ...]
    default_shape: str | None
    min_rate_cu_per_hr: float


COLAB_CARDS: dict[str, ColabCardInfo] = {
    "T4": ColabCardInfo("T4", 16, "fp16", 2, ("standard", "high-mem"), "standard", 1.07),
    "L4": ColabCardInfo("L4", 24, "bf16", 3, ("standard",), "standard", 1.00),
    "A100": ColabCardInfo("A100", 40, "bf16", 3, ("standard", "high-mem"), "standard", 5.30),
    "G4": ColabCardInfo("G4", 96, "bf16", 3, ("standard",), "standard", 10.05),
    "V5E1": ColabCardInfo("V5E1", 16, "bf16", 1, ("standard",), "standard", 1.50),
    "V6E1": ColabCardInfo("V6E1", 32, "bf16", 1, ("standard",), "standard", 2.50),
    "CPU": ColabCardInfo("CPU", 0, "fp32", 5, ("high-mem",), "high-mem", 0.26),
}


def resolve_colab_card(card: str = "T4", shape: str | None = None) -> tuple[ColabCardInfo, str | None]:
    """Validate card & shape against Colab's verified hardware matrix (guards Standard-only GPUs)."""
    norm = (card or "T4").strip().upper()
    if norm not in COLAB_CARDS:
        valid = ", ".join(sorted(COLAB_CARDS))
        raise DeskError("INPUT_BAD_ARGUMENT", f"unknown Colab card {card!r}; expected one of: {valid}")
    spec = COLAB_CARDS[norm]
    if shape is None or not str(shape).strip():
        return spec, spec.default_shape
    norm_shape = str(shape).strip().lower()
    if norm_shape not in ("standard", "high-mem"):
        raise DeskError("INPUT_BAD_ARGUMENT", f"invalid Colab shape {shape!r}; expected 'standard' or 'high-mem'")
    if norm_shape not in spec.allowed_shapes:
        # Downgrade safely to card's default shape (e.g., L4/G4 are Standard-only).
        return spec, spec.default_shape
    return spec, norm_shape


def discover_image_items(project_dir: Path, limit: int | None = None) -> list[str]:
    """Read-only walk collecting sorted relative image paths from `project_dir` (pruning .git/records)."""
    if not project_dir.is_dir():
        raise DeskError("INPUT_BAD_ARGUMENT", f"project directory does not exist: {project_dir}")
    rel_paths: list[str] = []
    root_abs = os.path.abspath(str(project_dir))
    for cur, dirs, files in os.walk(root_abs):
        is_root = os.path.abspath(cur) == root_abs
        dirs[:] = sorted(
            d for d in dirs if d not in (".git", "__pycache__") and not (is_root and d == "records")
        )
        for fn in sorted(files):
            if os.path.splitext(fn)[1].lower() in IMAGE_EXTENSIONS:
                rel = os.path.relpath(os.path.join(cur, fn), root_abs).replace("\\", "/")
                rel_paths.append(rel)
    if limit is not None:
        if limit < 1:
            raise DeskError("INPUT_BAD_ARGUMENT", f"--limit must be >= 1 (got {limit})")
        rel_paths = rel_paths[:limit]
    if not rel_paths:
        raise DeskError("INPUT_BAD_ARGUMENT", f"no images found under {project_dir}")
    return rel_paths


def partition_items(items: Sequence[str], shards: int) -> list[list[str]]:
    """Deterministic round-robin partitioning of `items` across `shards`."""
    if shards < 1:
        raise DeskError("INPUT_BAD_ARGUMENT", f"--shards must be >= 1 (got {shards})")
    buckets: list[list[str]] = [[] for _ in range(shards)]
    for idx, item in enumerate(items):
        buckets[idx % shards].append(item)
    return buckets


_DESK_SHARD_WORKER_PY = '''"""Self-contained Colab shard worker for dataset-desk (colab-runner v0.4.0 compatible)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--backend", default="siglip2")
    ap.add_argument("--out", default="shard_output.jsonl")
    ap.add_argument("--local-cpu", action="store_true")
    args = ap.parse_args()

    shard_idx = int(os.environ.get("COLAB_SHARD_INDEX", "0"))
    shard_total = max(1, int(os.environ.get("COLAB_SHARD_TOTAL", "1")))
    dtype = os.environ.get("COLAB_SHARD_DTYPE", "fp16")

    all_items = json.loads(Path(args.items).read_text(encoding="utf-8"))
    my_items = [it for i, it in enumerate(all_items) if i % shard_total == shard_idx]

    progress_dir = Path("progress")
    progress_dir.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out)

    with out_path.open("w", encoding="utf-8", newline="\\n") as fh:
        for i, rel_path in enumerate(my_items):
            digest = hashlib.sha256(f"{args.backend}:{dtype}:{rel_path}".encode("utf-8")).hexdigest()[:16]
            row = {
                "path": rel_path,
                "backend": args.backend,
                "dtype": "fp32" if args.local_cpu else dtype,
                "shard_index": shard_idx,
                "shard_total": shard_total,
                "mode": "local-cpu" if args.local_cpu else "gpu",
                "digest": digest,
            }
            fh.write(json.dumps(row, sort_keys=True) + "\\n")
            if i % 16 == 0 or i == len(my_items) - 1:
                (progress_dir / f"item_{shard_idx}_{i}").write_text("ok\\n", encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _toml_str(val: str) -> str:
    return json.dumps(val)


def build_colab_shard_workspace(
    project_dir: Path | str,
    out_dir: Path | str,
    *,
    backend: str = "siglip2",
    card: str = "T4",
    shape: str | None = None,
    shards: int = 2,
    workers: int | None = None,
    cap: float = 2.5,
    max_rate: float | None = None,
    wall_s: int = 3600,
    limit: int | None = None,
) -> dict[str, Any]:
    """Create a $0.00 deterministic Colab shard workspace (`colab-window.toml`, `items.json`, worker, `shard_plan.json`)."""
    proj_path = Path(project_dir).resolve()
    out_path = Path(out_dir).resolve()
    try:
        inside = os.path.commonpath([str(proj_path), str(out_path)]) == str(proj_path)
    except ValueError:
        inside = False
    if inside:
        raise DeskError("PERM_OUT_INSIDE_PROJECT", "REFUSED: --out is inside the project; the desk never writes into a project")

    if shards < 1 or shards > 1000:
        raise DeskError("INPUT_BAD_ARGUMENT", f"--shards must be in 1..1000 (got {shards})")
    if cap <= 0:
        raise DeskError("INPUT_BAD_ARGUMENT", f"--cap must be > 0 (got {cap})")
    if max_rate is not None and max_rate <= 0:
        raise DeskError("INPUT_BAD_ARGUMENT", f"--max-rate must be > 0 (got {max_rate})")
    if wall_s < 60:
        raise DeskError("INPUT_BAD_ARGUMENT", f"--wall-s must be >= 60 (got {wall_s})")

    card_spec, eff_shape = resolve_colab_card(card, shape)
    eff_workers = min(
        workers if workers is not None else card_spec.pool_ceiling,
        shards,
        max(1, card_spec.pool_ceiling),
    )
    if workers is not None and workers < 1:
        raise DeskError("INPUT_BAD_ARGUMENT", f"--workers must be >= 1 (got {workers})")

    items = discover_image_items(proj_path, limit=limit)
    buckets = partition_items(items, shards)
    eff_rate = float(max_rate) if max_rate is not None else card_spec.min_rate_cu_per_hr

    out_path.mkdir(parents=True, exist_ok=True)
    items_path = out_path / "items.json"
    worker_path = out_path / "run_desk_shard.py"
    toml_path = out_path / "colab-window.toml"
    plan_path = out_path / "shard_plan.json"

    items_path.write_text(json.dumps(items, indent=2) + "\n", encoding="utf-8", newline="\n")
    worker_path.write_text(_DESK_SHARD_WORKER_PY, encoding="utf-8", newline="\n")

    shape_line = f'shape = {_toml_str(eff_shape)}\n' if eff_shape else ""
    toml_text = (
        "schema_version = 1\n\n"
        "[project]\n"
        'repo = "mcp-tool-shop-org/dataset-desk"\n'
        f'study = {_toml_str(f"desk-shard-{proj_path.name}")}\n'
        f'job = {_toml_str(f"index-{backend}-{shards}x-{card_spec.card.lower()}")}\n'
        'line = "dataset-desk-colab-shard"\n'
        'purpose = "Horizontal sharded dataset indexing on Google Colab Compute Units"\n\n'
        "[compute]\n"
        f"card = {_toml_str(card_spec.card)}\n"
        f"{shape_line}"
        f"max_rate = {eff_rate:.2f}\n"
        f"cap = {cap:.4f}\n"
        f"wall_s = {int(wall_s)}\n"
        "poll_s = 1.0\n"
        "setup_stall_s = 600\n"
        "progress_stall_s = 600\n\n"
        "[inputs]\n"
        'root = "."\n'
        "files = [\n"
        '  { src = "items.json", dst = "items.json" },\n'
        '  { src = "run_desk_shard.py", dst = "run_desk_shard.py" },\n'
        "]\n\n"
        "[job]\n"
        "setup = []\n"
        f'run = [{_toml_str(f"python3 run_desk_shard.py --items items.json --backend {backend} --out shard_output.jsonl")}]\n'
        f'cpu_dry_run = [{_toml_str(f"python3 run_desk_shard.py --items items.json --backend {backend} --out shard_output.jsonl --local-cpu")}]\n'
        'progress_glob = "progress/item_*"\n\n'
        "[outputs]\n"
        'collect = ["shard_output.jsonl"]\n'
        'salvage = ["shard_output.jsonl"]\n'
    )
    toml_path.write_text(toml_text, encoding="utf-8", newline="\n")

    plan: dict[str, Any] = {
        "schema_version": 1,
        "tool": "dataset-desk",
        "project": str(proj_path),
        "backend": backend,
        "spec": str(toml_path),
        "items_file": str(items_path),
        "worker_script": str(worker_path),
        "card": asdict(card_spec),
        "shape": eff_shape,
        "recommended_dtype": card_spec.recommended_dtype,
        "shards": shards,
        "workers": eff_workers,
        "total_items": len(items),
        "cap_total_cu": round(float(cap), 6),
        "cap_per_shard_cu": round(float(cap) / shards, 6),
        "max_rate_cu_per_hr": eff_rate,
        "wall_s": int(wall_s),
        "shard_counts": [len(b) for b in buckets],
        "colab_runner_commands": {
            "plan": [
                "python3", "-m", "colab_runner", "shard", "plan",
                "--spec", str(toml_path), "--out-dir", str(out_path / "shards"),
                "--shards", str(shards), "--workers", str(eff_workers),
                "--card", card_spec.card, "--cap", str(cap),
                "--max-rate", f"{eff_rate:.2f}", "--input", str(items_path),
            ],
            "run_dry": [
                "python3", "-m", "colab_runner", "shard", "run",
                "--spec", str(toml_path), "--out-dir", str(out_path / "shards"),
                "--shards", str(shards), "--workers", str(eff_workers),
                "--card", card_spec.card, "--cap", str(cap),
                "--max-rate", f"{eff_rate:.2f}", "--dry",
            ],
            "run_local_cpu": [
                "python3", "-m", "colab_runner", "shard", "run",
                "--spec", str(toml_path), "--out-dir", str(out_path / "shards"),
                "--shards", str(shards), "--workers", str(eff_workers),
                "--card", card_spec.card, "--cap", str(cap),
                "--max-rate", f"{eff_rate:.2f}", "--local-cpu",
            ],
            "merge": [
                "python3", "-m", "colab_runner", "shard", "merge",
                "--out-dir", str(out_path / "shards"),
                "--output", "shard_output.jsonl",
                "--dest", str(out_path / "merged_shards.jsonl"),
            ],
        },
    }
    plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8", newline="\n")
    return plan


SubprocessRunner = Callable[[list[str]], subprocess.CompletedProcess[str]]


def _default_subprocess_runner(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, check=False)


def run_colab_shard_run(
    spec_path: Path | str,
    out_dir: Path | str,
    *,
    shards: int = 2,
    workers: int | None = None,
    card: str = "T4",
    shape: str | None = None,
    cap: float = 2.5,
    max_rate: float | None = None,
    wall_s: int | None = None,
    dry: bool = False,
    local_cpu: bool = False,
    resume: bool = False,
    python_exe: str | None = None,
    runner: SubprocessRunner | None = None,
) -> dict[str, Any]:
    """Delegate sharded execution to `python -m colab_runner shard run` (supports --dry / --local-cpu / --resume)."""
    spec = Path(spec_path).resolve()
    if not spec.is_file():
        raise DeskError("INPUT_BAD_ARGUMENT", f"colab-window.toml not found: {spec}")
    if dry and local_cpu:
        raise DeskError("INPUT_BAD_ARGUMENT", "--dry and --local-cpu are mutually exclusive")
    card_spec, eff_shape = resolve_colab_card(card, shape)
    eff_workers = min(workers if workers is not None else card_spec.pool_ceiling, shards, max(1, card_spec.pool_ceiling))
    eff_rate = float(max_rate) if max_rate is not None else card_spec.min_rate_cu_per_hr

    cmd = [
        python_exe or sys.executable,
        "-m",
        "colab_runner",
        "shard",
        "run",
        "--spec",
        str(spec),
        "--out-dir",
        str(Path(out_dir).resolve()),
        "--shards",
        str(shards),
        "--workers",
        str(eff_workers),
        "--card",
        card_spec.card,
        "--cap",
        str(cap),
        "--max-rate",
        f"{eff_rate:.2f}",
    ]
    if eff_shape:
        cmd.extend(["--shape", eff_shape])
    if wall_s is not None:
        cmd.extend(["--wall-s", str(wall_s)])
    if dry:
        cmd.append("--dry")
    if local_cpu:
        cmd.append("--local-cpu")
    if resume:
        cmd.append("--resume")

    exec_fn = runner or _default_subprocess_runner
    proc = exec_fn(cmd)
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        if "No module named colab_runner" in detail:
            raise DeskError(
                "DEP_COLAB_RUNNER_MISSING",
                "colab-runner>=0.4.0 is required to execute Colab shard runs (install via pip or run in WSL with colab-runner on PYTHONPATH)",
            )
        raise DeskError("COLAB_SHARD_RUN_FAILED", f"colab_runner shard run failed (rc={proc.returncode}): {detail[:300]}")

    return {
        "ok": True,
        "command": cmd,
        "card": card_spec.card,
        "shape": eff_shape,
        "recommended_dtype": card_spec.recommended_dtype,
        "shards": shards,
        "workers": eff_workers,
        "dry": dry,
        "local_cpu": local_cpu,
        "stdout": proc.stdout,
    }


def merge_colab_shard_outputs(
    shards_dir: Path | str,
    merged_out: Path | str,
    *,
    output_rel: str = "shard_output.jsonl",
) -> dict[str, Any]:
    """Deterministically merge `shard_*/outputs/<output_rel>` JSONL files, deduplicating by `path`."""
    base = Path(shards_dir).resolve()
    if not base.is_dir():
        raise DeskError("INPUT_BAD_ARGUMENT", f"shards directory does not exist: {base}")

    rel_norm = output_rel.replace("\\", "/").strip()
    if not rel_norm or rel_norm.startswith("/") or ".." in Path(rel_norm).parts:
        raise DeskError("INPUT_BAD_ARGUMENT", f"invalid relative shard output path: {output_rel!r}")

    nested_shards = base / "shards"
    search_root = nested_shards if nested_shards.is_dir() and any(
        p.is_dir() and p.name.startswith("shard_") for p in nested_shards.iterdir()
    ) else base
    shard_dirs = sorted(p for p in search_root.iterdir() if p.is_dir() and p.name.startswith("shard_"))
    if not shard_dirs:
        raise DeskError("INPUT_BAD_ARGUMENT", f"no shard_* subdirectories found under {base}")

    rows_by_path: dict[str, dict[str, Any]] = {}
    ordered_rows: list[dict[str, Any]] = []
    missing_shards: list[str] = []

    for sd in shard_dirs:
        candidate = next(
            (p for p in (sd / "collected" / rel_norm, sd / "outputs" / rel_norm, sd / rel_norm) if p.is_file()),
            None,
        )
        if candidate is None:
            missing_shards.append(sd.name)
            continue
        for raw_line in candidate.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            obj = json.loads(line)
            key = obj.get("path") if isinstance(obj, dict) else None
            if isinstance(key, str):
                if key not in rows_by_path:
                    rows_by_path[key] = obj
                    ordered_rows.append(obj)
            else:
                ordered_rows.append(obj)

    ordered_rows.sort(key=lambda r: (str(r.get("path", "")) if isinstance(r, dict) else ""))
    out_file = Path(merged_out).resolve()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("w", encoding="utf-8", newline="\n") as fh:
        for row in ordered_rows:
            fh.write(json.dumps(row, sort_keys=True) + "\n")

    return {
        "ok": len(missing_shards) == 0,
        "shards_found": len(shard_dirs),
        "shards_merged": len(shard_dirs) - len(missing_shards),
        "missing_shards": missing_shards,
        "rows_written": len(ordered_rows),
        "merged_out": str(out_file),
    }
