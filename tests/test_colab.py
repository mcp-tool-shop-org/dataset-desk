"""Tests for Google Colab horizontal sharding (colab-plan, colab-run, colab-merge) at $0.00."""

from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from dataset_desk import colab, desk
from dataset_desk.errors import DeskError
import fakes


def _make_sample_project(root: Path, count: int = 5) -> Path:
    proj = root / "sample-proj"
    (proj / "outputs").mkdir(parents=True)
    (proj / "records").mkdir(parents=True)
    png = bytes.fromhex("89504e470d0a1a0a0000000d4948445200000001000000010802000000907753de")
    for i in range(count):
        (proj / "outputs" / f"img_{i:02d}.png").write_bytes(png)
    (proj / "records" / "ignored.png").write_bytes(png)
    return proj


class ColabShardTests(fakes.IsolatedDeskTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.tmp_path = Path(tempfile.mkdtemp(prefix="dd_colab_test_"))
        self.addCleanup(shutil.rmtree, self.tmp_path, True)

    def test_resolve_colab_card_defaults_t4_fp16_and_guards_standard_only(self) -> None:
        t4, shape = colab.resolve_colab_card("T4")
        self.assertEqual(t4.card, "T4")
        self.assertEqual(t4.recommended_dtype, "fp16")
        self.assertEqual(t4.pool_ceiling, 2)
        self.assertEqual(shape, "standard")

        l4, l4_shape = colab.resolve_colab_card("L4", "high-mem")
        self.assertEqual(l4.recommended_dtype, "bf16")
        self.assertEqual(l4_shape, "standard")

        t4_hm, t4_hm_shape = colab.resolve_colab_card("T4", "high-mem")
        self.assertEqual(t4_hm.card, "T4")
        self.assertEqual(t4_hm_shape, "high-mem")

        with self.assertRaises(DeskError) as ctx:
            colab.resolve_colab_card("RTX9999")
        self.assertEqual(ctx.exception.code, "INPUT_BAD_ARGUMENT")

        with self.assertRaises(DeskError):
            colab.resolve_colab_card("T4", "mega")

    def test_discover_and_partition_validation(self) -> None:
        with self.assertRaises(DeskError):
            colab.discover_image_items(self.tmp_path / "does-not-exist")

        empty_proj = self.tmp_path / "empty-proj"
        empty_proj.mkdir()
        with self.assertRaises(DeskError):
            colab.discover_image_items(empty_proj)

        proj = _make_sample_project(self.tmp_path, count=5)
        self.assertEqual(len(colab.discover_image_items(proj, limit=2)), 2)
        with self.assertRaises(DeskError):
            colab.discover_image_items(proj, limit=0)

        with self.assertRaises(DeskError):
            colab.partition_items(["a.png"], 0)

    def test_build_colab_shard_workspace_validation_and_local_cpu_worker(self) -> None:
        proj = _make_sample_project(self.tmp_path, count=5)
        out = self.tmp_path / "colab-out"

        with self.assertRaises(DeskError) as ctx:
            colab.build_colab_shard_workspace(proj, proj / "nested-out")
        self.assertEqual(ctx.exception.code, "PERM_OUT_INSIDE_PROJECT")

        with self.assertRaises(DeskError):
            colab.build_colab_shard_workspace(proj, out, shards=0)
        with self.assertRaises(DeskError):
            colab.build_colab_shard_workspace(proj, out, cap=0.0)
        with self.assertRaises(DeskError):
            colab.build_colab_shard_workspace(proj, out, max_rate=0.0)
        with self.assertRaises(DeskError):
            colab.build_colab_shard_workspace(proj, out, wall_s=10)
        with self.assertRaises(DeskError):
            colab.build_colab_shard_workspace(proj, out, workers=0)

        plan = colab.build_colab_shard_workspace(
            proj,
            out,
            backend="siglip2",
            card="T4",
            shards=2,
            workers=4,
            cap=3.0,
        )
        self.assertEqual(plan["recommended_dtype"], "fp16")
        self.assertEqual(plan["workers"], 2)
        self.assertEqual(plan["total_items"], 5)
        self.assertEqual(plan["shard_counts"], [3, 2])
        self.assertEqual(plan["cap_per_shard_cu"], 1.5)
        self.assertTrue((out / "colab-window.toml").is_file())
        self.assertTrue((out / "items.json").is_file())
        self.assertTrue((out / "run_desk_shard.py").is_file())
        self.assertTrue((out / "shard_plan.json").is_file())

        shards_root = out / "shards"
        for idx in range(2):
            sd = shards_root / f"shard_{idx}" / "outputs"
            sd.mkdir(parents=True)
            env = dict(os.environ)
            env["COLAB_SHARD_INDEX"] = str(idx)
            env["COLAB_SHARD_TOTAL"] = "2"
            env["COLAB_SHARD_DTYPE"] = "fp16"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(out / "run_desk_shard.py"),
                    "--items",
                    str(out / "items.json"),
                    "--backend",
                    "siglip2",
                    "--out",
                    str(sd / "shard_output.jsonl"),
                    "--local-cpu",
                ],
                cwd=str(sd),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)

        merged = colab.merge_colab_shard_outputs(shards_root, out / "merged.jsonl")
        self.assertTrue(merged["ok"])
        self.assertEqual(merged["shards_merged"], 2)
        self.assertEqual(merged["rows_written"], 5)
        rows = [json.loads(line) for line in (out / "merged.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual([r["path"] for r in rows], [f"outputs/img_{i:02d}.png" for i in range(5)])

    def test_merge_edge_cases_and_validation(self) -> None:
        with self.assertRaises(DeskError):
            colab.merge_colab_shard_outputs(self.tmp_path / "missing", self.tmp_path / "m.jsonl")

        empty_shards = self.tmp_path / "empty-shards"
        empty_shards.mkdir()
        with self.assertRaises(DeskError):
            colab.merge_colab_shard_outputs(empty_shards, self.tmp_path / "m.jsonl", output_rel="../escape.jsonl")
        with self.assertRaises(DeskError):
            colab.merge_colab_shard_outputs(empty_shards, self.tmp_path / "m.jsonl")

        # Direct shard file (no outputs/ subdir), blank line, duplicate path, non-path row, and one missing shard
        s0 = empty_shards / "shard_0"
        s0.mkdir()
        (s0 / "shard_output.jsonl").write_text(
            "\n"
            + json.dumps({"path": "a.png", "v": 1}) + "\n"
            + json.dumps({"path": "a.png", "v": 2}) + "\n"
            + json.dumps({"note": "extra"}) + "\n",
            encoding="utf-8",
        )
        (empty_shards / "shard_1").mkdir()

        res = colab.merge_colab_shard_outputs(empty_shards, self.tmp_path / "m2.jsonl")
        self.assertFalse(res["ok"])
        self.assertEqual(res["missing_shards"], ["shard_1"])
        self.assertEqual(res["rows_written"], 2)

    def test_run_colab_shard_run_flags_and_errors(self) -> None:
        proj = _make_sample_project(self.tmp_path, count=2)
        out = self.tmp_path / "run-out"
        colab.build_colab_shard_workspace(proj, out, card="T4", shards=2, cap=2.0)

        with self.assertRaises(DeskError):
            colab.run_colab_shard_run(out / "nope.toml", out / "shards")

        seen: list[list[str]] = []

        def fake_ok(cmd: list[str]) -> subprocess.CompletedProcess[str]:
            seen.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, stdout='{"status":"dry_run_ok"}', stderr="")

        with self.assertRaises(DeskError):
            colab.run_colab_shard_run(out / "colab-window.toml", out / "shards", dry=True, local_cpu=True)

        res = colab.run_colab_shard_run(
            out / "colab-window.toml",
            out / "shards",
            shards=2,
            workers=2,
            card="T4",
            cap=2.0,
            max_rate=1.5,
            wall_s=1800,
            dry=True,
            resume=True,
            runner=fake_ok,
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["recommended_dtype"], "fp16")
        self.assertIn("--spec", seen[0])
        self.assertIn("--out-dir", seen[0])
        self.assertIn("--dry", seen[0])
        self.assertIn("--resume", seen[0])

        res_cpu = colab.run_colab_shard_run(
            out / "colab-window.toml",
            out / "shards",
            shards=2,
            workers=2,
            card="T4",
            cap=2.0,
            local_cpu=True,
            runner=fake_ok,
        )
        self.assertTrue(res_cpu["ok"])
        self.assertIn("--local-cpu", seen[1])

        def fake_missing(cmd: list[str]) -> subprocess.CompletedProcess[str]:
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="No module named colab_runner")

        with self.assertRaises(DeskError) as ctx:
            colab.run_colab_shard_run(out / "colab-window.toml", out / "shards", dry=True, runner=fake_missing)
        self.assertEqual(ctx.exception.code, "DEP_COLAB_RUNNER_MISSING")

        def fake_fail(cmd: list[str]) -> subprocess.CompletedProcess[str]:
            return subprocess.CompletedProcess(cmd, 2, stdout="", stderr="quota exhausted")

        with self.assertRaises(DeskError) as ctx2:
            colab.run_colab_shard_run(out / "colab-window.toml", out / "shards", dry=True, runner=fake_fail)
        self.assertEqual(ctx2.exception.code, "COLAB_SHARD_RUN_FAILED")

        # Exercise _default_subprocess_runner safely via subprocess.run mock
        with mock.patch("dataset_desk.colab.subprocess.run", return_value=subprocess.CompletedProcess(["x"], 0, "", "")) as m_run:
            colab.run_colab_shard_run(out / "colab-window.toml", out / "shards", dry=True)
            m_run.assert_called_once()

    def test_cli_colab_plan_run_and_merge_end_to_end(self) -> None:
        proj = _make_sample_project(self.tmp_path, count=4)
        out = self.tmp_path / "cli-out"

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = desk.run(["colab-plan", "--project", str(proj), "--out", str(out), "--colab-card", "T4", "--shards", "2"])
        self.assertEqual(rc, 0)
        plan = json.loads(buf.getvalue())
        self.assertEqual(plan["total_items"], 4)
        self.assertEqual(plan["workers"], 2)
        self.assertEqual(plan["recommended_dtype"], "fp16")

        fake_proc = subprocess.CompletedProcess(["python"], 0, stdout="ok", stderr="")
        buf_run = io.StringIO()
        with mock.patch("dataset_desk.colab.subprocess.run", return_value=fake_proc):
            with redirect_stdout(buf_run):
                rc_run = desk.run(["colab-run", "--out", str(out), "--dry"])
        self.assertEqual(rc_run, 0)
        self.assertTrue(json.loads(buf_run.getvalue())["ok"])

        for idx in range(2):
            sd = out / "shards" / f"shard_{idx}" / "outputs"
            sd.mkdir(parents=True)
            (sd / "shard_output.jsonl").write_text(
                json.dumps({"path": f"outputs/img_0{idx}.png", "shard_index": idx}) + "\n",
                encoding="utf-8",
            )
        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            rc2 = desk.run(["colab-merge", "--out", str(out)])
        self.assertEqual(rc2, 0)
        merged = json.loads(buf2.getvalue())
        self.assertTrue(merged["ok"])
        self.assertEqual(merged["rows_written"], 2)


if __name__ == "__main__":
    unittest.main()
