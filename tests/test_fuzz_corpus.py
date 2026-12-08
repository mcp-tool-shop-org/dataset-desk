"""Deterministic CPU property tests and corpus fuzz tests for dataset-desk parsers and schemas."""

from __future__ import annotations

import json
import os
import random
import tempfile
import unittest
from types import SimpleNamespace

from PIL import Image, PngImagePlugin

import fakes
from dataset_desk import description_gate, desk
from dataset_desk.errors import DeskError
from fuzz.fuzz_dataset_desk import TestOneInput


class FuzzCorpusAndRegressionTests(fakes.IsolatedDeskTestCase):
    """Run deterministic corpus/PRNG fuzz inputs and verify regression fixes on real parser edge cases."""

    def test_atheris_harness_seed_and_prng_corpus_never_crashes(self) -> None:
        seeds: list[bytes] = [
            b"",
            b"\x00",
            b"\x00" + b"[" * 1500 + b"]" * 1500,
            b"\x00" + b"{bad json \xff\xfe",
            b"\x00" + json.dumps({"prefix": "linocut,", "classes": {"a": {"required_terms": ["x"]}}}).encode(),
            b"\x01" + b'[{"canon": [1, 2], "judgment": "bad", "provenance": 99, "id": {"nested": 1}}]',
            b"\x01" + b'{"id": "x", "judgment": {"status": "approved", "explanation": 12345}}',
            b"\x02" + json.dumps({"1": {"class_type": "CLIPTextEncode", "inputs": {"text": ["2", 0]}}}).encode(),
            b"\x02" + json.dumps({"1": {"class_type": "LoraLoader", "inputs": {"lora_name": "a", "strength_model": "bad"}}}).encode(),
            b"\x03\xff\xfe\xfd\x00not-utf8",
            b"\x03" + b"[1, 2, 3]\n",
            b"\x04" + b"| id | edited text | seat_id |\n|---|---|---|\n| `r1` | a \\| b | s1 |\n",
            b"\x04\xff\xfe\xfd",
            b"\x05\x00\x00\x00",
            b"\x05\x01\x07\x07\x80\x40\x20",
            b"\x05\x02\x3f\x01\xff\x00\xaa\x55",
        ]
        for payload in seeds:
            TestOneInput(payload)

        rng = random.Random(20261208)
        for i in range(300):
            selector = i % 6
            length = rng.randint(0, 256)
            raw = bytes([selector]) + rng.randbytes(length)
            TestOneInput(raw)

    def test_json_line_map_handles_deep_nesting_and_malformed_input(self) -> None:
        deep = "[" * 1500 + "1" + "]" * 1500
        lines = description_gate._json_line_map(deep)
        self.assertEqual(lines[()], 1)

        for bad in ("{", "{abc}", "[1, 2,", '{"a":', '"\ud800'):
            res = description_gate._json_line_map(bad)
            self.assertIsInstance(res, dict)

    def test_comfy_png_prompt_handles_linked_text_and_malformed_nodes(self) -> None:
        graph = {
            "1": {"class_type": "CLIPTextEncode", "inputs": {"text": ["99", 0]}},
            "2": {"class_type": "CLIPTextEncode", "inputs": "not-a-dict"},
            "3": {"class_type": "KSampler", "inputs": {"seed": True, "positive": ["4", 0]}},
            "4": {"class_type": "CLIPTextEncode", "inputs": {"text": "  lantern beside stone gate  "}},
            "5": {"class_type": "LoraLoader", "inputs": {"lora_name": "style.safetensors", "strength_model": "oops"}},
            "6": "not-a-node",
        }
        meta = desk._png_prompt_meta(SimpleNamespace(info={"prompt": json.dumps(graph)}))
        self.assertNotIn("seed", meta)
        self.assertEqual(meta["prompt"], "lantern beside stone gate")
        self.assertEqual(meta["loras"], [{"name": "style.safetensors", "weight": 1.0}])

        with tempfile.TemporaryDirectory() as tmp:
            png_path = os.path.join(tmp, "linked.png")
            info = PngImagePlugin.PngInfo()
            info.add_text("prompt", json.dumps(graph))
            Image.new("RGB", (8, 8), (10, 20, 30)).save(png_path, pnginfo=info)
            self.assertEqual(description_gate._extract_png_prompt_text(png_path), "lantern beside stone gate")

    def test_record_wave_and_cache_loaders_survive_corrupt_json_and_non_dict_shapes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proj = os.path.join(tmp, "proj")
            out = os.path.join(tmp, "out")
            os.makedirs(os.path.join(proj, "records"), exist_ok=True)
            os.makedirs(os.path.join(proj, "outputs", "w1"), exist_ok=True)
            os.makedirs(out, exist_ok=True)

            with open(os.path.join(proj, "records", "list.json"), "w", encoding="utf-8") as fh:
                fh.write("[1, 2, 3]")
            with open(os.path.join(proj, "records", "badtypes.json"), "w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "id": {"bad": 1},
                        "asset_path": 99,
                        "canon": "not-dict",
                        "judgment": {"status": "approved", "explanation": 123},
                        "provenance": ["bad"],
                    },
                    fh,
                )
            with open(os.path.join(proj, "records", "badutf8.json"), "wb") as fh:
                fh.write(b"\xff\xfe\xfd")

            recs, problems = desk.load_records(proj)
            self.assertEqual(len(problems), 2)
            self.assertIn("", recs)

            with open(os.path.join(proj, "outputs", "w1", "generation.json"), "w", encoding="utf-8") as fh:
                fh.write('{"items": ["not-dict", {"file": 123, "prompt": "x"}]}')
            with open(os.path.join(proj, "outputs", "w1", "_curation.json"), "w", encoding="utf-8") as fh:
                fh.write('{"passed": [123], "failed": "bad"}')
            self.assertEqual(desk.load_wave_metadata(proj), {})
            self.assertEqual(description_gate._load_wave_prompts(proj), {})

            with open(os.path.join(out, "scan.jsonl"), "w", encoding="utf-8") as fh:
                fh.write(json.dumps({"scan_v": desk.SCAN_V, "sha256": ["unhashable"], "dhash": "a", "dhash_flip": "b", "palette": [0.0] * 30}) + "\n")
                fh.write("[1, 2]\n")
            self.assertEqual(desk._load_scan_cache(out), {})

            with open(os.path.join(out, "seat-edits.jsonl"), "w", encoding="utf-8") as fh:
                fh.write('{"id": "r1", "edited_text": "valid text"}\n')
                fh.write('{"id": "r2", "edited_text": 42, "seat": "s1"}\n')
                fh.write("{corrupt\n")
            self.assertEqual(description_gate.load_seat_edits(out), {})

            with open(os.path.join(out, "bad_ws.md"), "wb") as fh:
                fh.write(b"\xff\xfe\xfd")
            with self.assertRaises(DeskError):
                description_gate.import_worksheet_edits(os.path.join(out, "bad_ws.md"), out, seat="s1")

    def test_text_similarity_and_image_feature_properties(self) -> None:
        rng = random.Random(42)
        vocab = ["lantern", "stone", "courtyard", "moss", "harbour", "canal", "timber", "the", "and", "of"]
        for _ in range(100):
            a = " ".join(rng.choices(vocab, k=rng.randint(0, 20)))
            b = " ".join(rng.choices(vocab, k=rng.randint(0, 20)))
            j_ab = description_gate.content_jaccard(a, b)
            j_ba = description_gate.content_jaccard(b, a)
            self.assertAlmostEqual(j_ab, j_ba, places=12)
            self.assertGreaterEqual(j_ab, 0.0)
            self.assertLessEqual(j_ab, 1.0)
            if description_gate.content_word_set(a):
                self.assertEqual(description_gate.content_jaccard(a, a), 1.0)
            self.assertEqual(
                description_gate.normalize_text(description_gate.normalize_text(a)),
                description_gate.normalize_text(a),
            )
            wa, wb = description_gate.words(a), description_gate.words(b)
            run = description_gate.max_contiguous_run(wa, wb)
            self.assertEqual(run, description_gate.max_contiguous_run(wb, wa))
            self.assertGreaterEqual(run, 0)
            self.assertLessEqual(run, min(len(wa), len(wb)))

        for mode, color in (("RGB", (120, 40, 200)), ("RGBA", (120, 40, 200, 128)), ("L", 90), ("1", 1)):
            for size in ((1, 1), (7, 9), (8, 8), (33, 19)):
                im = Image.new(mode, size, color)
                dh = desk._dhash(im)
                dhf = desk._dhash_flip(im)
                pal = desk._palette(im)
                self.assertEqual(len(dh), 64)
                self.assertEqual(len(dhf), 64)
                self.assertEqual(len(pal), 30)
                self.assertTrue(all(0.0 <= v <= 1.0 for v in pal))


if __name__ == "__main__":
    unittest.main()
