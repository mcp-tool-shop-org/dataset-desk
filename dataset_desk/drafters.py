"""Blind image drafters (plain-sight / Florence-2, Qwen3-VL, and test fake) for the dataset desk."""

from __future__ import annotations

import os
import re

import numpy as np

from dataset_desk.errors import DeskError
from dataset_desk.registry import DEFAULT_DRAFTER, DRAFTER_REGISTRY

PLAIN_SIGHT_REPO = DRAFTER_REGISTRY["plain-sight"].repo
PLAIN_SIGHT_REVISION = DRAFTER_REGISTRY["plain-sight"].revision
FLORENCE2_REPO, FLORENCE2_REVISION = PLAIN_SIGHT_REPO, PLAIN_SIGHT_REVISION
QWEN3_VL_REPO = DRAFTER_REGISTRY["qwen3-vl"].repo
QWEN3_VL_REVISION = DRAFTER_REGISTRY["qwen3-vl"].revision
DEFAULT_DRAFTER_PROMPT = "Describe only what is visibly present in this image in 15 to 35 words."
_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_UNSET_DRAFTER = object()


def _is_hf_offline() -> bool:
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        val = os.environ.get(key, "").strip().lower()
        if val in ("1", "true", "yes", "on"):
            return True
    return False


class FakeDrafter:
    """Offline and deterministic drafter for tests.

    Accepts ONLY image paths (never generation prompts, canon.subject, or current descriptions) and records the exact
    paths received in `seen_paths` and per-image raw output in `raw_outputs`."""

    name = "fake"
    drafter_id = "plain-sight/florence-2-fake"
    revision = "fake-florence2-1"
    is_arm_model = False

    def __init__(self, prompt: str | None = None) -> None:
        self.seen_paths: list[str] = []
        self.prompt: str = prompt.strip() if isinstance(prompt, str) and prompt.strip() else DEFAULT_DRAFTER_PROMPT
        self.raw_outputs: dict[str, str] = {}
        self.last_raw_outputs: list[str] = []

    def draft(self, image_paths: list[str]) -> list[str]:
        if not isinstance(image_paths, list) or any(not isinstance(p, str) for p in image_paths):
            raise TypeError("drafter.draft() accepts a list[str] of image file paths only")
        from PIL import Image
        from dataset_desk import backends

        total = len(image_paths)
        backends._record_draft_heartbeat(self.name, phase="loading_model", drafted=0, total=total)
        backends._record_draft_heartbeat(self.name, phase="drafting", drafted=0, total=total)
        out: list[str] = []
        raw_batch: list[str] = []
        for idx, p in enumerate(image_paths):
            backends._maybe_stall_for_test(idx + 1)
            self.seen_paths.append(p)
            tone = "neutral"
            if p and os.path.isfile(p):
                try:
                    with Image.open(p) as im:
                        px = np.asarray(im.convert("RGB").resize((8, 8)), dtype=np.float32)
                    r, g, b = px.reshape(-1, 3).mean(axis=0)
                    tone = "crimson" if r > max(g, b) else ("emerald" if g > max(r, b) else "cobalt")
                except OSError:
                    pass
            stem = os.path.splitext(os.path.basename(p or "plate"))[0]
            clean = f"a weathered {tone} figure beside carved stone pillars in a dim courtyard ({stem})"
            raw = f"<fake_raw prompt={self.prompt!r}>{clean}</fake_raw>"
            self.raw_outputs[p] = raw
            raw_batch.append(raw)
            out.append(clean)
            backends._record_draft_heartbeat(self.name, phase="drafting", drafted=idx + 1, total=total, last_path=p)
        self.last_raw_outputs = raw_batch
        backends._record_draft_heartbeat(self.name, phase="done", drafted=total, total=total)
        return out


class PlainSightDrafter:
    """plain-sight (florence-community/Florence-2-large @ 4271c66b…) blind drafter.

    - Uses `plain_sight.engine.Florence2Engine` lazily when `plain-sight` is installed.
    - Otherwise mirrors `plain-sight`'s exact pin (`florence-community/Florence-2-large` at revision
      `4271c66b88cdbc05735372ec13b2360108de5317`) using native `transformers` classes only.
    - Enforces `local_files_only=True` and `HF_HUB_OFFLINE=1` around model loading so a missing snapshot raises a named
      error instead of downloading.
    - Records the `drafter_id`, `revision`, `prompt`, and per-image raw output."""

    name = "plain-sight"
    is_arm_model = False
    vram_mib = DRAFTER_REGISTRY["plain-sight"].vram_mib
    TASK_TOKEN = "<DETAILED_CAPTION>"

    def __init__(
        self,
        device: str = "cpu",
        threads: int = 4,
        model_id: str = PLAIN_SIGHT_REPO,
        revision: str = PLAIN_SIGHT_REVISION,
        detail: str = "medium",
        prompt: str | None = None,
        *,
        vram_budget: int = 26624,
        wait: float = 0.0,
    ):
        self.device, self.threads = device, threads
        self.model_id = model_id
        self.requested_revision = revision
        self.detail = detail
        self.prompt = prompt.strip() if isinstance(prompt, str) and prompt.strip() else self.TASK_TOKEN
        self.vram_budget = vram_budget
        self.wait = wait
        self._vram_checked = False
        self.drafter_id = model_id
        self.revision = revision
        self.engine = None
        self.torch = None
        self.processor = None
        self.model = None
        self.raw_outputs: dict[str, str] = {}
        self.last_raw_outputs: list[str] = []

    def _ensure_model(self) -> None:
        if self.engine is not None or self.model is not None:
            return
        from dataset_desk import backends

        if self.device != "cpu" and not self._vram_checked:
            backends.check_vram(
                self.device, self.vram_mib, vram_budget=self.vram_budget, wait=self.wait, name=self.name
            )
            self._vram_checked = True
        backends.enter_torch_region(self.threads)

        prev_hf_offline = os.environ.get("HF_HUB_OFFLINE")
        prev_tf_offline = os.environ.get("TRANSFORMERS_OFFLINE")
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        try:
            try:
                from plain_sight.engine import Florence2Engine
            except ImportError:
                Florence2Engine = None

            if Florence2Engine is not None:
                try:
                    with backends.transformers_warnings_off():
                        eng = Florence2Engine(
                            model_id=self.model_id,
                            revision=self.requested_revision,
                            device=self.device,
                            dtype="float32" if self.device == "cpu" else None,
                            eager_load=True,
                        )
                        if not getattr(eng, "loaded", False) and hasattr(eng, "_ensure_loaded"):
                            eng._ensure_loaded()
                except Exception as exc:
                    raise RuntimeError(
                        f"plain-sight offline load failed for repo {self.model_id!r} at revision "
                        f"{self.requested_revision!r} (HF_HUB_OFFLINE=1; no downloads permitted): {exc}"
                    ) from exc

                prov = eng.output_provenance() if hasattr(eng, "output_provenance") else {}
                loaded_id = prov.get("model_id") or getattr(eng, "model_id", None) or self.model_id
                loaded_rev = (
                    prov.get("revision_resolved")
                    or (eng.resolved_revision() if hasattr(eng, "resolved_revision") else None)
                    or getattr(eng, "revision", None)
                    or self.requested_revision
                )
                self.drafter_id = str(loaded_id)
                self.revision = str(loaded_rev)
                self.engine = eng
                return

            # Mirror plain-sight's exact pin and native transformers classes offline when plain-sight isn't installed
            import torch
            from transformers import AutoProcessor

            try:
                with backends.transformers_warnings_off():
                    processor = AutoProcessor.from_pretrained(
                        self.model_id,
                        revision=self.requested_revision,
                        local_files_only=True,
                    )
                    try:
                        from transformers import AutoModelForImageTextToText

                        model = AutoModelForImageTextToText.from_pretrained(
                            self.model_id,
                            revision=self.requested_revision,
                            local_files_only=True,
                        )
                    except (ValueError, KeyError, ImportError):
                        from transformers import Florence2ForConditionalGeneration

                        model = Florence2ForConditionalGeneration.from_pretrained(
                            self.model_id,
                            revision=self.requested_revision,
                            local_files_only=True,
                        )
                    model = model.eval().to(self.device)
            except Exception as exc:
                hint = ("install plain-sight (https://github.com/mcp-tool-shop-org/plain-sight) and make sure the "
                        "pinned snapshot is in the Hugging Face cache")
                raise RuntimeError(
                    f"plain-sight offline snapshot missing for repo {self.model_id!r} at revision "
                    f"{self.requested_revision!r} (local_files_only=True, HF_HUB_OFFLINE=1; {hint}): {exc}"
                ) from exc

            cfg = getattr(model, "config", None)
            loaded_id = getattr(cfg, "_name_or_path", None) or self.model_id
            loaded_rev = getattr(cfg, "_commit_hash", None) or self.requested_revision
            self.drafter_id = str(loaded_id)
            self.revision = str(loaded_rev)
            self.torch = torch
            self.processor = processor
            self.model = model
        finally:
            if prev_hf_offline is None:
                os.environ.pop("HF_HUB_OFFLINE", None)
            else:
                os.environ["HF_HUB_OFFLINE"] = prev_hf_offline
            if prev_tf_offline is None:
                os.environ.pop("TRANSFORMERS_OFFLINE", None)
            else:
                os.environ["TRANSFORMERS_OFFLINE"] = prev_tf_offline

    def draft(self, image_paths: list[str]) -> list[str]:
        if not isinstance(image_paths, list) or any(not isinstance(p, str) for p in image_paths):
            raise TypeError("drafter.draft() accepts a list[str] of image file paths only")
        from dataset_desk import backends

        total = len(image_paths)
        if not image_paths:
            self.last_raw_outputs = []
            backends._record_draft_heartbeat(self.name, phase="done", drafted=0, total=0)
            return []
        backends._record_draft_heartbeat(self.name, phase="loading_model", drafted=0, total=total)
        self._ensure_model()
        backends._record_draft_heartbeat(self.name, phase="drafting", drafted=0, total=total)

        if self.engine is not None:
            out_eng: list[str] = []
            raw_eng: list[str] = []
            for idx, p in enumerate(image_paths):
                backends._maybe_stall_for_test(idx + 1)
                raw_desc = str(self.engine.describe(p, detail=self.detail))
                self.raw_outputs[p] = raw_desc
                raw_eng.append(raw_desc)
                out_eng.append(raw_desc.strip())
                backends._record_draft_heartbeat(self.name, phase="drafting", drafted=idx + 1, total=total, last_path=p)
            self.last_raw_outputs = raw_eng
            backends._record_draft_heartbeat(self.name, phase="done", drafted=total, total=total)
            return out_eng

        from PIL import Image

        task_prompt = self.TASK_TOKEN
        out: list[str] = []
        raw_batch: list[str] = []
        for idx, p in enumerate(image_paths):
            backends._maybe_stall_for_test(idx + 1)
            with Image.open(p) as im:
                rgb = im.convert("RGB")
                w, h = rgb.size
            inputs = self.processor(text=task_prompt, images=rgb, return_tensors="pt").to(self.device)
            with self.torch.no_grad():
                gen_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=1024,
                    num_beams=3,
                    do_sample=False,
                )
            text = str(self.processor.batch_decode(gen_ids, skip_special_tokens=False)[0])
            self.raw_outputs[p] = text
            raw_batch.append(text)
            parsed = self.processor.post_process_generation(text, task=task_prompt, image_size=(w, h))
            out.append(str(parsed.get(task_prompt, text)).strip())
            backends._record_draft_heartbeat(self.name, phase="drafting", drafted=idx + 1, total=total, last_path=p)
        self.last_raw_outputs = raw_batch
        backends._record_draft_heartbeat(self.name, phase="done", drafted=total, total=total)
        return out


class Qwen3VLDrafter:
    """Qwen/Qwen3-VL-8B-Instruct @ 0c351dd0… blind drafter.

    - Pinned to `Qwen/Qwen3-VL-8B-Instruct` at revision `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b` (Apache-2.0).
    - Refuses any revision mismatch (both requested revision and loaded `_commit_hash`).
    - Honours `HF_HUB_OFFLINE` / `TRANSFORMERS_OFFLINE` via `local_files_only=True` and the VRAM governor (`check_vram`).
    - Accepts a per-project prompt string, stores it on `self.prompt`, saves the full raw output per image in
      `self.raw_outputs` / `self.last_raw_outputs`, and declares `is_arm_model = False`."""

    name = "qwen3-vl"
    is_arm_model = False
    vram_mib = DRAFTER_REGISTRY["qwen3-vl"].vram_mib

    def __init__(
        self,
        device: str = "cpu",
        threads: int = 4,
        model_id: str = QWEN3_VL_REPO,
        revision: str = QWEN3_VL_REVISION,
        prompt: str | None = None,
        *,
        vram_budget: int = 26624,
        wait: float = 0.0,
        max_new_tokens: int = 256,
    ):
        rev_str = str(revision or "")
        if not _HEX40_RE.match(rev_str) or (model_id == QWEN3_VL_REPO and rev_str != QWEN3_VL_REVISION):
            raise DeskError(
                "MODEL_REVISION_MISMATCH",
                f"REFUSED: qwen3-vl requires pinned 40-hex revision {QWEN3_VL_REVISION!r} for {model_id!r}, "
                f"got {revision!r}",
            )
        self.device, self.threads = device, threads
        self.model_id = model_id
        self.requested_revision = rev_str
        self.drafter_id = model_id
        self.revision = rev_str
        self.prompt: str = prompt.strip() if isinstance(prompt, str) and prompt.strip() else DEFAULT_DRAFTER_PROMPT
        self.vram_budget = vram_budget
        self.wait = wait
        self.max_new_tokens = max(1, int(max_new_tokens))
        self._vram_checked = False
        self.torch = None
        self.processor = None
        self.model = None
        self.raw_outputs: dict[str, str] = {}
        self.last_raw_outputs: list[str] = []

    def _ensure_model(self) -> None:
        if self.model is not None:
            return
        from dataset_desk import backends

        if self.device != "cpu" and not self._vram_checked:
            backends.check_vram(
                self.device, self.vram_mib, vram_budget=self.vram_budget, wait=self.wait, name=self.name
            )
            self._vram_checked = True
        backends.enter_torch_region(self.threads)

        offline = _is_hf_offline()
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        dtype = torch.bfloat16 if (self.device != "cpu" and torch.cuda.is_bf16_supported()) else torch.float32
        try:
            with backends.transformers_warnings_off():
                processor = AutoProcessor.from_pretrained(
                    self.model_id,
                    revision=self.requested_revision,
                    local_files_only=offline,
                )
                model = AutoModelForImageTextToText.from_pretrained(
                    self.model_id,
                    revision=self.requested_revision,
                    local_files_only=offline,
                    dtype=dtype,
                )
        except DeskError:
            raise
        except Exception as exc:
            if offline:
                raise DeskError(
                    "DEP_DRAFTER_OFFLINE",
                    f"REFUSED: qwen3-vl offline load failed for repo {self.model_id!r} at revision "
                    f"{self.requested_revision!r} (HF_HUB_OFFLINE=1; local_files_only=True): {exc}",
                    cause=exc,
                ) from exc
            raise

        cfg = getattr(model, "config", None)
        loaded_rev = getattr(cfg, "_commit_hash", None)
        proc_rev = getattr(processor, "_commit_hash", None)
        for source_label, actual_rev in (("model.config._commit_hash", loaded_rev), ("processor._commit_hash", proc_rev)):
            if actual_rev is not None and str(actual_rev) != self.requested_revision:
                raise DeskError(
                    "MODEL_REVISION_MISMATCH",
                    f"REFUSED: qwen3-vl {source_label} resolved to {actual_rev!r}, expected pinned revision "
                    f"{self.requested_revision!r}",
                )

        model = model.eval().to(self.device)
        loaded_id = getattr(cfg, "_name_or_path", None) or self.model_id
        self.drafter_id = str(loaded_id)
        self.revision = str(loaded_rev or self.requested_revision)
        self.torch = torch
        self.processor = processor
        self.model = model

    def draft(self, image_paths: list[str]) -> list[str]:
        if not isinstance(image_paths, list) or any(not isinstance(p, str) for p in image_paths):
            raise TypeError("drafter.draft() accepts a list[str] of image file paths only")
        from dataset_desk import backends

        total = len(image_paths)
        if not image_paths:
            self.last_raw_outputs = []
            backends._record_draft_heartbeat(self.name, phase="done", drafted=0, total=0)
            return []
        backends._record_draft_heartbeat(self.name, phase="loading_model", drafted=0, total=total)
        self._ensure_model()
        backends._record_draft_heartbeat(self.name, phase="drafting", drafted=0, total=total)

        from PIL import Image

        out: list[str] = []
        raw_batch: list[str] = []
        for idx, p in enumerate(image_paths):
            backends._maybe_stall_for_test(idx + 1)
            with Image.open(p) as im:
                rgb = im.convert("RGB")
            messages = [{
                "role": "user",
                "content": [
                    {"type": "image", "image": rgb},
                    {"type": "text", "text": self.prompt},
                ],
            }]
            if hasattr(self.processor, "apply_chat_template"):
                chat_text = self.processor.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            else:
                chat_text = self.prompt
            inputs = self.processor(text=[chat_text], images=[rgb], padding=True, return_tensors="pt").to(self.device)
            with self.torch.no_grad():
                gen_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                )
            raw_text = str(self.processor.batch_decode(gen_ids, skip_special_tokens=False)[0])
            in_ids = inputs.get("input_ids") if isinstance(inputs, dict) else getattr(inputs, "input_ids", None)
            trimmed_ids = gen_ids
            if in_ids is not None and hasattr(gen_ids, "shape") and hasattr(in_ids, "shape"):
                if len(gen_ids.shape) == 2 and len(in_ids.shape) == 2 and gen_ids.shape[1] >= in_ids.shape[1]:
                    trimmed_ids = [row[in_ids.shape[1]:] for row in gen_ids]
            clean_text = str(self.processor.batch_decode(trimmed_ids, skip_special_tokens=True)[0]).strip()
            self.raw_outputs[p] = raw_text
            raw_batch.append(raw_text)
            out.append(clean_text)
            backends._record_draft_heartbeat(self.name, phase="drafting", drafted=idx + 1, total=total, last_path=p)
        self.last_raw_outputs = raw_batch
        backends._record_draft_heartbeat(self.name, phase="done", drafted=total, total=total)
        return out


def make_drafter(
    name: str | None | object = _UNSET_DRAFTER,
    device: str = "cpu",
    threads: int = 4,
    grant: str | None = None,
    *,
    prompt: str | None = None,
    revision: str | None = None,
    vram_budget: int = 26624,
    wait: float = 0.0,
):
    from dataset_desk import backends

    resolved_name = DEFAULT_DRAFTER if name is _UNSET_DRAFTER else name
    if resolved_name in ("none", "", None):
        return None
    backends.check_device(device, grant)
    backends.cap_threads(threads)
    if resolved_name == "fake":
        return FakeDrafter(prompt=prompt)
    if resolved_name in ("plain-sight", "florence2"):
        ps_kw: dict = {
            "device": device,
            "threads": threads,
            "prompt": prompt,
            "vram_budget": vram_budget,
            "wait": wait,
        }
        if revision is not None:
            ps_kw["revision"] = revision
        drafter = PlainSightDrafter(**ps_kw)
    elif resolved_name == "qwen3-vl":
        qv_kw: dict = {
            "device": device,
            "threads": threads,
            "prompt": prompt,
            "vram_budget": vram_budget,
            "wait": wait,
        }
        if revision is not None:
            qv_kw["revision"] = revision
        drafter = Qwen3VLDrafter(**qv_kw)
    else:
        raise DeskError(
            "INPUT_UNKNOWN_DRAFTER",
            f"unknown drafter {resolved_name!r}: plain-sight, qwen3-vl, fake, or none",
        )
    if device != "cpu" and backends._can_probe_vram():
        backends.check_vram(device, drafter.vram_mib, vram_budget=vram_budget, wait=wait, name=drafter.name)
        drafter._vram_checked = True
    return drafter
