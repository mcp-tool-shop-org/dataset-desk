"""Per-project caption rules, JSON line mapping, and frozen stopword loading."""

from __future__ import annotations

import hashlib
import json
import json.decoder
import os
import re
from dataclasses import dataclass
from typing import Any

from dataset_desk.errors import DeskError

STOPWORDS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stopwords.txt")
CAPTION_RULES_FILENAME = "caption-rules.json"
KNOWN_MULTIMODAL_POOLS = frozenset({"rustline", "tallow-fen", "salt-road", "hesperia"})
_JSON_PRIM_RE = re.compile(r"(?:true|false|null|-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)")


def _skip_ws(raw_text: str, idx: int) -> int:
    n = len(raw_text)
    while idx < n and raw_text[idx] in " \t\r\n":
        idx += 1
    return idx


def _line_at(raw_text: str, idx: int) -> int:
    return raw_text.count("\n", 0, idx) + 1


def _read_object_key(
    raw_text: str,
    idx: int,
    parent_path: tuple[str | int, ...],
    lines: dict[tuple[str | int, ...], int],
) -> tuple[int, tuple[str | int, ...] | None]:
    n = len(raw_text)
    if idx >= n or raw_text[idx] != '"':
        return idx, None
    key_line = _line_at(raw_text, idx)
    try:
        key, next_idx = json.decoder.scanstring(raw_text, idx + 1)
    except (json.JSONDecodeError, ValueError):
        return n, None
    sub_path = (*parent_path, key)
    lines[sub_path] = key_line
    next_idx = _skip_ws(raw_text, next_idx)
    if next_idx < n and raw_text[next_idx] == ":":
        next_idx += 1
    return next_idx, sub_path


def _advance_object_frame(
    raw_text: str,
    idx: int,
    parent_path: tuple[str | int, ...],
    stack: list[tuple[str, tuple[str | int, ...], int]],
    lines: dict[tuple[str | int, ...], int],
) -> tuple[int, tuple[str | int, ...], bool]:
    n = len(raw_text)
    if idx < n and raw_text[idx] == ",":
        next_idx, sub_path = _read_object_key(raw_text, _skip_ws(raw_text, idx + 1), parent_path, lines)
        if sub_path is not None:
            return next_idx, sub_path, True
        stack.clear()
        return n, parent_path, True
    if idx < n and raw_text[idx] == "}":
        stack.pop()
        return idx + 1, parent_path, False
    stack.clear()
    return n, parent_path, True


def _advance_array_frame(
    raw_text: str,
    idx: int,
    parent_path: tuple[str | int, ...],
    elem_i: int,
    stack: list[tuple[str, tuple[str | int, ...], int]],
    lines: dict[tuple[str | int, ...], int],
) -> tuple[int, tuple[str | int, ...], bool]:
    n = len(raw_text)
    if idx < n and raw_text[idx] == ",":
        next_idx = _skip_ws(raw_text, idx + 1)
        if next_idx >= n:
            stack.clear()
            return next_idx, parent_path, True
        next_i = elem_i + 1
        elem_path = (*parent_path, next_i)
        lines[elem_path] = _line_at(raw_text, next_idx)
        stack[-1] = ("[", parent_path, next_i)
        return next_idx, elem_path, True
    if idx < n and raw_text[idx] == "]":
        stack.pop()
        return idx + 1, parent_path, False
    stack.clear()
    return n, parent_path, True


def _advance_json_stack(
    raw_text: str,
    idx: int,
    cur_path: tuple[str | int, ...],
    stack: list[tuple[str, tuple[str | int, ...], int]],
    lines: dict[tuple[str | int, ...], int],
) -> tuple[int, tuple[str | int, ...]]:
    while stack:
        kind, parent_path, elem_i = stack[-1]
        idx = _skip_ws(raw_text, idx)
        if kind == "{":
            idx, cur_path, stop = _advance_object_frame(raw_text, idx, parent_path, stack, lines)
        else:
            idx, cur_path, stop = _advance_array_frame(raw_text, idx, parent_path, elem_i, stack, lines)
        if stop:
            break
    return idx, cur_path


def _json_line_map(raw_text: str) -> dict[tuple[str | int, ...], int]:
    """Walk valid JSON text iteratively and record 1-based line numbers for every object key and array element."""
    lines: dict[tuple[str | int, ...], int] = {}
    n = len(raw_text)
    if n == 0:
        return lines

    stack: list[tuple[str, tuple[str | int, ...], int]] = []
    idx = _skip_ws(raw_text, 0)
    cur_path: tuple[str | int, ...] = ()

    while idx < n:
        idx = _skip_ws(raw_text, idx)
        if idx >= n:
            break
        lines.setdefault(cur_path, _line_at(raw_text, idx))
        ch = raw_text[idx]
        if ch == "{":
            next_idx = _skip_ws(raw_text, idx + 1)
            if next_idx < n and raw_text[next_idx] == "}":
                idx = next_idx + 1
            else:
                idx, sub_path = _read_object_key(raw_text, next_idx, cur_path, lines)
                if sub_path is None:
                    break
                stack.append(("{", cur_path, 0))
                cur_path = sub_path
                continue
        elif ch == "[":
            next_idx = _skip_ws(raw_text, idx + 1)
            if next_idx < n and raw_text[next_idx] == "]":
                idx = next_idx + 1
            else:
                if next_idx >= n:
                    break
                elem_path = (*cur_path, 0)
                lines[elem_path] = _line_at(raw_text, next_idx)
                stack.append(("[", cur_path, 0))
                cur_path = elem_path
                idx = next_idx
                continue
        elif ch == '"':
            try:
                _, idx = json.decoder.scanstring(raw_text, idx + 1)
            except (json.JSONDecodeError, ValueError):
                break
        else:
            m = _JSON_PRIM_RE.match(raw_text, idx)
            idx = m.end() if m else idx + 1

        idx, cur_path = _advance_json_stack(raw_text, idx, cur_path, stack, lines)
        if not stack:
            break

    return lines


@dataclass(frozen=True)
class ClassCaptionRule:
    """Per-class required terms and banned words from project config, with 1-based line numbers."""

    name: str
    required_terms: tuple[str, ...]
    term_lines: tuple[int, ...]
    banned_words: tuple[str, ...]
    line: int = 1


@dataclass(frozen=True)
class CaptionRules:
    """Per-project caption rules loaded from `caption-rules.json` (or `--caption-config`)."""

    config_label: str
    prefix: str
    prefix_line: int
    drafter: str | None
    drafter_line: int
    drafter_prompt: str | None
    drafter_prompt_line: int
    class_field: str | None
    class_pattern: str | None
    compiled_pattern: re.Pattern[str] | None
    backdrop_text: str
    backdrop_field: str | None
    backdrop_required: bool
    backdrop_banned_words: tuple[str, ...]
    backdrop_line: int
    global_banned_words: tuple[str, ...]
    classes: dict[str, ClassCaptionRule]
    multimodal_pool: str | None = None
    multimodal_pool_line: int = 1

    def _lookup_dot_field(self, raw_record: dict, field_path: str | None) -> str:
        if not field_path or not isinstance(raw_record, dict):
            return ""
        cur: Any = raw_record
        for part in field_path.split("."):
            if isinstance(cur, dict) and part in cur:
                cur = cur[part]
            else:
                cur = None
                break
        if cur is None and field_path in raw_record:
            cur = raw_record[field_path]
        return cur.strip() if isinstance(cur, str) else ""

    def resolve_class(self, raw_record: dict, asset_path: str = "") -> str | None:
        if self.class_field:
            val = self._lookup_dot_field(raw_record, self.class_field)
            if val:
                return val
        if self.compiled_pattern is not None and asset_path:
            norm_asset = asset_path.replace("\\", "/")
            m = self.compiled_pattern.search(norm_asset) or self.compiled_pattern.search(os.path.basename(norm_asset))
            if m is not None:
                if "class" in m.groupdict() and m.group("class"):
                    return str(m.group("class")).strip()
                if m.lastindex:
                    return str(m.group(1)).strip()
                return str(m.group(0)).strip()
        return None

    def resolve_backdrop(
        self,
        raw_record: dict,
        record_file: str,
        *,
        record_writer: str | None = None,
    ) -> tuple[str, str | None]:
        if self.backdrop_field:
            rec_val = self._lookup_dot_field(raw_record, self.backdrop_field)
            if rec_val:
                return rec_val, (record_writer or f"record:{record_file}")
        if self.backdrop_text:
            return self.backdrop_text, f"config:{self.config_label}:{self.backdrop_line}"
        return "", None

    def required_terms_for_class(self, cls_name: str | None) -> list[tuple[str, int]]:
        if not cls_name or cls_name not in self.classes:
            return []
        rule = self.classes[cls_name]
        return list(zip(rule.required_terms, rule.term_lines, strict=True))

    def banned_words_for_class(self, cls_name: str | None) -> list[str]:
        out: list[str] = []
        seen: set[str] = set()
        sources: list[tuple[str, ...]] = [self.global_banned_words, self.backdrop_banned_words]
        if cls_name and cls_name in self.classes:
            sources.append(self.classes[cls_name].banned_words)
        for seq in sources:
            for item in seq:
                key = item.lower().strip()
                if key and key not in seen:
                    seen.add(key)
                    out.append(item.strip())
        return out


def _config_display_label(config_path: str, project: str | None) -> str:
    abs_cfg = os.path.abspath(config_path)
    if project:
        abs_proj = os.path.abspath(project)
        try:
            if os.path.commonpath([abs_proj, abs_cfg]) == abs_proj:
                return os.path.relpath(abs_cfg, abs_proj).replace("\\", "/")
        except ValueError:
            pass
    return os.path.basename(abs_cfg)


def _as_str_tuple(val: Any, label: str) -> tuple[str, ...]:
    if val is None:
        return ()
    if not isinstance(val, list) or any(not isinstance(x, str) for x in val):
        raise DeskError("INPUT_BAD_ARGUMENT", f"caption config {label} must be a list of strings")
    return tuple(x.strip() for x in val if x.strip())


def _parse_optional_str(doc: dict, key: str, config_label: str, *, strip: bool = True) -> str | None:
    raw = doc.get(key)
    if raw is not None and not isinstance(raw, str):
        raise DeskError("INPUT_BAD_ARGUMENT", f"caption config {config_label!r} {key!r} must be a string")
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip() if strip else raw
    return cleaned if cleaned else None


def _parse_multimodal_pool(doc: dict, config_label: str) -> str | None:
    pool_raw = _parse_optional_str(doc, "multimodal_pool", config_label)
    if pool_raw is None:
        return None
    norm_pool = pool_raw.lower()
    if norm_pool not in KNOWN_MULTIMODAL_POOLS:
        raise DeskError(
            "INPUT_BAD_ARGUMENT",
            f"caption config {config_label!r} has unknown 'multimodal_pool' {doc.get('multimodal_pool')!r}; "
            f"expected one of {sorted(KNOWN_MULTIMODAL_POOLS)}",
        )
    return norm_pool


def _parse_class_pattern(doc: dict, config_label: str) -> tuple[str | None, re.Pattern[str] | None]:
    class_pattern = _parse_optional_str(doc, "class_pattern", config_label, strip=False)
    if class_pattern is None:
        return None, None
    try:
        return class_pattern, re.compile(class_pattern)
    except re.error as err:
        raise DeskError(
            "INPUT_BAD_ARGUMENT",
            f"caption config {config_label!r} has invalid 'class_pattern' regex: {err}",
            cause=err,
        ) from err


def _parse_backdrop_config(
    doc: dict,
    lmap: dict[tuple[str | int, ...], int],
    config_label: str,
) -> tuple[str, str | None, bool, tuple[str, ...], int]:
    b_raw = doc.get("backdrop")
    backdrop_line = lmap.get(("backdrop",), 1)
    if b_raw is None:
        return "", None, False, (), backdrop_line
    if isinstance(b_raw, str):
        return b_raw.strip(), None, False, (), backdrop_line
    if not isinstance(b_raw, dict):
        raise DeskError("INPUT_BAD_ARGUMENT", f"caption config {config_label!r} 'backdrop' must be a string or object")
    bt = b_raw.get("text")
    if bt is not None and not isinstance(bt, str):
        raise DeskError("INPUT_BAD_ARGUMENT", f"caption config {config_label!r} 'backdrop.text' must be a string")
    backdrop_text = bt.strip() if isinstance(bt, str) else ""
    if "text" in b_raw:
        backdrop_line = lmap.get(("backdrop", "text"), backdrop_line)
    bf = b_raw.get("field")
    if bf is not None and not isinstance(bf, str):
        raise DeskError("INPUT_BAD_ARGUMENT", f"caption config {config_label!r} 'backdrop.field' must be a string")
    backdrop_field = bf.strip() if isinstance(bf, str) and bf.strip() else None
    backdrop_required = bool(b_raw.get("required", False))
    backdrop_banned = _as_str_tuple(b_raw.get("banned_words"), "'backdrop.banned_words'")
    return backdrop_text, backdrop_field, backdrop_required, backdrop_banned, backdrop_line


def _parse_class_rules(
    doc: dict,
    lmap: dict[tuple[str | int, ...], int],
    config_label: str,
) -> dict[str, ClassCaptionRule]:
    classes_raw = doc.get("classes") or {}
    if not isinstance(classes_raw, dict):
        raise DeskError("INPUT_BAD_ARGUMENT", f"caption config {config_label!r} 'classes' must be an object")
    classes: dict[str, ClassCaptionRule] = {}
    for cls_name, cls_body in classes_raw.items():
        if not isinstance(cls_body, dict):
            raise DeskError("INPUT_BAD_ARGUMENT", f"caption config {config_label!r} class {cls_name!r} must be an object")
        req_raw = cls_body.get("required_terms")
        req_list_raw = req_raw if req_raw is not None else []
        if not isinstance(req_list_raw, list) or any(not isinstance(x, str) for x in req_list_raw):
            raise DeskError(
                "INPUT_BAD_ARGUMENT",
                f"caption config {config_label!r} class {cls_name!r} 'required_terms' must be a list of strings",
            )
        cls_line = lmap.get(("classes", cls_name, "required_terms"), lmap.get(("classes", cls_name), 1))
        req_terms: list[str] = []
        term_lines: list[int] = []
        for idx, t in enumerate(req_list_raw):
            if t.strip():
                req_terms.append(t.strip())
                term_lines.append(lmap.get(("classes", cls_name, "required_terms", idx), cls_line))
        ban_terms = _as_str_tuple(cls_body.get("banned_words"), f"class {cls_name!r} 'banned_words'")
        classes[str(cls_name)] = ClassCaptionRule(
            name=str(cls_name),
            required_terms=tuple(req_terms),
            term_lines=tuple(term_lines),
            banned_words=ban_terms,
            line=cls_line,
        )
    return classes


def _build_caption_rules(
    doc: dict,
    *,
    line_map: dict[tuple[str | int, ...], int] | None = None,
    config_label: str = CAPTION_RULES_FILENAME,
) -> CaptionRules:
    if not isinstance(doc, dict):
        raise DeskError("INPUT_BAD_ARGUMENT", f"caption config {config_label!r} must be a JSON object")
    lmap = line_map or {}
    multimodal_pool = _parse_multimodal_pool(doc, config_label)
    prefix_raw = doc.get("prefix")
    if prefix_raw is None and multimodal_pool is not None:
        prefix = ""
    elif isinstance(prefix_raw, str) and prefix_raw.strip():
        prefix = prefix_raw.strip()
    else:
        raise DeskError(
            "INPUT_BAD_ARGUMENT",
            f"caption config {config_label!r} must define a non-empty string 'prefix'",
        )

    drafter = _parse_optional_str(doc, "drafter", config_label)
    drafter_prompt = _parse_optional_str(doc, "drafter_prompt", config_label)
    class_field = _parse_optional_str(doc, "class_field", config_label)
    class_pattern, compiled_pat = _parse_class_pattern(doc, config_label)
    backdrop_text, backdrop_field, backdrop_required, backdrop_banned, backdrop_line = _parse_backdrop_config(
        doc, lmap, config_label
    )
    global_banned = _as_str_tuple(doc.get("banned_words"), "'banned_words'")
    classes = _parse_class_rules(doc, lmap, config_label)

    return CaptionRules(
        config_label=config_label,
        prefix=prefix,
        prefix_line=lmap.get(("prefix",), 1),
        drafter=drafter,
        drafter_line=lmap.get(("drafter",), 1),
        drafter_prompt=drafter_prompt,
        drafter_prompt_line=lmap.get(("drafter_prompt",), 1),
        class_field=class_field,
        class_pattern=class_pattern,
        compiled_pattern=compiled_pat,
        backdrop_text=backdrop_text,
        backdrop_field=backdrop_field,
        backdrop_required=backdrop_required,
        backdrop_banned_words=backdrop_banned,
        backdrop_line=backdrop_line,
        global_banned_words=global_banned,
        classes=classes,
        multimodal_pool=multimodal_pool,
        multimodal_pool_line=lmap.get(("multimodal_pool",), 1),
    )


def load_caption_rules(project: str | None = None, config_path: str | None = None) -> CaptionRules | None:
    """Load per-project caption rules from `--caption-config` or `<project>/caption-rules.json` when present."""
    target: str | None = None
    explicit = config_path is not None and config_path != ""
    if explicit:
        target = os.path.abspath(str(config_path))
        if not os.path.isfile(target):
            raise DeskError("INPUT_BAD_ARGUMENT", f"caption config file not found: {target}")
    elif project:
        cand = os.path.join(project, CAPTION_RULES_FILENAME)
        if os.path.isfile(cand):
            target = cand
    if target is None:
        return None
    try:
        with open(target, encoding="utf-8") as f:
            raw_text = f.read()
        doc = json.loads(raw_text)
    except (OSError, json.JSONDecodeError, UnicodeDecodeError, RecursionError) as err:
        raise DeskError("INPUT_BAD_ARGUMENT", f"cannot parse caption config {target!r}: {err}", cause=err) from err
    line_map = _json_line_map(raw_text)
    label = _config_display_label(target, project)
    return _build_caption_rules(doc, line_map=line_map, config_label=label)


def coerce_caption_rules(
    rules: CaptionRules | dict | str | None,
    *,
    project: str | None = None,
) -> CaptionRules | None:
    if rules is None or isinstance(rules, CaptionRules):
        return rules
    if isinstance(rules, str):
        return load_caption_rules(project=project, config_path=rules)
    if isinstance(rules, dict):
        return _build_caption_rules(rules, config_label=CAPTION_RULES_FILENAME)
    raise DeskError("INPUT_BAD_ARGUMENT", f"unsupported caption_rules type: {type(rules).__name__}")


def stopwords_sha256(path: str = STOPWORDS_PATH) -> str:
    """Return the SHA-256 hex digest of the committed stopword list (with LF line endings normalized)."""
    with open(path, "rb") as f:
        raw = f.read().replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def load_stopwords(path: str = STOPWORDS_PATH) -> frozenset[str]:
    """Load the frozen stopword set from stopwords.txt."""
    with open(path, encoding="utf-8") as f:
        return frozenset(line.strip().lower() for line in f if line.strip() and not line.startswith("#"))


STOPWORDS: frozenset[str] = load_stopwords()
STOPWORDS_SHA256: str = stopwords_sha256()
