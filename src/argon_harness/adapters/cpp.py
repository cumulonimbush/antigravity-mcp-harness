"""
C/C++ diagnostic adapter supporting single-line & pretty-printed multi-line GCC JSON
(`-fdiagnostics-format=json`) as well as standard GCC, Clang, and MSVC text diagnostics
(including inside CMake/Make/Ninja/pip builds).
"""

import json
import re
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from ..normalizer import normalize_for_cache
from ..source_window import adaptive_radius, fetch_source_window
from .base import DiagnosticAdapter

# Only GCC/G++ support `-fdiagnostics-format=json`; Clang rejects it!
GCC_ONLY_CMD_REGEX = re.compile(r"^(gcc|g\+\+)(?=\s|$)")
INFO_ONLY_FLAGS_REGEX = re.compile(r"(?:^|\s)(?:--version|-v|-dumpmachine|-E|--help)\b")

# Standard GCC/Clang text diagnostic: <file>:<line>:(<col>:)? (fatal )?error: <msg>
GCC_CLANG_TEXT_REGEX = re.compile(
    r"^[ \t]*(?P<file>(?:[a-zA-Z]:)?[^:\s\n][^:\n]*):(?P<line>\d+):(?:(?P<col>\d+):)?\s*(?P<kind>fatal error|error):\s*(?P<msg>.+)$",
    re.MULTILINE,
)

# Standard MSVC text diagnostic: <file>(<line>[,<col>]): (fatal )?error [Cxxxx]: <msg>
MSVC_TEXT_REGEX = re.compile(
    r"^[ \t]*(?P<file>(?:[a-zA-Z]:)?[^(\s\n][^(\n]*)\((?P<line>\d+)(?:,(?P<col>\d+))?\)\s*:\s*(?P<kind>fatal error|error)\s*(?P<code>[A-Z]+\d+)?\s*:\s*(?P<msg>.+)$",
    re.MULTILINE,
)

NOISY_NOTE_PREFIXES = (
    "candidate",
    "there are ",
    "template argument deduction",
    "is not derived from",
    "mismatched types",
    "in expansion of",
)


class CppAdapter(DiagnosticAdapter):
    name = "cpp"

    def prepare_command(self, command: str) -> str:
        cmd = command.strip()
        if (
            GCC_ONLY_CMD_REGEX.search(cmd)
            and "-fdiagnostics-format" not in cmd
            and not INFO_ONLY_FLAGS_REGEX.search(cmd)
        ):
            return GCC_ONLY_CMD_REGEX.sub(r"\1 -fdiagnostics-format=json", cmd, count=1)
        return command

    def can_handle(self, command: str, raw_stdout: str, raw_stderr: str) -> bool:
        cmd = command.strip()
        if re.match(r"^(gcc|g\+\+|clang|clang\+\+|cl(?:\.exe)?|cmake|make|ninja)(?=\s|$)", cmd, re.IGNORECASE):
            return True
        combined = raw_stdout + "\n" + raw_stderr
        if GCC_CLANG_TEXT_REGEX.search(combined) or MSVC_TEXT_REGEX.search(combined):
            return True
        if "[" in combined and '"kind"' in combined and '"locations"' in combined:
            return True
        return False

    def compact(
        self,
        raw_stdout: str,
        raw_stderr: str,
        cwd: Path,
        max_errors: int,
    ) -> Optional[str]:
        max_errors = max(1, int(max_errors))
        combined_text = raw_stdout + "\n" + raw_stderr
        json_records: List[Dict[str, Any]] = []
        text_records: List[Tuple[str, int, int, str, str]] = []
        linker_events: List[str] = []
        total_errors = 0

        # 1. Parse multi-line pretty-printed or single-line GCC JSON diagnostic arrays
        consumed_spans: List[Tuple[int, int]] = []
        if "[" in combined_text and '"kind"' in combined_text and '"locations"' in combined_text:
            for start_idx, end_idx, items in self._iter_gcc_json_arrays(combined_text):
                consumed_spans.append((start_idx, end_idx))
                for item in items:
                    if isinstance(item, dict) and item.get("kind") in ("error", "fatal error"):
                        total_errors += 1
                        if len(json_records) < max_errors:
                            json_records.append(item)

        # Build non-JSON residual text for linker events & text fallback
        residual_text = self._strip_spans(combined_text, consumed_spans) if consumed_spans else combined_text

        for line in residual_text.splitlines():
            s = line.strip()
            if not s:
                continue
            low = s.lower()
            if any(
                k in low
                for k in ("undefined reference", "ld returned", "collect2: error", "lnk20", "lnk11")
            ):
                if len(linker_events) < 12:
                    linker_events.append(normalize_for_cache(s))

        # 2. If no JSON diagnostics were emitted, parse GCC/Clang/MSVC text diagnostics
        if total_errors == 0:
            for match in GCC_CLANG_TEXT_REGEX.finditer(residual_text):
                file_name = match.group("file").strip()
                line_num = int(match.group("line"))
                col_num = int(match.group("col") or 0)
                main_msg = normalize_for_cache(match.group("msg"))
                total_errors += 1
                if len(text_records) < max_errors:
                    text_records.append((file_name, line_num, col_num, main_msg, "C/C++"))

            for match in MSVC_TEXT_REGEX.finditer(residual_text):
                file_name = match.group("file").strip()
                line_num = int(match.group("line"))
                col_num = int(match.group("col") or 0)
                code = match.group("code") or "C/C++"
                main_msg = normalize_for_cache(match.group("msg"))
                total_errors += 1
                if len(text_records) < max_errors:
                    text_records.append((file_name, line_num, col_num, main_msg, code))

        radius = adaptive_radius(total_errors)
        compacted_errors: List[str] = []

        if json_records:
            for item in json_records:
                formatted = self._format_gcc_json(item, cwd, radius=radius)
                if formatted:
                    compacted_errors.append(formatted)
        elif text_records:
            for file_name, line_num, col_num, main_msg, tag in text_records:
                compacted_errors.append(
                    self._format_text_error(
                        file_name, line_num, col_num, main_msg, cwd, tag=tag, radius=radius
                    )
                )

        out: List[str] = []
        if compacted_errors:
            out.append(
                f"[STRUCTURED DIAGNOSTICS: Showing {len(compacted_errors)} of {total_errors} root errors]"
            )
            out.extend(compacted_errors)
            if total_errors > max_errors:
                out.append(f"... (+{total_errors - max_errors} downstream cascade errors suppressed)")

        if linker_events:
            out.append("[RUNTIME / LINKER / ASSERTION EVENTS]")
            out.extend(linker_events)

        if not out:
            return None

        return "\n\n".join(out)

    @staticmethod
    def _iter_gcc_json_arrays(text: str) -> Iterator[Tuple[int, int, List[Any]]]:
        """Yield `(start, end, list_obj)` for each JSON diagnostic array in `text`."""
        decoder = json.JSONDecoder()
        pos = 0
        length = len(text)
        while pos < length:
            idx = text.find("[", pos)
            if idx == -1:
                break
            # Quick lookahead: a GCC JSON diagnostic array starts with `[` followed by whitespace then `{` or `]`
            next_idx = idx + 1
            while next_idx < length and text[next_idx] in " \t\r\n":
                next_idx += 1
            if next_idx >= length or text[next_idx] not in ("{", "]"):
                pos = idx + 1
                continue
            try:
                obj, end_idx = decoder.raw_decode(text, idx)
            except json.JSONDecodeError:
                pos = idx + 1
                continue
            if isinstance(obj, list):
                yield idx, end_idx, obj
                pos = end_idx
            else:
                pos = idx + 1

    @staticmethod
    def _strip_spans(text: str, spans: List[Tuple[int, int]]) -> str:
        parts: List[str] = []
        last = 0
        for start, end in spans:
            if start > last:
                parts.append(text[last:start])
            last = max(last, end)
        if last < len(text):
            parts.append(text[last:])
        return "\n".join(parts)

    @staticmethod
    def _is_in_workspace(file_path: str, cwd: Path) -> bool:
        if not file_path or file_path.startswith("<"):
            return False
        try:
            cwd_resolved = cwd.resolve()
            cand = Path(file_path)
            target = cand.resolve() if cand.is_absolute() else (cwd_resolved / cand).resolve()
            return target.is_file() and target.is_relative_to(cwd_resolved)
        except Exception:
            return False

    @staticmethod
    def _relativize(file_path: str, cwd: Path) -> str:
        if not file_path or file_path.startswith("<"):
            return file_path
        try:
            cwd_resolved = cwd.resolve()
            cand = Path(file_path)
            target = cand.resolve() if cand.is_absolute() else (cwd_resolved / cand).resolve()
            if target.is_relative_to(cwd_resolved):
                return str(target.relative_to(cwd_resolved)).replace("\\", "/")
        except Exception:
            pass
        return file_path.replace("\\", "/")

    def _format_text_error(
        self,
        file_name: str,
        line_num: int,
        col_num: int,
        main_msg: str,
        cwd: Path,
        tag: str = "C/C++",
        radius: int = 2,
    ) -> str:
        display_file = self._relativize(file_name, cwd)
        res = [f"ERR[{tag}] {display_file}:{line_num}:{col_num} -> {main_msg}"]
        src_win = fetch_source_window(file_name, line_num, cwd, radius=radius)
        if src_win:
            res.append(f"  Source Context:\n{src_win}")
        return "\n".join(res)

    def _format_gcc_json(
        self, diag: Dict[str, Any], cwd: Path, radius: int = 2
    ) -> Optional[str]:
        if diag.get("kind") not in ("error", "fatal error"):
            return None

        main_msg = normalize_for_cache(diag.get("message", ""))
        locs = diag.get("locations", [])
        file_name, line_num, col_num = "unknown", 0, 0
        if locs and isinstance(locs[0], dict):
            caret = locs[0].get("caret", {}) or {}
            file_name = caret.get("file", "unknown")
            line_num = int(caret.get("line", 0) or 0)
            col_num = int(caret.get("column", 0) or 0)

        origin_note: Optional[str] = None
        origin_loc: Optional[Tuple[str, int]] = None
        fix_hint: Optional[str] = None

        for child in diag.get("children", []):
            if not isinstance(child, dict):
                continue
            c_msg_raw = child.get("message", "") or ""
            c_msg_low = c_msg_raw.strip().lower()
            c_locs = child.get("locations", [])
            if c_locs and isinstance(c_locs[0], dict):
                c_caret = c_locs[0].get("caret", {}) or {}
                c_file = c_caret.get("file", "")
                c_line = int(c_caret.get("line", 0) or 0)
                if c_file and c_line > 0:
                    in_ws = self._is_in_workspace(c_file, cwd)
                    if origin_loc is None and in_ws:
                        origin_loc = (c_file, c_line)
                        origin_note = f"Triggered at {self._relativize(c_file, cwd)}:{c_line}"
                    elif (
                        origin_note is None
                        and not c_file.startswith("/usr/")
                        and ("instantiation" in c_msg_low or "required from" in c_msg_low)
                    ):
                        origin_note = f"Triggered at {self._relativize(c_file, cwd)}:{c_line}"

            if (
                fix_hint is None
                and child.get("kind") == "note"
                and c_msg_low
                and not any(p in c_msg_low for p in NOISY_NOTE_PREFIXES)
            ):
                fix_hint = normalize_for_cache(c_msg_raw)

        display_file = self._relativize(file_name, cwd)
        res = [f"ERR[C/C++] {display_file}:{line_num}:{col_num} -> {main_msg}"]
        if origin_note:
            res.append(f"  Origin : {origin_note}")
        if fix_hint:
            res.append(f"  Note   : {fix_hint}")

        src_win = fetch_source_window(file_name, line_num, cwd, radius=radius)
        if not src_win and origin_loc is not None:
            src_win = fetch_source_window(origin_loc[0], origin_loc[1], cwd, radius=radius)
        if src_win:
            res.append(f"  Source Context:\n{src_win}")

        return "\n".join(res)
