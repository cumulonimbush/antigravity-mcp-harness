"""
Fallback diagnostic compactor using generic block pruning, middle-snip critical
error scanning, and head/tail truncation.
"""

import re
from pathlib import Path
from typing import List, Tuple

from ..normalizer import normalize_for_cache
from .base import DiagnosticAdapter

FALLBACK_SPLIT_REGEX = re.compile(
    r"(?=\n(?:error\[E\d+\]|error:|fatal error:|FAILED |FAIL: |ERROR: |Traceback \(most recent call last\):|panicked at))"
)

HIGH_SEVERITY_REGEX = re.compile(
    r"(?<![A-Za-z])(?:FATAL|CRITICAL|PANIC|SEGFAULT)(?![A-Za-z])",
    re.IGNORECASE,
)
MED_SEVERITY_REGEX = re.compile(
    r"(?<![A-Za-z])(?:ERROR|EXCEPTION|FAILED)(?![A-Za-z])",
    re.IGNORECASE,
)
BENIGN_ZERO_REGEX = re.compile(
    r"\b(?:0|no)\s+(?:errors?|failures?|fatals?)\b|\berrors?\s*[:=]\s*0\b",
    re.IGNORECASE,
)

SHORT_PASSTHROUGH_CHARS = 450
HEAD_CHARS = 1400
TAIL_CHARS = 800
MAX_SURFACED_LINE_CHARS = 220


class FallbackAdapter(DiagnosticAdapter):
    name = "fallback"

    def can_handle(self, command: str, raw_stdout: str, raw_stderr: str) -> bool:
        return True

    def compact(
        self,
        raw_stdout: str,
        raw_stderr: str,
        cwd: Path,
        max_errors: int,
        max_chars: int = 2400,
    ) -> str:
        max_errors = max(1, int(max_errors))
        err_s = raw_stderr.strip()
        out_s = raw_stdout.strip()

        # OPT-01: Skip stream header framing for short single-stream outputs
        if (len(raw_stdout) + len(raw_stderr)) < SHORT_PASSTHROUGH_CHARS:
            if err_s and not out_s:
                return normalize_for_cache(err_s)
            if out_s and not err_s:
                return normalize_for_cache(out_s)

        parts: List[str] = []
        if err_s:
            parts.append(f"--- STDERR ---\n{err_s}")
        if out_s:
            parts.append(f"--- STDOUT ---\n{out_s}")
        combined = "\n".join(parts) if parts else "(no output)"
        norm = normalize_for_cache(combined)

        blocks = FALLBACK_SPLIT_REGEX.split("\n" + norm)
        if len(blocks) > max_errors + 1:
            kept = "".join(blocks[: max_errors + 1]).strip()
            norm = f"{kept}\n\n[... +{len(blocks) - (max_errors + 1)} error blocks pruned ...]"

        if len(norm) > max_chars:
            head_end = min(HEAD_CHARS, max_chars // 2)
            tail_start = max(head_end, len(norm) - TAIL_CHARS)
            surfaced = self._scan_snipped_middle(norm, head_end, tail_start, max_errors)
            if surfaced:
                marker = (
                    f"[... SNIPPED (Use inspect_raw_log tool to query) "
                    f"— Surfaced {len(surfaced)} critical line(s) from middle ...]\n"
                    + "\n".join(surfaced)
                )
            else:
                marker = "[... SNIPPED (Use inspect_raw_log tool to query) ...]"
            return f"{norm[:head_end]}\n\n{marker}\n\n{norm[tail_start:]}"
        return norm

    @staticmethod
    def _scan_snipped_middle(
        norm: str, head_end: int, tail_start: int, max_errors: int
    ) -> List[str]:
        """Scan lines hidden between `head_end` and `tail_start` for critical failure keywords."""
        high_hits: List[Tuple[int, str]] = []
        med_hits: List[Tuple[int, str]] = []

        offset = 0
        for line_no, raw_line in enumerate(norm.splitlines(keepends=True), start=1):
            line_end = offset + len(raw_line)
            # Only inspect lines not completely visible in head or tail
            if line_end > head_end and offset < tail_start:
                s = raw_line.strip()
                if s and not BENIGN_ZERO_REGEX.search(s):
                    if HIGH_SEVERITY_REGEX.search(s):
                        high_hits.append((line_no, s))
                    elif MED_SEVERITY_REGEX.search(s):
                        med_hits.append((line_no, s))
            offset = line_end

        selected = (high_hits + med_hits)[:max_errors]
        selected.sort(key=lambda item: item[0])

        formatted: List[str] = []
        for line_no, text in selected:
            if len(text) > MAX_SURFACED_LINE_CHARS:
                text = text[:MAX_SURFACED_LINE_CHARS] + "..."
            formatted.append(f"  L{line_no}: {text}")
        return formatted
