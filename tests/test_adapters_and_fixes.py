#!/usr/bin/env python3
"""
Regression and feature verification test suite for documented P0/P1 issues and
optimizations (`BUG-07`, `BUG-08`, `BUG-09`, `BUG-11`/`OPT-03`, `OPT-01`, `OPT-02`, `OPT-04`).
"""

import json
import re
import shutil
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from argon_harness.adapters import (
    CppAdapter,
    DiagnosticCompactor,
    FallbackAdapter,
    PythonAdapter,
    RustAdapter,
)
from argon_harness.engine import ExecutionEngine
from argon_harness.normalizer import normalize_for_cache
from argon_harness.server import MCP_TOOLS
from argon_harness.source_window import adaptive_radius

TOKEN_PATTERN = re.compile(
    r"[ ]{2,8}|\r?\n|->|::|==|!=|<=|>=|&&|\|\||//|\*\*|\+=|-=|\*=|/=|=>"
    r"|[A-Za-z_][A-Za-z0-9_]{0,11}|[0-9]{1,3}|[^\sA-Za-z0-9_]|[ \t]+"
)


def _est_tokens(text: str) -> int:
    return len(TOKEN_PATTERN.findall(text)) if text else 0


class TestAdaptersAndFixes(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.workdir = Path(self.tmp_dir.name).resolve()
        self.engine = ExecutionEngine(initial_cwd=self.workdir)
        self.py = sys.executable

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    # ------------------------------------------------------------------
    # BUG-07: Multi-line pretty-printed GCC JSON parsing & source context
    # ------------------------------------------------------------------
    @unittest.skipUnless(shutil.which("g++"), "g++ toolchain not available")
    def test_bug07_cpp_multiline_pretty_json_real_gpp(self) -> None:
        src_dir = self.workdir / "src"
        src_dir.mkdir()
        (src_dir / "broken.cpp").write_text(
            textwrap.dedent(
                """\
                #include <string>
                #include <vector>

                int compute(const std::vector<int>& v) {
                    v.clear();
                    std::string s = 12345;
                    int x = nullptr;
                    return s.missing_method() + x;
                }
                """
            ),
            encoding="utf-8",
        )
        out = self.engine.execute("g++ -std=c++17 -fsyntax-only src/broken.cpp", max_errors=2)
        self.assertIn("[EXIT: 1]", out)
        self.assertIn("[STRUCTURED DIAGNOSTICS: Showing 2 of", out)
        self.assertIn("ERR[C/C++]", out)
        self.assertIn("Source Context:", out)
        self.assertIn("downstream cascade errors suppressed", out)
        self.assertNotIn("--- STDERR ---", out)
        self.assertNotIn("SNIPPED", out)

    def test_bug07_cpp_multi_array_and_workspace_origin_fallback(self) -> None:
        cpp_file = self.workdir / "spatial.cpp"
        cpp_file.write_text(
            textwrap.dedent(
                """\
                #include <map>
                struct Key { int x; };
                void insert_key() {
                    std::map<Key, int> m;
                    m[Key{1}] = 42;
                }
                """
            ),
            encoding="utf-8",
        )
        # Pretty-printed multi-line GCC JSON where primary location is in a system header
        # and child note points back to workspace file `spatial.cpp:5`, followed by linker error.
        pretty_payload = (
            json.dumps(
                [
                    {
                        "kind": "error",
                        "message": "no match for 'operator<' (operand types are 'const Key' and 'const Key')",
                        "locations": [
                            {
                                "caret": {
                                    "file": "C:/Tools/C++/gcc/include/c++/15.2.0/bits/stl_function.h",
                                    "line": 405,
                                    "column": 20,
                                }
                            }
                        ],
                        "children": [
                            {
                                "kind": "note",
                                "message": "there are 5 candidates",
                                "locations": [],
                            },
                            {
                                "kind": "note",
                                "message": "required from here",
                                "locations": [
                                    {
                                        "caret": {
                                            "file": str(cpp_file),
                                            "line": 5,
                                            "column": 6,
                                        }
                                    }
                                ],
                            },
                        ],
                    }
                ],
                indent=2,
            )
            + "\ncollect2: error: ld returned 1 exit status\n"
        )
        adapter = CppAdapter()
        self.assertTrue(adapter.can_handle("custom_build.sh", "", pretty_payload))
        compacted = adapter.compact("", pretty_payload, self.workdir, max_errors=3)
        self.assertIsNotNone(compacted)
        assert compacted is not None
        self.assertIn("[STRUCTURED DIAGNOSTICS: Showing 1 of 1 root errors]", compacted)
        self.assertIn("Origin : Triggered at spatial.cpp:5", compacted)
        self.assertIn(">>    5 |     m[Key{1}] = 42;", compacted)
        self.assertIn("collect2: error: ld returned 1 exit status", compacted)
        self.assertNotIn("there are 5 candidates", compacted)

    # ------------------------------------------------------------------
    # BUG-08: Clean g++ builds (EXIT: 0) strip empty `[]` JSON arrays
    # ------------------------------------------------------------------
    @unittest.skipUnless(shutil.which("g++"), "g++ toolchain not available")
    def test_bug08_clean_gpp_strips_empty_json_array(self) -> None:
        ok_cpp = self.workdir / "ok.cpp"
        ok_cpp.write_text("int add(int a, int b) { return a + b; }\n", encoding="utf-8")
        out = self.engine.execute("g++ -std=c++17 -fsyntax-only ok.cpp")
        self.assertIn("[EXIT: 0]", out)
        self.assertIn("SUCCESS", out)
        self.assertFalse(out.rstrip().endswith("[]"), f"Unexpected trailing [] in: {out!r}")

    def test_bug08_preserves_legitimate_stdout_empty_list(self) -> None:
        out = self.engine.execute(f'"{self.py}" -c "print([])"')
        self.assertIn("[EXIT: 0]", out)
        self.assertTrue(out.rstrip().endswith("[]"))

    # ------------------------------------------------------------------
    # BUG-09: FallbackAdapter surfaces critical lines from snipped middle
    # ------------------------------------------------------------------
    def test_bug09_fallback_middle_snip_surfaces_critical_errors(self) -> None:
        head_noise = "\n".join(
            f"[INFO] Initializing shard worker #{i:02d} config=default_profile_v2 cache=warm status=READY"
            for i in range(1, 28)
        )
        middle_lines = "\n".join(
            [
                "[INFO] Diagnostics check: 0 errors found in preflight",
                "[CONFIG_FATAL] Missing shader cache manifest for target_tier=2 (code=E_MANIFEST_404)",
                "[ERROR] Secondary downstream bind failed on socket worker",
                "[CRITICAL] Cluster quorum lost during bootstrap",
            ]
        )
        tail_noise = "\n".join(
            f"[WARN] Draining downstream worker queue #{i:02d}: peer channel closed cleanly after upstream abort"
            for i in range(1, 45)
        )
        raw_out = f"{head_noise}\n{middle_lines}\n{tail_noise}"

        fb = FallbackAdapter()
        compacted = fb.compact(raw_out, "", self.workdir, max_errors=2)
        self.assertIn("SNIPPED", compacted)
        self.assertIn("Surfaced 2 critical line(s) from middle", compacted)
        # Priority 1 (FATAL + CRITICAL) must be surfaced ahead of Priority 2 (ERROR)
        self.assertIn("[CONFIG_FATAL] Missing shader cache manifest", compacted)
        self.assertIn("[CRITICAL] Cluster quorum lost", compacted)
        self.assertNotIn("0 errors found in preflight", compacted)
        self.assertNotIn("Secondary downstream bind failed", compacted)
        # Accurate line number prefix present
        self.assertRegex(compacted, r"L\d+:\s+\[CONFIG_FATAL\]")

    # ------------------------------------------------------------------
    # BUG-11 / OPT-03: Rust panic thread ID scrubbing & loop detection
    # ------------------------------------------------------------------
    def test_bug11_opt03_rust_panic_tid_scrubbing_and_loop_detection(self) -> None:
        p1 = "thread 'tests::test_total_momentum_weighted' (32872) panicked at src\\lib.rs:63:9:"
        p2 = "thread 'tests::test_total_momentum_weighted' (91405) panicked at src\\lib.rs:63:9:"
        n1 = normalize_for_cache(p1)
        n2 = normalize_for_cache(p2)
        self.assertEqual(n1, n2)
        self.assertIn("([TID])", n1)

        # Verify consecutive runs with different random Rust panic thread IDs trigger loop detection
        fake_rust = self.workdir / "rust_panic_sim.py"
        fake_rust.write_text(
            textwrap.dedent(
                """\
                import random, sys
                tid = random.randint(10000, 99999)
                print(f"thread 'tests::test_momentum' ({tid}) panicked at src/lib.rs:42:9:")
                print("assertion `left == right` failed")
                print("test result: FAILED. 0 passed; 1 failed; finished in 0.01s")
                sys.exit(101)
                """
            ),
            encoding="utf-8",
        )
        run1 = self.engine.execute(f'"{self.py}" "{fake_rust}"', lang="rust")
        self.assertNotIn("[CRITICAL LOOP DETECTED", run1)
        self.assertIn("([TID])", run1)

        run2 = self.engine.execute(f'"{self.py}" "{fake_rust}"', lang="rust")
        self.assertIn("[CRITICAL LOOP DETECTED", run2)

    # ------------------------------------------------------------------
    # OPT-01: Short-output passthrough & compact framing
    # ------------------------------------------------------------------
    def test_opt01_short_output_passthrough_and_compact_framing(self) -> None:
        out = self.engine.execute(f'"{self.py}" -c "import sys; print(\'bad flag\'); sys.exit(2)"')
        self.assertIn("[EXIT: 2]", out)
        self.assertIn("bad flag", out)
        self.assertNotIn("--- STDOUT ---", out)
        self.assertNotIn("[Raw log", out)
        # Raw log must still be written to disk for inspect_raw_log
        self.assertIn("bad flag", self.engine.inspect_raw_log(grep_pattern="bad flag"))

        # Single-frame Python unittest error omits caret noise and redundant Details block
        tfile = self.workdir / "test_single.py"
        tfile.write_text(
            textwrap.dedent(
                """\
                import unittest
                class T(unittest.TestCase):
                    def test_one(self):
                        self.assertEqual(2 + 2, 5)
                if __name__ == "__main__":
                    unittest.main()
                """
            ),
            encoding="utf-8",
        )
        ut_out = self.engine.execute(f'"{self.py}" -m unittest test_single')
        self.assertIn("ERR[PYTHON]", ut_out)
        self.assertIn("AssertionError: 4 != 5", ut_out)
        self.assertIn("Source Context:", ut_out)
        self.assertNotIn("~~~~", ut_out)
        self.assertNotIn("  Details:", ut_out)
        self.assertNotIn("[Raw log", ut_out)

    # ------------------------------------------------------------------
    # OPT-02: Slim SKILL.md & MCP tool schema upfront token budget
    # ------------------------------------------------------------------
    def test_opt02_slim_skill_and_tool_schemas_token_budget(self) -> None:
        skill_text = (PROJECT_ROOT / "SKILL.md").read_text(encoding="utf-8")
        exec_schema = json.dumps(MCP_TOOLS[0])
        inspect_schema = json.dumps(MCP_TOOLS[1])

        skill_toks = _est_tokens(skill_text)
        exec_toks = _est_tokens(exec_schema)
        inspect_toks = _est_tokens(inspect_schema)

        # Previously: SKILL.md = 903 tokens, exec_bounded = 365 (1,268 total)
        self.assertLessEqual(skill_toks, 350, f"SKILL.md too verbose: {skill_toks} tokens")
        self.assertLessEqual(exec_toks, 250, f"exec_bounded schema too verbose: {exec_toks} tokens")
        self.assertLessEqual(
            skill_toks + exec_toks,
            550,
            f"Upfront tax too high: {skill_toks + exec_toks} tokens",
        )
        self.assertLessEqual(inspect_toks, 130)

        # Contract fields must remain intact
        props = MCP_TOOLS[0]["inputSchema"]["properties"]
        self.assertEqual(set(props.keys()), {"command", "workdir", "max_errors", "timeout", "lang"})
        self.assertEqual(props["lang"]["enum"], ["auto", "rust", "cpp", "python", "raw"])
        self.assertEqual(MCP_TOOLS[0]["inputSchema"]["required"], ["command"])

    # ------------------------------------------------------------------
    # OPT-04: Adaptive source window radius (+/-4 single, +/-2 cascade)
    # ------------------------------------------------------------------
    def test_opt04_adaptive_source_window_radius(self) -> None:
        self.assertEqual(adaptive_radius(1), 4)
        self.assertEqual(adaptive_radius(2), 2)
        self.assertEqual(adaptive_radius(10), 2)

        # Create a 15-line source file to verify exact line span for single vs multi error
        lines = [f"line_{i} = {i}" for i in range(1, 16)]
        py_src = self.workdir / "mod.py"
        py_src.write_text("\n".join(lines) + "\n", encoding="utf-8")

        single_tb = (
            "Traceback (most recent call last):\n"
            f'  File "{py_src}", line 8, in <module>\n'
            "    line_8 = 8\n"
            "ValueError: single_err\n"
        )
        py_adapter = PythonAdapter()
        single_out = py_adapter.compact("", single_tb, self.workdir, max_errors=3)
        assert single_out is not None
        # radius=4 around line 8 -> lines 4..12 inclusive
        self.assertIn("     4 | line_4 = 4", single_out)
        self.assertIn(">>    8 | line_8 = 8", single_out)
        self.assertIn("    12 | line_12 = 12", single_out)
        self.assertNotIn("     3 | line_3 = 3", single_out)
        self.assertNotIn("    13 | line_13 = 13", single_out)

        # Multi-error cascade -> radius=2 around line 8 -> lines 6..10 inclusive
        cpp_src = self.workdir / "multi.cpp"
        cpp_src.write_text("\n".join(f"int v{i} = {i};" for i in range(1, 16)) + "\n", encoding="utf-8")
        cpp_single = CppAdapter().compact(
            "", f"{cpp_src.name}:8:1: error: single cpp err\n", self.workdir, max_errors=3
        )
        cpp_multi = CppAdapter().compact(
            "",
            f"{cpp_src.name}:8:1: error: err 1\n{cpp_src.name}:9:1: error: err 2\n",
            self.workdir,
            max_errors=3,
        )
        assert cpp_single is not None and cpp_multi is not None
        self.assertIn("     4 | int v4 = 4;", cpp_single)
        self.assertIn("    12 | int v12 = 12;", cpp_single)
        self.assertNotIn("     4 | int v4 = 4;", cpp_multi)
        self.assertIn("     6 | int v6 = 6;", cpp_multi)
        self.assertIn("    10 | int v10 = 10;", cpp_multi)

        # RustAdapter single vs multi adaptive radius
        rs_src = self.workdir / "lib.rs"
        rs_src.write_text("\n".join(f"let v{i} = {i};" for i in range(1, 16)) + "\n", encoding="utf-8")
        rs_single = RustAdapter().compact(
            "", "error[E0308]: single\n  --> lib.rs:8:5\n", self.workdir, max_errors=3
        )
        rs_multi = RustAdapter().compact(
            "",
            "error[E0308]: e1\n  --> lib.rs:8:5\nerror[E0308]: e2\n  --> lib.rs:9:5\n",
            self.workdir,
            max_errors=3,
        )
        assert rs_single is not None and rs_multi is not None
        self.assertIn("     4 | let v4 = 4;", rs_single)
        self.assertIn("    12 | let v12 = 12;", rs_single)
        self.assertNotIn("     4 | let v4 = 4;", rs_multi)
        self.assertIn("     6 | let v6 = 6;", rs_multi)


if __name__ == "__main__":
    unittest.main()
