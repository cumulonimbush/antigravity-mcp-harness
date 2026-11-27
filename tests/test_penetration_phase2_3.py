#!/usr/bin/env python3
"""
Phase 2 & 3 penetration, concurrency, native-crash, protocol fuzzing, and
polyglot stress test suite (`PT-11` .. `PT-18`) for `argon-mcp-harness`.
"""

import json
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from argon_harness.adapters import DiagnosticCompactor, PythonAdapter
from argon_harness.engine import ExecutionEngine, NATIVE_CRASH_CODES


class TestPenetrationPhase2And3(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.workdir = Path(self.tmp_dir.name).resolve()
        self.engine = ExecutionEngine(initial_cwd=self.workdir)
        self.py = sys.executable

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    # ------------------------------------------------------------------
    # PT-11: multiprocessing / ProcessPoolExecutor RemoteTraceback & BrokenProcessPool
    # ------------------------------------------------------------------
    def test_pt11_multiprocessing_remote_traceback_and_broken_pool(self) -> None:
        worker_script = self.workdir / "mp_crash.py"
        worker_script.write_text(
            textwrap.dedent(
                """\
                from concurrent.futures import ProcessPoolExecutor

                def worker_task(x):
                    return 100 / (x - x)

                if __name__ == "__main__":
                    with ProcessPoolExecutor(max_workers=1) as pool:
                        fut = pool.submit(worker_task, 5)
                        fut.result()
                """
            ),
            encoding="utf-8",
        )
        out = self.engine.execute(f'"{self.py}" "{worker_script}"', timeout_sec=30)
        self.assertIn("[EXIT: 1]", out)
        # Nested RemoteTraceback + main traceback must be grouped as 1 chained root error
        self.assertIn("[STRUCTURED DIAGNOSTICS: Showing 1 of 1 root errors]", out)
        self.assertIn("Chained Traceback #1", out)
        self.assertIn("ZeroDivisionError: division by zero", out)
        self.assertIn("mp_crash.py:", out)
        self.assertIn("Source Context:", out)

        # Also verify BrokenProcessPool does not leak stdlib frames as primary
        broken_script = self.workdir / "mp_broken.py"
        broken_script.write_text(
            textwrap.dedent(
                """\
                import os
                from concurrent.futures import ProcessPoolExecutor

                def abrupt_exit(_):
                    os._exit(99)

                if __name__ == "__main__":
                    with ProcessPoolExecutor(max_workers=1) as pool:
                        pool.submit(abrupt_exit, 1).result()
                """
            ),
            encoding="utf-8",
        )
        broken_out = self.engine.execute(f'"{self.py}" "{broken_script}"', timeout_sec=30)
        self.assertIn("BrokenProcessPool", broken_out)
        self.assertIn("mp_broken.py:9", broken_out)
        self.assertIn(">>    9 |         pool.submit(abrupt_exit, 1).result()", broken_out)

    # ------------------------------------------------------------------
    # PT-12: asyncio.TaskGroup ExceptionGroup vs unawaited coroutine RuntimeWarning
    # ------------------------------------------------------------------
    def test_pt12_asyncio_taskgroup_and_coroutine_warning_separation(self) -> None:
        # 1. Real subprocess emitting real CPython unawaited coroutine RuntimeWarning
        #    alongside an ExceptionGroup (no loopback sockets required in sandboxes).
        async_script = self.workdir / "async_tg_fail.py"
        async_script.write_text(
            textwrap.dedent(
                """\
                import gc

                async def never_awaited():
                    return 123

                def run_task_group():
                    _leaked = never_awaited()
                    del _leaked
                    gc.collect()
                    raise ExceptionGroup(
                        "unhandled errors in a TaskGroup",
                        [ValueError("task_alpha_boom"), TypeError("task_beta_boom")],
                    )

                run_task_group()
                """
            ),
            encoding="utf-8",
        )
        out = self.engine.execute(f'"{self.py}" -W always "{async_script}"')
        self.assertIn("[EXIT: 1]", out)
        self.assertIn("[STRUCTURED DIAGNOSTICS: Showing 1 of 1 root errors]", out)
        headline = next(line for line in out.splitlines() if line.startswith("ERR[PYTHON]"))
        self.assertNotIn("RuntimeWarning", headline)
        self.assertIn("ValueError: task_alpha_boom", out)
        self.assertNotIn("was never awaited", out)
        self.assertIn("async_tg_fail.py:10", out)
        self.assertIn("Source Context:", out)

        # 2. Verbatim asyncio.TaskGroup traceback with trailing RuntimeWarning at GC shutdown
        verbatim_tg_stderr = (
            "  + Exception Group Traceback (most recent call last):\n"
            f'  |   File "{async_script}", line 15, in <module>\n'
            "  |     run_task_group()\n"
            '  |   File "C:\\Tools\\Python3.14\\Lib\\asyncio\\taskgroups.py", line 145, in __aexit__\n'
            "  |     raise me from None\n"
            "  | ExceptionGroup: unhandled errors in a TaskGroup (1 sub-exception)\n"
            "  +-+---------------- 1 ----------------\n"
            "    | Traceback (most recent call last):\n"
            f'    |   File "{async_script}", line 10, in run_task_group\n'
            '    |     raise ValueError("task_alpha_boom")\n'
            "    | ValueError: task_alpha_boom\n"
            "    +------------------------------------\n"
            "sys:1: RuntimeWarning: coroutine 'never_awaited' was never awaited\n"
            "RuntimeWarning: Enable tracemalloc to get the object allocation traceback\n"
        )
        compacted = PythonAdapter().compact("", verbatim_tg_stderr, self.workdir, max_errors=3)
        self.assertIsNotNone(compacted)
        assert compacted is not None
        self.assertIn("ValueError: task_alpha_boom", compacted)
        self.assertNotIn("RuntimeWarning", compacted)
        self.assertNotIn("was never awaited", compacted)
        self.assertIn("async_tg_fail.py:10", compacted)

    # ------------------------------------------------------------------
    # PT-13: Deep RecursionError (direct & mutual recursion) compaction
    # ------------------------------------------------------------------
    def test_pt13_deep_recursion_error_compaction(self) -> None:
        rec_script = self.workdir / "deep_rec.py"
        rec_script.write_text(
            textwrap.dedent(
                """\
                def recurse(n):
                    return recurse(n + 1)

                recurse(0)
                """
            ),
            encoding="utf-8",
        )
        out = self.engine.execute(f'"{self.py}" "{rec_script}"')
        self.assertIn("[STRUCTURED DIAGNOSTICS: Showing 1 of 1 root errors]", out)
        self.assertIn("RecursionError: maximum recursion depth exceeded", out)
        self.assertIn("Previous line repeated", out)
        self.assertIn("deep_rec.py:2", out)
        self.assertIn(">>    2 |     return recurse(n + 1)", out)
        self.assertLess(len(out), 2500)

        # Mutual recursion (no Python built-in '[Previous line repeated]' line)
        mutual_script = self.workdir / "mutual_rec.py"
        mutual_script.write_text(
            textwrap.dedent(
                """\
                def ping(n):
                    return pong(n + 1)

                def pong(n):
                    return ping(n + 1)

                ping(0)
                """
            ),
            encoding="utf-8",
        )
        mut_out = self.engine.execute(f'"{self.py}" "{mutual_script}"')
        self.assertIn("RecursionError: maximum recursion depth exceeded", mut_out)
        self.assertIn("repeated recursion lines omitted", mut_out)
        self.assertIn("mutual_rec.py:", mut_out)
        self.assertIn("Source Context:", mut_out)
        self.assertLess(len(mut_out), 2500)

    # ------------------------------------------------------------------
    # PT-14: pytest parametrize (20 failing cases) & stdlib doctest
    # ------------------------------------------------------------------
    def test_pt14_pytest_parametrize_and_doctest(self) -> None:
        target = self.workdir / "test_param.py"
        target.write_text(
            textwrap.dedent(
                """\
                def check_value(val):
                    assert val > 100
                """
            ),
            encoding="utf-8",
        )
        # Build realistic 20-case pytest parametrize failure output (with underscores!)
        blocks = []
        for i in range(20):
            blocks.append(
                f"__________ test_compute[case_{i}-expected_{i * 2}] __________\n"
                f"test_param.py:2: in check_value\n"
                f"    assert val > 100\n"
                f"E   AssertionError: assert {i} > 100\n"
            )
        pytest_stdout = (
            "=================================== FAILURES ===================================\n"
            + "\n".join(blocks)
            + "\n=========================== short test summary info ============================\n"
            + "20 failed in 0.12s\n"
        )
        adapter = PythonAdapter()
        compacted = adapter.compact(pytest_stdout, "", self.workdir, max_errors=3)
        self.assertIsNotNone(compacted)
        assert compacted is not None
        self.assertIn("[STRUCTURED DIAGNOSTICS: Showing 3 of 20 root errors]", compacted)
        self.assertIn("... (+17 downstream cascade errors suppressed)", compacted)
        self.assertIn("test_compute[case_0-expected_0]", compacted)
        self.assertIn("test_compute[case_2-expected_4]", compacted)
        self.assertNotIn("test_compute[case_3-expected_6]", compacted)
        self.assertIn(">>    2 |     assert val > 100", compacted)

        # Real stdlib `python -m doctest` failure
        dt_file = self.workdir / "math_doc.py"
        dt_file.write_text(
            textwrap.dedent(
                '''\
                def double(x):
                    """Return 2 * x.

                    >>> double(3)
                    999
                    """
                    return x * 2
                '''
            ),
            encoding="utf-8",
        )
        dt_out = self.engine.execute(f'"{self.py}" -m doctest math_doc.py')
        self.assertIn("[EXIT: 1]", dt_out)
        self.assertIn("[STRUCTURED DIAGNOSTICS: Showing 1 of 1 root errors]", dt_out)
        self.assertIn("Doctest #1", dt_out)
        self.assertIn("Expected:", dt_out)
        self.assertIn("999", dt_out)
        self.assertIn("Source Context:", dt_out)
        self.assertIn("[TEST SUMMARY]", dt_out)

    # ------------------------------------------------------------------
    # PT-15: Native C-Extension Segfault / Access Violation & faulthandler
    # ------------------------------------------------------------------
    def test_pt15_native_crash_and_faulthandler(self) -> None:
        # Verify crash table covers both POSIX (-11/139) and Windows (0xC0000005)
        self.assertIn("SIGSEGV", NATIVE_CRASH_CODES[-11])
        self.assertIn("SIGSEGV", NATIVE_CRASH_CODES[139])
        self.assertIn("0xC0000005", NATIVE_CRASH_CODES[3221225477])
        self.assertIn("0xC0000005", NATIVE_CRASH_CODES[-1073741819])
        self.assertEqual(
            ExecutionEngine._detect_native_crash(3221225477, ""),
            "Access Violation (0xC0000005)",
        )
        self.assertEqual(
            ExecutionEngine._detect_native_crash(-11, ""),
            "SIGSEGV (Segmentation fault)",
        )

        crash_script = self.workdir / "segfault_sim.py"
        crash_script.write_text(
            textwrap.dedent(
                """\
                import faulthandler

                faulthandler.enable()

                def trigger_segfault():
                    faulthandler._sigsegv()

                trigger_segfault()
                """
            ),
            encoding="utf-8",
        )
        out = self.engine.execute(f'"{self.py}" "{crash_script}"', timeout_sec=15)
        self.assertIn("[NATIVE CRASH:", out)
        self.assertIn("Native Crash", out)
        self.assertIn("segfault_sim.py:6", out)
        self.assertIn(">>    6 |     faulthandler._sigsegv()", out)

    # ------------------------------------------------------------------
    # PT-16: JSON-RPC 2.0 Framing, Invalid UTF-8 & 1 MB Payload Fuzzing
    # ------------------------------------------------------------------
    def test_pt16_jsonrpc_framing_1mb_payload_and_invalid_utf8(self) -> None:
        entrypoint = PROJECT_ROOT / "argon_harness_mcp.py"
        proc = subprocess.Popen(
            [self.py, str(entrypoint)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            huge_str = "A" * 1_048_576  # 1 MiB payload
            chunks = [
                # 1. Invalid UTF-8 bytes
                b"\xff\xfe\xfd not utf8\n",
                # 2. Malformed JSON
                b"{broken_json: true\n",
                # 3. Non-dict JSON values
                b"[1, 2, 3]\n",
                b"null\n",
                # 4. Missing required `command` argument
                (
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": 10,
                            "method": "tools/call",
                            "params": {"name": "exec_bounded", "arguments": {}},
                        }
                    )
                    + "\n"
                ).encode("utf-8"),
                # 5. 1 MB valid JSON-RPC request (unknown method to avoid OS cmd-line limit)
                (
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": 11,
                            "method": "fuzz/huge",
                            "params": {"blob": huge_str},
                        }
                    )
                    + "\n"
                ).encode("utf-8"),
                # 6. Valid recovery request proving the server loop stayed alive!
                (
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": 12,
                            "method": "tools/call",
                            "params": {
                                "name": "exec_bounded",
                                "arguments": {
                                    "command": f'"{self.py}" -c "print(\'SURVIVED_FUZZ\')"',
                                    "workdir": str(self.workdir),
                                },
                            },
                        }
                    )
                    + "\n"
                ).encode("utf-8"),
            ]
            stdout_bytes, _ = proc.communicate(input=b"".join(chunks), timeout=20)
            lines = [l for l in stdout_bytes.decode("utf-8", errors="replace").splitlines() if l.strip()]
            responses = [json.loads(l) for l in lines]

            # Verify parse error (-32700), invalid request (-32600), missing command error,
            # 1 MB method-not-found (-32601), and final healthy tool execution!
            error_codes = [r["error"]["code"] for r in responses if "error" in r]
            self.assertIn(-32700, error_codes)
            self.assertIn(-32600, error_codes)
            self.assertIn(-32601, error_codes)

            by_id = {r.get("id"): r for r in responses if r.get("id") is not None}
            self.assertIn("Missing or non-string 'command'", by_id[10]["result"]["content"][0]["text"])
            self.assertEqual(by_id[11]["error"]["code"], -32601)
            self.assertIn("SURVIVED_FUZZ", by_id[12]["result"]["content"][0]["text"])
            self.assertEqual(proc.returncode, 0)
        finally:
            proc.kill()

    # ------------------------------------------------------------------
    # PT-17: Hybrid Python + Rust/C++/MSVC builds (pip install / maturin)
    # ------------------------------------------------------------------
    def test_pt17_hybrid_python_rust_cpp_builds(self) -> None:
        # 1. `maturin develop` emitting Windows-path rustc text error
        rs_file = self.workdir / "src" / "bindings.rs"
        rs_file.parent.mkdir(parents=True, exist_ok=True)
        rs_file.write_text("pub fn bad() -> i32 {\n    \"str\"\n}\n", encoding="utf-8")
        maturin_err = (
            "🍹 Building a mixed python/rust project\n"
            f"error[E0308]: mismatched types\n"
            f"  --> {rs_file}:2:5\n"
            "  |\n"
            '2 |     "str"\n'
            "  |     ^^^^^ expected `i32`, found `&str`\n"
        )
        compactor = DiagnosticCompactor(max_errors=3, cwd=self.workdir, lang="auto")
        rust_out = compactor.parse_and_compact("maturin develop", "", maturin_err)
        self.assertIn("ERR[E0308]", rust_out)
        self.assertIn('>>    2 |     "str"', rust_out)

        # 2. `pip install -e .` emitting indented gcc error + Python setuptools traceback
        c_file = self.workdir / "ext.c"
        c_file.write_text("int f(void) {\n    int x = undeclared_var;\n    return x;\n}\n", encoding="utf-8")
        pip_gcc_err = (
            "Building wheels for collected packages: myext\n"
            "  ext.c:2:13: error: 'undeclared_var' undeclared (first use in this function)\n"
            "Traceback (most recent call last):\n"
            '  File "setup.py", line 10, in <module>\n'
            "    setup()\n"
            "RuntimeError: build failed\n"
        )
        gcc_out = compactor.parse_and_compact("pip install -e .", "", pip_gcc_err)
        self.assertIn("ERR[C/C++] ext.c:2:13", gcc_out)
        self.assertIn(">>    2 |     int x = undeclared_var;", gcc_out)

        # 3. `pip install -e .` emitting MSVC cl.exe error
        msvc_err = (
            "  ext.c(2,13): error C2065: 'undeclared_var': undeclared identifier\n"
            "error: command 'cl.exe' failed with exit code 2\n"
        )
        msvc_out = compactor.parse_and_compact("pip install -e .", "", msvc_err)
        self.assertIn("ERR[C2065] ext.c:2:13", msvc_out)
        self.assertIn(">>    2 |     int x = undeclared_var;", msvc_out)

    # ------------------------------------------------------------------
    # PT-18: Read-Only workdir log fallback to `~/.gemini/logs/argon_last_run.log`
    # ------------------------------------------------------------------
    def test_pt18_readonly_workdir_log_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as fake_home_tmp:
            fake_home = Path(fake_home_tmp).resolve()
            ro_dir = self.workdir / "ro_workspace"
            ro_dir.mkdir()
            # Place a regular file at `.antigravity` so `mkdir('.antigravity/logs')` raises OSError
            (ro_dir / ".antigravity").write_text("blocker", encoding="utf-8")

            with mock.patch("argon_harness.engine.Path.home", return_value=fake_home):
                engine = ExecutionEngine(initial_cwd=ro_dir)
                out = engine.execute(f'"{self.py}" -c "print(\'RO_FALLBACK_OK\')"')
                self.assertIn("[EXIT: 0]", out)
                self.assertIn("RO_FALLBACK_OK", out)

                expected_fallback = fake_home / ".gemini" / "logs" / "argon_last_run.log"
                self.assertEqual(engine.last_log_file, expected_fallback)
                self.assertTrue(expected_fallback.is_file())
                self.assertIn("RO_FALLBACK_OK", engine.inspect_raw_log(grep_pattern="RO_FALLBACK_OK"))

                # Also verify write_text OSError fallback when resolve_log_file succeeds
                rw_dir = self.workdir / "write_fail_ws"
                rw_dir.mkdir()
                engine2 = ExecutionEngine(initial_cwd=rw_dir)
                orig_write_text = Path.write_text

                def _fail_primary_write(path_self: Path, *args, **kwargs):
                    if path_self.name == "last_run.log":
                        raise PermissionError("Read-only filesystem")
                    return orig_write_text(path_self, *args, **kwargs)

                with mock.patch.object(Path, "write_text", _fail_primary_write):
                    out2 = engine2.execute(f'"{self.py}" -c "print(\'WRITE_ERR_FALLBACK\')"')
                    self.assertIn("WRITE_ERR_FALLBACK", out2)
                    self.assertEqual(engine2.last_log_file, expected_fallback)
                    self.assertIn("WRITE_ERR_FALLBACK", engine2.inspect_raw_log(grep_pattern="WRITE_ERR_FALLBACK"))


if __name__ == "__main__":
    unittest.main()
