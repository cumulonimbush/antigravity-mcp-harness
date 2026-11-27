# Argon MCP Harness (`argon-mcp-harness`)

Zero-dependency Python 3.10+ Model Context Protocol (MCP) server over stdio (`JSON-RPC 2.0`) designed to protect **Antigravity / Gemini 4 Argon's cognitive budget and prefix cache** during terminal execution, compilation, and testing loops.

## Key Capabilities

1. **Bounded Execution (`exec_bounded`)**: Enforces deterministic timeouts (default 90s), kills runaway process trees cleanly on Windows (`taskkill /F /T` + Windows Job Objects) and POSIX (`os.killpg`), annotates native crashes (`SIGSEGV`, `0xC0000005`, etc.), and handles multiline Windows commands without `cmd.exe` truncation.
2. **Prefix-Cache Scrubbing (`normalizer.py`)**: Normalizes volatile tokens (ANSI escape sequences, ISO timestamps, hex memory addresses `0x...`, execution durations `0.001s`/`12ms`/`µs`/`ns`, `PID=...`, Rust panic thread IDs `([TID])`, and ephemeral temp paths) before returning text to the LLM.
3. **Output-Driven Polyglot Diagnostic Compaction (`adapters/`)**:
   - **Rust (`RustAdapter`)**: Injects `--message-format=json` into Cargo commands, parses `rustc` JSON and text errors (including Windows drive-letter paths inside `maturin`), extracts failed test stdout blocks, and injects adaptive source context windows (`+/-4` lines for 1 error, `+/-2` for cascades).
   - **C/C++ (`CppAdapter`)**: Injects `-fdiagnostics-format=json` only for direct `gcc`/`g++` calls (never breaking `clang`/`clang++`), parses both pretty-printed multi-line and single-line GCC JSON (with workspace-local template origin context) as well as GCC, Clang, and MSVC text diagnostics (including inside `cmake --build`, `make`, `ninja`, and `pip install`), and strips bare `[]` on clean `EXIT: 0` builds.
   - **Python (`PythonAdapter`)**: Compacts `unittest`, `pytest` (including parametrize with underscored IDs), `doctest`, chained/multiprocessing `RemoteTraceback`, `asyncio.TaskGroup` `ExceptionGroup` (stripping unawaited coroutine `RuntimeWarning` noise), deep `RecursionError`, `faulthandler` native crashes, and `SyntaxError`s with adaptive workspace source windows.
   - **Fallback (`FallbackAdapter`)**: Scans snipped middle slices (`1400..len-800`) to surface up to `max_errors` prioritized failure lines (`FATAL|CRITICAL|PANIC|SEGFAULT|ERROR|EXCEPTION|FAILED`) with line numbers, and skips stream headers for short single-stream outputs.
4. **Deterministic Loop Interruption (`engine.py`)**: Computes a SHA-256 hash of the cache-normalized diagnostic output and injects `[CRITICAL LOOP DETECTED]` if two consecutive failing runs produce identical diagnostics.
5. **On-Demand Raw Log Inspection (`inspect_raw_log`)**: Dynamically saves the full unpruned `stdout`/`stderr` to `<cwd>/.antigravity/logs/last_run.log` (with automatic fallback to `~/.gemini/logs/argon_last_run.log`) for regex/tail querying without spawning a shell.

---

## Empirical Token Benchmark Results

Evaluated via [run_token_benchmark.py](file:///c:/Workspace/Projects/argon-mcp-harness/benchmarks/run_token_benchmark.py) over live JSON-RPC 2.0 stdio (`argon_harness_mcp.py`) against an **un-mutated raw shell baseline** (no `--message-format=json`, `-fdiagnostics-format=json`, or `--tb=short` inflation). Full details are in [BENCHMARK_REPORT.md](file:///c:/Workspace/Projects/argon-mcp-harness/BENCHMARK_REPORT.md) and [results.json](file:///c:/Workspace/Projects/argon-mcp-harness/benchmarks/results.json).

- **Measured Upfront Overhead (`OPT-02`):** `SKILL.md` (`266` tokens) + `exec_bounded` schema (`224` tokens) = **`490` tokens** (`590` tokens with `inspect_raw_log`), down `-61.4%` from the `1,268`-token baseline.
- **Measured Per-Call Wrapper Tax:** `call_mcp_tool` JSON envelopes add **~3–33 tokens/call** over native `run_command`.

| ID | Scenario | Turns | Raw 1x Tok | Harness 1x Tok | 1x Saved | Cumul. Saved (Excl. Upfront) | Cumul. Saved (Incl. Upfront) |
| :---: | :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| **A** | Low-noise commands & 1 trivial Python bug | 3 | 653 | 536 | **+17.9%** | **+10.9%** | **-108.2%** |
| **B** | Python 18-test refactor cascade + retry loop | 4 | 7,626 | 3,192 | **+58.1%** | **+62.5%** | **+54.5%** |
| **C** | Rust (`cargo check` + `cargo test`) cascade | 3 | 4,687 | 2,070 | **+55.8%** | **+59.6%** | **+46.8%** |
| **D** | C++17 (`g++`) STL/const cascade | 2 | 8,827 | 812 | **+90.8%** | **+91.2%** | **+85.7%** |
| **E** | Fallback middle-snip `CONFIG_FATAL` surfacing | 1 | 2,070 | 824 | **+60.2%** | **+60.2%** | **+36.5%** |
| **ALL** | **Combined Suite Total** | **13** | **23,863** | **7,434** | **+68.8%** | **+69.6%** | **+58.4%** |

*(Cumulative session tokens count each turn $t$ across $(N - t + 1)$ model passes in an $N$-turn loop.)*

---

## Operational Guardrails

Enforced for workspace agents via [AGENTS.md](file:///c:/Workspace/Projects/argon-mcp-harness/AGENTS.md):
- Use `exec_bounded` for builds, test suites, long-running commands, and multi-turn error loops; skip it on trivial short checks (`--version`, `dir /b`, `git status`) in brief 1–2 turn sessions where the `490`-token upfront overhead isn't amortized.
- Never re-run a command just to inspect snipped output — query `<workdir>/.antigravity/logs/last_run.log` with `inspect_raw_log`.
- Halt repetitive tweaks immediately on `[CRITICAL LOOP DETECTED]`.

---

## Running Tests & Benchmarks

```powershell
# Full regression, E2E stdio, adapter fix, and penetration test suite (35 tests)
C:\Tools\Python3.14\python.exe -m unittest discover -s tests -v

# Re-run the 5-scenario token benchmark (updates benchmarks/results.json & BENCHMARK_REPORT.md)
C:\Tools\Python3.14\python.exe benchmarks/run_token_benchmark.py
```

### Test Suite Layout (`tests/`)
- [test_harness_e2e.py](file:///c:/Workspace/Projects/argon-mcp-harness/tests/test_harness_e2e.py) — Core v2.0 E2E & regression tests (`E2E-01`..`E2E-08`, 8 tests)
- [test_python_penetration.py](file:///c:/Workspace/Projects/argon-mcp-harness/tests/test_python_penetration.py) — Phase 1 Python penetration & stress tests (`PT-01`..`PT-10`, 10 tests)
- [test_adapters_and_fixes.py](file:///c:/Workspace/Projects/argon-mcp-harness/tests/test_adapters_and_fixes.py) — P0/P1 bug-fix & optimization regression tests (`BUG-07`..`BUG-09`, `BUG-11`/`OPT-03`, `OPT-01`, `OPT-02`, `OPT-04`, 9 tests)
- [test_penetration_phase2_3.py](file:///c:/Workspace/Projects/argon-mcp-harness/tests/test_penetration_phase2_3.py) — Phase 2 & 3 concurrency, native crash, JSON-RPC fuzzing, hybrid build, and RO fallback tests (`PT-11`..`PT-18`, 8 tests)

## Documentation Index

- [AGENTS.md](file:///c:/Workspace/Projects/argon-mcp-harness/AGENTS.md) — Directory-scoped agent policies and guardrails
- [KANBAN.md](file:///c:/Workspace/Projects/argon-mcp-harness/KANBAN.md) — Bug, optimization, and test-roadmap board
- [BENCHMARK_REPORT.md](file:///c:/Workspace/Projects/argon-mcp-harness/BENCHMARK_REPORT.md) — Full per-turn token benchmark data
- [PENETRATION_TESTING.md](file:///c:/Workspace/Projects/argon-mcp-harness/PENETRATION_TESTING.md) — Penetration & stress test records (`PT-01`..`PT-18`)
- [HANDOFF.md](file:///c:/Workspace/Projects/argon-mcp-harness/HANDOFF.md) — Architecture spec & v1.0->v2.0 migration notes

It's intended for personal use.
