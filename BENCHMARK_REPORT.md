# `argon-mcp-harness` Realistic Token-Usage Benchmark Report

> **Generated:** 2026-11-19 10:24 UTC  
> **Python Runtime:** `3.14.3`  
> **Tokenizer:** Deterministic BPE-approximation (`TOKEN_PATTERN`, ~3.3–3.8 chars/token on code & logs; exact char counts also reported)

---

## 1. Benchmark Methodology & Fairness Controls

This benchmark evaluates `argon-mcp-harness` over **real JSON-RPC 2.0 stdio** (`argon_harness_mcp.py`) against an **un-mutated Raw Shell baseline** (`subprocess.run` with `CARGO_TERM_COLOR=never` and no injected `--message-format=json` / `-fdiagnostics-format=json` / `--tb=short` flags).

To reflect true end-to-end token impact in an LLM coding loop, the accounting includes:
1. **1x Direct I/O Tokens**: Tool call arguments (`run_command` vs `call_mcp_tool`) + returned tool output.
2. **Cumulative Session Context Tokens**: In an $N$-turn loop, turn $t$ stays in conversation history for $(N - t + 1)$ model passes, weighting early-turn verbosity heavily.
3. **Fixed Upfront Harness Overhead**: Token cost of loading `SKILL.md` and MCP tool JSON schemas (`exec_bounded.json`, `inspect_raw_log.json`), reported **both with and without** upfront amortization.

### Measured Upfront Context Overhead

| Component | Chars | Est. Tokens | Notes |
| :--- | ---: | ---: | :--- |
| `SKILL.md` | 626 | 266 | Loaded when `/argon-mcp-harness` skill is activated |
| `exec_bounded.json` schema | 453 | 224 | Loaded once via MCP schema read |
| `inspect_raw_log.json` schema | 217 | 100 | Loaded when raw log inspection is needed |
| **Total Upfront (`exec_bounded` + Skill)** | 1,079 | **490** | Charged per turn in uncached/cumulative session comparison |
| **Total Upfront (Full MCP + Skill)** | 1,296 | **590** | When `inspect_raw_log` is also loaded |

---

## 2. Executive Summary Across All 5 Scenarios

| ID | Scenario | Turns | Raw 1x Tok | Harness 1x Tok | 1x Saved | Raw Cumul. Tok | Harness Cumul. (No Upfront) | Cumul. Saved (No Upfront) | Harness Cumul. (With Upfront) | Cumul. Saved (With Upfront) |
| :---: | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **A** | Everyday Low-Noise Commands & Trivial 1-Bug Fix | 3 | 653 | 536 | **+17.9%** | 1,234 | 1,099 | **+10.9%** | 2,569 | **-108.2%** |
| **B** | Multi-Turn Python Package Refactor & 18-Test Cascade + Loop Detection | 4 | 7,626 | 3,192 | **+58.1%** | 24,569 | 9,226 | **+62.5%** | 11,186 | **+54.5%** |
| **C** | Rust Crate Refactor with Cascading `rustc` Type/Trait Errors | 3 | 4,687 | 2,070 | **+55.8%** | 11,469 | 4,628 | **+59.6%** | 6,098 | **+46.8%** |
| **D** | C++17 (`g++`) STL Template & Const-Correctness Cascade | 2 | 8,827 | 812 | **+90.8%** | 17,577 | 1,539 | **+91.2%** | 2,519 | **+85.7%** |
| **E** | Fallback Snip Blind-Spot Requiring `inspect_raw_log` Follow-Up | 1 | 2,070 | 824 | **+60.2%** | 2,070 | 824 | **+60.2%** | 1,314 | **+36.5%** |
| **ALL** | **Combined Suite Total** | **13** | **23,863** | **7,434** | **+68.8%** | **56,919** | **17,316** | **+69.6%** | **23,686** | **+58.4%** |

> **Note on Upfront Cost:** In scenarios where `SKILL.md` + `exec_bounded.json` (~490 tokens) are paid once and stay pinned across $N$ turns, small 2–3 turn tasks with tiny raw logs will show negative net savings once upfront schema/skill overhead is included.

---

## 3. Per-Scenario Turn-by-Turn Breakdown

### Scenario A: Everyday Low-Noise Commands & Trivial 1-Bug Fix
- **Category:** Python (Simple / Low-Noise)
- **1x Characters:** Raw `1,175` chars vs Harness `1,285` chars
- **1x Tokens (Call + Output):** Raw `653` vs Harness `536` (**+117 tokens / +17.9%**)
- **Cumulative Context Tokens (excl. upfront):** Raw `1,234` vs Harness `1,099` (**+135 tokens / +10.9%**)
- **Cumulative Context Tokens (incl. upfront):** Harness `2,569` (**-1,335 tokens / -108.2%**)

| Turn | Step | Tool | Raw Call+Out (Tok) | Harness Call+Out (Tok) | Delta (Tok) | Raw Chars | Harness Chars | Notes |
| :---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| 1 | Workspace status / version check | `exec_bounded` | 92 (67+25) | 132 (100+32) | -40 | 204 | 312 | Short status command: harness framing adds tokens. |
| 2 | Single trivial test failure (1/4 fails) | `exec_bounded` | 397 (61+336) | 299 (66+233) | +98 | 701 | 734 | Single short AssertionError: source window + headers rival raw. |
| 3 | Clean 4-test pass (EXIT 0) | `exec_bounded` | 164 (63+101) | 105 (66+39) | +59 | 270 | 239 | Clean pass. |

### Scenario B: Multi-Turn Python Package Refactor & 18-Test Cascade + Loop Detection
- **Category:** Python (Medium Multi-File)
- **1x Characters:** Raw `20,580` chars vs Harness `9,114` chars
- **1x Tokens (Call + Output):** Raw `7,626` vs Harness `3,192` (**+4,434 tokens / +58.1%**)
- **Cumulative Context Tokens (excl. upfront):** Raw `24,569` vs Harness `9,226` (**+15,343 tokens / +62.5%**)
- **Cumulative Context Tokens (incl. upfront):** Harness `11,186` (**+13,383 tokens / +54.5%**)

| Turn | Step | Tool | Raw Call+Out (Tok) | Harness Call+Out (Tok) | Delta (Tok) | Raw Chars | Harness Chars | Notes |
| :---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| 1 | Broken refactor (9/18 unittest failures) | `exec_bounded` | 4,212 (67+4145) | 1,166 (100+1066) | +3,046 | 10,373 | 3,063 | 9 failures pruned to max_errors=3 with workspace source context. |
| 2 | Partial fix (3/18 failures remain) | `exec_bounded` | 1,435 (71+1364) | 829 (70+759) | +606 | 4,072 | 2,349 | 3 edge-case failures remain. |
| 3 | Identical retry (duration volatility & loop check) | `exec_bounded` | 1,437 (73+1364) | 878 (70+808) | +559 | 4,071 | 2,489 | Tests prefix-cache normalization and [CRITICAL LOOP DETECTED]. |
| 4 | Clean 18-test pass (EXIT 0) | `exec_bounded` | 542 (69+473) | 319 (70+249) | +223 | 2,064 | 1,213 | Verbose unittest -v passing lines collapsed to tail/summary. |

**Scenario Extra Checks:**
- `harness_loop_banner_triggered`: `True`
- `turn2_vs_turn3_loop_banner_tokens`: `49`
- `harness_t3_preview`: `[EXIT: 1] [CWD: argon_bench_b_pgv0920p]
[CRITICAL LOOP DETECTED: Identical diagnostic output twice in a row. Do NOT repeat minor syntax tweaks. Re-evaluate core types/lifetimes.]

... [+2150 chars]`

### Scenario C: Rust Crate Refactor with Cascading `rustc` Type/Trait Errors
- **Category:** Rust (`cargo check` / `cargo test`)
- **1x Characters:** Raw `11,562` chars vs Harness `5,542` chars
- **1x Tokens (Call + Output):** Raw `4,687` vs Harness `2,070` (**+2,617 tokens / +55.8%**)
- **Cumulative Context Tokens (excl. upfront):** Raw `11,469` vs Harness `4,628` (**+6,841 tokens / +59.6%**)
- **Cumulative Context Tokens (incl. upfront):** Harness `6,098` (**+5,371 tokens / +46.8%**)

| Turn | Step | Tool | Raw Call+Out (Tok) | Harness Call+Out (Tok) | Delta (Tok) | Raw Chars | Harness Chars | Notes |
| :---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| 1 | Cascading rustc errors (cargo check) | `exec_bounded` | 2,646 (44+2602) | 732 (77+655) | +1,914 | 5,663 | 1,571 | Real cargo check: raw text vs --message-format=json compacted to 3 errors. |
| 2 | Failing cargo test (2 panics + stdout noise) | `exec_bounded` | 1,490 (44+1446) | 1,094 (47+1047) | +396 | 4,313 | 3,333 | RustAdapter extracts panics & failed test stdout tail. |
| 3 | Passing cargo test (EXIT 0) | `exec_bounded` | 551 (44+507) | 244 (47+197) | +307 | 1,586 | 638 | Clean cargo test run. |

**Scenario Extra Checks:**
- `turn1_structured_diagnostics`: `True`
- `turn1_source_context_injected`: `True`
- `turn2_failed_test_stdout_extracted`: `True`

### Scenario D: C++17 (`g++`) STL Template & Const-Correctness Cascade
- **Category:** C++ (`g++`)
- **1x Characters:** Raw `21,425` chars vs Harness `2,039` chars
- **1x Tokens (Call + Output):** Raw `8,827` vs Harness `812` (**+8,015 tokens / +90.8%**)
- **Cumulative Context Tokens (excl. upfront):** Raw `17,577` vs Harness `1,539` (**+16,038 tokens / +91.2%**)
- **Cumulative Context Tokens (incl. upfront):** Harness `2,519` (**+15,058 tokens / +85.7%**)

| Turn | Step | Tool | Raw Call+Out (Tok) | Harness Call+Out (Tok) | Delta (Tok) | Raw Chars | Harness Chars | Notes |
| :---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| 1 | GCC STL template & const cascade | `exec_bounded` | 8,750 (69+8681) | 727 (99+628) | +8,023 | 21,244 | 1,835 | CppAdapter parsed multi-line GCC JSON & pruned cascade with source context. |
| 2 | Clean C++17 build (EXIT 0) | `exec_bounded` | 77 (71+6) | 85 (69+16) | -8 | 181 | 204 | Clean g++ build (`[]` stripped cleanly). |

**Scenario Extra Checks:**
- `cpp_adapter_structured_diagnostics_used`: `True`
- `cpp_adapter_source_context_injected`: `True`
- `fell_back_to_fallback_adapter`: `False`
- `clean_build_emits_empty_json_array`: `False`

### Scenario E: Fallback Snip Blind-Spot Requiring `inspect_raw_log` Follow-Up
- **Category:** Generic CLI / FallbackAdapter
- **1x Characters:** Raw `6,591` chars vs Harness `2,517` chars
- **1x Tokens (Call + Output):** Raw `2,070` vs Harness `824` (**+1,246 tokens / +60.2%**)
- **Cumulative Context Tokens (excl. upfront):** Raw `2,070` vs Harness `824` (**+1,246 tokens / +60.2%**)
- **Cumulative Context Tokens (incl. upfront):** Harness `1,314` (**+756 tokens / +36.5%**)

| Turn | Step | Tool | Raw Call+Out (Tok) | Harness Call+Out (Tok) | Delta (Tok) | Raw Chars | Harness Chars | Notes |
| :---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| 1 | Build runner fails with middle CONFIG_FATAL | `exec_bounded` | 2,070 (59+2011) | 824 (94+730) | +1,246 | 6,591 | 2,517 | FallbackAdapter surfaced middle CONFIG_FATAL on Turn 1 (no inspect_raw_log needed). |

**Scenario Extra Checks:**
- `config_fatal_surfaced_in_turn1_harness`: `True`
- `config_fatal_hidden_in_turn1_harness`: `False`
- `inspect_raw_log_needed`: `False`
- `config_fatal_found_by_inspect`: `False`

---

## 4. Break-Even Analysis & Candid Assessment

### Break-Even Math
- **Fixed upfront cost (`SKILL.md` + `exec_bounded.json`):** `490` tokens (`590` tokens when `inspect_raw_log.json` is also read).
- **Per-call wrapper tax (`call_mcp_tool` vs `run_command`):** On identical commands, `call_mcp_tool` adds ~3–33 tokens/call (higher on Turn 1 when `workdir` is passed).
- **Session Break-Even:** With upfront overhead at `490` tokens, Scenario B (`+54.5%`), Scenario C (`+46.8%`), Scenario D (`+85.7%`), and Scenario E (`+36.5%`) all reflect real net cumulative impact after charging upfront skill + schema overhead on every turn.

### Key Scenario Outcomes
- **Low-Noise & Trivial 1-Bug Loop (Scenario A):** `653` raw vs `536` harness 1x tokens (`+17.9%` 1x, `+10.9%` cumulative excl. upfront, `-108.2%` incl. upfront).
- **Large Python `unittest` Cascades & Loop Detection (Scenario B):** Turn-1 dropped from `4,212` to `1,166` tokens, yielding `+58.1%` 1x savings (`+54.5%` cumulative with upfront) and firing `[CRITICAL LOOP DETECTED]` on Turn 3.
- **Rust `rustc` Cascades (Scenario C):** Turn-1 `cargo check` dropped from `2,646` to `732` tokens (`+72.3%`), yielding `+55.8%` 1x savings (`+46.8%` cumulative with upfront).
- **C++17 (`g++`) Multi-Line JSON Compaction (Scenario D):** `CppAdapter` parsed multi-line GCC JSON (`cpp_adapter_structured_diagnostics_used = True`, `cpp_adapter_source_context_injected = True`, `clean_build_emits_empty_json_array = False`), cutting 1x tokens from `8,827` to `812` (`+90.8%`, `+85.7%` cumulative with upfront).
- **Fallback Middle-Snip Keyword Surfacing (Scenario E):** `FallbackAdapter` surfaced `CONFIG_FATAL` directly on Turn 1 (`config_fatal_surfaced_in_turn1_harness = True`, `inspect_raw_log_needed = False`), saving `+60.2%` 1x (`+36.5%` cumulative with upfront) with zero extra round-trips.
- **Adaptive Source Windows (`OPT-04`):** Uses `+/-4` lines on single-error failures to minimize follow-up `read_file` calls, and compact `+/-2` lines on multi-error cascades.
