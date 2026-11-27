"""
JSON-RPC 2.0 stdio MCP server transport and tool schemas for `argon-mcp-harness`.
"""

import json
import sys
from typing import Any, Dict, Optional

from . import __version__
from .engine import ExecutionEngine

ENGINE = ExecutionEngine()

MCP_TOOLS = [
    {
        "name": "exec_bounded",
        "description": "Run bounded build/test command with compaction, source context, and loop break.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "workdir": {"type": "string"},
                "max_errors": {"type": "integer", "default": 3},
                "timeout": {"type": "integer", "default": 90},
                "lang": {
                    "type": "string",
                    "enum": ["auto", "rust", "cpp", "python", "raw"],
                    "default": "auto",
                },
            },
            "required": ["command"],
        },
    },
    {
        "name": "inspect_raw_log",
        "description": "Grep or tail last command raw log.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "grep_pattern": {"type": "string"},
                "tail_lines": {"type": "integer", "default": 40},
            },
        },
    },
]


def handle_rpc(msg: Any, engine: ExecutionEngine = ENGINE) -> Optional[Dict[str, Any]]:
    if not isinstance(msg, dict):
        return {
            "jsonrpc": "2.0",
            "id": None,
            "error": {"code": -32600, "message": "Invalid Request"},
        }

    method = msg.get("method")
    msg_id = msg.get("id")
    params = msg.get("params", {})
    if not isinstance(params, dict):
        params = {}

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "argon-harness-mcp", "version": __version__},
            },
        }
    elif method == "notifications/initialized":
        return None
    elif method == "tools/list":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": MCP_TOOLS}}
    elif method == "tools/call":
        name = params.get("name")
        args = params.get("arguments", {})
        if not isinstance(args, dict):
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "content": [{"type": "text", "text": "[HARNESS ERROR] Invalid arguments object."}],
                    "isError": True,
                },
            }
        try:
            if name == "exec_bounded":
                cmd = args.get("command")
                if not isinstance(cmd, str):
                    out = "[HARNESS ERROR] Missing or non-string 'command' parameter."
                else:
                    out = engine.execute(
                        command=cmd,
                        workdir=args.get("workdir"),
                        max_errors=int(args.get("max_errors", 3)),
                        timeout_sec=int(args.get("timeout", 90)),
                        lang=str(args.get("lang", "auto")),
                    )
            elif name == "inspect_raw_log":
                out = engine.inspect_raw_log(
                    grep_pattern=args.get("grep_pattern"),
                    tail_lines=int(args.get("tail_lines", 40)),
                )
            else:
                out = f"[Unknown tool: {name}]"
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {"content": [{"type": "text", "text": out}], "isError": False},
            }
        except Exception as e:
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "content": [{"type": "text", "text": f"[HARNESS EXCEPTION] {e}"}],
                    "isError": True,
                },
            }
    elif msg_id is not None:
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "error": {"code": -32601, "message": "Method not found"},
        }
    return None


def main() -> None:
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace", newline="\n")

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            try:
                req = json.loads(line)
            except json.JSONDecodeError as parse_err:
                err_resp = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {parse_err.msg}"},
                }
                sys.stdout.write(json.dumps(err_resp) + "\n")
                sys.stdout.flush()
                continue

            resp = handle_rpc(req)
            if resp is not None:
                sys.stdout.write(json.dumps(resp) + "\n")
                sys.stdout.flush()
        except Exception as err:
            sys.stderr.write(f"[MCP Fatal Loop Error] {err}\n")
            sys.stderr.flush()
