#!/usr/bin/env python3
"""Antigravity lifecycle hook for Super-Agent Harness.

- PostToolUse: When <cwd>/.superagent/active_session.json exists with a valid run_dir,
  logs tool events to ledger.jsonl using state_store-compatible schema and file locking.
- PreToolUse (disabled by default in hooks.json): When enabled and an active Mandate
  session exists, enforces read_only path/command boundaries and forbidden patterns.
"""

from __future__ import annotations

import json
import re
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]

MUTATING_CMD_PATTERNS = (
    r"\brm\s+",
    r"\bmv\s+",
    r"\bcp\s+",
    r"\bgit\s+(commit|push|reset|checkout|clean|rebase|merge|apply)\b",
    r"\bpip\s+install\b",
    r"\bnpm\s+install\b",
    r"(^|[^>])>\s*[^&]",
)


def _is_within_prefix(target_path: str, prefixes: list[str], cwd: Path) -> bool:
    if not target_path:
        return False
    resolved = Path(target_path)
    if not resolved.is_absolute():
        resolved = (cwd / resolved).resolve()
    else:
        resolved = resolved.resolve()
    for prefix in prefixes:
        if not prefix:
            continue
        p = Path(prefix).expanduser().resolve()
        if resolved == p or p in resolved.parents:
            return True
    return False


def _append_hook_ledger(run_dir: Path, entry: dict[str, Any]) -> None:
    ledger_path = run_dir / "ledger.jsonl"
    line = json.dumps(entry, ensure_ascii=False) + "\n"
    with ledger_path.open("a", encoding="utf-8") as fh:
        if fcntl is not None:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            fh.write(line)
            fh.flush()
        finally:
            if fcntl is not None:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def main() -> None:
    try:
        payload = json.load(sys.stdin)
    except Exception:
        print("{}")
        return

    event_name = payload.get("hookEventName", "")
    cwd = Path(payload.get("cwd") or ".").resolve()
    session_file = cwd / ".superagent" / "active_session.json"

    if not session_file.exists():
        if event_name == "PreToolUse":
            print(json.dumps({"decision": "ask", "reason": "No active Super-Agent Mandate session found."}))
        else:
            print("{}")
        return

    try:
        session = json.loads(session_file.read_text(encoding="utf-8"))
    except Exception:
        print("{}" if event_name != "PreToolUse" else json.dumps({"decision": "ask", "reason": "Unreadable active_session.json"}))
        return

    tool_call = payload.get("toolCall") or {}
    tool_name = str(tool_call.get("name") or "")
    tool_args = tool_call.get("args") or {}

    if event_name == "PostToolUse":
        raw_run_dir = str(session.get("run_dir") or "").strip()
        if raw_run_dir:
            run_dir = Path(raw_run_dir).expanduser().resolve()
            if run_dir.is_dir():
                entry = {
                    "event_id": f"EVT-{uuid.uuid4().hex[:8]}",
                    "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "event_type": "HOOK_TOOL_EXECUTED",
                    "parent_ids": [str(session.get("run_id"))] if session.get("run_id") else [],
                    "data": {
                        "step_idx": payload.get("stepIdx"),
                        "tool": tool_name,
                        "error": payload.get("error", ""),
                        "conversation_id": payload.get("conversationId", ""),
                    },
                }
                _append_hook_ledger(run_dir, entry)
        print("{}")
        return

    if event_name == "PreToolUse":
        if tool_name in ("write_file", "edit_file") and session.get("read_only", True):
            target = str(tool_args.get("Path") or "")
            prefixes = list(session.get("allowed_write_prefixes") or [])
            if raw := str(session.get("run_dir") or "").strip():
                prefixes.append(raw)
            if not _is_within_prefix(target, prefixes, cwd):
                print(
                    json.dumps(
                        {
                            "decision": "deny",
                            "reason": f"Blocked {tool_name} to '{target}' under read-only Super-Agent Mandate.",
                        }
                    )
                )
                return

        if tool_name == "run_command":
            cmd = str(tool_args.get("CommandLine") or "")
            for pat in session.get("forbidden_patterns") or []:
                if re.search(pat, cmd, flags=re.IGNORECASE):
                    print(
                        json.dumps(
                            {"decision": "deny", "reason": f"Blocked by Super-Agent Mandate forbidden pattern: {pat}"}
                        )
                    )
                    return
            if session.get("read_only", True):
                for pat in MUTATING_CMD_PATTERNS:
                    if re.search(pat, cmd):
                        print(
                            json.dumps(
                                {"decision": "deny", "reason": f"Blocked by read-only Super-Agent Mandate (matched {pat})."}
                            )
                        )
                        return

        print(json.dumps({"decision": "ask", "reason": "Super-Agent Mandate pre-check passed; confirming execution."}))
        return

    print("{}")


if __name__ == "__main__":
    main()
