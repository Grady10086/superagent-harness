#!/usr/bin/env python3
"""Antigravity lifecycle hook for Super-Agent Harness.

- PostToolUse: When <cwd>/.superagent/active_session.json exists, logs tool events
  to the active run's ledger.jsonl for Chain-of-Recall auditability. Otherwise fast-exits {}.
- PreToolUse (disabled by default in hooks.json): When enabled and an active Mandate
  session exists, enforces read_only and forbidden command patterns deterministically.
"""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

MUTATING_CMD_PATTERNS = (
    r"\brm\s+",
    r"\bmv\s+",
    r"\bcp\s+",
    r"\bgit\s+(commit|push|reset|checkout|clean|rebase|merge)\b",
    r"\bpip\s+install\b",
    r"\bnpm\s+install\b",
    r"(^|[^>])>\s*[^&]",
)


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
    tool_name = tool_call.get("name", "")
    tool_args = tool_call.get("args") or {}

    if event_name == "PostToolUse":
        run_dir = Path(session.get("run_dir", ""))
        if run_dir.exists():
            entry = {
                "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "event_type": "HOOK_TOOL_EXECUTED",
                "step_idx": payload.get("stepIdx"),
                "tool": tool_name,
                "error": payload.get("error", ""),
                "conversation_id": payload.get("conversationId", ""),
            }
            with (run_dir / "ledger.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        print("{}")
        return

    if event_name == "PreToolUse":
        cmd = str(tool_args.get("CommandLine") or "")
        for pat in session.get("forbidden_patterns") or []:
            if re.search(pat, cmd, flags=re.IGNORECASE):
                print(json.dumps({"decision": "deny", "reason": f"Blocked by Super-Agent Mandate forbidden pattern: {pat}"}))
                return
        if session.get("read_only", True):
            for pat in MUTATING_CMD_PATTERNS:
                if re.search(pat, cmd):
                    print(json.dumps({"decision": "deny", "reason": f"Blocked by read-only Super-Agent Mandate (matched {pat})."}))
                    return
        print(json.dumps({"decision": "ask", "reason": "Super-Agent Mandate pre-check passed; confirming execution."}))
        return

    print("{}")


if __name__ == "__main__":
    main()
