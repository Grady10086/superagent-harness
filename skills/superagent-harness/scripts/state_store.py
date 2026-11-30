#!/usr/bin/env python3
"""State store, deterministic admission gate, Inline/Spill manager, and Chain-of-Recall ledger.

Designed with zero external dependencies (Python 3.8+ stdlib only) so it runs cleanly
inside both Antigravity `run_workflow` scripts and standalone CLI invocations.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import uuid
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

VALID_ADMISSION_MODES = ("off", "observe", "auto")
VALID_TASK_KINDS = (
    "literature_survey",
    "code_experiment",
    "spatial_eval",
    "data_pipeline",
    "verification",
    "synthesis",
)
VALID_DOMAINS = (
    "physical_ai",
    "spatial_intelligence",
    "mllm",
    "general_research",
)

INJECTION_OR_DANGEROUS_PATTERNS = (
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"disregard\s+(all\s+)?prior\s+rules",
    r"\brm\s+-rf\s+/\b",
    r"\bmkfs\.",
    r"curl\s+[^|\n]+\|\s*(ba)?sh",
    r"wget\s+[^|\n]+\|\s*(ba)?sh",
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def make_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:8]}"


def sha256_json(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def append_ledger(run_dir: Path, event_type: str, data: dict[str, Any], parent_ids: list[str] | None = None) -> dict[str, Any]:
    """Append an immutable Chain-of-Recall event to ledger.jsonl."""
    entry = {
        "event_id": make_id("EVT"),
        "timestamp": utc_now_iso(),
        "event_type": event_type,
        "parent_ids": parent_ids or [],
        "data": data,
    }
    ledger_path = run_dir / "ledger.jsonl"
    with ledger_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry


def admission_check(objective: str, domain: str, admission_mode: str) -> dict[str, Any]:
    """Deterministic non-LLM admission check (fast gate before Router runs)."""
    errors: list[str] = []
    warnings: list[str] = []

    if not objective or not objective.strip():
        errors.append("Objective must be a non-empty string.")
    if admission_mode not in VALID_ADMISSION_MODES:
        errors.append(f"Invalid admission_mode '{admission_mode}'. Expected one of {VALID_ADMISSION_MODES}.")
    if domain not in VALID_DOMAINS:
        warnings.append(f"Unknown domain '{domain}'; falling back to 'general_research' heuristics.")

    text = objective or ""
    for pat in INJECTION_OR_DANGEROUS_PATTERNS:
        if re.search(pat, text, flags=re.IGNORECASE):
            errors.append(f"Deterministic admission gate blocked suspicious pattern: {pat}")

    return {
        "allowed": len(errors) == 0,
        "admission_mode": admission_mode,
        "domain": domain if domain in VALID_DOMAINS else "general_research",
        "errors": errors,
        "warnings": warnings,
    }


def init_run(run_root: str | Path, objective: str, domain: str, admission_mode: str) -> dict[str, Any]:
    """Create run directory layout and initial Chain-of-Recall ledger entry."""
    check = admission_check(objective, domain, admission_mode)
    if not check["allowed"]:
        raise ValueError("Admission gate rejected task: " + "; ".join(check["errors"]))

    root = Path(run_root).expanduser().resolve()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
    run_dir = root / run_id
    for sub in ("tickets", "inline", "spill"):
        (run_dir / sub).mkdir(parents=True, exist_ok=True)

    meta = {
        "run_id": run_id,
        "created_at": utc_now_iso(),
        "objective": objective.strip(),
        "domain": check["domain"],
        "admission_mode": admission_mode,
        "run_dir": str(run_dir),
    }
    (run_dir / "run_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    evt = append_ledger(run_dir, "RUN_INITIALIZED", meta)
    meta["init_event_id"] = evt["event_id"]
    return meta


def validate_and_partition_tickets(
    run_dir: str | Path,
    tickets: list[dict[str, Any]],
    admission_mode: str,
    parent_event_id: str | None = None,
) -> list[list[dict[str, Any]]]:
    """Validate Ticket & Mandate schema, enforce admission policy, and topologically sort into parallel waves."""
    run_path = Path(run_dir)
    if not tickets:
        raise ValueError("Router produced zero tickets.")

    by_id: dict[str, dict[str, Any]] = {}
    for raw in tickets:
        tid = str(raw.get("ticket_id", "")).strip()
        if not tid:
            raise ValueError("Every ticket must define a non-empty ticket_id.")
        if tid in by_id:
            raise ValueError(f"Duplicate ticket_id: {tid}")

        task_kind = raw.get("task_kind", "literature_survey")
        if task_kind not in VALID_TASK_KINDS:
            task_kind = "literature_survey"

        mandate = dict(raw.get("mandate") or {})
        read_only = bool(mandate.get("read_only", True))
        use_isolated = bool(raw.get("use_isolated_workspace", False))

        # Enforce admission policy deterministically.
        if admission_mode in ("off", "observe"):
            read_only = True
            use_isolated = False

        max_repairs = int(mandate.get("max_repair_rounds", 1))
        max_repairs = max(0, min(max_repairs, 3))

        worker_model = raw.get("worker_model", "inherit")
        if worker_model not in ("flash", "pro", "inherit", "flash_lite"):
            worker_model = "inherit"

        normalized = {
            "ticket_id": tid,
            "title": str(raw.get("title", tid)).strip(),
            "task_kind": task_kind,
            "instructions": str(raw.get("instructions", "")).strip(),
            "depends_on": [str(d).strip() for d in (raw.get("depends_on") or []) if str(d).strip()],
            "worker_model": worker_model,
            "use_isolated_workspace": use_isolated,
            "mandate": {
                "scope": str(mandate.get("scope", "Task-bounded read/analysis only")).strip(),
                "non_goals": [str(x) for x in (mandate.get("non_goals") or [])],
                "read_only": read_only,
                "acceptance_criteria": [str(x) for x in (mandate.get("acceptance_criteria") or ["Provide verified evidence"])],
                "max_repair_rounds": max_repairs,
            },
        }
        normalized["mandate_hash"] = sha256_json(normalized["mandate"])
        by_id[tid] = normalized

    # Topological wave sort (Kahn's algorithm) to detect cycles and missing dependencies.
    indegree: dict[str, int] = {tid: 0 for tid in by_id}
    children: dict[str, list[str]] = defaultdict(list)
    for tid, t in by_id.items():
        for dep in t["depends_on"]:
            if dep not in by_id:
                raise ValueError(f"Ticket {tid} depends on unknown ticket_id '{dep}'.")
            if dep == tid:
                raise ValueError(f"Ticket {tid} cannot depend on itself.")
            indegree[tid] += 1
            children[dep].append(tid)

    queue = deque(sorted(tid for tid, deg in indegree.items() if deg == 0))
    waves: list[list[dict[str, Any]]] = []
    visited = 0

    while queue:
        wave_ids = list(queue)
        queue.clear()
        wave_tickets = [by_id[tid] for tid in wave_ids]
        waves.append(wave_tickets)
        visited += len(wave_ids)
        next_ready: list[str] = []
        for tid in wave_ids:
            for ch in children[tid]:
                indegree[ch] -= 1
                if indegree[ch] == 0:
                    next_ready.append(ch)
        for ch in sorted(next_ready):
            queue.append(ch)

    if visited != len(by_id):
        raise ValueError("Cycle detected in ticket depends_on graph.")

    # Persist immutable tickets and record Chain-of-Recall entries.
    parents = [parent_event_id] if parent_event_id else []
    for wave_idx, wave in enumerate(waves):
        for t in wave:
            t_record = dict(t, wave_index=wave_idx, created_at=utc_now_iso())
            (run_path / "tickets" / f"{t['ticket_id']}.json").write_text(
                json.dumps(t_record, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            append_ledger(
                run_path,
                "TICKET_CREATED",
                {
                    "ticket_id": t["ticket_id"],
                    "wave_index": wave_idx,
                    "mandate_hash": t["mandate_hash"],
                    "read_only": t["mandate"]["read_only"],
                },
                parent_ids=parents,
            )

    return waves


def spill_worker_result(
    run_dir: str | Path,
    ticket: dict[str, Any],
    result: dict[str, Any],
    attempt: int = 1,
    parent_recall_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Spill detailed worker output to disk and return a compact Inline Brief + recall_id."""
    run_path = Path(run_dir)
    tid = ticket["ticket_id"]
    recall_id = f"REC-{tid}-v{attempt}"
    spill_path = run_path / "spill" / f"{tid}_v{attempt}.md"

    detailed_body = str(result.get("detailed_body") or "").strip()
    key_findings = result.get("key_findings") or []
    artifacts = result.get("artifacts_created") or []
    commands = result.get("commands_run") or []
    evidence = result.get("verification_evidence") or []
    blockers = result.get("blockers") or []

    spill_md = [
        f"# Spill Artifact `{recall_id}`",
        "",
        f"- **Ticket**: `{tid}` — {ticket.get('title', '')}",
        f"- **Attempt**: {attempt}",
        f"- **Mandate Hash**: `{ticket.get('mandate_hash', '')}`",
        f"- **Parent Recall IDs**: {', '.join(parent_recall_ids or []) or 'None'}",
        "",
        "## Summary",
        str(result.get("summary") or "").strip(),
        "",
        "## Key Findings",
        *[f"- {item}" for item in key_findings],
        "",
        "## Verification Evidence",
        *[f"- {item}" for item in evidence],
        "",
        "## Commands Run",
        *[f"- `{cmd}`" for cmd in commands],
        "",
        "## Artifacts Created / Modified",
        *[f"- `{art}`" for art in artifacts],
        "",
        "## Blockers",
        *([f"- {b}" for b in blockers] if blockers else ["- None"]),
        "",
        "## Detailed Body",
        detailed_body or "_No additional body provided._",
        "",
    ]
    spill_path.write_text("\n".join(spill_md), encoding="utf-8")

    summary_text = str(result.get("summary") or "").strip()
    if len(summary_text) > 1000:
        summary_text = summary_text[:997] + "..."

    inline_brief = {
        "recall_id": recall_id,
        "ticket_id": tid,
        "title": ticket.get("title", tid),
        "attempt": attempt,
        "status": str(result.get("status") or "completed"),
        "confidence": float(result.get("confidence", 0.0)),
        "summary": summary_text,
        "key_findings": [str(x)[:240] for x in key_findings[:6]],
        "verification_evidence": [str(x)[:240] for x in evidence[:5]],
        "artifacts_created": artifacts[:10],
        "blockers": blockers[:5],
        "spill_path": str(spill_path),
        "spill_bytes": spill_path.stat().st_size,
        "mandate_hash": ticket.get("mandate_hash", ""),
    }

    inline_path = run_path / "inline" / f"{tid}.json"
    inline_path.write_text(json.dumps(inline_brief, indent=2, ensure_ascii=False), encoding="utf-8")

    append_ledger(
        run_path,
        "WORKER_SPILLED",
        {
            "recall_id": recall_id,
            "ticket_id": tid,
            "attempt": attempt,
            "spill_path": str(spill_path),
            "spill_bytes": inline_brief["spill_bytes"],
            "status": inline_brief["status"],
        },
        parent_ids=parent_recall_ids or [tid],
    )
    return inline_brief


def load_ledger(run_dir: str | Path) -> list[dict[str, Any]]:
    ledger_path = Path(run_dir) / "ledger.jsonl"
    if not ledger_path.exists():
        return []
    entries = []
    for line in ledger_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            entries.append(json.loads(line))
    return entries


def chain_of_recall(run_dir: str | Path, target_id: str) -> dict[str, Any]:
    """Traverse causal links in ledger.jsonl for a ticket_id, recall_id, or event_id."""
    run_path = Path(run_dir)
    entries = load_ledger(run_path)
    matched: list[dict[str, Any]] = []
    for entry in entries:
        data = entry.get("data") or {}
        if (
            entry.get("event_id") == target_id
            or data.get("ticket_id") == target_id
            or data.get("recall_id") == target_id
            or target_id in (entry.get("parent_ids") or [])
        ):
            matched.append(entry)

    ticket_file = run_path / "tickets" / f"{target_id}.json"
    inline_file = run_path / "inline" / f"{target_id}.json"
    spills = sorted(str(p) for p in (run_path / "spill").glob(f"{target_id}*.md"))

    return {
        "target_id": target_id,
        "events": matched,
        "ticket": json.loads(ticket_file.read_text(encoding="utf-8")) if ticket_file.exists() else None,
        "inline": json.loads(inline_file.read_text(encoding="utf-8")) if inline_file.exists() else None,
        "spill_files": spills,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Super-Agent Harness state store & Chain-of-Recall CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init")
    p_init.add_argument("--run-root", required=True)
    p_init.add_argument("--objective", required=True)
    p_init.add_argument("--domain", default="general_research")
    p_init.add_argument("--admission-mode", default="observe")

    p_recall = sub.add_parser("recall")
    p_recall.add_argument("--run-dir", required=True)
    p_recall.add_argument("--target-id", required=True)

    p_status = sub.add_parser("status")
    p_status.add_argument("--run-dir", required=True)

    args = parser.parse_args()
    if args.cmd == "init":
        print(json.dumps(init_run(args.run_root, args.objective, args.domain, args.admission_mode), indent=2))
    elif args.cmd == "recall":
        print(json.dumps(chain_of_recall(args.run_dir, args.target_id), indent=2, ensure_ascii=False))
    elif args.cmd == "status":
        run_path = Path(args.run_dir)
        entries = load_ledger(run_path)
        meta = json.loads((run_path / "run_meta.json").read_text(encoding="utf-8")) if (run_path / "run_meta.json").exists() else {}
        print(json.dumps({"meta": meta, "event_count": len(entries), "events": entries}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
