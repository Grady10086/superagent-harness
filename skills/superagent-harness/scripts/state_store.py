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

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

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


def safe_int(value: Any, default: int, lo: int | None = None, hi: int | None = None) -> int:
    try:
        num = int(value) if value is not None else default
    except (TypeError, ValueError):
        num = default
    if lo is not None:
        num = max(lo, num)
    if hi is not None:
        num = min(hi, num)
    return num


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value) if value is not None else default
    except (TypeError, ValueError):
        return default


def append_ledger(
    run_dir: Path,
    event_type: str,
    data: dict[str, Any],
    parent_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Append an immutable Chain-of-Recall event to ledger.jsonl with file locking."""
    entry = {
        "event_id": make_id("EVT"),
        "timestamp": utc_now_iso(),
        "event_type": event_type,
        "parent_ids": [str(p) for p in (parent_ids or []) if p],
        "data": data,
    }
    ledger_path = Path(run_dir) / "ledger.jsonl"
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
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


def write_active_session(
    workspace_dir: str | Path,
    run_dir: str | Path,
    run_id: str,
    read_only: bool,
    forbidden_patterns: list[str] | None = None,
) -> Path:
    """Create <workspace>/.superagent/active_session.json for lifecycle hooks."""
    ws = Path(workspace_dir).expanduser().resolve()
    run_path = Path(run_dir).expanduser().resolve()
    session_file = ws / ".superagent" / "active_session.json"
    session_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_id": run_id,
        "run_dir": str(run_path),
        "read_only": bool(read_only),
        "allowed_write_prefixes": [str(run_path)],
        "forbidden_patterns": forbidden_patterns or [],
        "created_at": utc_now_iso(),
    }
    session_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return session_file


def clear_active_session(workspace_dir: str | Path, run_id: str) -> bool:
    """Remove active_session.json only if it belongs to run_id."""
    session_file = Path(workspace_dir).expanduser().resolve() / ".superagent" / "active_session.json"
    if not session_file.exists():
        return False
    try:
        data = json.loads(session_file.read_text(encoding="utf-8"))
        if data.get("run_id") == run_id:
            session_file.unlink()
            return True
    except Exception:
        return False
    return False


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

        max_repairs = safe_int(mandate.get("max_repair_rounds"), default=1, lo=0, hi=3)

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
                "acceptance_criteria": [
                    str(x) for x in (mandate.get("acceptance_criteria") or ["Provide verified evidence"])
                ],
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
            evt = append_ledger(
                run_path,
                "TICKET_CREATED",
                {
                    "ticket_id": t["ticket_id"],
                    "wave_index": wave_idx,
                    "depends_on": t["depends_on"],
                    "mandate_hash": t["mandate_hash"],
                    "read_only": t["mandate"]["read_only"],
                },
                parent_ids=parents,
            )
            t["created_event_id"] = evt["event_id"]

    return waves


def check_metric_grounding(
    metrics: list[dict[str, Any]],
    verification_evidence: list[str],
    detailed_body: str,
) -> list[str]:
    """Flag quantitative metric claims whose value/source cannot be found in evidence or spill text."""
    corpus = "\n".join(str(x) for x in verification_evidence) + "\n" + detailed_body
    corpus_lower = corpus.lower()
    warnings: list[str] = []
    for idx, m in enumerate(metrics):
        if not isinstance(m, dict):
            continue
        name = str(m.get("metric_name") or f"metric[{idx}]")
        raw_val = m.get("value")
        val = "" if raw_val is None else str(raw_val).strip()
        src = str(m.get("source_ref") or "").strip()
        if not val:
            warnings.append(f"{name}: missing metric value")
            continue
        if val.lower() not in corpus_lower:
            warnings.append(f"{name}={val}: value not found in verification_evidence or detailed_body")
        if not src:
            warnings.append(f"{name}={val}: missing source_ref")
    return warnings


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
    key_findings = [str(x) for x in (result.get("key_findings") or [])]
    artifacts = [str(x) for x in (result.get("artifacts_created") or [])]
    commands = [str(x) for x in (result.get("commands_run") or [])]
    evidence = [str(x) for x in (result.get("verification_evidence") or [])]
    blockers = [str(x) for x in (result.get("blockers") or [])]
    metrics = [m for m in (result.get("metrics") or []) if isinstance(m, dict)]

    metric_warnings = check_metric_grounding(metrics, evidence, detailed_body)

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
        *([f"- {item}" for item in key_findings] or ["- None"]),
        "",
        "## Reported Metrics",
        *(
            [
                f"- `{m.get('dataset', '?')}` | `{m.get('metric_name', '?')}` = **{m.get('value', '?')}** "
                f"(baseline: {m.get('baseline', 'n/a')}, source: `{m.get('source_ref', 'missing')}`)"
                for m in metrics
            ]
            or ["- None"]
        ),
        "",
        "## Metric Grounding Warnings",
        *([f"- {w}" for w in metric_warnings] or ["- None"]),
        "",
        "## Verification Evidence",
        *([f"- {item}" for item in evidence] or ["- None"]),
        "",
        "## Commands Run",
        *([f"- `{cmd}`" for cmd in commands] or ["- None"]),
        "",
        "## Artifacts Created / Modified",
        *([f"- `{art}`" for art in artifacts] or ["- None"]),
        "",
        "## Blockers",
        *([f"- {b}" for b in blockers] or ["- None"]),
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
        "confidence": safe_float(result.get("confidence"), 0.0),
        "summary": summary_text,
        "key_findings": [x[:240] for x in key_findings[:6]],
        "metrics": metrics[:10],
        "metric_grounding_warnings": metric_warnings[:10],
        "verification_evidence": [x[:240] for x in evidence[:5]],
        "artifacts_created": artifacts[:10],
        "blockers": blockers[:5],
        "spill_path": str(spill_path),
        "spill_bytes": spill_path.stat().st_size,
        "mandate_hash": ticket.get("mandate_hash", ""),
    }

    # Keep versioned inline brief AND latest pointer.
    versioned_inline = run_path / "inline" / f"{tid}_v{attempt}.json"
    versioned_inline.write_text(json.dumps(inline_brief, indent=2, ensure_ascii=False), encoding="utf-8")
    latest_inline = run_path / "inline" / f"{tid}.json"
    latest_inline.write_text(json.dumps(inline_brief, indent=2, ensure_ascii=False), encoding="utf-8")

    parents = list(parent_recall_ids or [])
    if ticket.get("created_event_id"):
        parents.append(str(ticket["created_event_id"]))
    else:
        parents.append(tid)

    evt = append_ledger(
        run_path,
        "WORKER_SPILLED",
        {
            "recall_id": recall_id,
            "ticket_id": tid,
            "attempt": attempt,
            "spill_path": str(spill_path),
            "spill_bytes": inline_brief["spill_bytes"],
            "status": inline_brief["status"],
            "metric_warnings": len(metric_warnings),
        },
        parent_ids=parents,
    )
    inline_brief["event_id"] = evt["event_id"]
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
    """Recursively traverse causal links in ledger.jsonl & ticket DAG for any ticket_id, recall_id, or event_id."""
    run_path = Path(run_dir)
    entries = load_ledger(run_path)

    # Index ledger events for bidirectional graph traversal.
    by_event_id: dict[str, dict[str, Any]] = {}
    children_by_parent: dict[str, list[str]] = defaultdict(list)
    events_by_token: dict[str, list[str]] = defaultdict(list)

    for entry in entries:
        eid = str(entry.get("event_id") or "")
        if not eid:
            continue
        by_event_id[eid] = entry
        data = entry.get("data") or {}
        for token_key in ("ticket_id", "recall_id"):
            val = data.get(token_key)
            if val:
                events_by_token[str(val)].append(eid)
        for pid in entry.get("parent_ids") or []:
            children_by_parent[str(pid)].append(eid)
            events_by_token[str(pid)].append(eid)

    # Load all tickets to resolve depends_on links too.
    all_tickets: dict[str, dict[str, Any]] = {}
    for tf in sorted((run_path / "tickets").glob("*.json")):
        tdata = json.loads(tf.read_text(encoding="utf-8"))
        all_tickets[tdata["ticket_id"]] = tdata

    seed_events: list[str] = []
    if target_id in by_event_id:
        seed_events.append(target_id)
    seed_events.extend(events_by_token.get(target_id, []))

    visited_events: set[str] = set()
    visited_tickets: set[str] = set()
    if target_id in all_tickets:
        visited_tickets.add(target_id)

    queue: deque[str] = deque(seed_events)
    while queue:
        eid = queue.popleft()
        if eid in visited_events or eid not in by_event_id:
            continue
        visited_events.add(eid)
        ev = by_event_id[eid]
        data = ev.get("data") or {}
        if data.get("ticket_id"):
            visited_tickets.add(str(data["ticket_id"]))
        for pid in ev.get("parent_ids") or []:
            if pid in by_event_id and pid not in visited_events:
                queue.append(pid)
            for linked in events_by_token.get(pid, []):
                if linked not in visited_events:
                    queue.append(linked)
        for child_eid in children_by_parent.get(eid, []):
            if child_eid not in visited_events:
                queue.append(child_eid)
        if data.get("recall_id"):
            for child_eid in children_by_parent.get(str(data["recall_id"]), []):
                if child_eid not in visited_events:
                    queue.append(child_eid)

    # Expand upstream/downstream ticket dependencies and include their events.
    t_queue = deque(sorted(visited_tickets))
    while t_queue:
        tid = t_queue.popleft()
        t = all_tickets.get(tid)
        if not t:
            continue
        for dep in t.get("depends_on") or []:
            if dep not in visited_tickets:
                visited_tickets.add(dep)
                t_queue.append(dep)
        for other_tid, other_t in all_tickets.items():
            if tid in (other_t.get("depends_on") or []) and other_tid not in visited_tickets:
                visited_tickets.add(other_tid)
                t_queue.append(other_tid)

    for tid in sorted(visited_tickets):
        for eid in events_by_token.get(tid, []):
            visited_events.add(eid)

    ordered_events = [e for e in entries if e.get("event_id") in visited_events]
    resolved_tickets = [all_tickets[tid] for tid in sorted(visited_tickets) if tid in all_tickets]

    inline_versions: list[dict[str, Any]] = []
    spill_files: list[str] = []
    for tid in sorted(visited_tickets):
        for inf in sorted((run_path / "inline").glob(f"{tid}_v*.json")):
            inline_versions.append(json.loads(inf.read_text(encoding="utf-8")))
        if not inline_versions:
            legacy = run_path / "inline" / f"{tid}.json"
            if legacy.exists():
                inline_versions.append(json.loads(legacy.read_text(encoding="utf-8")))
        spill_files.extend(sorted(str(p) for p in (run_path / "spill").glob(f"{tid}*.md")))

    return {
        "target_id": target_id,
        "resolved_ticket_ids": sorted(visited_tickets),
        "events": ordered_events,
        "tickets": resolved_tickets,
        "inline_versions": inline_versions,
        "spill_files": sorted(set(spill_files)),
    }


DOMAIN_INVARIANTS: dict[str, str] = {
    "physical_ai": "Dynamics, action-space units/bounds, control frequency (Hz), coordinate frames, sim-to-real observability/gap, and physical safety limits.",
    "spatial_intelligence": "SE(3)/Sim(3) transforms, camera convention (w2c vs c2w, OpenCV vs OpenGL), intrinsics (fx, fy, cx, cy), metric scale, occlusion, and 3D metrics (Chamfer, PSNR, ATE).",
    "mllm": "Visual token/patch budget, modality alignment bottleneck, prompt/benchmark leakage, zero-shot vs fine-tuned parity, and hallucination grounding.",
    "general_research": "Causal variable isolation, minimal null/ablation baseline, reproducibility, and concrete file/command evidence.",
}

BASELINE_GITIGNORE = """# Python & Environments
__pycache__/
*.py[cod]
.venv/
venv/
*.egg-info/

# Super-Agent Heavy Spill & Active Session Locks
.superagent/active_session.json
.superagent/runs/*/spill/
.superagent/runs/*/ledger.jsonl

# Heavy Data, Weights & Logs
data/
datasets/
checkpoints/
*.pt
*.pth
*.ckpt
*.safetensors
*.onnx
*.bin
*.sqlite
*.sqlite-*
*.log
"""


def ensure_project_gitignore(target_dir: Path) -> Path:
    """Create or append the standard storage-policy .gitignore baseline without duplicating lines."""
    gitignore_path = target_dir / ".gitignore"
    if not gitignore_path.exists():
        gitignore_path.write_text(BASELINE_GITIGNORE, encoding="utf-8")
        return gitignore_path

    existing_text = gitignore_path.read_text(encoding="utf-8")
    existing_lines = {line.strip() for line in existing_text.splitlines() if line.strip() and not line.strip().startswith("#")}
    missing = [
        line
        for line in BASELINE_GITIGNORE.splitlines()
        if line.strip() and not line.strip().startswith("#") and line.strip() not in existing_lines
    ]
    if missing:
        prefix = "\n" if existing_text and not existing_text.endswith("\n") else ""
        addition = f"{prefix}\n# Added by superagent-harness storage policy\n" + "\n".join(missing) + "\n"
        gitignore_path.write_text(existing_text + addition, encoding="utf-8")
    return gitignore_path


def init_project_agents(
    project_dir: str | Path,
    domain: str = "general_research",
    admission_mode: str = "observe",
    force: bool = False,
    with_gitignore: bool = False,
) -> Path:
    """Scaffold a project-level AGENTS.md with Super-Agent & First-Principles defaults."""
    if domain not in VALID_DOMAINS:
        raise ValueError(f"Invalid domain '{domain}'. Expected one of {VALID_DOMAINS}.")
    if admission_mode not in VALID_ADMISSION_MODES:
        raise ValueError(f"Invalid admission_mode '{admission_mode}'. Expected one of {VALID_ADMISSION_MODES}.")

    target_dir = Path(project_dir).expanduser().resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    agents_path = target_dir / "AGENTS.md"
    if agents_path.exists() and not force:
        raise FileExistsError(f"{agents_path} already exists (pass force=True / --force to overwrite).")

    invariants = DOMAIN_INVARIANTS[domain]
    content = f"""# Project Super-Agent & First-Principles Defaults

## Workflow Routing
- Default orchestration: For multi-step research, codebase/paper audits, experiment design, or evaluation pipelines, use the `superagent-harness` skill (`run_workflow` -> `harness_wf.py`) instead of a single monolithic loop.
- Simple 1-2 step questions or single-file lookups: answer directly without spawning a full workflow DAG.
- Default `domain`: `{domain}`
- Default `admission_mode`: `{admission_mode}` (switch to `auto` only when explicitly asked to edit code or run mutating experiments).

## Thinking & Verification Protocol
1. **First Principles**: Decompose problems into fundamental mathematical, physical, geometric, or systems axioms rather than surface analogies.
2. **Domain Invariants ({domain})**: {invariants}
3. **Fact vs. Inference Separation**: Strictly separate Observed Facts (`file:line`, stdout, exact metrics) from Derivations and Hypotheses.
4. **Inversion & Falsification First**: Proactively hunt for silent failure modes (unit/frame mismatches, data/prompt leakage, numerical instability, confounding baselines) before accepting results.
5. **Minimal Causal Baseline**: Verify the simplest causal baseline or reproduction before introducing complexity.
"""
    agents_path.write_text(content, encoding="utf-8")
    if with_gitignore:
        ensure_project_gitignore(target_dir)
    return agents_path


def compute_quality_scorecard(runs_root: str | Path) -> dict[str, Any]:
    """Compute deterministic database/run-ledger quality telemetry for self-evolution."""
    root = Path(runs_root).expanduser().resolve()
    if not root.exists():
        return {
            "runs_root": str(root),
            "total_runs": 0,
            "completed_runs": 0,
            "total_tickets": 0,
            "blocked_tickets": 0,
            "worker_failures": 0,
            "watchdog_audits": 0,
            "watchdog_first_pass_rate": 0.0,
            "repair_waves": 0,
            "total_metric_warnings": 0,
            "quality_score": 0.0,
            "failure_patterns": [],
            "recent_runs": [],
        }

    run_dirs = sorted([p for p in root.iterdir() if p.is_dir() and (p / "ledger.jsonl").exists()])
    total_runs = len(run_dirs)
    completed_runs = 0
    total_tickets = 0
    blocked_tickets = 0
    worker_failures = 0
    watchdog_audits = 0
    watchdog_first_passes = 0
    repair_waves = 0
    total_metric_warnings = 0
    pattern_counts: dict[str, int] = defaultdict(int)
    recent_runs: list[dict[str, Any]] = []

    for rdir in run_dirs:
        entries = load_ledger(rdir)
        meta = (
            json.loads((rdir / "run_meta.json").read_text(encoding="utf-8"))
            if (rdir / "run_meta.json").exists()
            else {"run_id": rdir.name}
        )
        run_tickets = 0
        run_passed = None
        has_report = False

        for ev in entries:
            etype = ev.get("event_type", "")
            data = ev.get("data") or {}
            if etype == "TICKET_CREATED":
                total_tickets += 1
                run_tickets += 1
            elif etype == "WORKER_FAILED":
                worker_failures += 1
                pattern_counts[f"WORKER_FAILED: {str(data.get('error', 'unknown'))[:80]}"] += 1
            elif etype == "ROUTER_VALIDATION_RETRY":
                pattern_counts[f"ROUTER_RETRY: {str(data.get('error', 'unknown'))[:80]}"] += 1
            elif etype == "WATCHDOG_VERDICT":
                watchdog_audits += 1
                passed = bool(data.get("overall_passed"))
                run_passed = passed
                if passed:
                    watchdog_first_passes += 1
                for v in data.get("verdicts") or []:
                    if v.get("status") != "PASS":
                        pattern_counts[f"WATCHDOG_{v.get('status')}: {str(v.get('reason', ''))[:80]}"] += 1
            elif etype == "WATCHDOG_VERDICT_REPAIR":
                repair_waves += 1
            elif etype == "REPORT_SYNTHESIZED":
                has_report = True
                completed_runs += 1

        for inf in sorted((rdir / "inline").glob("*_v*.json")):
            brief = json.loads(inf.read_text(encoding="utf-8"))
            if brief.get("status") == "blocked":
                blocked_tickets += 1
            warns = brief.get("metric_grounding_warnings") or []
            total_metric_warnings += len(warns)
            for w in warns:
                pattern_counts[f"METRIC_WARNING: {str(w)[:80]}"] += 1

        recent_runs.append(
            {
                "run_id": meta.get("run_id", rdir.name),
                "domain": meta.get("domain", "unknown"),
                "admission_mode": meta.get("admission_mode", "unknown"),
                "tickets": run_tickets,
                "watchdog_first_pass": run_passed,
                "has_report": has_report,
            }
        )

    completion_rate = (completed_runs / total_runs) if total_runs else 0.0
    first_pass_rate = (watchdog_first_passes / watchdog_audits) if watchdog_audits else 1.0
    non_blocked_rate = ((total_tickets - blocked_tickets) / total_tickets) if total_tickets else 1.0
    warning_penalty = min(0.3, total_metric_warnings * 0.02)
    quality_score = round(
        max(0.0, 0.4 * completion_rate + 0.35 * first_pass_rate + 0.25 * non_blocked_rate - warning_penalty),
        4,
    )

    top_patterns = [
        {"pattern": pat, "count": cnt}
        for pat, cnt in sorted(pattern_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
    ]

    return {
        "runs_root": str(root),
        "total_runs": total_runs,
        "completed_runs": completed_runs,
        "total_tickets": total_tickets,
        "blocked_tickets": blocked_tickets,
        "worker_failures": worker_failures,
        "watchdog_audits": watchdog_audits,
        "watchdog_first_pass_rate": round(first_pass_rate, 4),
        "repair_waves": repair_waves,
        "total_metric_warnings": total_metric_warnings,
        "quality_score": quality_score,
        "failure_patterns": top_patterns,
        "recent_runs": recent_runs[-10:],
    }


def record_evolution_event(
    runs_root: str | Path,
    event_type: str,
    data: dict[str, Any],
) -> dict[str, Any]:
    """Append an evolution telemetry record to <runs_root>/../evolution_ledger.jsonl."""
    root = Path(runs_root).expanduser().resolve()
    superagent_dir = root.parent if root.name == "runs" else root
    superagent_dir.mkdir(parents=True, exist_ok=True)
    entry = {
        "event_id": make_id("EVO"),
        "timestamp": utc_now_iso(),
        "event_type": event_type,
        "data": data,
    }
    evo_path = superagent_dir / "evolution_ledger.jsonl"
    line = json.dumps(entry, ensure_ascii=False) + "\n"
    with evo_path.open("a", encoding="utf-8") as fh:
        if fcntl is not None:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            fh.write(line)
            fh.flush()
        finally:
            if fcntl is not None:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    return entry


def main() -> None:
    parser = argparse.ArgumentParser(description="Super-Agent Harness state store & Chain-of-Recall CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init")
    p_init.add_argument("--run-root", required=True)
    p_init.add_argument("--objective", required=True)
    p_init.add_argument("--domain", default="general_research")
    p_init.add_argument("--admission-mode", default="observe")

    p_proj = sub.add_parser("init-project")
    p_proj.add_argument("--project-dir", required=True)
    p_proj.add_argument("--domain", default="general_research", choices=VALID_DOMAINS)
    p_proj.add_argument("--admission-mode", default="observe", choices=VALID_ADMISSION_MODES)
    p_proj.add_argument("--force", action="store_true")
    p_proj.add_argument("--with-gitignore", action="store_true", help="Also scaffold/update baseline .gitignore")

    p_recall = sub.add_parser("recall")
    p_recall.add_argument("--run-dir", required=True)
    p_recall.add_argument("--target-id", required=True)

    p_status = sub.add_parser("status")
    p_status.add_argument("--run-dir", required=True)

    p_evolve = sub.add_parser("evolve-scan")
    p_evolve.add_argument("--runs-root", required=True)

    args = parser.parse_args()
    if args.cmd == "init":
        print(json.dumps(init_run(args.run_root, args.objective, args.domain, args.admission_mode), indent=2))
    elif args.cmd == "init-project":
        out = init_project_agents(
            args.project_dir,
            args.domain,
            args.admission_mode,
            force=args.force,
            with_gitignore=args.with_gitignore,
        )
        payload = {"agents_path": str(out), "domain": args.domain, "admission_mode": args.admission_mode}
        if args.with_gitignore:
            payload["gitignore_path"] = str(out.parent / ".gitignore")
        print(json.dumps(payload, indent=2))
    elif args.cmd == "recall":
        print(json.dumps(chain_of_recall(args.run_dir, args.target_id), indent=2, ensure_ascii=False))
    elif args.cmd == "status":
        run_path = Path(args.run_dir)
        entries = load_ledger(run_path)
        meta = (
            json.loads((run_path / "run_meta.json").read_text(encoding="utf-8"))
            if (run_path / "run_meta.json").exists()
            else {}
        )
        print(json.dumps({"meta": meta, "event_count": len(entries), "events": entries}, indent=2, ensure_ascii=False))
    elif args.cmd == "evolve-scan":
        print(json.dumps(compute_quality_scorecard(args.runs_root), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
