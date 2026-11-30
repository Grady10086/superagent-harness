# Contracts & Schemas

## 1. Ticket & Mandate (`tickets/<ticket_id>.json`)

```json
{
  "ticket_id": "T-01",
  "title": "Audit SE(3) frame conversions",
  "task_kind": "spatial_eval",
  "instructions": "...",
  "depends_on": [],
  "worker_model": "pro",
  "use_isolated_workspace": false,
  "wave_index": 0,
  "mandate": {
    "scope": "Read camera calibration and projection modules only",
    "non_goals": ["Do not modify training hyperparameters"],
    "read_only": true,
    "acceptance_criteria": [
      "Identify coordinate frame convention per module with file:line evidence"
    ],
    "max_repair_rounds": 1
  },
  "mandate_hash": "<sha256>"
}
```

## 2. Inline Brief (`inline/<ticket_id>.json`)

```json
{
  "recall_id": "REC-T-01-v1",
  "ticket_id": "T-01",
  "attempt": 1,
  "status": "completed",
  "confidence": 0.9,
  "summary": "Concise <=1000 char summary",
  "key_findings": ["..."],
  "verification_evidence": ["file.py:L10-L42 verified OpenCV +Z forward"],
  "artifacts_created": [],
  "blockers": [],
  "spill_path": "/abs/path/spill/T-01_v1.md",
  "spill_bytes": 4820,
  "mandate_hash": "<sha256>"
}
```

## 3. Active Hook Session (`<cwd>/.superagent/active_session.json`)

Used by `hooks.json` (`superagent-recall-audit` and optional `superagent-mandate-gate`):

```json
{
  "run_dir": "/abs/path/.superagent/runs/20261127-...",
  "read_only": true,
  "forbidden_patterns": ["git\\s+push", "rm\\s+-rf"]
}
```
