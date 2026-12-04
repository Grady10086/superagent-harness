#!/usr/bin/env python3
"""Quality-Driven Self-Evolution Workflow (`run_workflow` script).

Turns Database (`.superagent/runs/*` ledger, Watchdog verdicts, metric grounding)
and Codebase quality (test suite / static checks) into bounded, regression-gated
capability improvements:
  Phase 0: Deterministic Quality Scorecard & Baseline Verification
  Phase 1: Evolution Proposer (`flash`) -> Concrete Candidates
  Phase 2: Regression-Gated Promotion (`observe` = proposals only; `auto` = isolated branch + test gate + Verifier)
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any


def _load_state_store() -> Any:
    candidates = []
    if args.get("state_store_path"):
        candidates.append(Path(str(args["state_store_path"])).expanduser())
    candidates.append(
        Path.home()
        / ".gemini"
        / "config"
        / "plugins"
        / "superagent-harness"
        / "skills"
        / "superagent-harness"
        / "scripts"
        / "state_store.py"
    )
    for ws in WORKSPACES:
        candidates.append(
            Path(ws) / ".agents" / "plugins" / "superagent-harness" / "skills" / "superagent-harness" / "scripts" / "state_store.py"
        )
    for path in candidates:
        if path.is_file():
            spec = importlib.util.spec_from_file_location("superagent_state_store", str(path))
            if spec and spec.loader:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                return mod
    raise FileNotFoundError("Could not locate state_store.py")


state_store = _load_state_store()

PROPOSAL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["diagnosis_summary", "proposals"],
    "properties": {
        "diagnosis_summary": {"type": "string"},
        "proposals": {
            "type": "array",
            "minItems": 1,
            "maxItems": 5,
            "items": {
                "type": "object",
                "required": [
                    "proposal_id",
                    "category",
                    "target_file",
                    "evidence_refs",
                    "rationale",
                    "expected_metric_impact",
                    "concrete_change",
                ],
                "properties": {
                    "proposal_id": {"type": "string"},
                    "category": {
                        "type": "string",
                        "enum": ["rule_or_prompt", "deterministic_gate", "knowledge_base", "regression_test"],
                    },
                    "target_file": {"type": "string"},
                    "evidence_refs": {"type": "array", "items": {"type": "string"}},
                    "rationale": {"type": "string"},
                    "expected_metric_impact": {"type": "string"},
                    "concrete_change": {"type": "string"},
                },
            },
        },
    },
}

VERIFIER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["approved", "summary", "checks_passed", "rejected_proposals"],
    "properties": {
        "approved": {"type": "boolean"},
        "summary": {"type": "string"},
        "checks_passed": {"type": "array", "items": {"type": "string"}},
        "rejected_proposals": {"type": "array", "items": {"type": "string"}},
    },
}


def resolve_runs_root(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit).expanduser().resolve()
    if WORKSPACES:
        return Path(WORKSPACES[0]) / ".superagent" / "runs"
    return Path.home() / ".gemini" / "antigravity" / "scratch" / ".superagent" / "runs"


async def run_evolution() -> str:
    admission_mode = str(args.get("admission_mode") or "observe").strip()
    if admission_mode not in ("observe", "auto"):
        raise ValueError("evolve_wf.py supports admission_mode 'observe' or 'auto'.")
    runs_root = resolve_runs_root(args.get("runs_root"))
    test_cmd = str(args.get("test_cmd") or "").strip()

    phase("Deterministic Quality Scorecard")
    scorecard = state_store.compute_quality_scorecard(runs_root)
    log(
        f"Scanned {scorecard['total_runs']} run(s) | quality_score={scorecard['quality_score']} | "
        f"first_pass={scorecard['watchdog_first_pass_rate']} | metric_warnings={scorecard['total_metric_warnings']}"
    )

    test_status = "not_configured"
    if test_cmd:
        try:
            test_out = await call_tool("run_command", CommandLine=test_cmd, WaitMsBeforeAsync=10000, toolSummary="Run baseline test suite")
            test_status = f"passed: {test_out[:400]}"
        except Exception as exc:
            test_status = f"failed: {exc}"
        log(f"Baseline test_cmd status: {test_status.splitlines()[0]}")

    phase("Evolution Proposer (First-Principles Diagnosis)")
    proposer_prompt = f"""You are the Super-Agent Evolution Proposer.
Analyze our empirical Database Quality Scorecard (run ledgers, Watchdog verdicts, metric grounding) and Codebase test status.
Propose 1–5 concrete, minimal, high-leverage improvements grounded strictly in observed failure patterns.
Never invent metrics or speculate without citing `evidence_refs` (run IDs, failure patterns, or file paths).

## Baseline Quality Scorecard
```json
{json.dumps(scorecard, indent=2, ensure_ascii=False)}
```

## Codebase Baseline Test Status
{test_status}
"""
    plan = await agent(proposer_prompt, schema=PROPOSAL_SCHEMA, role="Evolution Proposer", model="flash")

    out_dir = runs_root.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    proposals_json_path = out_dir / "evolution_proposals.json"
    proposals_md_path = out_dir / "evolution_proposals.md"
    proposals_json_path.write_text(json.dumps({"scorecard": scorecard, "plan": plan}, indent=2, ensure_ascii=False), encoding="utf-8")

    md_lines = [
        "# Super-Agent Evolution Proposals",
        "",
        f"- **Baseline Quality Score**: `{scorecard['quality_score']}` (`{scorecard['total_runs']}` runs, `{scorecard['total_tickets']}` tickets)",
        f"- **Baseline Test Status**: `{test_status.splitlines()[0]}`",
        "",
        "## Diagnosis",
        plan["diagnosis_summary"],
        "",
        "## Proposals",
    ]
    for p in plan["proposals"]:
        md_lines.extend(
            [
                f"### {p['proposal_id']} — `{p['category']}` → `{p['target_file']}`",
                f"- **Evidence**: {', '.join(p['evidence_refs'])}",
                f"- **Expected Impact**: {p['expected_metric_impact']}",
                f"- **Rationale**: {p['rationale']}",
                f"- **Concrete Change**:\n\n{p['concrete_change']}",
                "",
            ]
        )
    proposals_md_path.write_text("\n".join(md_lines), encoding="utf-8")
    state_store.record_evolution_event(runs_root, "EVOLUTION_PROPOSED", {"scorecard": scorecard, "proposals_path": str(proposals_md_path)})

    if admission_mode == "observe" or not WORKSPACES:
        log(f"Observe mode: proposals saved to {proposals_md_path}")
        return str(proposals_md_path)

    phase("Isolated Implementation & Blind Code Review Gate (auto)")
    impl_schema = {
        "type": "object",
        "required": ["modified_files", "unified_diff", "test_command_run", "test_exit_code", "raw_test_stdout"],
        "properties": {
            "modified_files": {"type": "array", "items": {"type": "string"}},
            "unified_diff": {"type": "string"},
            "test_command_run": {"type": "string"},
            "test_exit_code": {"type": "integer"},
            "raw_test_stdout": {"type": "string"},
        },
    }
    implementer_prompt = f"""Implement ONLY the highest-confidence, non-breaking proposals below in this isolated branch workspace, and add regression tests where applicable.
Run `{test_cmd or 'python3 -m unittest'}` and capture `git diff` plus exact raw test output. Do NOT include persuasive self-grading prose.

```json
{json.dumps(plan['proposals'], indent=2, ensure_ascii=False)}
```
"""
    impl_artifact = await agent(
        implementer_prompt,
        schema=impl_schema,
        role="Evolution Implementer",
        workspace="branch",
        model="inherit",
    )

    mech_ok = (
        int(impl_artifact.get("test_exit_code", 1)) == 0
        and bool((impl_artifact.get("unified_diff") or "").strip())
    )
    verdict = await agent(
        f"""You are a Context-Isolated Blind Code Reviewer enforcing Mill's Law on self-evolution patches.
Audit ONLY the raw `unified_diff`, `test_exit_code`, and `raw_test_stdout` against the approved proposals.
Reject immediately (`approved: false`) if:
- `mech_ok` is False (`{mech_ok}`),
- assertions/mandates/gates were weakened or deleted (reward hacking),
- claimed changes in `proposals` are absent from `unified_diff`, or
- new code lacks regression coverage.

## Approved Proposals
```json
{json.dumps(plan['proposals'], indent=2, ensure_ascii=False)}
```

## Raw Implementation Artifact (No Self-Grading)
```json
{json.dumps(impl_artifact, indent=2, ensure_ascii=False)}
```
""",
        schema=VERIFIER_SCHEMA,
        role="Blind Evolution Code Reviewer",
        model="inherit",
    )
    if not mech_ok:
        verdict["approved"] = False
    state_store.record_evolution_event(runs_root, "EVOLUTION_VERIFIED", {"verdict": verdict, "mechanical_ok": mech_ok, "baseline_score": scorecard["quality_score"]})
    log(f"Blind Evolution Code Reviewer: approved={verdict['approved']} | {verdict['summary']}")
    return str(proposals_md_path)


out_path = await run_evolution()
print(f"SUPERAGENT_EVOLUTION_PATH={out_path}")
