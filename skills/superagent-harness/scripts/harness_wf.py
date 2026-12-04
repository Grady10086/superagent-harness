#!/usr/bin/env python3
"""Super-Agent Research Harness (`run_workflow` script).

Implements DeepSeek Harness (`dsh`) / Super-Agent principles in Antigravity:
  Phase 0: Deterministic Admission Gate, Ledger Init & Hook Session Activation
  Phase 1: Lightweight Router -> Immutable Tickets & Mandates (with 1 corrective retry)
  Phase 2: Fault-Tolerant Wave-based Parallel Workers with Inline/Spill & Metric Grounding
  Phase 3: Independent Persistent Watchdog/Verifier & Multi-Round Bounded Auto-Repair Loop
  Phase 4: Chain-of-Recall Synthesizer -> Final Report (with Verification Warning Banner)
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
        candidates.append(
            Path(ws) / ".agents" / "skills" / "superagent-harness" / "scripts" / "state_store.py"
        )
    for path in candidates:
        if path.is_file():
            spec = importlib.util.spec_from_file_location("superagent_state_store", str(path))
            if spec and spec.loader:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                return mod
    raise FileNotFoundError(
        "Could not locate state_store.py in plugin or workspace paths: "
        + ", ".join(str(p) for p in candidates)
    )


state_store = _load_state_store()

DOMAIN_GUIDANCE: dict[str, str] = {
    "physical_ai": (
        "Domain Focus: Physical AI (VLA, world models, sim-to-real, robotics control). "
        "Reason from first principles (dynamics, DOFs, latency, observability): explicitly verify "
        "action-space parameterization/units, control frequency, coordinate frames, sim-to-real domain gap "
        "assumptions, seed variance, and safety/joint limits."
    ),
    "spatial_intelligence": (
        "Domain Focus: Spatial Intelligence (3D reconstruction, 3DGS, NeRF, SLAM, spatial VLM benchmarks). "
        "Reason from first principles (projective geometry, SE(3)/Sim(3) group structure, scale identifiability): "
        "explicitly verify coordinate conventions, camera intrinsics/extrinsics, metric scale, "
        "occlusion/view-consistency edge cases, and quantitative 3D metrics (Chamfer, PSNR, ATE)."
    ),
    "mllm": (
        "Domain Focus: Multimodal Large Language Models (vision/audio/video encoders, alignment, reasoning, evals). "
        "Reason from first principles (information bottleneck, token budget, causal attribution): "
        "explicitly verify visual token / patch budget, prompt or benchmark leakage, zero-shot vs fine-tuned parity, "
        "hallucination benchmarks, and ablation rigor."
    ),
    "general_research": (
        "Domain Focus: AI Research & Engineering. Reason from first principles (causal isolation, falsifiability, "
        "minimal baselines): explicitly verify baseline parity, experimental controls, reproducibility, and concrete file/command evidence."
    ),
}

FIRST_PRINCIPLES_DIRECTIVE = (
    "First-Principles & Core Laws Protocol: "
    "(1) First Principles: reduce to fundamental axioms/invariants rather than surface analogies; "
    "(2) Epistemic Split: separate Observed Facts (file:line, stdout, equations) from Derivations and Hypotheses; "
    "(3) Mill's Law: never self-certify without mechanical + raw artifact evidence (an independent Blind Reviewer will audit your raw code/diffs against your claims); "
    "(4) Joint-Penalty Law (C_max < 1): plan invariants deeply upfront and batch independent tool calls in parallel rather than fragmented multi-turn thrashing—correctness strictly dominates brevity."
)

ROUTER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["objective_summary", "tickets"],
    "properties": {
        "objective_summary": {"type": "string"},
        "tickets": {
            "type": "array",
            "minItems": 1,
            "maxItems": 8,
            "items": {
                "type": "object",
                "required": [
                    "ticket_id",
                    "title",
                    "task_kind",
                    "instructions",
                    "depends_on",
                    "worker_model",
                    "use_isolated_workspace",
                    "mandate",
                ],
                "properties": {
                    "ticket_id": {"type": "string"},
                    "title": {"type": "string"},
                    "task_kind": {"type": "string", "enum": list(state_store.VALID_TASK_KINDS)},
                    "instructions": {"type": "string"},
                    "depends_on": {"type": "array", "items": {"type": "string"}},
                    "worker_model": {"type": "string", "enum": ["flash", "pro", "inherit"]},
                    "use_isolated_workspace": {"type": "boolean"},
                    "mandate": {
                        "type": "object",
                        "required": ["scope", "non_goals", "read_only", "acceptance_criteria", "max_repair_rounds"],
                        "properties": {
                            "scope": {"type": "string"},
                            "non_goals": {"type": "array", "items": {"type": "string"}},
                            "read_only": {"type": "boolean"},
                            "acceptance_criteria": {"type": "array", "items": {"type": "string"}},
                            "max_repair_rounds": {"type": "integer"},
                        },
                    },
                },
            },
        },
    },
}

WORKER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": [
        "status",
        "summary",
        "key_findings",
        "metrics",
        "verification_evidence",
        "artifacts_created",
        "commands_run",
        "blockers",
        "confidence",
        "detailed_body",
    ],
    "properties": {
        "status": {"type": "string", "enum": ["completed", "partial", "blocked"]},
        "summary": {"type": "string"},
        "key_findings": {"type": "array", "items": {"type": "string"}},
        "metrics": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["dataset", "metric_name", "value", "baseline", "source_ref"],
                "properties": {
                    "dataset": {"type": "string"},
                    "metric_name": {"type": "string"},
                    "value": {"type": "string"},
                    "baseline": {"type": "string"},
                    "source_ref": {"type": "string"},
                },
            },
        },
        "verification_evidence": {"type": "array", "items": {"type": "string"}},
        "artifacts_created": {"type": "array", "items": {"type": "string"}},
        "commands_run": {"type": "array", "items": {"type": "string"}},
        "blockers": {"type": "array", "items": {"type": "string"}},
        "confidence": {"type": "number"},
        "detailed_body": {"type": "string"},
    },
}

WATCHDOG_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["overall_passed", "summary", "verdicts"],
    "properties": {
        "overall_passed": {"type": "boolean"},
        "summary": {"type": "string"},
        "verdicts": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["ticket_id", "status", "reason", "repair_instruction"],
                "properties": {
                    "ticket_id": {"type": "string"},
                    "status": {
                        "type": "string",
                        "enum": [
                            "PASS",
                            "DRIFT",
                            "INSUFFICIENT_EVIDENCE",
                            "STALLED",
                            "MECHANICAL_FAIL",
                            "BLIND_REVIEW_FAIL",
                        ],
                    },
                    "reason": {"type": "string"},
                    "repair_instruction": {"type": "string"},
                },
            },
        },
    },
}

BLIND_REVIEW_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["verdict", "summary", "discrepancies", "repair_instruction"],
    "properties": {
        "verdict": {
            "type": "string",
            "enum": ["PASS", "CLAIM_MISMATCH", "REWARD_HACKING", "BUG_OR_UNTESTED"],
        },
        "summary": {"type": "string"},
        "discrepancies": {"type": "array", "items": {"type": "string"}},
        "repair_instruction": {"type": "string"},
    },
}


def resolve_run_root(explicit_root: str | None) -> Path:
    if explicit_root:
        return Path(explicit_root).expanduser().resolve()
    if WORKSPACES:
        return Path(WORKSPACES[0]) / ".superagent" / "runs"
    return Path.home() / ".gemini" / "antigravity" / "scratch" / ".superagent" / "runs"


def build_worker_prompt(
    ticket: dict[str, Any],
    inline_map: dict[str, dict[str, Any]],
    domain_note: str,
    ws_mode: str,
    repair_instruction: str | None = None,
) -> str:
    dep_blocks = []
    for dep_id in ticket["depends_on"]:
        brief = inline_map.get(dep_id)
        if brief:
            mech_ok = (brief.get("mechanical_gate") or {}).get("mechanical_passed", True)
            dep_blocks.append(
                json.dumps(
                    {
                        "recall_id": brief["recall_id"],
                        "ticket_id": dep_id,
                        "trust_tier": "VERIFIED_MECHANICAL" if mech_ok and brief["status"] != "blocked" else "QUARANTINED_CHECK_SPILL",
                        "summary": brief["summary"],
                        "key_findings": brief["key_findings"],
                        "spill_path": brief["spill_path"],
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )

    mandate_json = json.dumps(ticket["mandate"], ensure_ascii=False, indent=2)
    repair_section = (
        f"\n## Watchdog Repair Directive (MUST ADDRESS)\n{repair_instruction}\n"
        if repair_instruction
        else ""
    )
    deps_section = "\n".join(dep_blocks) if dep_blocks else "None (wave-0 root ticket)."
    branch_note = (
        "\n- **Branch Isolation Active (`workspace=\"branch\"`)**: Downstream waves do NOT automatically merge this branch. "
        "Include exact changed file paths and a concise `git diff` / patch block inside `detailed_body` so downstream tickets can recall/apply it."
        if ws_mode == "branch"
        else ""
    )

    return f"""Execute Ticket `{ticket['ticket_id']}`: {ticket['title']}

{domain_note}

## Immutable Mandate (DO NOT VIOLATE)
```json
{mandate_json}
```
- If `read_only` is true, DO NOT edit, create, or delete repository files or run mutating commands.
- Stay strictly inside `scope` and respect `non_goals`.
- Every claim in `key_findings` and every number in `metrics` MUST appear verbatim with its `source_ref` in `verification_evidence` or `detailed_body`.{branch_note}
- {FIRST_PRINCIPLES_DIRECTIVE}

## Predecessor Inline Context & Chain-of-Recall Pointers
If you need deeper raw details from a predecessor ticket, read its `spill_path` directly with `read_file`:
{deps_section}
{repair_section}
## Task Instructions
{ticket['instructions']}

Return your result strictly via `finish` matching the output schema. Put concise takeaways in `summary` (<= 800 chars) and rich technical details, equations, tables, diffs, or citations in `detailed_body` (which will be spilled to disk).
"""


async def route_with_retry(
    router_prompt: str,
    run_dir: Path,
    admission_mode: str,
    init_event_id: str,
) -> tuple[dict[str, Any], list[list[dict[str, Any]]]]:
    """Invoke Router and allow 1 deterministic correction retry if DAG/schema validation fails."""
    plan = await agent(router_prompt, schema=ROUTER_SCHEMA, role="Super-Agent Router", model="flash")
    try:
        waves = state_store.validate_and_partition_tickets(
            run_dir,
            plan["tickets"],
            admission_mode=admission_mode,
            parent_event_id=init_event_id,
        )
        return plan, waves
    except ValueError as err:
        log(f"Router plan validation failed ({err}); requesting 1 corrective retry.")
        state_store.append_ledger(run_dir, "ROUTER_VALIDATION_RETRY", {"error": str(err)}, parent_ids=[init_event_id])
        fix_prompt = (
            f"{router_prompt}\n\n## Previous Plan Validation Error (FIX THIS)\n"
            f"{err}\nEnsure all `ticket_id` values are unique, `depends_on` forms an acyclic DAG, "
            f"and every referenced dependency exists."
        )
        plan = await agent(fix_prompt, schema=ROUTER_SCHEMA, role="Super-Agent Router (Retry)", model="flash")
        waves = state_store.validate_and_partition_tickets(
            run_dir,
            plan["tickets"],
            admission_mode=admission_mode,
            parent_event_id=init_event_id,
        )
        return plan, waves


async def execute_harness() -> str:
    objective = str(args.get("objective") or "").strip()
    domain = str(args.get("domain") or "general_research").strip()
    admission_mode = str(args.get("admission_mode") or "observe").strip()
    max_parallel = state_store.safe_int(args.get("max_parallel"), default=4, lo=1, hi=8)
    run_root = resolve_run_root(args.get("run_root"))

    phase("Admission & Session Bootstrap")
    meta = state_store.init_run(run_root, objective, domain, admission_mode)
    run_dir = Path(meta["run_dir"])
    domain = meta["domain"]
    domain_note = DOMAIN_GUIDANCE[domain]
    log(f"Initialized run {meta['run_id']} | domain={domain} | admission={admission_mode}")
    log(f"Run directory: {run_dir}")

    active_ws = Path(WORKSPACES[0]) if WORKSPACES else None
    if active_ws is not None:
        state_store.write_active_session(
            active_ws,
            run_dir=run_dir,
            run_id=meta["run_id"],
            read_only=(admission_mode != "auto"),
        )

    try:
        phase("Router: Ticket & Mandate Decomposition")
        ws_summary = f"Active workspaces: {list(WORKSPACES)}" if WORKSPACES else "No active workspace (scratch/research mode)."
        router_prompt = f"""You are the Super-Agent Router (Coordinator).
Your job is ONLY to decompose the research/engineering objective into a clean DAG of bounded Tickets with strict Mandates.
Do NOT execute code, do NOT read large files, and do NOT solve the research task yourself.

## Objective
{objective}

## Environment & Policy
- {ws_summary}
- {domain_note}
- {FIRST_PRINCIPLES_DIRECTIVE}
- Admission Mode: `{admission_mode}` (`off` = plan only; `observe` = read-only research/audit; `auto` = allows code edits & repair).
- Use `T-01`, `T-02`, ... for `ticket_id`. Decompose along causal bottlenecks, invariants, and falsifiable hypotheses rather than superficial file splits.
- Keep `depends_on` minimal so independent tickets run concurrently in parallel waves.
- Use `worker_model: "flash"` for literature triage / fast checks, and `"pro"` or `"inherit"` for deep mathematical, spatial, MLLM, or coding tasks.
- Set `use_isolated_workspace: true` ONLY for parallel/independent code-editing experiments under `auto` mode whose outputs do not need to be directly inherited on disk by downstream tickets.
"""
        plan, waves = await route_with_retry(router_prompt, run_dir, admission_mode, meta["init_event_id"])
        log(f"Router produced {sum(len(w) for w in waves)} ticket(s) across {len(waves)} wave(s).")

        if admission_mode == "off":
            plan_path = run_dir / "final_report.md"
            plan_path.write_text(
                f"# Super-Agent Plan Only (`admission_mode=off`)\n\n{plan['objective_summary']}\n\n"
                f"Tickets created in `{run_dir / 'tickets'}`.\n",
                encoding="utf-8",
            )
            log(f"Admission mode is 'off'. Stopping after Router plan: {plan_path}")
            return f"Plan generated at {run_dir}"

        phase("Parallel Workers: Wave Execution")
        inline_map: dict[str, dict[str, Any]] = {}
        ticket_by_id: dict[str, dict[str, Any]] = {}
        attempt_counts: dict[str, int] = {}

        async def run_one_ticket(ticket: dict[str, Any], repair_instruction: str | None = None) -> dict[str, Any]:
            tid = ticket["ticket_id"]
            attempt = attempt_counts.get(tid, 0) + 1
            attempt_counts[tid] = attempt
            ticket_by_id[tid] = ticket

            ws_mode = "inherit"
            if (
                admission_mode == "auto"
                and not ticket["mandate"]["read_only"]
                and ticket.get("use_isolated_workspace")
                and len(WORKSPACES) > 0
            ):
                ws_mode = "branch"

            prompt = build_worker_prompt(ticket, inline_map, domain_note, ws_mode=ws_mode, repair_instruction=repair_instruction)
            try:
                res = await agent(
                    prompt,
                    schema=WORKER_SCHEMA,
                    role=f"{tid} (v{attempt}): {ticket['title'][:40]}",
                    type_name="self",
                    workspace=ws_mode,
                    model=ticket["worker_model"],
                )
            except Exception as exc:
                log(f"[{tid} v{attempt}] Worker failed with exception: {exc}")
                res = {
                    "status": "blocked",
                    "summary": f"Worker execution failed: {exc}",
                    "key_findings": [],
                    "metrics": [],
                    "verification_evidence": [],
                    "artifacts_created": [],
                    "commands_run": [],
                    "blockers": [str(exc)],
                    "confidence": 0.0,
                    "detailed_body": f"Worker raised an unhandled exception on attempt {attempt}:\n\n{exc}",
                }
                state_store.append_ledger(run_dir, "WORKER_FAILED", {"ticket_id": tid, "attempt": attempt, "error": str(exc)})

            parent_recalls = [inline_map[d]["recall_id"] for d in ticket["depends_on"] if d in inline_map]
            brief = state_store.spill_worker_result(
                run_dir,
                ticket,
                res,
                attempt=attempt,
                parent_recall_ids=parent_recalls,
                workspace_dir=active_ws,
                ws_mode=ws_mode,
            )
            inline_map[tid] = brief
            mech = brief["mechanical_gate"]
            log(
                f"[{brief['recall_id']}] {tid} -> status={brief['status']}, mech={'PASS' if mech['mechanical_passed'] else 'FAIL'}, "
                f"code_review_req={mech['code_review_required']}, spill={brief['spill_bytes']}B"
            )
            return brief

        for wave_idx, wave in enumerate(waves):
            log(f"Executing wave {wave_idx} ({len(wave)} ticket(s))")
            for start in range(0, len(wave), max_parallel):
                chunk = wave[start : start + max_parallel]
                await parallel(chunk, lambda t: run_one_ticket(t))

        blind_reviews: dict[str, dict[str, Any]] = {}

        async def run_blind_code_review_for_ticket(ticket: dict[str, Any]) -> dict[str, Any]:
            """Mill's Law: physically context-isolated Blind Code Reviewer (never sees Worker confidence/self-grade)."""
            tid = ticket["ticket_id"]
            brief = inline_map[tid]
            mech = brief.get("mechanical_gate") or {}
            blind_payload = {
                "ticket_id": tid,
                "title": ticket["title"],
                "instructions": ticket["instructions"],
                "mandate": ticket["mandate"],
                "mechanical_hard_gate": mech,
                "claimed_artifacts_created": brief.get("artifacts_created") or [],
                "claimed_commands_run": brief.get("commands_run") or [],
                "claimed_key_findings": brief.get("key_findings") or [],
                "claimed_metrics": brief.get("metrics") or [],
                "spill_path": brief.get("spill_path"),
            }
            blind_prompt = f"""You are a Context-Isolated Blind Code & Evidence Reviewer enforcing Mill's Law.
You have ZERO shared context with the executing Worker, and the Worker's self-reported status/confidence has been stripped.
Do NOT edit any files or run mutating commands.

{domain_note}

## Audit Protocol (Mill's Law)
1. Inspect the actual modified/created files in `verified_artifacts` / `claimed_artifacts_created` AND read `spill_path` with `read_file` (plus read-only `git diff` / `git status` if applicable).
2. Check for **CLAIM_MISMATCH**: did the Worker claim code edits, functions, tests, or experimental results that do NOT actually exist in the files/diffs?
3. Check for **REWARD_HACKING**: did the Worker weaken/delete assertions, mock out the core logic under test, hardcode expected outputs, or bypass Mandate `non_goals`?
4. Check for **BUG_OR_UNTESTED**: are there logic bugs, shape/frame/unit errors, unhandled edge cases, or missing verification tests?
5. If `mechanical_hard_gate.mechanical_passed` is false, you MUST NOT return `PASS`.

## Blind Review Input Packet
```json
{json.dumps(blind_payload, indent=2, ensure_ascii=False)}
```
"""
            rev = await agent(
                blind_prompt,
                schema=BLIND_REVIEW_SCHEMA,
                role=f"Blind Code Review: {tid}",
                type_name="self",
                workspace="inherit",
                model="inherit",
            )
            blind_reviews[tid] = rev
            state_store.append_ledger(
                run_dir,
                "BLIND_CODE_REVIEW",
                {"ticket_id": tid, "recall_id": brief["recall_id"], **rev},
                parent_ids=[brief.get("event_id", tid)],
            )
            log(f"[BlindReview {tid}] verdict={rev['verdict']} | {rev['summary'][:120]}")
            return rev

        async def run_needed_blind_reviews(target_tickets: list[dict[str, Any]]) -> None:
            code_tickets = [
                t
                for t in target_tickets
                if (inline_map.get(t["ticket_id"], {}).get("mechanical_gate") or {}).get("code_review_required")
            ]
            if not code_tickets:
                return
            phase("Context-Isolated Blind Code Review (Mill's Law)")
            log(f"Running isolated Blind Code Review on {len(code_tickets)} code ticket(s)")
            for start in range(0, len(code_tickets), max_parallel):
                chunk = code_tickets[start : start + max_parallel]
                await parallel(chunk, lambda t: run_blind_code_review_for_ticket(t))

        def enforce_hard_gates_on_verdict(raw_verdict: dict[str, Any]) -> dict[str, Any]:
            """Prevent Watchdog from overriding Mechanical Hard Gate or Blind Code Review failures."""
            by_tid = {v["ticket_id"]: dict(v) for v in (raw_verdict.get("verdicts") or [])}
            for tid, ticket in sorted(ticket_by_id.items()):
                brief = inline_map.get(tid) or {}
                mech = brief.get("mechanical_gate") or {"mechanical_passed": True, "hard_failures": []}
                brev = blind_reviews.get(tid)
                cur = by_tid.get(
                    tid,
                    {"ticket_id": tid, "status": "PASS", "reason": "Passed.", "repair_instruction": ""},
                )
                if not mech.get("mechanical_passed", True):
                    hf_text = "; ".join(mech.get("hard_failures") or ["mechanical gate failed"])
                    cur["status"] = "MECHANICAL_FAIL"
                    cur["reason"] = f"Mechanical Hard Gate failed: {hf_text}"
                    cur["repair_instruction"] = cur["repair_instruction"] or f"Fix mechanical hard-gate failures: {hf_text}"
                elif brev and brev.get("verdict") != "PASS":
                    disc = "; ".join(brev.get("discrepancies") or [brev.get("summary", "blind review failed")])
                    cur["status"] = "BLIND_REVIEW_FAIL"
                    cur["reason"] = f"Blind Code Review ({brev['verdict']}): {disc}"
                    cur["repair_instruction"] = brev.get("repair_instruction") or cur["repair_instruction"] or f"Address blind code review defects: {disc}"
                by_tid[tid] = cur

            merged_list = [by_tid[tid] for tid in sorted(by_tid)]
            overall_ok = bool(raw_verdict.get("overall_passed", True)) and all(v["status"] == "PASS" for v in merged_list)
            return {
                "overall_passed": overall_ok,
                "summary": raw_verdict.get("summary", ""),
                "verdicts": merged_list,
            }

        await run_needed_blind_reviews(list(ticket_by_id.values()))

        phase("Watchdog & Mandate Verifier")
        watchdog = agent(
            "You are an independent Watchdog & Mandate Verifier enforcing Mill's Law. You never write production code or do the worker's job; "
            "you strictly audit Mechanical Hard Gate results, Blind Code Review verdicts, and Inline Briefs (reading spill_path files when evidence looks thin) "
            "against each Ticket's immutable Mandate.",
            role="Watchdog & Verifier",
            model="flash",
        )

        def build_audit_payload() -> str:
            items = []
            for tid, ticket in sorted(ticket_by_id.items()):
                items.append({
                    "ticket_id": tid,
                    "mandate": ticket["mandate"],
                    "mandate_hash": ticket["mandate_hash"],
                    "inline_brief": inline_map.get(tid),
                    "blind_code_review": blind_reviews.get(tid),
                })
            return json.dumps(items, indent=2, ensure_ascii=False)

        raw_verdict = await watchdog(
            f"Audit all completed tickets against their immutable Mandates. "
            f"Verify Mechanical Hard Gate compliance, Blind Code Review verdicts, metric grounding (`metric_grounding_warnings`), scope compliance, and {domain_note}\n\n"
            f"If a brief looks suspicious or lacks concrete numbers/citations, use `read_file` on its `spill_path`.\n\n"
            f"```json\n{build_audit_payload()}\n```",
            schema=WATCHDOG_SCHEMA,
        )
        verdict = enforce_hard_gates_on_verdict(raw_verdict)
        state_store.append_ledger(run_dir, "WATCHDOG_VERDICT", {"round": 1, **verdict})
        log(f"Watchdog round 1: overall_passed={verdict['overall_passed']} | {verdict['summary']}")

        repair_round = 0
        max_global_repairs = max((t["mandate"]["max_repair_rounds"] for t in ticket_by_id.values()), default=0)
        while not verdict["overall_passed"] and admission_mode == "auto" and repair_round < max_global_repairs:
            repairable = []
            for v in verdict["verdicts"]:
                if v["status"] != "PASS":
                    tid = v["ticket_id"]
                    t = ticket_by_id.get(tid)
                    if t and attempt_counts.get(tid, 1) <= t["mandate"]["max_repair_rounds"]:
                        repairable.append((t, v["repair_instruction"]))

            if not repairable:
                break

            repair_round += 1
            phase(f"Watchdog-Triggered Repair Wave (Round {repair_round})")
            log(f"Dispatching {len(repairable)} repair worker(s)")
            for start in range(0, len(repairable), max_parallel):
                chunk = repairable[start : start + max_parallel]
                await parallel(chunk, lambda pair: run_one_ticket(pair[0], repair_instruction=pair[1]))

            await run_needed_blind_reviews([pair[0] for pair in repairable])

            raw_verdict = await watchdog(
                f"Re-audit the repaired tickets (round {repair_round}, preserving prior context). Updated briefs & blind reviews:\n\n"
                f"```json\n{build_audit_payload()}\n```",
                schema=WATCHDOG_SCHEMA,
            )
            verdict = enforce_hard_gates_on_verdict(raw_verdict)
            state_store.append_ledger(run_dir, "WATCHDOG_VERDICT_REPAIR", {"round": repair_round + 1, **verdict})
            log(f"Watchdog post-repair round {repair_round}: overall_passed={verdict['overall_passed']} | {verdict['summary']}")

        del watchdog

        phase("Online Distillation & Synthesizer (Scale-Out-Then-Scale-In)")
        wd_map = {v["ticket_id"]: v for v in verdict.get("verdicts", [])}
        distilled_packet = state_store.build_distilled_context_packet(
            objective=objective,
            domain=domain,
            tickets_by_id=ticket_by_id,
            inline_map=inline_map,
            blind_reviews=blind_reviews,
            watchdog_verdicts=wd_map,
        )
        (run_dir / "distilled_packet.json").write_text(
            json.dumps(distilled_packet, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        synth_prompt = f"""You are the Research Synthesizer for run `{meta['run_id']}` operating under the Scale-Out-Then-Scale-In Law.

## Prefix-Aligned Canonical Distillate Packet
Use ONLY `verified_distillates` as established conclusions (read their `spill_path` with `read_file` when exact equations, diffs, or benchmark tables are needed).
Treat `quarantined_outputs` strictly as unverified/disputed items—NEVER merge them as established facts!

```json
{json.dumps(distilled_packet, indent=2, ensure_ascii=False)}
```

## Watchdog Final Verdict
```json
{json.dumps(verdict, indent=2, ensure_ascii=False)}
```

Include a `Chain of Recall & Blind Review` table at the end mapping each `ticket_id` -> `recall_id` -> `spill_path` -> `Mechanical Gate` -> `Blind Code Review` -> `Watchdog Status`.
Return the complete markdown report via `finish` (`type: string`).
"""
        final_report = await agent(synth_prompt, schema={"type": "string"}, role="Research Synthesizer", model="inherit")

        if not verdict.get("overall_passed"):
            failed = [v for v in verdict.get("verdicts", []) if v.get("status") != "PASS"]
            banner_lines = [
                "> [!WARNING]",
                f"> **Watchdog Verification Incomplete (`admission_mode={admission_mode}`)**: {verdict.get('summary', '')}",
            ]
            for f in failed:
                banner_lines.append(f"> - `{f.get('ticket_id')}` (`{f.get('status')}`): {f.get('reason')}")
            final_report = "\n".join(banner_lines) + "\n\n" + final_report

        report_path = run_dir / "final_report.md"
        report_path.write_text(final_report, encoding="utf-8")
        state_store.append_ledger(run_dir, "REPORT_SYNTHESIZED", {"report_path": str(report_path)})
        log(f"Final report written to {report_path}")
        return str(report_path)
    finally:
        if active_ws is not None:
            state_store.clear_active_session(active_ws, meta["run_id"])


result_path = await execute_harness()
print(f"SUPERAGENT_REPORT_PATH={result_path}")
