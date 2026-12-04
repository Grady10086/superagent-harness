# Architecture: DeepSeek Super-Agent Harness → Antigravity

This plugin adapts the core patterns from **DeepSeek Harness (`dsh`)** and *Exploring Super-agent Design* (`dsh-superagent-prototype`) to Antigravity's native orchestration primitives.

## Concept Mapping

| DeepSeek Harness (`dsh` / Super-Agent) | Implementation in `superagent-harness` |
| :--- | :--- |
| **Deterministic Fast Path & Admission** (`off` / `observe` / `auto`) | `fast_watch.py` (zero-LLM anomaly scan for `/schedule`), `state_store.admission_check()`, `validate_and_partition_tickets()`, and `hooks.json` `PreToolUse` (`run_command\|write_file\|edit_file`). |
| **Lightweight Router** (attention-budget coordinator) | Phase 1 `route_with_retry(..., model="flash")` outputs structured DAG of Tickets with 1 corrective retry on schema/DAG errors. |
| **Ticket & Immutable Mandate** | `tickets/<id>.json` persists `mandate` + SHA-256 `mandate_hash`; `observe` mode forces `read_only=true` and `use_isolated_workspace=false`. |
| **Fault-Tolerant Parallel Workers** | `parallel(chunk, ...)` across Kahn-sorted DAG waves with per-ticket exception isolation; code-editing workers in `auto` mode can use `workspace="branch"` with explicit diff/patch spill instructions. |
| **Inline / Spill + Metric Grounding** | `spill_worker_result()` writes full `detailed_body` to `spill/<tid>_v<n>.md`, saves versioned `inline/<tid>_v<n>.json` + latest `inline/<tid>.json`, and runs `check_metric_grounding()` against reported metrics. |
| **Recursive Chain of Recall** | File-locked `ledger.jsonl` links `RUN_INITIALIZED -> TICKET_CREATED -> WORKER_SPILLED -> WATCHDOG_VERDICT -> REPORT_SYNTHESIZED`; `chain_of_recall()` performs bidirectional BFS across events, `parent_ids`, and `depends_on`. |
| **Multi-Round Watchdog & Verifier** | Persistent context-keeping `watchdog = agent(..., model="flash")` audits compliance and drives bounded `while` repair waves up to `max_repair_rounds <= 3`. |
| **Mill's Law (Mechanical Gate + Blind Code Review)** | `verify_worker_output_mechanically()` blocks empty spin, dangling/0B files, syntax errors, and `read_only` violations; every code ticket spawns a context-isolated `Blind Code Reviewer` (stripped of Worker confidence/self-grade) that Watchdog cannot override. |
| **Joint-Penalty & Order-Preservation ($C_{\max} < 1$)** | `compute_quality_scorecard()` caps joint turn/repair/warning penalties at `C_MAX = 0.25 < 1.0`, guaranteeing any verified run (`>= 0.75`) strictly outranks any unverified/cheating run (`<= 0.50`). |
| **Scale-Out-Then-Scale-In Distillation** | `build_distilled_context_packet()` enforces an invariant prefix and isolates `quarantined_outputs` from `verified_distillates` before synthesis. |

## Domain Checklists for AI Research

- **`physical_ai`**: Action-space units/bounds, control frequency (Hz), coordinate frames (robot base vs world vs camera), sim-to-real assumptions, multi-seed variance, physical safety constraints.
- **`spatial_intelligence`**: Right/left-handed coordinate conventions, SE(3) transforms, camera intrinsics/extrinsics, metric vs relative scale, occlusion/view-consistency edge cases, 3D evaluation metrics.
- **`mllm`**: Vision/audio/video tokenizer & patch budget, context-length vs image-tile trade-offs, prompt/benchmark leakage, zero-shot vs fine-tuned comparability, hallucination/grounding metrics.
