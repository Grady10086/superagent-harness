# Architecture: DeepSeek Super-Agent Harness → Antigravity

This plugin adapts the core patterns from **DeepSeek Harness (`dsh`)** and *Exploring Super-agent Design* (`dsh-superagent-prototype`) to Antigravity's native orchestration primitives.

## Concept Mapping

| DeepSeek Harness (`dsh` / Super-Agent) | Implementation in `superagent-harness` |
| :--- | :--- |
| **Deterministic Admission Gate** (`off` / `observe` / `auto`) | `state_store.admission_check()` + `validate_and_partition_tickets()` enforce mode bounds before/after Router planning; optional `hooks.json` `PreToolUse` gate. |
| **Lightweight Router** (attention-budget coordinator) | Phase 1 `agent(..., model="flash")` outputs structured DAG of Tickets without reading raw repo/logs. |
| **Ticket & Immutable Mandate** | `tickets/<id>.json` persists `mandate` + SHA-256 `mandate_hash`; `observe` mode forces `read_only=true` and `use_isolated_workspace=false`. |
| **Isolated Parallel Workers** | `parallel(chunk, ...)` across Kahn-sorted DAG waves; code-editing workers in `auto` mode get `workspace="branch"`. |
| **Inline / Spill Memory Tiering** | `spill_worker_result()` writes full `detailed_body` to `spill/<tid>_v<n>.md` and returns a bounded Inline Brief (`<= 1000` char summary + `recall_id`). |
| **Chain of Recall** | `ledger.jsonl` records `parent_ids` linking `RUN_INITIALIZED -> TICKET_CREATED -> WORKER_SPILLED -> WATCHDOG_VERDICT -> REPORT_SYNTHESIZED`; `state_store.py recall` traverses any ID. |
| **Watchdog & Verifier** | Persistent context-keeping `watchdog = agent(..., model="flash")` audits compliance against Mandates and triggers bounded repair waves (`max_repair_rounds <= 3`). |

## Domain Checklists for AI Research

- **`physical_ai`**: Action-space units/bounds, control frequency (Hz), coordinate frames (robot base vs world vs camera), sim-to-real assumptions, multi-seed variance, physical safety constraints.
- **`spatial_intelligence`**: Right/left-handed coordinate conventions, SE(3) transforms, camera intrinsics/extrinsics, metric vs relative scale, occlusion/view-consistency edge cases, 3D evaluation metrics.
- **`mllm`**: Vision/audio/video tokenizer & patch budget, context-length vs image-tile trade-offs, prompt/benchmark leakage, zero-shot vs fine-tuned comparability, hallucination/grounding metrics.
