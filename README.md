# Super-Agent Research Harness (`superagent-harness`)

An Antigravity plugin implementing **DeepSeek Harness (`dsh`) / Super-Agent** design principles tailored for **Physical AI**, **Spatial Intelligence**, and **Multimodal LLM (MLLM)** research workflows.

## Architecture Overview

1. **Router-Worker Separation (`harness_wf.py`)**
   - A lightweight **Router** (`flash`) parses the research goal, filters noise, and emits a dependency-aware DAG of bounded **Tickets**.
   - Parallel isolated **Workers** (`parallel` / `workspace="branch"` when editing code) execute single-responsibility tasks without polluting the coordinator's context.
2. **Ticket & Mandate Admission (`state_store.py`)**
   - Every Ticket carries an immutable **Mandate** (`scope`, `non_goals`, `read_only`, `acceptance_criteria`, `max_repair_rounds`).
   - Supports three admission levels modeled on `dsh-superagent`: `off` (plan only), `observe` (read-only execution), and `auto` (full execution + bounded auto-repair).
3. **Inline / Spill Context & Chain of Recall (`state_store.py`)**
   - Full worker outputs and raw logs are spilled to `.superagent/runs/<run_id>/spill/<ticket_id>_v<attempt>.md`.
   - Only compact Inline Briefs (`inline/<ticket_id>.json`) and explicit `recall_id` pointers flow between stages.
   - `ledger.jsonl` records every causal link (`RUN_INITIALIZED -> TICKET_CREATED -> WORKER_SPILLED -> WATCHDOG_VERDICT -> REPORT_SYNTHESIZED`) for on-demand Chain-of-Recall traversal.
4. **Watchdog & Verifier Loop (`harness_wf.py`)**
   - An independent persistent **Watchdog/Verifier** audits outputs against each Ticket's Mandate and triggers targeted repair rounds on drift or missing evidence.
5. **Lifecycle Hooks (`hooks.json`)**
   - `superagent-recall-audit` (`PostToolUse`): automatically records tool executions to `ledger.jsonl` when an active `.superagent/active_session.json` exists in `cwd`.
   - `superagent-mandate-gate` (`PreToolUse`, disabled by default): optional strict `run_command` gate enforcing active Mandate constraints.

## Installation

### Global Antigravity Plugin

```bash
git clone https://github.com/Grady10086/superagent-harness.git ~/.gemini/config/plugins/superagent-harness
```

### Workspace-Scoped Plugin

```bash
git clone https://github.com/Grady10086/superagent-harness.git .agents/plugins/superagent-harness
```

## Verification

Run the unit tests (Python 3.8+, stdlib only):

```bash
python3 skills/superagent-harness/scripts/test_harness.py -v
```
