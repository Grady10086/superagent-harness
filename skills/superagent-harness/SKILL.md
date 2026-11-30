---
name: superagent-harness
description: >-
  DeepSeek-inspired Super-Agent Research Harness for Physical AI, Spatial
  Intelligence, and Multimodal LLM (MLLM) workflows. Use when orchestrating
  multi-step AI research, paper/codebase audits, parallel experiment pipelines,
  or scheduled monitoring using Router-Worker decoupling, Ticket & Mandate
  admission gates, Inline/Spill + Chain-of-Recall memory, and Watchdog
  verification.
---

# Super-Agent Research Harness

Run structured, bounded, high-signal multi-agent workflows modeled on **DeepSeek Harness (`dsh`) / Super-Agent**.

## When to Use

- **Physical AI**: VLA policies, world models, sim-to-real transfer, control/safety audits.
- **Spatial Intelligence**: 3D reconstruction (3DGS/NeRF), camera geometry/SE(3), spatial reasoning evals.
- **Multimodal LLMs (MLLM)**: vision/audio/video alignment, visual token budgets, hallucination & VQA benchmarks.
- **General Research / Engineering**: any task that benefits from splitting planning (**Router**) from parallel isolated execution (**Workers**), enforcing **Mandates**, spilling heavy outputs (**Inline/Spill**), and independent **Watchdog** verification.

## Quick Execution (`run_workflow`)

Invoke `run_workflow` with `ScriptPath` pointing to [harness_wf.py](./scripts/harness_wf.py) (expand `~` to the user's home directory, or resolve the active workspace `.agents/plugins/superagent-harness/...` path):

```json
{
  "ScriptPath": "~/.gemini/config/plugins/superagent-harness/skills/superagent-harness/scripts/harness_wf.py",
  "Description": "Super-Agent Research Harness run",
  "Args": {
    "objective": "<clear research or engineering objective>",
    "domain": "physical_ai",
    "admission_mode": "observe",
    "max_parallel": 4
  }
}
```

### `Args` Reference

| Arg | Default | Values / Notes |
| :--- | :--- | :--- |
| `objective` | *(required)* | Research goal, paper/repo target, or experiment specification |
| `domain` | `"general_research"` | `"physical_ai"`, `"spatial_intelligence"`, `"mllm"`, `"general_research"` |
| `admission_mode` | `"observe"` | `"off"` (Router plan only), `"observe"` (read-only research/audit), `"auto"` (isolated code edits + Watchdog auto-repair) |
| `max_parallel` | `4` | Concurrent workers per dependency wave (`1..8`) |
| `run_root` | auto | Defaults to `<workspace>/.superagent/runs` (or `~/.gemini/antigravity/scratch/.superagent/runs` when no workspace is open) |

## Workflow Stages

1. **Deterministic Admission (`state_store.py`)**: Fast non-LLM filter validates `objective`, `domain`, `admission_mode`, and blocks injection/destructive shell patterns before spawning any agent.
2. **Router (`flash`)**: Decomposes the objective into a DAG of Tickets, each locked with an immutable **Mandate** (`scope`, `non_goals`, `read_only`, `acceptance_criteria`, `max_repair_rounds`).
3. **Parallel Workers (`parallel` + `workspace="branch"` in `auto` code edits)**: Executes wave by wave. Full outputs spill to `spill/<ticket_id>_v<attempt>.md`; only compact Inline Briefs (`inline/<ticket_id>.json`) and `recall_id`s propagate downstream.
4. **Watchdog & Verifier**: Independent persistent `flash` auditor checks Inline Briefs (and reads `spill_path` when needed) against each Ticket's Mandate. In `auto` mode, failed tickets trigger bounded repair waves.
5. **Synthesizer**: Produces `final_report.md` with a **Chain of Recall** index table.

## Chain of Recall & Run Inspection

Inspect any run's causal history (`EVENT -> TICKET -> WORKER -> SPILL -> VERDICT`) without loading full logs into chat context:

```bash
python3 ~/.gemini/config/plugins/superagent-harness/skills/superagent-harness/scripts/state_store.py recall --run-dir <run_dir> --target-id T-01
python3 ~/.gemini/config/plugins/superagent-harness/skills/superagent-harness/scripts/state_store.py status --run-dir <run_dir>
```

## Scheduled Background Watchdog & Strict Hooks

- **Background monitoring**: Pair with `/schedule` to run periodic `observe`-mode checks (e.g., training log anomaly scans, arXiv/repo updates, or benchmark regression audits) that open Tickets only when anomalies trigger.
- **Strict `PreToolUse` Mandate Gate**: By default `superagent-mandate-gate` in `hooks.json` is `"enabled": false` so everyday sessions are unaffected. To enforce read-only/forbidden command rules at tool level during an active session, create `<cwd>/.superagent/active_session.json` and set `"enabled": true` on `superagent-mandate-gate`.

## References

- Architecture & DeepSeek Harness mapping: [architecture.md](./references/architecture.md)
- Ticket, Mandate, Worker, and Watchdog schemas: [schemas.md](./references/schemas.md)
