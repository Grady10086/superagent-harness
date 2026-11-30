# Super-Agent Research Harness (`superagent-harness`)

An Antigravity plugin implementing **DeepSeek Harness (`dsh`) / Super-Agent** design principles tailored for **Physical AI**, **Spatial Intelligence**, and **Multimodal LLM (MLLM)** research workflows.

## Architecture Overview

1. **Deterministic Fast Path & Admission (`fast_watch.py`, `state_store.py`)**
   - `fast_watch.py` performs zero-token pre-checks on training logs (`NaN`, `CUDA OOM`, stalled runs), eval metric regressions, or git commits before waking any LLM.
   - `admission_check()` enforces `off` / `observe` / `auto` policies and filters prompt-injection or destructive shell patterns before Router invocation.
2. **Router-Worker Separation (`harness_wf.py`)**
   - A lightweight **Router** (`flash`, with 1-retry DAG/schema self-healing) emits a dependency-aware DAG of bounded **Tickets**.
   - Fault-tolerant parallel **Workers** execute wave by wave without single-ticket exceptions cancelling siblings.
3. **Ticket & Mandate Discipline (`state_store.py`, `hooks.json`)**
   - Every Ticket carries an immutable **Mandate** (`scope`, `non_goals`, `read_only`, `acceptance_criteria`, `max_repair_rounds`) hashed with SHA-256.
   - `harness_wf.py` manages `<cwd>/.superagent/active_session.json` so `PostToolUse` (`superagent-recall-audit`) and optional `PreToolUse` (`superagent-mandate-gate` for `run_command|write_file|edit_file`) bind directly to the run.
4. **Inline / Spill + Metric Grounding + Recursive Chain of Recall**
   - Full worker outputs spill to `spill/<ticket_id>_v<attempt>.md` alongside versioned `inline/<ticket_id>_v<attempt>.json` briefs.
   - `check_metric_grounding()` flags quantitative `metrics` lacking verifiable values/sources.
   - `chain_of_recall()` runs bidirectional graph traversal across file-locked `ledger.jsonl` events and `depends_on` edges for any `ticket_id`, `recall_id`, or `event_id`.
5. **Multi-Round Watchdog & Verifier Loop (`harness_wf.py`)**
   - An independent persistent **Watchdog/Verifier** audits Inline Briefs and Spill files against Mandates and drives bounded `while` repair rounds in `auto` mode.

## Installation

### Global Antigravity Plugin

```bash
git clone https://github.com/Grady10086/superagent-harness.git ~/.gemini/config/plugins/superagent-harness
```

### Workspace-Scoped Plugin

```bash
git clone https://github.com/Grady10086/superagent-harness.git .agents/plugins/superagent-harness
```

## Zero-Prompt Project Setup (with First-Principles Defaults)

Generate a project-root `AGENTS.md` that locks your project's `domain`, `admission_mode`, and First-Principles / Falsification thinking protocol so every new session starts ready without extra prompting:

```bash
python3 ~/.gemini/config/plugins/superagent-harness/skills/superagent-harness/scripts/state_store.py \
  init-project --project-dir /path/to/your-repo --domain physical_ai --admission-mode observe
```

## Verification

Run unit tests (Python 3.8+, stdlib only):

```bash
python3 skills/superagent-harness/scripts/test_harness.py -v
```
