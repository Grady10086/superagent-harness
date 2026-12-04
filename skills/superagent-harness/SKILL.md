---
name: superagent-harness
description: >-
  DeepSeek-inspired Super-Agent Research Harness for Physical AI, Spatial
  Intelligence, and Multimodal LLM (MLLM) workflows. Use when orchestrating
  multi-step AI research, paper/codebase audits, parallel experiment pipelines,
  or scheduled monitoring using Router-Worker decoupling, Ticket & Mandate
  admission gates, Inline/Spill + Chain-of-Recall memory, Watchdog verification,
  and zero-token Fast-Path monitoring.
---

# Super-Agent Research Harness

Run structured, bounded, high-signal multi-agent workflows modeled on **DeepSeek Harness (`dsh`) / Super-Agent**.

## When to Use

- **Physical AI**: VLA policies, world models, sim-to-real transfer, control/safety audits.
- **Spatial Intelligence**: 3D reconstruction (3DGS/NeRF), camera geometry/SE(3), spatial reasoning evals.
- **Multimodal LLMs (MLLM)**: vision/audio/video alignment, visual token budgets, hallucination & VQA benchmarks.
- **General Research / Engineering**: any task that benefits from splitting planning (**Router**) from parallel isolated execution (**Workers**), enforcing **Mandates**, spilling heavy outputs (**Inline/Spill**), and independent **Watchdog** verification.

## Quick Execution (`run_workflow`)

Invoke `run_workflow` with `ScriptPath` pointing to [harness_wf.py](./scripts/harness_wf.py) (expand `~` to the user's home directory, or resolve the active workspace `.agents/plugins/superagent-harness/...` path). Argument types and defaults are documented in [workflow.json](./workflow.json):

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

## Workflow Stages & Three Core Laws

1. **Deterministic Admission & Session Hook (`state_store.py`)**: Fast non-LLM filter validates `objective`, `domain`, `admission_mode`, blocks injection/destructive shell patterns, and manages `<workspace>/.superagent/active_session.json`.
2. **Router (`flash`, 1-retry self-healing)**: Decomposes the objective into an orthogonal DAG of Tickets locked with immutable **Mandates** (`Scale-Out`).
3. **Fault-Tolerant Parallel Workers + Mechanical Hard Gate (`Mill's Law`, `Joint-Penalty C_max < 1`)**: Workers plan invariants deeply per turn instead of fragmented thrashing (`C_max < 1`). `spill_worker_result()` immediately runs `verify_worker_output_mechanically()` to block empty spin, dangling/0-byte artifacts, `read_only` violations, Python syntax errors, and ungrounded metrics.
4. **Context-Isolated Blind Code Review (`Mill's Law`)**: Every code/pipeline ticket (`code_review_required=True`) is audited by a fresh, physically isolated `Blind Code Reviewer` (stripped of Worker confidence/self-status) that inspects raw files/diffs against claims to catch `CLAIM_MISMATCH`, `REWARD_HACKING`, and `BUG_OR_UNTESTED`.
5. **Multi-Round Watchdog & Online Distillation (`Scale-Out-Then-Scale-In`)**: Watchdog enforces hard gates (cannot override Mechanical or Blind Review failures) and drives bounded repair waves in `auto` mode. `build_distilled_context_packet()` merges verified findings under a prefix-aligned high-SNR contract while quarantining unverified outputs before `Synthesizer` writes `final_report.md`.

## Chain of Recall & Run Inspection

Traverse causal history recursively (`EVT <-> TICKET <-> REC <-> WATCHDOG`, upstream & downstream dependencies) by passing any `ticket_id`, `recall_id`, or `event_id`:

```bash
python3 ~/.gemini/config/plugins/superagent-harness/skills/superagent-harness/scripts/state_store.py recall --run-dir <run_dir> --target-id REC-T-01-v1
python3 ~/.gemini/config/plugins/superagent-harness/skills/superagent-harness/scripts/state_store.py status --run-dir <run_dir>
```

## Fast-Path Monitoring (`/schedule`) & Strict Hooks

- **Zero-token Fast Path (`fast_watch.py`)**: Pair with `/schedule` to scan training logs (`NaN`, `CUDA OOM`, stalled mtime), metric JSON regressions, or git commits before invoking any LLM. Only trigger `harness_wf.py` when `fast_watch.py` exits with code `2`:
  ```bash
  python3 ~/.gemini/config/plugins/superagent-harness/skills/superagent-harness/scripts/fast_watch.py \
    --domain physical_ai --log-file runs/train.log --stale-minutes 30 --metrics-json runs/eval.json --min-thresholds '{"success_rate": 0.65}'
  ```
- **Strict `PreToolUse` Mandate Gate**: `superagent-mandate-gate` in `hooks.json` is `"enabled": false` by default. Enabling it enforces `read_only` command & `write_file`/`edit_file` path prefix restrictions whenever `active_session.json` is active.

## Compliant HPC Pilot-Job & GPU Worker Pool (`hpc_pool.py`)

Eliminate repeated Slurm queue waits across continuous evaluation batches using a shared-filesystem Pilot-Job Worker Pool (`/scratch/...`) that consumes queued tasks back-to-back, slices multi-GPU allocations (`CUDA_VISIBLE_DEVICES`), catches `SIGUSR1`/`SIGTERM` pre-timeout signals, and **voluntarily releases GPUs** after `--idle-timeout-sec` when the queue is empty (never runs fake GPU load):

```bash
# 1. Initialize pool & generate sbatch script (inspect before submitting on cluster)
python3 ~/.gemini/config/plugins/superagent-harness/skills/superagent-harness/scripts/hpc_pool.py init --pool-dir /scratch/<user>/eval_pool
python3 ~/.gemini/config/plugins/superagent-harness/skills/superagent-harness/scripts/hpc_pool.py render-sbatch \
  --output /scratch/<user>/eval_pool/pilot.sbatch --account <slurm_account> \
  --pool-dir /scratch/<user>/eval_pool --workdir /scratch/<user>/project \
  --hpc-pool-script /scratch/<user>/superagent-harness/skills/superagent-harness/scripts/hpc_pool.py \
  --gpus 2 --gpus-per-slot 1 --hours 12 --keep-alive --auto-chain

# 2. Push evaluation tasks anytime from login node (zero new sbatch queue wait!)
python3 .../hpc_pool.py enqueue --pool-dir /scratch/<user>/eval_pool --task-id exp01_s0 --priority 10 -- python3 eval.py --shard 0
python3 .../hpc_pool.py status --pool-dir /scratch/<user>/eval_pool
# Stop workers gracefully when your evaluation campaign is completely done:
python3 .../hpc_pool.py drain --pool-dir /scratch/<user>/eval_pool
```

## Quality-Driven Self-Evolution (`evolve_wf.py`)

Measure Database (`.superagent/runs/*` ledger, Watchdog verdicts, metric grounding) and Codebase quality, and propose/verify regression-gated improvements:

```bash
# 1. Deterministic Quality Scorecard (zero LLM)
python3 ~/.gemini/config/plugins/superagent-harness/skills/superagent-harness/scripts/state_store.py \
  evolve-scan --runs-root .superagent/runs
```

Or invoke `run_workflow` with `ScriptPath: "~/.gemini/config/plugins/superagent-harness/skills/superagent-harness/scripts/evolve_wf.py"` (`Args`: `{"admission_mode": "observe", "test_cmd": "..."}`) to generate `evolution_proposals.md` (or test in `workspace="branch"` under `auto` mode).

## Zero-Prompt Project Setup

Scaffold a project-level `AGENTS.md` (with domain defaults + First-Principles reasoning protocol) in one command:

```bash
python3 ~/.gemini/config/plugins/superagent-harness/skills/superagent-harness/scripts/state_store.py \
  init-project --project-dir /path/to/your-repo --domain physical_ai --admission-mode observe
```

## References

- Architecture & DeepSeek Harness mapping: [architecture.md](./references/architecture.md)
- Ticket, Mandate, Worker, and Watchdog schemas: [schemas.md](./references/schemas.md)
- Project-level `AGENTS.md` template: [project-agents-template.md](./references/project-agents-template.md)
