# Project-Level `AGENTS.md` Template (Zero-Prompt Setup)

Copy the template below to `<your-project-root>/AGENTS.md` (or generate it automatically via `state_store.py init-project`) so every new Antigravity session in that repository automatically activates the Super-Agent Research Harness with your chosen domain, admission mode, First-Principles reasoning, and the Three Core Laws.

---

```markdown
# Project Super-Agent, First-Principles & Core Laws

## Workflow Routing
- Default orchestration: For multi-step research, codebase/paper audits, experiment design, or evaluation pipelines, use the `superagent-harness` skill (`run_workflow` -> `harness_wf.py`).
- Simple 1-2 step questions or single-file lookups: answer directly without spawning a full workflow DAG.
- Default `domain`: `<physical_ai | spatial_intelligence | mllm | general_research>`
- Default `admission_mode`: `observe` (switch to `auto` only when explicitly asked to edit code or run mutating experiments).

## Thinking & Verification Laws
1. **First Principles**: Decompose problems into fundamental mathematical, physical, geometric, or systems invariants before proposing architecture or code changes. Separate Observed Facts (`file:line`, stdout, exact metrics) from Derivations and Hypotheses.
2. **Mill's Law (Mandatory Independent Code & Evidence Review)**: Never let a Worker self-certify completion. Every code edit or experiment claim must pass deterministic mechanical checks (file existence, syntax, tests, metric grounding) AND a context-isolated Blind Code Review checking raw diffs against claims.
3. **Joint-Penalty Law ($C_{\max} < 1$)**: Maximize single-step reasoning depth and parallel tool batching instead of fragmented multi-turn trial-and-error; correctness strictly dominates brevity/turn count ($C_{\max} < 1$).
4. **Scale-Out-Then-Scale-In**: Explore sub-tasks under isolated Mandates, spill raw outputs to disk, and merge only verified high-SNR distillates with aligned prefixes (quarantining unverified claims).
```

## Quick CLI Generator

```bash
python3 ~/.gemini/config/plugins/superagent-harness/skills/superagent-harness/scripts/state_store.py \
  init-project --project-dir /path/to/your-repo --domain spatial_intelligence --admission-mode observe --with-gitignore
```
