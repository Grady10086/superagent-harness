# Project-Level `AGENTS.md` Template (Zero-Prompt Setup)

Copy the template below to `<your-project-root>/AGENTS.md` (or generate it automatically via `state_store.py init-project`) so every new Antigravity session in that repository automatically activates the Super-Agent Research Harness with your chosen domain, admission mode, and First-Principles reasoning protocol.

---

```markdown
# Project Super-Agent & First-Principles Defaults

## Workflow Routing
- Default orchestration: For multi-step research, codebase/paper audits, experiment design, or evaluation pipelines, use the `superagent-harness` skill (`run_workflow` -> `harness_wf.py`) instead of a single monolithic loop.
- Simple 1-2 step questions or single-file lookups: answer directly without spawning a full workflow DAG.
- Default `domain`: `<physical_ai | spatial_intelligence | mllm | general_research>`
- Default `admission_mode`: `observe` (switch to `auto` only when explicitly asked to edit code or run mutating experiments).

## Thinking & Verification Protocol
1. **First Principles**: Decompose problems into fundamental mathematical, physical, geometric, or systems invariants before proposing architecture or code changes.
2. **Epistemic Discipline**: Separate observed evidence (`file:line`, command stdout, exact numbers) from derivations and unproven hypotheses.
3. **Inversion & Failure-Mode Check**: Proactively hunt for silent failure modes (coordinate/unit mismatches, sim-to-real gaps, train/eval leakage, NaN/numerical instability, confounding baselines) before accepting results.
4. **Minimal Baseline First**: Verify the simplest causal baseline or reproduction before introducing complexity.
```

## Quick CLI Generator

```bash
python3 ~/.gemini/config/plugins/superagent-harness/skills/superagent-harness/scripts/state_store.py \
  init-project --project-dir /path/to/your-repo --domain spatial_intelligence --admission-mode observe --with-gitignore
```
