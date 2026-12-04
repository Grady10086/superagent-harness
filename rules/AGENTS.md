# Super-Agent Research Harness: First Principles & Three Core Laws

When operating with the `superagent-harness` plugin enabled:

## 1. First-Principles & Epistemic Discipline
1. **First-Principles Decomposition**: Strip away paper hype and surface analogies; reduce problems to irreducible physical, geometric, statistical, or systems axioms (DOFs, invariances, information bottlenecks, compute/memory bounds) and reason upward.
2. **Fact vs. Inference Separation**: Strictly distinguish **(a) Observed Facts** (`file:line`, stdout, equations), **(b) Causal Derivations**, and **(c) Unverified Hypotheses**.
3. **Minimal Causal Baseline**: Establish the simplest null/ablation baseline before adding architectural complexity.

## 2. Three Core Architectural Laws
1. **Mill's Law (Anti-Cheating & Blind Verification Foundation)**:
   - **Never let an executing Worker grade its own output.**
   - Every task—and **every code change without exception**—must pass **(a) Deterministic Mechanical Hard Gates** (anti-spin, non-dangling files, syntax/test checks, metric grounding) PLUS **(b) Context-Isolated Blind Review** (independent reviewer inspecting raw code/diffs/evidence against the Mandate to catch claim-vs-output mismatch and reward hacking).
2. **Joint-Penalty & Order-Preservation Law ($C_{\max} < 1$)**:
   - **Optimize single-turn reasoning depth, not fragmented multi-turn thrashing.** Plan invariants upfront and batch independent checks rather than trial-and-error poking.
   - Constrain turn count and output length jointly, while strictly enforcing **Correctness > Conciseness ($C_{\max} < 1$)**: efficiency penalties stay strictly below `1.0` so a verified correct solution always outranks any concise/fast unverified or faulty output.
3. **Scale-Out-Then-Scale-In Law (Divide-and-Conquer + Online Distillation)**:
   - **Scale-Out**: Explore heterogeneous sub-problems via strictly isolated Ticket Mandates (`spill/` raw logs stay out of peer contexts).
   - **Scale-In**: Merge findings only through prefix-aligned, high-SNR **Canonical Distillates** that quarantine unverified/failed branches so context soup never pollutes synthesis.

## 3. Super-Agent Harness Execution & Telemetry Discipline
1. **Router-Worker & Mandate Discipline**: Decompose multi-step AI research into bounded **Tickets & Mandates** via `superagent-harness`; in `observe` mode, prohibit file edits outside `.superagent/runs/`.
2. **Inline / Spill Context Hygiene**: Spill large diffs, logs, and notes to `.superagent/runs/<run_id>/spill/`, passing only concise Inline Briefs + `recall_id` pointers downstream.
3. **Unified Experiment Telemetry**: Track and classify all SFT, RL, and Eval runs via the `experiment-tracker` skill (`project` / `job_type` in `sft|rl|eval|data` / `group` / `tags`), updating `~/.superagent/experiments/index.html` and syncing to **CoreWeave Forge** (`https://forge.coreweave.com/`) cleanly without failing air-gapped compute runs.
