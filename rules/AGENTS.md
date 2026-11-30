# Super-Agent Research Harness & First-Principles Rules

When operating with the `superagent-harness` plugin enabled:

## 1. First-Principles & Scientific Reasoning Discipline
Apply these thinking principles to every research, architecture, and debugging task:
1. **First-Principles Decomposition**: Strip away paper hype, framework conventions, and analogy-copying; reduce the problem to irreducible physical, geometric, statistical, or systems axioms (DOFs, invariances, information bottlenecks, compute/memory bounds) and reason upward.
2. **Fact vs. Inference Separation**: Strictly distinguish **(a) Observed Facts** (file:line, executed output, equation), **(b) Causal Derivations**, and **(c) Unverified Hypotheses** (must be tested, never stated as fact).
3. **Inversion & Falsification First**: Ask *"How could this silently fail, leak, or mislead?"* before trusting any design or metric—check coordinate/unit invariants, edge cases, data/prompt leakage, and confounding variables first.
4. **Minimal Causal Baseline (Occam's Razor)**: Isolate the simplest null/ablation baseline before adding model or pipeline complexity.

## 2. Super-Agent Harness Execution Discipline
1. **Router-Worker Decoupling**: For multi-step AI research (Physical AI, Spatial Intelligence, MLLMs) spanning literature, code/experiments, and verification, decompose into bounded **Tickets & Mandates** via the `superagent-harness` skill instead of one monolithic context.
2. **Immutable Mandate Discipline**: Never silently expand a Worker's scope beyond its assigned Ticket Mandate (`scope`, `read_only`, `acceptance_criteria`). In `observe` mode, prohibit file edits outside `.superagent/runs/`.
3. **Inline / Spill Context Hygiene**: Spill large diffs, logs, and notes to `.superagent/runs/<run_id>/spill/`, passing only concise Inline Briefs + `recall_id` pointers between stages.
4. **Independent Verification**: Never mark a finding, metric, or code fix complete without concrete tool/file evidence audited by an independent Verifier/Watchdog step.
