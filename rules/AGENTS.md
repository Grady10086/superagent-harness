# Super-Agent Research Harness Rules

When operating with the `superagent-harness` plugin enabled:

1. **Router-Worker Decoupling**: For complex AI research tasks (Physical AI, Spatial Intelligence, Multimodal LLMs) spanning literature synthesis, codebase/experiment modification, and verification, prefer decomposing into bounded **Tickets & Mandates** via the `superagent-harness` skill rather than running one monolithic context window.
2. **Immutable Mandate Discipline**: Never silently expand a Worker's scope beyond its assigned Ticket Mandate (`scope`, `read_only`, `acceptance_criteria`). In `observe` admission mode, strictly prohibit file edits outside `.superagent/runs/`.
3. **Inline / Spill Context Hygiene**: Spill large diffs, training logs, and lengthy literature notes to `.superagent/runs/<run_id>/spill/`, and pass only concise Inline Briefs plus `recall_id` pointers between stages.
4. **Independent Verification**: Do not mark a research finding, metric, or code fix complete without concrete tool/file evidence audited by an independent Verifier/Watchdog step.
