---
name: experiment-tracker
description: >-
  Unified SFT, RL (GRPO/PPO), and Eval curve monitoring, CoreWeave Forge
  (https://forge.coreweave.com/) telemetry syncing, and local categorized web
  dashboard inside Super-Agent Research Harness. Use when tracking SFT/RL
  training curves, syncing air-gapped or remote cluster logs to CoreWeave Forge,
  building a unified categorized experiment website, or delegating live
  experiment telemetry monitoring to a subagent.
---

# Experiment Tracker (`experiment-tracker`)

Monitor, classify, and visualize **SFT**, **RL**, and **Eval** experiments across clusters (`124`, `Torch HPC`, local) on **CoreWeave Forge** (`https://forge.coreweave.com/`) and the local fallback **Unified Experiment Hub** (`~/.superagent/experiments/index.html`). Under the hood, Forge transport uses the standard `wandb` Python SDK authenticated against your Forge organization.

---

## 1. Unified Experiment Taxonomy

Every registered run uses consistent taxonomy so **CoreWeave Forge** and the local web hub match 1-to-1:

| Field | CoreWeave Forge Mapping | Canonical Values / Examples |
| :--- | :--- | :--- |
| `project` | `project` in Forge | Project name, e.g. `ActiveSupersensing` |
| `category` | `job_type` (`sft` \| `rl` \| `eval` \| `data`) | Separate tabs/lanes for **`sft`**, **`rl`**, **`eval`** |
| `group` | `group` in Forge | Series ID, e.g. `stage1_v3_markov768`, `stage2_grpo_v2_markov768`, `eval_b40` |
| `cluster` | Tag `cluster:<name>` | `124`, `torch_h200`, `torch_any`, `local` |
| `model` | Tag `model:<name>` + `config` | e.g. `Qwen2.5-VL-7B-Instruct`, `Qwen2.5-VL-7B-Stage1-v3-markov768` |
| `protocol` | Tag `protocol:<name>` + `config` | e.g. `markov768`, `legacy` |
| `tags` | `tags` in Forge | `["category:sft", "cluster:124", "protocol:markov768", ...]` |

### Canonical Metric Namespaces

- **`sft/*`**: `sft/loss`, `sft/raw_loss`, `sft/lr`, `sft/grad_norm`, `sft/avg_weight`, `sft/seq_len`, `sft/unmasked_tokens`, `sft/epoch`
- **`rl/*`**: `rl/mean_reward`, `rl/mean_proc_reward`, `rl/mean_term_reward`, `rl/kl`, `rl/grad_norm`, `rl/clip_frac`, `rl/finish_rate`, `rl/false_finish_rate`, `rl/not_found_rate`, `rl/rej_rate`, `rl/mean_ang_deg`, `rl/mean_dt_s`, `rl/phase_id` (`0=local_lock`, `1=mid_search`, `2=cold_start`)
- **`eval/*`**: `eval/hit_rate_45deg_30s`, `eval/hit_rate_30deg_15s`, `eval/pose_near_rate_45deg_30s`, `eval/finish_rate`, `eval/not_found_rate`, `eval/rejection_rate`, `eval/mean_angular_err_deg`, `eval/mean_time_err_s`
- **`sys/*`**: `sys/elapsed_s`

---

## 2. CLI Quick Reference (`exp_tracker.py`)

Script path: `~/.gemini/config/plugins/superagent-harness/skills/experiment-tracker/scripts/exp_tracker.py`

### Ingest Logs / Eval Summaries (Idempotent)

```bash
TRACKER=~/.gemini/config/plugins/superagent-harness/skills/experiment-tracker/scripts/exp_tracker.py

# SFT log
python3 "$TRACKER" ingest \
  --source path/to/train.log \
  --run-id stage1_v3_sft_124 --name "Stage1-v3 SFT (markov768)" \
  --project ActiveSupersensing --category sft --group stage1_v3_markov768 \
  --cluster 124 --model Qwen2.5-VL-7B-Instruct --protocol markov768

# RL (GRPO) log
python3 "$TRACKER" ingest \
  --source path/to/grpo_train.log \
  --run-id stage2_grpo_v2_124 --name "Stage2-v2 Dense GRPO (124)" \
  --project ActiveSupersensing --category rl --group stage2_grpo_v2_markov768 \
  --cluster 124 --model Qwen2.5-VL-7B-Stage1-v3-markov768 --protocol markov768

# Eval summary JSON
python3 "$TRACKER" ingest \
  --source path/to/summary.json \
  --run-id stage1_v3_eval_seen_s0 --name "Stage1-v3 Eval Seen S0 (b40)" \
  --project ActiveSupersensing --category eval --group eval_b40 \
  --cluster 124 --model Qwen2.5-VL-7B-Stage1-v3-markov768 --protocol markov768
```

### Sync to CoreWeave Forge (`https://forge.coreweave.com/`)

```bash
# 1. One-time auth using your Forge API key from https://forge.coreweave.com/wandb/authorize:
pip install wandb && wandb login

# 2. Push all runs preserving category/group/tags (uses wandb SDK under the hood):
python3 "$TRACKER" sync-forge --all --org "<your-forge-org>"
# Optional flags: --run-id <id> --base-url <custom_url> --mode online|offline --unset-proxy --proxy http://127.0.0.1:7898
```

### Build Local Fallback Website & Serve

```bash
python3 "$TRACKER" build-hub
# Output: ~/.superagent/experiments/index.html

# Optional local HTTP server (http://127.0.0.1:8765):
python3 "$TRACKER" serve --port 8765
```

---

## 3. Air-Gap / Proxy-Resilient Forge Sync Protocol

Compute nodes (Slurm workers without outbound internet) or servers with stale proxy vars must **never** fail training because of telemetry uploads:

1. **In-Trainer Hook (`--forge-mode offline|disabled|online`)**: Training scripts accept `--forge-mode`, `--forge-project`, `--forge-org`, `--forge-group`, `--forge-run-name`, `--forge-tags` (with `--wandb-*` aliases) and swallow any transport errors so rank-0 logs always continue.
2. **Pull & Centralize on Coordinator/Mac**: Periodically pull logs/eval JSONs to `~/.superagent/experiments/raw/<project>/...`, run `exp_tracker.py ingest` + `build-hub`, and push cleanly to **CoreWeave Forge** from an authenticated host via `exp_tracker.py sync-forge --all --org "<your-forge-org>"`.
3. **Never inspect or copy remote `.netrc` secrets**: Always verify auth strictly via `https://forge.coreweave.com/wandb/authorize` (`wandb login` or `WANDB_API_KEY`) on the syncing host.

---

## 4. Subagent Blueprint (`Experiment Telemetry Monitor`)

Delegate recurring or multi-cluster telemetry collection to a dedicated subagent using `define_subagent` + `invoke_subagent` (and pair with `/schedule` for automatic refresh every N minutes):

```text
Role: Experiment Telemetry Monitor
TypeName: exp-telemetry-monitor
Tools: Read/Write/RunCommand (EnableWriteTools=true)
SystemPrompt:
  You are an Experiment Telemetry Monitor operating under superagent-harness rules.
  1. Pull updated training logs and eval summaries read-only from active clusters
     (never touch training processes or GPU state, never print .netrc/API keys).
  2. Run `exp_tracker.py ingest` with accurate taxonomy (project, category=sft|rl|eval,
     group, cluster, model, protocol) and rebuild `~/.superagent/experiments/index.html`.
  3. Flag anomalies immediately: NaN/Inf loss, KL spike (> 0.05), reward collapse,
     false_finish_rate regression, rejection_rate > 1%, or stalled log mtime.
  4. If the Forge transport (`wandb` SDK + auth) is ready, run
     `exp_tracker.py sync-forge --all` to update https://forge.coreweave.com/;
     otherwise report the updated local hub path clearly.
```

Example live polling schedule with `/schedule`:
- Every 15 minutes while jobs are active, sync logs from `neurips-gpu` / `Torch`, run `ingest` + `build-hub` (and `sync-forge` if authenticated), and report deltas.
