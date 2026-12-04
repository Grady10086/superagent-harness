#!/usr/bin/env python3
"""Unified SFT, RL, and Eval Experiment Tracker, W&B Syncer, and Static Web Hub Generator."""
from __future__ import annotations

import argparse
import functools
import http.server
import json
import math
import os
import re
import socketserver
import sys
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_HUB_DIR = Path.home() / ".superagent" / "experiments"
VALID_CATEGORIES = ("sft", "rl", "eval", "data")
PHASE_NAME_TO_ID = {"local_lock": 0, "mid_search": 1, "cold_start": 2}

SFT_STEP_RE = re.compile(r"^\[Stage1-SFT\]\s+(\{.*\})\s*$")
SFT_DONE_RE = re.compile(r"^\[Stage1-SFT\]\s+DONE:\s+(\{.*\})\s*$")
GRPO_STEP_RE = re.compile(r"^\[Stage2-GRPO\]\s+(\{.*\})\s*$")
GRPO_DONE_RE = re.compile(r"^\[Stage2-GRPO\]\s+DONE:\s+(\{.*\})\s*$")


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _safe_float(v: Any) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    try:
        val = float(v)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def _sanitize_run_id(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw.strip())
    return cleaned.strip("._-") or "unnamed_run"


def normalize_sft_record(rec: dict[str, Any]) -> tuple[int, dict[str, float]]:
    step = int(rec.get("step", 0))
    metrics: dict[str, float] = {}
    key_map = {
        "loss": "sft/loss",
        "raw_loss": "sft/raw_loss",
        "lr": "sft/lr",
        "grad_norm": "sft/grad_norm",
        "avg_weight": "sft/avg_weight",
        "seq_len": "sft/seq_len",
        "unmasked_tokens": "sft/unmasked_tokens",
        "epoch": "sft/epoch",
        "elapsed_s": "sys/elapsed_s",
    }
    for src_k, dst_k in key_map.items():
        val = _safe_float(rec.get(src_k))
        if val is not None:
            metrics[dst_k] = val
    return step, metrics


def normalize_grpo_record(rec: dict[str, Any]) -> tuple[int, dict[str, float], str | None]:
    step = int(rec.get("step", 0))
    metrics: dict[str, float] = {}
    phase_str = str(rec["phase"]) if isinstance(rec.get("phase"), str) and rec.get("phase") else None
    if phase_str is not None and phase_str in PHASE_NAME_TO_ID:
        metrics["rl/phase_id"] = float(PHASE_NAME_TO_ID[phase_str])
    key_map = {
        "mean_reward": "rl/mean_reward",
        "mean_proc_reward": "rl/mean_proc_reward",
        "mean_term_reward": "rl/mean_term_reward",
        "finish_rate": "rl/finish_rate",
        "false_finish_rate": "rl/false_finish_rate",
        "not_found_rate": "rl/not_found_rate",
        "rej_rate": "rl/rej_rate",
        "clip_frac": "rl/clip_frac",
        "mean_ang_deg": "rl/mean_ang_deg",
        "mean_dt_s": "rl/mean_dt_s",
        "kl": "rl/kl",
        "grad_norm": "rl/grad_norm",
        "iter": "rl/iter",
        "elapsed_s": "sys/elapsed_s",
    }
    for src_k, dst_k in key_map.items():
        val = _safe_float(rec.get(src_k))
        if val is not None:
            metrics[dst_k] = val
    return step, metrics, phase_str


EVAL_RATE_KEYS = (
    "rejection_rate",
    "zero_rejection_episode_rate",
    "finish_rate",
    "not_found_rate",
    "mean_observations_used",
    "mean_angular_err_deg",
    "mean_time_err_s",
    "hit_rate_45deg_30s",
    "hit_rate_30deg_15s",
    "pose_near_rate_45deg_30s",
    "overall_hit_rate",
    "overall_accuracy",
    "r0_accuracy",
    "r1_accuracy",
)

EVAL_META_KEYS = (
    "schema",
    "label",
    "model_path",
    "backend",
    "split_group",
    "render_size",
    "budget",
    "num_tasks",
    "unique_videos",
    "total_steps",
    "total_rejections",
    "total_no_view_change",
)

EVAL_TABLE_COLUMNS = [
    "task_id",
    "video_id",
    "hit_45deg_30s",
    "pose_near_45deg_30s",
    "finished_by_model",
    "ended_not_found",
    "angular_err_deg",
    "time_err_s",
    "steps_used",
    "rejections",
]


def normalize_eval_summary(data: dict[str, Any]) -> tuple[dict[str, float], dict[str, Any]]:
    metrics: dict[str, float] = {}
    for k in EVAL_RATE_KEYS:
        val = _safe_float(data.get(k))
        if val is not None:
            metrics[f"eval/{k}"] = val

    # Also flatten `rounds` from unified_overall.json if present.
    rounds = data.get("rounds")
    if isinstance(rounds, dict):
        for rname, rvals in rounds.items():
            if not isinstance(rvals, dict):
                continue
            for rk, rv in rvals.items():
                fv = _safe_float(rv)
                if fv is not None:
                    metrics[f"eval/{rname}_{rk}"] = fv

    meta = {k: data[k] for k in EVAL_META_KEYS if k in data}
    return metrics, meta


def _build_eval_points_from_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert per-task eval records into cumulative 1..N progression points."""
    points: list[dict[str, Any]] = []
    n_hit45 = 0
    n_hit30 = 0
    n_near = 0
    n_fin = 0
    n_nf = 0
    n_zero_rej = 0
    cum_steps = 0
    cum_rej = 0
    cum_obs = 0.0
    ang_vals: list[float] = []
    dt_vals: list[float] = []

    for idx, rec in enumerate(records, start=1):
        if not isinstance(rec, dict):
            continue
        if rec.get("hit_45deg_30s"):
            n_hit45 += 1
        if rec.get("hit_30deg_15s"):
            n_hit30 += 1
        if rec.get("pose_near_45deg_30s"):
            n_near += 1
        if rec.get("finished_by_model"):
            n_fin += 1
        if rec.get("ended_not_found"):
            n_nf += 1

        rej = int(_safe_float(rec.get("rejections")) or 0)
        steps_used = int(_safe_float(rec.get("steps_used")) or 0)
        obs = _safe_float(rec.get("observations"))
        if rej == 0:
            n_zero_rej += 1
        cum_rej += rej
        cum_steps += steps_used
        if obs is not None:
            cum_obs += obs

        ang = _safe_float(rec.get("angular_err_deg"))
        if ang is not None:
            ang_vals.append(ang)
        dt = _safe_float(rec.get("time_err_s"))
        if dt is not None:
            dt_vals.append(dt)

        step_metrics: dict[str, float] = {
            "eval/hit_rate_45deg_30s": round(n_hit45 / idx, 4),
            "eval/hit_rate_30deg_15s": round(n_hit30 / idx, 4),
            "eval/pose_near_rate_45deg_30s": round(n_near / idx, 4),
            "eval/finish_rate": round(n_fin / idx, 4),
            "eval/not_found_rate": round(n_nf / idx, 4),
            "eval/zero_rejection_episode_rate": round(n_zero_rej / idx, 4),
            "eval/rejection_rate": round(cum_rej / max(1, cum_steps if cum_steps > 0 else idx), 4),
        }
        if obs is not None:
            step_metrics["eval/mean_observations_used"] = round(cum_obs / idx, 2)
        if ang_vals:
            step_metrics["eval/mean_angular_err_deg"] = round(sum(ang_vals) / len(ang_vals), 2)
        if dt_vals:
            step_metrics["eval/mean_time_err_s"] = round(sum(dt_vals) / len(dt_vals), 2)
        points.append({"step": idx, "metrics": step_metrics})
    return points


def _parse_eval_sources(source_paths: list[Path]) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    """Load and optionally merge one or more sharded eval summary JSONs."""
    objs: list[dict[str, Any]] = []
    for sp in source_paths:
        obj = json.loads(sp.read_text(encoding="utf-8", errors="replace"))
        if isinstance(obj, dict):
            objs.append(obj)

    if not objs:
        return [], {}, []

    merged_records: list[dict[str, Any]] = []
    for obj in objs:
        recs = obj.get("records")
        if isinstance(recs, list):
            merged_records.extend(r for r in recs if isinstance(r, dict))

    merged_meta: dict[str, Any] = {}
    for k in ("schema", "label", "model_path", "backend", "split_group", "render_size", "budget"):
        for obj in objs:
            if k in obj and k not in merged_meta:
                merged_meta[k] = obj[k]
    if len(objs) > 1:
        merged_meta["shard_count"] = len(objs)

    for sk in ("num_tasks", "total_steps", "total_rejections", "total_no_view_change"):
        vals = [_safe_float(o.get(sk)) for o in objs]
        if any(v is not None for v in vals):
            merged_meta[sk] = int(sum(v or 0.0 for v in vals))

    if merged_records:
        vids = {str(r.get("video_id", "")) for r in merged_records if r.get("video_id")}
        if vids:
            merged_meta["unique_videos"] = len(vids)
        merged_meta["num_tasks"] = len(merged_records)
        points = _build_eval_points_from_records(merged_records)
        if points:
            merged_meta.update(points[-1]["metrics"])
        return points, merged_meta, merged_records

    # Single aggregate summary without per-task records: emit 2 points so charts plot a line instead of a solid bar.
    eval_metrics, single_meta = normalize_eval_summary(objs[0])
    merged_meta = {**single_meta, **merged_meta, **eval_metrics}
    if not eval_metrics:
        return [], merged_meta, []
    points = [{"step": 0, "metrics": dict(eval_metrics)}, {"step": 1, "metrics": dict(eval_metrics)}]
    return points, merged_meta, []


def parse_source_file(
    source_path: Path, fmt: str = "auto"
) -> tuple[str, list[dict[str, Any]], dict[str, Any], str]:
    """Parse log/JSON source into (inferred_category, points, summary_meta, status)."""
    text = source_path.read_text(encoding="utf-8", errors="replace")
    points: list[dict[str, Any]] = []
    summary_meta: dict[str, Any] = {}
    status = "running"

    if fmt in ("auto", "eval_summary") and source_path.suffix == ".json":
        obj = json.loads(text)
        if isinstance(obj, dict):
            if isinstance(obj.get("step_logs"), list) and obj.get("step_logs"):
                # train_summary.json or grpo_summary.json
                schema = str(obj.get("schema", ""))
                cat = "rl" if "grpo" in schema else "sft"
                for row in obj["step_logs"]:
                    if not isinstance(row, dict):
                        continue
                    if cat == "rl":
                        step, metrics, phase = normalize_grpo_record(row)
                        pt: dict[str, Any] = {"step": step, "metrics": metrics}
                        if phase:
                            pt["phase"] = phase
                        points.append(pt)
                    else:
                        step, metrics = normalize_sft_record(row)
                        points.append({"step": step, "metrics": metrics})
                summary_meta = {k: v for k, v in obj.items() if k != "step_logs"}
                return cat, points, summary_meta, "completed"
            eval_points, eval_meta, _ = _parse_eval_sources([source_path])
            if eval_points:
                return "eval", eval_points, eval_meta, "completed"

    detected_cat: str | None = None
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if fmt in ("auto", "sft_log"):
            m_done = SFT_DONE_RE.match(line)
            if m_done:
                summary_meta = json.loads(m_done.group(1))
                status = "completed"
                detected_cat = "sft"
                continue
            m_step = SFT_STEP_RE.match(line)
            if m_step:
                rec = json.loads(m_step.group(1))
                step, metrics = normalize_sft_record(rec)
                if metrics:
                    points.append({"step": step, "metrics": metrics})
                    detected_cat = "sft"
                continue
        if fmt in ("auto", "grpo_log"):
            m_done = GRPO_DONE_RE.match(line)
            if m_done:
                summary_meta = json.loads(m_done.group(1))
                status = "completed"
                detected_cat = "rl"
                continue
            m_step = GRPO_STEP_RE.match(line)
            if m_step:
                rec = json.loads(m_step.group(1))
                step, metrics, phase = normalize_grpo_record(rec)
                if metrics:
                    pt = {"step": step, "metrics": metrics}
                    if phase:
                        pt["phase"] = phase
                    points.append(pt)
                    detected_cat = "rl"
                continue
        if fmt == "jsonl":
            obj = json.loads(line)
            if isinstance(obj, dict):
                step = int(obj.get("step", len(points) + 1))
                raw_metrics = obj.get("metrics", obj)
                cleaned = {
                    str(k): v
                    for k, val in raw_metrics.items()
                    if k != "step" and (v := _safe_float(val)) is not None
                }
                if cleaned:
                    points.append({"step": step, "metrics": cleaned})

    # Deduplicate by step keeping latest line (useful when logs retry)
    by_step: dict[int, dict[str, Any]] = {}
    for pt in points:
        by_step[int(pt["step"])] = pt
    ordered = [by_step[s] for s in sorted(by_step)]

    if points and status != "completed":
        status = "running"
    elif not points and not summary_meta:
        status = "empty"

    return detected_cat or "sft", ordered, summary_meta, status


def _load_registry(hub_dir: Path) -> dict[str, Any]:
    reg_path = hub_dir / "registry.json"
    if reg_path.exists():
        data = json.loads(reg_path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("runs"), dict):
            return data
    return {"schema": "superagent_experiment_registry_v1", "updated_at": _utc_now(), "runs": {}}


def _save_registry(hub_dir: Path, reg: dict[str, Any]) -> None:
    hub_dir.mkdir(parents=True, exist_ok=True)
    reg["updated_at"] = _utc_now()
    (hub_dir / "registry.json").write_text(json.dumps(reg, indent=2, ensure_ascii=False), encoding="utf-8")


def cmd_ingest(args: argparse.Namespace) -> dict[str, Any]:
    hub_dir = Path(args.hub_dir).expanduser().resolve()
    raw_sources = [s.strip() for s in str(args.source).split(",") if s.strip()]
    source_paths = [Path(s).expanduser().resolve() for s in raw_sources]
    for sp in source_paths:
        if not sp.is_file():
            raise FileNotFoundError(f"Source file not found: {sp}")

    eval_records: list[dict[str, Any]] = []
    if len(source_paths) > 1 or (
        args.format == "eval_summary" or (args.format == "auto" and source_paths[0].suffix == ".json" and args.category == "eval")
    ):
        if len(source_paths) > 1 or args.format == "eval_summary":
            points, summary_meta, eval_records = _parse_eval_sources(source_paths)
            inferred_cat = "eval"
            parsed_status = "completed"
        else:
            inferred_cat, points, summary_meta, parsed_status = parse_source_file(source_paths[0], fmt=args.format)
            obj = json.loads(source_paths[0].read_text(encoding="utf-8", errors="replace"))
            if isinstance(obj, dict) and isinstance(obj.get("records"), list):
                eval_records = [r for r in obj["records"] if isinstance(r, dict)]
    else:
        inferred_cat, points, summary_meta, parsed_status = parse_source_file(source_paths[0], fmt=args.format)
        if inferred_cat == "eval" and source_paths[0].suffix == ".json":
            obj = json.loads(source_paths[0].read_text(encoding="utf-8", errors="replace"))
            if isinstance(obj, dict) and isinstance(obj.get("records"), list):
                eval_records = [r for r in obj["records"] if isinstance(r, dict)]

    category = args.category or inferred_cat
    if category not in VALID_CATEGORIES:
        raise ValueError(f"Unsupported category {category!r}; expected one of {VALID_CATEGORIES}")

    run_id = _sanitize_run_id(args.run_id or source_paths[0].stem)
    reg = _load_registry(hub_dir)
    existing = reg["runs"].get(run_id, {})

    run_dir = hub_dir / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_file = run_dir / "metrics.jsonl"
    with metrics_file.open("w", encoding="utf-8") as fh:
        for pt in points:
            fh.write(json.dumps(pt, ensure_ascii=False) + "\n")

    records_file: Path | None = None
    if eval_records:
        records_file = run_dir / "records.json"
        records_file.write_text(json.dumps(eval_records, indent=2, ensure_ascii=False), encoding="utf-8")

    model_name = args.model or str(summary_meta.get("model_path", existing.get("model", "")))
    protocol = args.protocol or str(summary_meta.get("protocol", existing.get("protocol", "")))
    raw_tags = [t.strip() for t in (args.tags or "").split(",") if t.strip()]
    base_tags = [f"category:{category}"]
    if args.cluster:
        base_tags.append(f"cluster:{args.cluster}")
    if model_name:
        base_tags.append(f"model:{Path(model_name).name}")
    if protocol:
        base_tags.append(f"protocol:{protocol}")
    tags = sorted(set(existing.get("tags", []) + base_tags + raw_tags))

    latest_metrics = dict(points[-1]["metrics"]) if points else {}
    status = args.status or parsed_status
    run_entry = {
        "run_id": run_id,
        "name": args.name or existing.get("name") or run_id,
        "project": args.project or existing.get("project") or "default",
        "category": category,
        "group": args.group or existing.get("group") or "default",
        "cluster": args.cluster or existing.get("cluster") or "local",
        "model": model_name,
        "protocol": protocol,
        "tags": tags,
        "status": status,
        "num_points": len(points),
        "last_step": points[-1]["step"] if points else None,
        "latest_metrics": latest_metrics,
        "summary": summary_meta or existing.get("summary", {}),
        "source_path": ",".join(str(p) for p in source_paths),
        "metrics_file": str(metrics_file),
        "records_file": str(records_file) if records_file is not None else existing.get("records_file"),
        "forge_url": existing.get("forge_url") or existing.get("wandb_url"),
        "wandb_url": existing.get("wandb_url") or existing.get("forge_url"),
        "wandb_id": existing.get("wandb_id") or run_id,
        "wandb_synced_at": existing.get("wandb_synced_at"),
        "updated_at": _utc_now(),
    }
    reg["runs"][run_id] = run_entry
    _save_registry(hub_dir, reg)
    return run_entry


def _read_run_points(run_entry: dict[str, Any]) -> list[dict[str, Any]]:
    mf = Path(run_entry["metrics_file"])
    if not mf.is_file():
        return []
    out: list[dict[str, Any]] = []
    for line in mf.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def cmd_sync_forge(args: argparse.Namespace) -> list[dict[str, Any]]:
    if args.unset_proxy:
        for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
            os.environ.pop(k, None)
    if args.proxy:
        os.environ["http_proxy"] = args.proxy
        os.environ["https_proxy"] = args.proxy
        os.environ["HTTP_PROXY"] = args.proxy
        os.environ["HTTPS_PROXY"] = args.proxy
    if getattr(args, "base_url", ""):
        os.environ["WANDB_BASE_URL"] = args.base_url

    try:
        import wandb  # type: ignore
    except ImportError as exc:
        print(
            "ERROR: `wandb` SDK (required for CoreWeave Forge sync) is not installed.\n"
            "Install & authenticate with your Forge key from https://forge.coreweave.com/wandb/authorize :\n"
            "  pip install wandb && wandb login",
            file=sys.stderr,
        )
        raise SystemExit(2) from exc

    hub_dir = Path(args.hub_dir).expanduser().resolve()
    reg = _load_registry(hub_dir)
    all_runs = reg["runs"]
    if args.run_id:
        if args.run_id not in all_runs:
            raise KeyError(f"Run ID not found in registry: {args.run_id}")
        target_ids = [args.run_id]
    elif args.all:
        target_ids = sorted(all_runs.keys())
    else:
        raise ValueError("Specify --run-id <id> or --all for sync-forge")

    org = getattr(args, "org", "") or getattr(args, "entity", "")
    results: list[dict[str, Any]] = []
    for rid in target_ids:
        entry = all_runs[rid]
        if args.project_override:
            project = args.project_override
        else:
            project = entry.get("project") or "ActiveSupersensing"
        points = _read_run_points(entry)

        init_kwargs: dict[str, Any] = {
            "project": project,
            "job_type": entry.get("category", "sft"),
            "group": entry.get("group", "default"),
            "name": entry.get("name", rid),
            "id": entry.get("wandb_id") or rid,
            "resume": "allow",
            "tags": entry.get("tags", []),
            "config": {
                "cluster": entry.get("cluster"),
                "model": entry.get("model"),
                "protocol": entry.get("protocol"),
                "category": entry.get("category"),
                **(entry.get("summary") if isinstance(entry.get("summary"), dict) else {}),
            },
            "mode": args.mode,
            "reinit": True,
        }
        if org:
            init_kwargs["entity"] = org

        run = wandb.init(**init_kwargs)
        try:
            last_step = 0
            for pt in points:
                step_val = int(pt["step"])
                last_step = max(last_step, step_val)
                metrics = dict(pt.get("metrics", {}))
                if metrics:
                    run.log(metrics, step=step_val)
            rf_path = entry.get("records_file")
            if entry.get("category") == "eval" and rf_path and Path(rf_path).is_file() and hasattr(wandb, "Table"):
                eval_recs = json.loads(Path(rf_path).read_text(encoding="utf-8"))
                if isinstance(eval_recs, list) and eval_recs:
                    rows = [[rec.get(col) for col in EVAL_TABLE_COLUMNS] for rec in eval_recs if isinstance(rec, dict)]
                    if rows:
                        tbl = wandb.Table(columns=EVAL_TABLE_COLUMNS, data=rows)
                        run.log({"eval/tasks_table": tbl}, step=last_step)
            url = getattr(run, "url", None) or (run.get_url() if hasattr(run, "get_url") else None)
        finally:
            run.finish()

        entry["forge_url"] = url
        entry["wandb_url"] = url
        entry["wandb_synced_at"] = _utc_now()
        results.append({"run_id": rid, "project": project, "job_type": entry["category"], "url": url, "steps": len(points)})

    _save_registry(hub_dir, reg)
    return results


def cmd_sync_wandb(args: argparse.Namespace) -> list[dict[str, Any]]:
    """Backward-compatible alias for `cmd_sync_forge`."""
    return cmd_sync_forge(args)


def build_hub_payload(hub_dir: Path) -> dict[str, Any]:
    reg = _load_registry(hub_dir)
    runs_out: list[dict[str, Any]] = []
    for rid in sorted(reg["runs"].keys()):
        entry = dict(reg["runs"][rid])
        points = _read_run_points(entry)
        runs_out.append({**entry, "points": points})
    return {
        "schema": "superagent_hub_payload_v1",
        "generated_at": _utc_now(),
        "runs": runs_out,
    }


HUB_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Super-Agent Experiment Hub</title>
<style>
  :root {
    --bg: #0b1020;
    --panel: #121931;
    --panel-2: #182242;
    --border: #26335c;
    --text: #e6ecff;
    --muted: #93a3cf;
    --sft: #38bdf8;
    --rl: #a78bfa;
    --eval: #34d399;
    --warn: #fbbf24;
    --danger: #f87171;
    --accent: #60a5fa;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "PingFang SC", "Microsoft YaHei", sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.45;
  }
  header {
    padding: 18px 28px;
    border-bottom: 1px solid var(--border);
    background: linear-gradient(135deg, #0f172a 0%, #161f3d 100%);
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
  }
  header h1 { margin: 0; font-size: 20px; font-weight: 700; letter-spacing: 0.2px; }
  header .sub { color: var(--muted); font-size: 13px; margin-top: 2px; }
  .wrap { max-width: 1460px; margin: 0 auto; padding: 20px 24px 48px; }
  .kpi-row {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
    gap: 12px;
    margin-bottom: 18px;
  }
  .kpi {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 14px;
  }
  .kpi .label { font-size: 12px; color: var(--muted); }
  .kpi .val { font-size: 24px; font-weight: 700; margin-top: 4px; }
  .controls {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px;
    margin-bottom: 18px;
    background: var(--panel);
    border: 1px solid var(--border);
    padding: 12px 14px;
    border-radius: 10px;
  }
  .tabs { display: flex; gap: 6px; }
  .tab {
    border: 1px solid var(--border);
    background: var(--panel-2);
    color: var(--muted);
    padding: 6px 14px;
    border-radius: 7px;
    cursor: pointer;
    font-size: 13px;
    font-weight: 600;
  }
  .tab.active {
    background: var(--accent);
    color: #081020;
    border-color: var(--accent);
  }
  select, input[type="text"] {
    background: var(--panel-2);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 6px 10px;
    font-size: 13px;
  }
  .section {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px;
    margin-bottom: 20px;
  }
  .section h2 {
    margin: 0 0 12px 0;
    font-size: 16px;
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .badge {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
  }
  .b-sft { background: rgba(56,189,248,0.18); color: var(--sft); border: 1px solid rgba(56,189,248,0.4); }
  .b-rl { background: rgba(167,139,250,0.18); color: var(--rl); border: 1px solid rgba(167,139,250,0.4); }
  .b-eval { background: rgba(52,211,153,0.18); color: var(--eval); border: 1px solid rgba(52,211,153,0.4); }
  .b-ok { background: rgba(52,211,153,0.14); color: var(--eval); }
  .b-run { background: rgba(251,191,36,0.16); color: var(--warn); }
  .b-off { background: rgba(147,163,207,0.14); color: var(--muted); }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td {
    text-align: left;
    padding: 8px 10px;
    border-bottom: 1px solid var(--border);
    vertical-align: middle;
  }
  th { color: var(--muted); font-weight: 600; font-size: 12px; }
  tr:hover td { background: rgba(255,255,255,0.02); }
  a { color: var(--accent); text-decoration: none; }
  a:hover { text-decoration: underline; }
  .chart-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(410px, 1fr));
    gap: 14px;
  }
  .chart-card {
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px;
    position: relative;
  }
  .chart-head {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 6px;
  }
  .chart-title { font-size: 13px; font-weight: 700; }
  .chart-latest { font-size: 12px; color: var(--muted); font-family: ui-monospace, monospace; }
  .legend { display: flex; flex-wrap: wrap; gap: 10px; font-size: 12px; color: var(--muted); margin-bottom: 10px; }
  .legend-item { display: inline-flex; align-items: center; gap: 5px; }
  .dot { width: 9px; height: 9px; border-radius: 50%; display: inline-block; }
  svg.chart-svg { width: 100%; height: 220px; display: block; overflow: visible; }
  .tooltip {
    position: fixed;
    pointer-events: none;
    background: rgba(10, 15, 30, 0.96);
    border: 1px solid var(--accent);
    border-radius: 8px;
    padding: 8px 10px;
    font-size: 12px;
    z-index: 99;
    display: none;
    max-width: 320px;
    box-shadow: 0 8px 24px rgba(0,0,0,0.45);
  }
  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
  .empty { color: var(--muted); font-size: 13px; padding: 12px 0; }
</style>
</head>
<body>
<header>
  <div>
    <h1>Super-Agent Experiment Telemetry Hub</h1>
    <div class="sub">Unified SFT / RL / Eval Dashboard &middot; Generated <span id="gen-time"></span></div>
  </div>
  <div class="sub mono">CoreWeave Forge Taxonomy: project / job_type(sft|rl|eval) / group / tags</div>
</header>

<div class="wrap">
  <div class="kpi-row" id="kpis"></div>

  <div class="controls">
    <div class="tabs" id="cat-tabs">
      <button class="tab active" data-cat="all">All</button>
      <button class="tab" data-cat="sft">SFT</button>
      <button class="tab" data-cat="rl">RL</button>
      <button class="tab" data-cat="eval">Eval</button>
    </div>
    <select id="proj-filter"><option value="all">Project: All</option></select>
    <select id="cluster-filter"><option value="all">Cluster: All</option></select>
    <select id="group-filter"><option value="all">Group: All</option></select>
    <input id="search-box" type="text" placeholder="Filter run name / model / tag..." />
  </div>

  <div class="section">
    <h2>Experiments Registry</h2>
    <div style="overflow-x:auto;">
      <table>
        <thead>
          <tr>
            <th>Show</th>
            <th>Category</th>
            <th>Run Name</th>
            <th>Project / Group</th>
            <th>Cluster</th>
            <th>Status</th>
            <th>Steps</th>
            <th>Key Metrics</th>
            <th>Forge</th>
          </tr>
        </thead>
        <tbody id="runs-tbody"></tbody>
      </table>
    </div>
  </div>

  <div class="section" id="sft-section">
    <h2><span class="badge b-sft">SFT</span> Supervised Fine-Tuning Curves</h2>
    <div class="legend" id="sft-legend"></div>
    <div class="chart-grid" id="sft-charts"></div>
  </div>

  <div class="section" id="rl-section">
    <h2><span class="badge b-rl">RL</span> Step-Level GRPO / Process Reward Curves</h2>
    <div class="legend" id="rl-legend"></div>
    <div class="chart-grid" id="rl-charts"></div>
  </div>

  <div class="section" id="eval-section">
    <h2><span class="badge b-eval">Eval</span> Closed-Loop Evaluation Comparison</h2>
    <div style="overflow-x:auto;">
      <table>
        <thead>
          <tr>
            <th>Run</th>
            <th>Group</th>
            <th>Model</th>
            <th>Split / Backend</th>
            <th>Tasks (Budget)</th>
            <th>Hit 45&deg;/30s</th>
            <th>Pose Near</th>
            <th>Finish %</th>
            <th>NotFound %</th>
            <th>Rej %</th>
            <th>Ang Err &deg;</th>
            <th>Time Err s</th>
          </tr>
        </thead>
        <tbody id="eval-tbody"></tbody>
      </table>
    </div>
  </div>
</div>

<div class="tooltip" id="tooltip"></div>

<script>
const PAYLOAD = __PAYLOAD_JSON__;
const PALETTE = ["#38bdf8", "#a78bfa", "#34d399", "#fbbf24", "#f87171", "#f472b6", "#2dd4bf", "#fb923c"];
const SFT_METRICS = [
  { key: "sft/loss", title: "Weighted Loss (sft/loss)" },
  { key: "sft/raw_loss", title: "Raw Token Loss (sft/raw_loss)" },
  { key: "sft/lr", title: "Learning Rate (sft/lr)" },
  { key: "sft/grad_norm", title: "Grad Norm (sft/grad_norm)" },
  { key: "sft/avg_weight", title: "Step Sample Weight (sft/avg_weight)" },
  { key: "sft/seq_len", title: "Sequence Length (sft/seq_len)" }
];
const RL_METRICS = [
  { key: "rl/mean_reward", title: "Mean Total Reward (rl/mean_reward)" },
  { key: "rl/mean_proc_reward", title: "Mean Process Reward (rl/mean_proc_reward)" },
  { key: "rl/mean_term_reward", title: "Mean Terminal Reward (rl/mean_term_reward)" },
  { key: "rl/kl", title: "KL Divergence vs Ref (rl/kl)" },
  { key: "rl/finish_rate", title: "Finish Rate (rl/finish_rate)" },
  { key: "rl/false_finish_rate", title: "False Finish Rate (rl/false_finish_rate)" },
  { key: "rl/not_found_rate", title: "Not-Found Rate (rl/not_found_rate)" },
  { key: "rl/rej_rate", title: "Tool Rejection Rate (rl/rej_rate)" },
  { key: "rl/mean_ang_deg", title: "Mean Final Angular Error (deg)" },
  { key: "rl/mean_dt_s", title: "Mean Final Time Error (s)" },
  { key: "rl/grad_norm", title: "Grad Norm (rl/grad_norm)" },
  { key: "rl/phase_id", title: "Curriculum Phase (0=local, 1=mid, 2=cold)" }
];

const state = {
  cat: "all",
  project: "all",
  cluster: "all",
  group: "all",
  query: "",
  hiddenRuns: new Set()
};

function fmtNum(v) {
  if (v === null || v === undefined || Number.isNaN(v)) return "-";
  const a = Math.abs(v);
  if (a > 0 && a < 1e-3) return v.toExponential(2);
  if (a >= 100) return v.toFixed(1);
  if (a >= 1) return v.toFixed(3);
  return v.toFixed(4);
}

function fmtPct(v) {
  if (v === null || v === undefined || Number.isNaN(v)) return "-";
  return (v * 100).toFixed(1) + "%";
}

function populateSelect(id, label, values) {
  const sel = document.getElementById(id);
  const cur = sel.value;
  sel.innerHTML = `<option value="all">${label}: All</option>`;
  [...new Set(values.filter(Boolean))].sort().forEach(v => {
    const opt = document.createElement("option");
    opt.value = v;
    opt.textContent = `${label}: ${v}`;
    sel.appendChild(opt);
  });
  if ([...sel.options].some(o => o.value === cur)) sel.value = cur;
}

function filteredRuns() {
  const q = state.query.trim().toLowerCase();
  return PAYLOAD.runs.filter(r => {
    if (state.cat !== "all" && r.category !== state.cat) return false;
    if (state.project !== "all" && r.project !== state.project) return false;
    if (state.cluster !== "all" && r.cluster !== state.cluster) return false;
    if (state.group !== "all" && r.group !== state.group) return false;
    if (q) {
      const hay = `${r.run_id} ${r.name} ${r.model} ${r.group} ${(r.tags || []).join(" ")}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });
}

function renderKPIs(runs) {
  const sftN = runs.filter(r => r.category === "sft").length;
  const rlN = runs.filter(r => r.category === "rl").length;
  const evalN = runs.filter(r => r.category === "eval").length;
  const forgeN = runs.filter(r => r.forge_url || r.wandb_url).length;
  const latest = runs.map(r => r.updated_at || "").sort().pop() || "-";
  document.getElementById("kpis").innerHTML = `
    <div class="kpi"><div class="label">Visible Runs</div><div class="val">${runs.length}</div></div>
    <div class="kpi"><div class="label">SFT Runs</div><div class="val" style="color:var(--sft)">${sftN}</div></div>
    <div class="kpi"><div class="label">RL Runs</div><div class="val" style="color:var(--rl)">${rlN}</div></div>
    <div class="kpi"><div class="label">Eval Runs</div><div class="val" style="color:var(--eval)">${evalN}</div></div>
    <div class="kpi"><div class="label">Forge Synced</div><div class="val">${forgeN} / ${runs.length}</div></div>
    <div class="kpi"><div class="label">Last Ingest (UTC)</div><div class="val mono" style="font-size:14px;margin-top:10px">${latest.replace("T"," ").replace("+00:00","")}</div></div>
  `;
}

function summarizeRun(r) {
  const m = r.latest_metrics || {};
  if (r.category === "sft") {
    return `loss=${fmtNum(m["sft/loss"])} · raw=${fmtNum(m["sft/raw_loss"])} · lr=${fmtNum(m["sft/lr"])}`;
  }
  if (r.category === "rl") {
    return `R=${fmtNum(m["rl/mean_reward"])} · false_fin=${fmtPct(m["rl/false_finish_rate"])} · kl=${fmtNum(m["rl/kl"])}`;
  }
  if (r.category === "eval") {
    return `hit45=${fmtPct(m["eval/hit_rate_45deg_30s"])} · near=${fmtPct(m["eval/pose_near_rate_45deg_30s"])} · rej=${fmtPct(m["eval/rejection_rate"])}`;
  }
  return "-";
}

function renderRunsTable(runs) {
  const tbody = document.getElementById("runs-tbody");
  if (!runs.length) {
    tbody.innerHTML = `<tr><td colspan="9" class="empty">No matching runs.</td></tr>`;
    return;
  }
  tbody.innerHTML = runs.map(r => {
    const catCls = r.category === "sft" ? "b-sft" : (r.category === "rl" ? "b-rl" : "b-eval");
    const stCls = r.status === "completed" ? "b-ok" : "b-run";
    const checked = !state.hiddenRuns.has(r.run_id) ? "checked" : "";
    const forgeUrl = r.forge_url || r.wandb_url;
    const forgeHtml = forgeUrl
      ? `<a href="${forgeUrl}" target="_blank" rel="noopener">Open Forge</a>`
      : `<span class="badge b-off">Local Only</span>`;
    return `<tr>
      <td><input type="checkbox" class="run-toggle" data-id="${r.run_id}" ${checked} /></td>
      <td><span class="badge ${catCls}">${r.category}</span></td>
      <td><strong>${r.name}</strong><div class="sub mono" style="font-size:11px;color:var(--muted)">${r.run_id}</div></td>
      <td>${r.project}<div class="mono" style="font-size:11px;color:var(--muted)">${r.group}</div></td>
      <td class="mono">${r.cluster}</td>
      <td><span class="badge ${stCls}">${r.status}</span></td>
      <td class="mono">${r.num_points}</td>
      <td class="mono" style="font-size:12px">${summarizeRun(r)}</td>
      <td>${forgeHtml}</td>
    </tr>`;
  }).join("");
  document.querySelectorAll(".run-toggle").forEach(el => {
    el.addEventListener("change", e => {
      const id = e.target.dataset.id;
      if (e.target.checked) state.hiddenRuns.delete(id);
      else state.hiddenRuns.add(id);
      renderChartsSection("sft", SFT_METRICS, runs);
      renderChartsSection("rl", RL_METRICS, runs);
    });
  });
}

function renderChartsSection(category, metricDefs, allVisibleRuns) {
  const sec = document.getElementById(`${category}-section`);
  const catRuns = allVisibleRuns.filter(r => r.category === category && !state.hiddenRuns.has(r.run_id));
  if (state.cat !== "all" && state.cat !== category) {
    sec.style.display = "none";
    return;
  }
  sec.style.display = "block";
  const legendEl = document.getElementById(`${category}-legend`);
  const gridEl = document.getElementById(`${category}-charts`);
  if (!catRuns.length) {
    legendEl.innerHTML = "";
    gridEl.innerHTML = `<div class="empty">No visible ${category.toUpperCase()} runs selected.</div>`;
    return;
  }
  legendEl.innerHTML = catRuns.map((r, i) => {
    const col = PALETTE[i % PALETTE.length];
    return `<span class="legend-item"><span class="dot" style="background:${col}"></span>${r.name} (${r.num_points} pts)</span>`;
  }).join("");

  gridEl.innerHTML = "";
  const tooltip = document.getElementById("tooltip");

  metricDefs.forEach(mdef => {
    const seriesList = catRuns.map((r, i) => {
      const pts = (r.points || [])
        .filter(p => p.metrics && typeof p.metrics[mdef.key] === "number")
        .map(p => ({ x: p.step, y: p.metrics[mdef.key], phase: p.phase || "" }));
      return { run: r, color: PALETTE[i % PALETTE.length], pts };
    }).filter(s => s.pts.length > 0);

    if (!seriesList.length) return;

    const card = document.createElement("div");
    card.className = "chart-card";
    const latestTxt = seriesList.map(s => `${s.run.run_id}: ${fmtNum(s.pts[s.pts.length - 1].y)}`).slice(0, 2).join(" | ");
    card.innerHTML = `
      <div class="chart-head">
        <div class="chart-title">${mdef.title}</div>
        <div class="chart-latest">${latestTxt}</div>
      </div>
    `;

    const W = 440, H = 210, ML = 48, MR = 14, MT = 12, MB = 28;
    const IW = W - ML - MR, IH = H - MT - MB;
    const allX = seriesList.flatMap(s => s.pts.map(p => p.x));
    const allY = seriesList.flatMap(s => s.pts.map(p => p.y));
    const minX = Math.min(...allX), maxX = Math.max(...allX);
    let minY = Math.min(...allY), maxY = Math.max(...allY);
    if (minY === maxY) { minY -= 0.5; maxY += 0.5; }
    else { const pad = (maxY - minY) * 0.08; minY -= pad; maxY += pad; }

    const sx = x => ML + (maxX === minX ? IW / 2 : ((x - minX) / (maxX - minX)) * IW);
    const sy = y => MT + IH - ((y - minY) / (maxY - minY)) * IH;

    const ns = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(ns, "svg");
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    svg.setAttribute("class", "chart-svg");

    // Gridlines
    for (let g = 0; g <= 4; g++) {
      const yy = MT + (IH * g) / 4;
      const yVal = maxY - ((maxY - minY) * g) / 4;
      const line = document.createElementNS(ns, "line");
      line.setAttribute("x1", ML); line.setAttribute("x2", W - MR);
      line.setAttribute("y1", yy); line.setAttribute("y2", yy);
      line.setAttribute("stroke", "#253257"); line.setAttribute("stroke-dasharray", "3,3");
      svg.appendChild(line);

      const lbl = document.createElementNS(ns, "text");
      lbl.setAttribute("x", ML - 6); lbl.setAttribute("y", yy + 4);
      lbl.setAttribute("text-anchor", "end");
      lbl.setAttribute("fill", "#8b9cc7"); lbl.setAttribute("font-size", "10");
      lbl.textContent = fmtNum(yVal);
      svg.appendChild(lbl);
    }

    // X ticks
    for (let tx = 0; tx <= 4; tx++) {
      const xv = Math.round(minX + ((maxX - minX) * tx) / 4);
      const xx = sx(xv);
      const lbl = document.createElementNS(ns, "text");
      lbl.setAttribute("x", xx); lbl.setAttribute("y", H - 6);
      lbl.setAttribute("text-anchor", "middle");
      lbl.setAttribute("fill", "#8b9cc7"); lbl.setAttribute("font-size", "10");
      lbl.textContent = xv;
      svg.appendChild(lbl);
    }

    // Polyline per series
    seriesList.forEach(s => {
      const d = s.pts.map((p, idx) => `${idx === 0 ? "M" : "L"}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join(" ");
      const path = document.createElementNS(ns, "path");
      path.setAttribute("d", d);
      path.setAttribute("fill", "none");
      path.setAttribute("stroke", s.color);
      path.setAttribute("stroke-width", "2");
      svg.appendChild(path);
    });

    const hoverLine = document.createElementNS(ns, "line");
    hoverLine.setAttribute("y1", MT); hoverLine.setAttribute("y2", MT + IH);
    hoverLine.setAttribute("stroke", "#93a3cf"); hoverLine.setAttribute("stroke-width", "1");
    hoverLine.setAttribute("opacity", "0");
    svg.appendChild(hoverLine);

    const overlay = document.createElementNS(ns, "rect");
    overlay.setAttribute("x", ML); overlay.setAttribute("y", MT);
    overlay.setAttribute("width", IW); overlay.setAttribute("height", IH);
    overlay.setAttribute("fill", "transparent");
    overlay.addEventListener("mousemove", ev => {
      const rect = svg.getBoundingClientRect();
      const relX = ((ev.clientX - rect.left) / rect.width) * W;
      const targetX = minX + ((Math.max(ML, Math.min(W - MR, relX)) - ML) / IW) * (maxX - minX);
      const lines = [];
      let snapX = targetX;
      seriesList.forEach(s => {
        let best = s.pts[0];
        let bestD = Math.abs(best.x - targetX);
        for (const p of s.pts) {
          const dd = Math.abs(p.x - targetX);
          if (dd < bestD) { best = p; bestD = dd; }
        }
        snapX = best.x;
        const ph = best.phase ? ` [${best.phase}]` : "";
        lines.push(`<div><span style="color:${s.color}">&#9679;</span> ${s.run.name}: <strong class="mono">${fmtNum(best.y)}</strong>${ph}</div>`);
      });
      hoverLine.setAttribute("x1", sx(snapX)); hoverLine.setAttribute("x2", sx(snapX));
      hoverLine.setAttribute("opacity", "0.85");
      tooltip.innerHTML = `<div class="mono" style="margin-bottom:4px;color:var(--accent)">Step ${snapX}</div>${lines.join("")}`;
      tooltip.style.display = "block";
      tooltip.style.left = Math.min(window.innerWidth - 330, ev.clientX + 14) + "px";
      tooltip.style.top = Math.min(window.innerHeight - 140, ev.clientY + 14) + "px";
    });
    overlay.addEventListener("mouseleave", () => {
      hoverLine.setAttribute("opacity", "0");
      tooltip.style.display = "none";
    });
    svg.appendChild(overlay);
    card.appendChild(svg);
    gridEl.appendChild(card);
  });
}

function renderEvalSection(allVisibleRuns) {
  const sec = document.getElementById("eval-section");
  if (state.cat !== "all" && state.cat !== "eval") {
    sec.style.display = "none";
    return;
  }
  sec.style.display = "block";
  const evalRuns = allVisibleRuns.filter(r => r.category === "eval");
  const tbody = document.getElementById("eval-tbody");
  if (!evalRuns.length) {
    tbody.innerHTML = `<tr><td colspan="12" class="empty">No Eval runs match current filters.</td></tr>`;
    return;
  }
  tbody.innerHTML = evalRuns.map(r => {
    const m = r.latest_metrics || {};
    const s = r.summary || {};
    return `<tr>
      <td><strong>${r.name}</strong></td>
      <td class="mono">${r.group}</td>
      <td class="mono" style="font-size:12px">${(r.model || "").split("/").pop() || "-"}</td>
      <td class="mono">${s.split_group || "-"} / ${s.backend || "-"}</td>
      <td class="mono">${s.num_tasks ?? m["eval/num_tasks"] ?? "-"} (${s.budget ?? m["eval/budget"] ?? "-"})</td>
      <td class="mono">${fmtPct(m["eval/hit_rate_45deg_30s"])}</td>
      <td class="mono">${fmtPct(m["eval/pose_near_rate_45deg_30s"])}</td>
      <td class="mono">${fmtPct(m["eval/finish_rate"])}</td>
      <td class="mono">${fmtPct(m["eval/not_found_rate"])}</td>
      <td class="mono">${fmtPct(m["eval/rejection_rate"])}</td>
      <td class="mono">${fmtNum(m["eval/mean_angular_err_deg"])}</td>
      <td class="mono">${fmtNum(m["eval/mean_time_err_s"])}</td>
    </tr>`;
  }).join("");
}

function refresh() {
  const runs = filteredRuns();
  renderKPIs(runs);
  renderRunsTable(runs);
  renderChartsSection("sft", SFT_METRICS, runs);
  renderChartsSection("rl", RL_METRICS, runs);
  renderEvalSection(runs);
}

document.getElementById("gen-time").textContent = PAYLOAD.generated_at;
populateSelect("proj-filter", "Project", PAYLOAD.runs.map(r => r.project));
populateSelect("cluster-filter", "Cluster", PAYLOAD.runs.map(r => r.cluster));
populateSelect("group-filter", "Group", PAYLOAD.runs.map(r => r.group));

document.querySelectorAll(".tab").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    state.cat = btn.dataset.cat;
    refresh();
  });
});
document.getElementById("proj-filter").addEventListener("change", e => { state.project = e.target.value; refresh(); });
document.getElementById("cluster-filter").addEventListener("change", e => { state.cluster = e.target.value; refresh(); });
document.getElementById("group-filter").addEventListener("change", e => { state.group = e.target.value; refresh(); });
document.getElementById("search-box").addEventListener("input", e => { state.query = e.target.value; refresh(); });

refresh();
</script>
</body>
</html>
"""


def cmd_build_hub(args: argparse.Namespace) -> Path:
    hub_dir = Path(args.hub_dir).expanduser().resolve()
    hub_dir.mkdir(parents=True, exist_ok=True)
    payload = build_hub_payload(hub_dir)
    html = HUB_HTML_TEMPLATE.replace("__PAYLOAD_JSON__", json.dumps(payload, ensure_ascii=False))
    out_path = Path(args.output).expanduser().resolve() if args.output else (hub_dir / "index.html")
    out_path.write_text(html, encoding="utf-8")
    return out_path


def cmd_list(args: argparse.Namespace) -> list[dict[str, Any]]:
    hub_dir = Path(args.hub_dir).expanduser().resolve()
    reg = _load_registry(hub_dir)
    rows = []
    for rid in sorted(reg["runs"].keys()):
        r = reg["runs"][rid]
        if args.category and r.get("category") != args.category:
            continue
        if args.project and r.get("project") != args.project:
            continue
        rows.append(
            {
                "run_id": rid,
                "category": r.get("category"),
                "project": r.get("project"),
                "group": r.get("group"),
                "cluster": r.get("cluster"),
                "status": r.get("status"),
                "num_points": r.get("num_points"),
                "forge_url": r.get("forge_url") or r.get("wandb_url"),
            }
        )
    return rows


def cmd_serve(args: argparse.Namespace) -> None:
    hub_dir = Path(args.hub_dir).expanduser().resolve()
    if not (hub_dir / "index.html").exists():
        cmd_build_hub(argparse.Namespace(hub_dir=str(hub_dir), output=""))
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(hub_dir))
    with socketserver.TCPServer(("127.0.0.1", int(args.port)), handler) as httpd:
        print(f"Serving Experiment Hub at http://127.0.0.1:{args.port}/index.html (Ctrl+C to stop)", flush=True)
        httpd.serve_forever()


def _add_sync_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--run-id", default="")
    p.add_argument("--all", action="store_true")
    p.add_argument("--org", "--entity", dest="org", default="")
    p.add_argument("--base-url", default="")
    p.add_argument("--project-override", default="")
    p.add_argument("--mode", choices=["online", "offline"], default="online")
    p.add_argument("--unset-proxy", action="store_true")
    p.add_argument("--proxy", default="")


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Super-Agent Experiment Tracker (SFT / RL / Eval + CoreWeave Forge)")
    ap.add_argument("--hub-dir", default=str(DEFAULT_HUB_DIR), help="Hub registry directory")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ing = sub.add_parser("ingest", help="Ingest a training log, JSONL, or eval summary JSON")
    p_ing.add_argument("--source", required=True)
    p_ing.add_argument("--format", choices=["auto", "sft_log", "grpo_log", "jsonl", "eval_summary"], default="auto")
    p_ing.add_argument("--run-id", default="")
    p_ing.add_argument("--name", default="")
    p_ing.add_argument("--project", default="ActiveSupersensing")
    p_ing.add_argument("--category", choices=list(VALID_CATEGORIES), default=None)
    p_ing.add_argument("--group", default="default")
    p_ing.add_argument("--cluster", default="local")
    p_ing.add_argument("--model", default="")
    p_ing.add_argument("--protocol", default="")
    p_ing.add_argument("--tags", default="")
    p_ing.add_argument("--status", default="")

    _add_sync_args(sub.add_parser("sync-forge", help="Sync registered runs to CoreWeave Forge (https://forge.coreweave.com/)"))
    _add_sync_args(sub.add_parser("sync-wandb", help="Alias for sync-forge"))

    p_hub = sub.add_parser("build-hub", help="Build unified self-contained HTML experiment hub")
    p_hub.add_argument("--output", default="")

    p_list = sub.add_parser("list", help="List registered runs")
    p_list.add_argument("--category", choices=list(VALID_CATEGORIES), default=None)
    p_list.add_argument("--project", default="")

    p_srv = sub.add_parser("serve", help="Serve ~/.superagent/experiments over HTTP")
    p_srv.add_argument("--port", type=int, default=8765)
    return ap


def main() -> None:
    ap = build_arg_parser()
    args = ap.parse_args()
    if args.cmd == "ingest":
        entry = cmd_ingest(args)
        print(json.dumps({k: v for k, v in entry.items() if k != "summary"}, indent=2, ensure_ascii=False))
    elif args.cmd in ("sync-forge", "sync-wandb"):
        res = cmd_sync_forge(args)
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.cmd == "build-hub":
        out = cmd_build_hub(args)
        print(json.dumps({"hub_html": str(out)}, indent=2))
    elif args.cmd == "list":
        print(json.dumps(cmd_list(args), indent=2, ensure_ascii=False))
    elif args.cmd == "serve":
        cmd_serve(args)


if __name__ == "__main__":
    main()
