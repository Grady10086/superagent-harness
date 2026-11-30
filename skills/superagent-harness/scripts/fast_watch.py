#!/usr/bin/env python3
"""Deterministic Fast-Path Monitor for scheduled Super-Agent Harness runs (`/schedule`).

Zero-LLM pre-flight check: inspects training logs, evaluation metric JSONs, or git repo diffs.
Exits 0 when healthy (`triggered: false`) so `/schedule` spends zero LLM tokens.
Exits 2 with JSON payload (`triggered: true` + `suggested_workflow_args`) when anomalies fire.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

LOG_ANOMALY_PATTERNS = (
    r"\bNaN\b",
    r"\binf\b",
    r"CUDA out of memory",
    r"RuntimeError:",
    r"Traceback \(most recent call last\):",
    r"loss[=:\s]+nan",
)


def check_log_file(log_path: Path, stale_minutes: float | None = None) -> list[str]:
    reasons: list[str] = []
    if not log_path.exists():
        return [f"Log file missing: {log_path}"]

    if stale_minutes is not None:
        age_min = (time.time() - log_path.stat().st_mtime) / 60.0
        if age_min > stale_minutes:
            reasons.append(f"Log stalled for {age_min:.1f} min (> {stale_minutes} min): {log_path}")

    tail_lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-200:]
    tail_text = "\n".join(tail_lines)
    for pat in LOG_ANOMALY_PATTERNS:
        if re.search(pat, tail_text, flags=re.IGNORECASE):
            reasons.append(f"Detected anomaly pattern '{pat}' in {log_path.name}")
    return reasons


def check_metrics_json(
    metrics_path: Path,
    min_thresholds: dict[str, float] | None = None,
    max_thresholds: dict[str, float] | None = None,
) -> list[str]:
    reasons: list[str] = []
    if not metrics_path.exists():
        return [f"Metrics JSON missing: {metrics_path}"]
    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    for key, floor in (min_thresholds or {}).items():
        if key not in data:
            reasons.append(f"Missing expected metric '{key}' in {metrics_path.name}")
        elif float(data[key]) < float(floor):
            reasons.append(f"Metric regression: {key}={data[key]} < min {floor}")
    for key, ceil in (max_thresholds or {}).items():
        if key not in data:
            reasons.append(f"Missing expected metric '{key}' in {metrics_path.name}")
        elif float(data[key]) > float(ceil):
            reasons.append(f"Metric threshold exceeded: {key}={data[key]} > max {ceil}")
    return reasons


def check_git_diff(repo_dir: Path, since_ref: str) -> list[str]:
    proc = subprocess.run(
        ["git", "-C", str(repo_dir), "rev-list", "--count", f"{since_ref}..HEAD"],
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        return [f"Failed git rev-list against '{since_ref}': {proc.stderr.strip()}"]
    count = int((proc.stdout or "0").strip() or "0")
    if count > 0:
        return [f"Detected {count} new commit(s) since {since_ref} in {repo_dir.name}"]
    return []


def run_fast_watch(
    domain: str = "general_research",
    admission_mode: str = "observe",
    log_file: str | None = None,
    stale_minutes: float | None = None,
    metrics_json: str | None = None,
    min_thresholds: dict[str, float] | None = None,
    max_thresholds: dict[str, float] | None = None,
    repo_dir: str | None = None,
    since_ref: str | None = None,
) -> dict[str, Any]:
    reasons: list[str] = []
    if log_file:
        reasons.extend(check_log_file(Path(log_file), stale_minutes=stale_minutes))
    if metrics_json:
        reasons.extend(check_metrics_json(Path(metrics_json), min_thresholds=min_thresholds, max_thresholds=max_thresholds))
    if repo_dir and since_ref:
        reasons.extend(check_git_diff(Path(repo_dir), since_ref=since_ref))

    triggered = len(reasons) > 0
    payload: dict[str, Any] = {
        "triggered": triggered,
        "reasons": reasons,
        "suggested_workflow_args": None,
    }
    if triggered:
        payload["suggested_workflow_args"] = {
            "objective": "Investigate fast_watch anomalies: " + "; ".join(reasons),
            "domain": domain,
            "admission_mode": admission_mode,
            "max_parallel": 3,
        }
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Deterministic Fast-Path Monitor for Super-Agent Harness")
    parser.add_argument("--domain", default="general_research")
    parser.add_argument("--admission-mode", default="observe")
    parser.add_argument("--log-file")
    parser.add_argument("--stale-minutes", type=float)
    parser.add_argument("--metrics-json")
    parser.add_argument("--min-thresholds", help="JSON dict of metric: min_value")
    parser.add_argument("--max-thresholds", help="JSON dict of metric: max_value")
    parser.add_argument("--repo-dir")
    parser.add_argument("--since-ref")
    args = parser.parse_args()

    result = run_fast_watch(
        domain=args.domain,
        admission_mode=args.admission_mode,
        log_file=args.log_file,
        stale_minutes=args.stale_minutes,
        metrics_json=args.metrics_json,
        min_thresholds=json.loads(args.min_thresholds) if args.min_thresholds else None,
        max_thresholds=json.loads(args.max_thresholds) if args.max_thresholds else None,
        repo_dir=args.repo_dir,
        since_ref=args.since_ref,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    sys.exit(2 if result["triggered"] else 0)


if __name__ == "__main__":
    main()
