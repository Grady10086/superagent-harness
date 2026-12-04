#!/usr/bin/env python3
"""Compliant HPC Pilot-Job & Shared-Filesystem GPU Worker Pool (`hpc_pool.py`).

Solves repeated Slurm queue waits for continuous evaluation workloads WITHOUT
violating cluster policies (never runs dummy GPU burn loops; auto-releases the
allocation after `--idle-timeout-sec` when the queue is empty).

Architecture (POSIX / Lustre / GPFS safe, Python 3.8+ stdlib only):
  pool_dir/
  ├── pending/       # Queued task JSONs (append anytime from login node)
  ├── running/       # Atomically claimed via os.rename by active GPU workers
  ├── done/          # Completed task records + exit codes + walltimes
  ├── failed/        # Non-zero exit or exhausted infra-retry tasks
  ├── workers/       # Per-slot worker heartbeats (host, slurm_job_id, gpu_ids)
  ├── logs/          # Per-task stdout/stderr logs
  └── pool_ledger.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
import re
import shlex
import signal
import socket
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

try:
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]

SUBDIRS = ("pending", "running", "done", "failed", "workers", "logs", "chain_locks")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def append_pool_ledger(pool_dir: Path, event_type: str, data: dict[str, Any]) -> None:
    entry = {
        "event_id": f"HPC-{uuid.uuid4().hex[:8]}",
        "timestamp": utc_now_iso(),
        "event_type": event_type,
        "data": data,
    }
    ledger = pool_dir / "pool_ledger.jsonl"
    line = json.dumps(entry, ensure_ascii=False) + "\n"
    with ledger.open("a", encoding="utf-8") as fh:
        if fcntl is not None:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            fh.write(line)
            fh.flush()
        finally:
            if fcntl is not None:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def init_pool(pool_dir: str | Path) -> Path:
    root = Path(pool_dir).expanduser().resolve()
    for sub in SUBDIRS:
        (root / sub).mkdir(parents=True, exist_ok=True)
    meta_file = root / "pool_meta.json"
    if not meta_file.exists():
        meta_file.write_text(
            json.dumps({"pool_dir": str(root), "created_at": utc_now_iso()}, indent=2),
            encoding="utf-8",
        )
        append_pool_ledger(root, "POOL_INITIALIZED", {"pool_dir": str(root)})
    return root


def enqueue_task(
    pool_dir: str | Path,
    command: list[str],
    task_id: str | None = None,
    workdir: str | None = None,
    priority: int = 100,
    max_retries: int = 1,
    exclusive_gpu: bool = False,
    env_overrides: dict[str, str] | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Enqueue an evaluation command atomically into pending/."""
    if not command:
        raise ValueError("Task command must be non-empty.")
    root = init_pool(pool_dir)
    tid = (task_id or f"task-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}").strip()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", tid):
        raise ValueError(f"Invalid task_id '{tid}': use alphanumeric, '_', '.', '-'.")

    # Deduplicate across pending / running / done to protect research-eval-resume invariants.
    for state in ("pending", "running", "done"):
        existing = list((root / state).glob(f"*__{tid}.json"))
        if existing:
            raise FileExistsError(f"Task '{tid}' already exists in {state}/ ({existing[0].name}).")

    prio = max(0, min(int(priority), 9999))
    fname = f"{prio:04d}__{tid}.json"
    cmd_hash = hashlib.sha256(json.dumps({"cmd": command, "workdir": workdir, "env": env_overrides}, sort_keys=True).encode()).hexdigest()[:16]

    record = {
        "task_id": tid,
        "filename": fname,
        "priority": prio,
        "command": list(command),
        "workdir": workdir,
        "env_overrides": env_overrides or {},
        "protocol_hash": cmd_hash,
        "attempt": 0,
        "max_retries": max(0, min(int(max_retries), 5)),
        "exclusive_gpu": bool(exclusive_gpu),
        "enqueued_at": utc_now_iso(),
        "metadata": metadata or {},
    }

    tmp_file = root / "pending" / f".tmp.{fname}.{uuid.uuid4().hex[:6]}"
    dst_file = root / "pending" / fname
    tmp_file.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_file, dst_file)
    append_pool_ledger(root, "TASK_ENQUEUED", {"task_id": tid, "priority": prio, "protocol_hash": cmd_hash})
    return record


def claim_next_task(root: Path, worker_id: str, gpu_csv: str) -> tuple[Path, dict[str, Any]] | None:
    """Atomically claim the highest-priority (lowest numeric prefix) task in pending/."""
    candidates = sorted(p for p in (root / "pending").glob("*.json") if not p.name.startswith("."))
    for src in candidates:
        dst = root / "running" / src.name
        try:
            os.rename(src, dst)
        except FileNotFoundError:
            continue
        except OSError:
            continue

        data = json.loads(dst.read_text(encoding="utf-8"))
        data["attempt"] = int(data.get("attempt", 0)) + 1
        data["claimed_by"] = worker_id
        data["gpu_ids"] = gpu_csv
        data["slurm_job_id"] = os.environ.get("SLURM_JOB_ID", "")
        data["host"] = socket.gethostname()
        data["started_at"] = utc_now_iso()
        dst.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        append_pool_ledger(
            root,
            "TASK_CLAIMED",
            {"task_id": data["task_id"], "worker_id": worker_id, "gpu_ids": gpu_csv, "attempt": data["attempt"]},
        )
        return dst, data
    return None


def write_heartbeat(root: Path, worker_id: str, gpu_csv: str, status: str, current_task: str | None) -> None:
    hb_path = root / "workers" / f"{worker_id}.json"
    payload = {
        "worker_id": worker_id,
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
        "gpu_ids": gpu_csv,
        "status": status,
        "current_task": current_task,
        "updated_at": utc_now_iso(),
        "epoch": time.time(),
    }
    tmp = root / "workers" / f".tmp.{worker_id}.json"
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, hb_path)


def set_drain_flag(pool_dir: str | Path, drain: bool) -> Path:
    root = init_pool(pool_dir)
    flag = root / "DRAIN"
    if drain:
        flag.write_text(utc_now_iso() + "\n", encoding="utf-8")
        append_pool_ledger(root, "POOL_DRAIN_REQUESTED", {})
    elif flag.exists():
        flag.unlink()
        append_pool_ledger(root, "POOL_RESUMED", {})
    return flag


def maybe_submit_chain_job(root: Path, chain_sbatch: str | None, keep_alive: bool = False) -> str | None:
    """Submit a single successor sbatch job on walltime drain (unless DRAIN flag is set)."""
    if not chain_sbatch or (root / "DRAIN").exists():
        return None
    pending_files = [p for p in (root / "pending").glob("*.json") if not p.name.startswith(".")]
    if not pending_files and not keep_alive:
        return None

    job_id = os.environ.get("SLURM_JOB_ID") or f"local-{os.getpid()}"
    lock_dir = root / "chain_locks" / f"chain_{job_id}"
    try:
        os.mkdir(lock_dir)
    except FileExistsError:
        return None

    cmd = ["sbatch", "--parsable"]
    if os.environ.get("SLURM_JOB_ID"):
        cmd.append(f"--dependency=afterany:{os.environ['SLURM_JOB_ID']}")
    cmd.append(chain_sbatch)
    proc = subprocess.run(cmd, text=True, capture_output=True, check=False)
    next_job = (proc.stdout or "").strip()
    append_pool_ledger(
        root,
        "AUTO_CHAIN_SUBMITTED",
        {"from_job": job_id, "next_job": next_job, "returncode": proc.returncode, "stderr": (proc.stderr or "").strip()},
    )
    return next_job if proc.returncode == 0 else None


class ResidentServiceManager:
    """Manages an optional legitimate resident inference server (e.g. vLLM/SGLang) per worker slot.

    Supports yielding GPU memory on demand for `exclusive_gpu=True` tasks and restarting
    cleanly for service-backed evaluation tasks. Never sends synthetic/fake GPU burn traffic.
    """

    def __init__(self, root: Path, worker_id: str, gpu_csv: str, service_cmd: str | None, port: int) -> None:
        self.root = root
        self.worker_id = worker_id
        self.gpu_csv = gpu_csv
        self.service_cmd = (service_cmd or "").strip()
        self.port = port
        self.proc: subprocess.Popen[bytes] | None = None
        self._fout: Any = None

    @property
    def configured(self) -> bool:
        return bool(self.service_cmd)

    def is_alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def ensure_running(self) -> None:
        if not self.configured or self.is_alive():
            return
        formatted = self.service_cmd.replace("{port}", str(self.port))
        argv = shlex.split(formatted)
        env = dict(os.environ)
        if self.gpu_csv != "":
            env["CUDA_VISIBLE_DEVICES"] = self.gpu_csv
        env["EVAL_SERVICE_PORT"] = str(self.port)
        log_path = self.root / "logs" / f"service_{self.worker_id}_{self.port}.log"
        self._fout = log_path.open("a", encoding="utf-8")
        self.proc = subprocess.Popen(argv, env=env, stdout=self._fout, stderr=subprocess.STDOUT)
        append_pool_ledger(
            self.root,
            "SERVICE_STARTED",
            {"worker_id": self.worker_id, "port": self.port, "pid": self.proc.pid, "gpu_ids": self.gpu_csv},
        )

    def stop(self, reason: str = "shutdown") -> None:
        if self.proc is not None and self.proc.poll() is None:
            pid = self.proc.pid
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)
            append_pool_ledger(
                self.root,
                "SERVICE_STOPPED",
                {"worker_id": self.worker_id, "port": self.port, "pid": pid, "reason": reason},
            )
        self.proc = None
        if self._fout is not None:
            try:
                self._fout.close()
            except Exception:
                pass
            self._fout = None


def run_single_slot_worker(
    pool_dir: str | Path,
    worker_id: str,
    gpu_csv: str = "",
    idle_timeout_sec: float = 600.0,
    poll_interval_sec: float = 5.0,
    heartbeat_interval_sec: float = 20.0,
    max_tasks: int = 0,
    chain_sbatch: str | None = None,
    service_cmd: str | None = None,
    service_port: int = 18000,
) -> dict[str, int]:
    """Run one worker slot loop until idle_timeout_sec, drain signal, or max_tasks."""
    root = init_pool(pool_dir)
    draining = False
    interrupted = False

    def _on_usr1(_signum: int, _frame: Any) -> None:
        nonlocal draining
        draining = True

    def _on_term(_signum: int, _frame: Any) -> None:
        nonlocal draining, interrupted
        draining = True
        interrupted = True

    signal.signal(signal.SIGTERM, _on_term)
    signal.signal(signal.SIGINT, _on_term)
    if hasattr(signal, "SIGUSR1"):
        signal.signal(signal.SIGUSR1, _on_usr1)

    idle_since = time.monotonic()
    completed = 0
    failed = 0
    requeued = 0

    service_mgr = ResidentServiceManager(root, worker_id, gpu_csv, service_cmd, service_port)
    write_heartbeat(root, worker_id, gpu_csv, "idle", None)
    try:
        if service_mgr.configured:
            service_mgr.ensure_running()
        while not draining:
            if (root / "DRAIN").exists():
                append_pool_ledger(root, "WORKER_DRAIN_EXIT", {"worker_id": worker_id})
                break
            if max_tasks > 0 and (completed + failed) >= max_tasks:
                break

            claimed = claim_next_task(root, worker_id, gpu_csv)
            if claimed is None:
                write_heartbeat(root, worker_id, gpu_csv, "idle", None)
                if idle_timeout_sec > 0 and (time.monotonic() - idle_since) >= idle_timeout_sec:
                    append_pool_ledger(
                        root,
                        "WORKER_IDLE_RELEASE",
                        {"worker_id": worker_id, "idle_timeout_sec": idle_timeout_sec},
                    )
                    break
                sleep_dur = (
                    min(poll_interval_sec, max(0.05, idle_timeout_sec - (time.monotonic() - idle_since)))
                    if idle_timeout_sec > 0
                    else poll_interval_sec
                )
                time.sleep(sleep_dur)
                continue

            running_path, task = claimed
            tid = task["task_id"]
            attempt = task["attempt"]
            if task.get("exclusive_gpu"):
                service_mgr.stop(reason=f"yield_for_exclusive_task:{tid}")
            elif service_mgr.configured:
                service_mgr.ensure_running()
            write_heartbeat(root, worker_id, gpu_csv, "running", tid)

            log_out = root / "logs" / f"{tid}_v{attempt}.out"
            log_err = root / "logs" / f"{tid}_v{attempt}.err"
            env = dict(os.environ)
            if gpu_csv != "":
                env["CUDA_VISIBLE_DEVICES"] = gpu_csv
            if service_mgr.configured and not task.get("exclusive_gpu"):
                env["EVAL_SERVICE_PORT"] = str(service_port)
                env["EVAL_SERVICE_URL"] = f"http://127.0.0.1:{service_port}"
            for k, v in (task.get("env_overrides") or {}).items():
                env[str(k)] = str(v)

            cwd = task.get("workdir") or None
            t0 = time.monotonic()
            with log_out.open("w", encoding="utf-8") as fout, log_err.open("w", encoding="utf-8") as ferr:
                proc = subprocess.Popen(task["command"], cwd=cwd, env=env, stdout=fout, stderr=ferr)
                last_hb = time.monotonic()
                while proc.poll() is None:
                    if interrupted:
                        proc.terminate()
                        try:
                            proc.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                        break
                    if (time.monotonic() - last_hb) >= heartbeat_interval_sec:
                        write_heartbeat(root, worker_id, gpu_csv, "running", tid)
                        last_hb = time.monotonic()
                    time.sleep(0.2)

            elapsed = round(time.monotonic() - t0, 3)
            rc = proc.returncode if proc.returncode is not None else -1
            task["finished_at"] = utc_now_iso()
            task["elapsed_sec"] = elapsed
            task["returncode"] = rc
            task["stdout_log"] = str(log_out)
            task["stderr_log"] = str(log_err)

            if interrupted:
                # Graceful SIGTERM/SIGINT preemption: return unfinished task to pending/ without counting against app errors.
                task["attempt"] = max(0, attempt - 1)
                dst = root / "pending" / running_path.name
                running_path.write_text(json.dumps(task, indent=2, ensure_ascii=False), encoding="utf-8")
                os.replace(running_path, dst)
                requeued += 1
                append_pool_ledger(root, "TASK_PREEMPT_REQUEUED", {"task_id": tid, "worker_id": worker_id})
                break

            if rc == 0:
                dst = root / "done" / running_path.name
                running_path.write_text(json.dumps(task, indent=2, ensure_ascii=False), encoding="utf-8")
                os.replace(running_path, dst)
                completed += 1
                append_pool_ledger(root, "TASK_COMPLETED", {"task_id": tid, "elapsed_sec": elapsed, "worker_id": worker_id})
            elif attempt <= int(task.get("max_retries", 0)):
                dst = root / "pending" / running_path.name
                running_path.write_text(json.dumps(task, indent=2, ensure_ascii=False), encoding="utf-8")
                os.replace(running_path, dst)
                requeued += 1
                append_pool_ledger(
                    root,
                    "TASK_RETRY_QUEUED",
                    {"task_id": tid, "attempt": attempt, "returncode": rc, "worker_id": worker_id},
                )
            else:
                dst = root / "failed" / running_path.name
                running_path.write_text(json.dumps(task, indent=2, ensure_ascii=False), encoding="utf-8")
                os.replace(running_path, dst)
                failed += 1
                append_pool_ledger(root, "TASK_FAILED", {"task_id": tid, "returncode": rc, "worker_id": worker_id})

            if task.get("exclusive_gpu") and service_mgr.configured and not draining:
                service_mgr.ensure_running()
            idle_since = time.monotonic()

        if draining:
            maybe_submit_chain_job(root, chain_sbatch, keep_alive=(idle_timeout_sec <= 0))
    finally:
        service_mgr.stop(reason="worker_exit")
        write_heartbeat(root, worker_id, gpu_csv, "stopped", None)

    return {"completed": completed, "failed": failed, "requeued": requeued}


def detect_gpu_slots(explicit_gpu_ids: str | None, gpus_per_slot: int) -> list[str]:
    raw = explicit_gpu_ids if explicit_gpu_ids is not None else os.environ.get("CUDA_VISIBLE_DEVICES", "")
    gpus = [g.strip() for g in raw.split(",") if g.strip()]
    if not gpus or gpus_per_slot <= 0:
        return [""]
    slots: list[str] = []
    for idx in range(0, len(gpus), gpus_per_slot):
        chunk = gpus[idx : idx + gpus_per_slot]
        if len(chunk) == gpus_per_slot:
            slots.append(",".join(chunk))
    return slots or [",".join(gpus)]


def _slot_entry(kwargs: dict[str, Any]) -> None:
    run_single_slot_worker(**kwargs)


def run_worker_pool(
    pool_dir: str | Path,
    gpu_ids: str | None = None,
    gpus_per_slot: int = 1,
    slots: int | None = None,
    idle_timeout_sec: float = 600.0,
    poll_interval_sec: float = 5.0,
    max_tasks: int = 0,
    chain_sbatch: str | None = None,
    service_cmd: str | None = None,
    service_port_base: int = 18000,
) -> dict[str, Any]:
    gpu_slices = detect_gpu_slots(gpu_ids, gpus_per_slot)
    if slots is not None and slots > 0:
        if gpu_slices == [""]:
            gpu_slices = ["" for _ in range(slots)]
        else:
            gpu_slices = gpu_slices[:slots]

    base_id = f"{socket.gethostname()}-{os.environ.get('SLURM_JOB_ID') or os.getpid()}"
    if len(gpu_slices) == 1:
        stats = run_single_slot_worker(
            pool_dir=pool_dir,
            worker_id=f"{base_id}-s0",
            gpu_csv=gpu_slices[0],
            idle_timeout_sec=idle_timeout_sec,
            poll_interval_sec=poll_interval_sec,
            max_tasks=max_tasks,
            chain_sbatch=chain_sbatch,
            service_cmd=service_cmd,
            service_port=service_port_base,
        )
        return {"slots": 1, "stats": stats}

    procs: list[multiprocessing.Process] = []
    for idx, g_csv in enumerate(gpu_slices):
        kw = {
            "pool_dir": str(pool_dir),
            "worker_id": f"{base_id}-s{idx}",
            "gpu_csv": g_csv,
            "idle_timeout_sec": idle_timeout_sec,
            "poll_interval_sec": poll_interval_sec,
            "max_tasks": max_tasks,
            "chain_sbatch": chain_sbatch if idx == 0 else None,
            "service_cmd": service_cmd,
            "service_port": service_port_base + idx,
        }
        p = multiprocessing.Process(target=_slot_entry, args=(kw,))
        p.start()
        procs.append(p)

    for p in procs:
        p.join()
    return {"slots": len(procs), "exitcodes": [p.exitcode for p in procs]}


def requeue_stale_tasks(pool_dir: str | Path, stale_sec: float = 300.0) -> list[str]:
    """Recover orphaned tasks in running/ whose worker heartbeat exceeded stale_sec."""
    root = init_pool(pool_dir)
    now = time.time()
    hb_epochs: dict[str, float] = {}
    for wf in (root / "workers").glob("*.json"):
        if wf.name.startswith("."):
            continue
        try:
            wdata = json.loads(wf.read_text(encoding="utf-8"))
            hb_epochs[wdata["worker_id"]] = float(wdata.get("epoch", 0.0))
        except Exception:
            continue

    recovered: list[str] = []
    for rf in sorted((root / "running").glob("*.json")):
        if rf.name.startswith("."):
            continue
        tdata = json.loads(rf.read_text(encoding="utf-8"))
        wid = str(tdata.get("claimed_by") or "")
        last_seen = hb_epochs.get(wid, 0.0)
        if (now - last_seen) > stale_sec:
            dst = root / "pending" / rf.name
            os.replace(rf, dst)
            recovered.append(tdata["task_id"])
            append_pool_ledger(root, "STALE_TASK_RECOVERED", {"task_id": tdata["task_id"], "stale_worker": wid})
    return recovered


def pool_status(pool_dir: str | Path) -> dict[str, Any]:
    root = Path(pool_dir).expanduser().resolve()
    counts = {}
    for s in ("pending", "running", "done", "failed"):
        d = root / s
        counts[s] = len([p for p in d.glob("*.json") if not p.name.startswith(".")]) if d.exists() else 0
    active_workers = []
    if (root / "workers").exists():
        for wf in sorted((root / "workers").glob("*.json")):
            if wf.name.startswith("."):
                continue
            w = json.loads(wf.read_text(encoding="utf-8"))
            if w.get("status") != "stopped":
                active_workers.append(w)
    return {
        "pool_dir": str(root),
        "draining": (root / "DRAIN").exists(),
        "counts": counts,
        "active_workers": active_workers,
    }


def render_pilot_sbatch(
    output_path: str | Path,
    account: str,
    pool_dir: str,
    workdir: str,
    hpc_pool_script: str,
    name: str = "eval-pilot",
    hours: int = 12,
    cpus: int = 16,
    mem_gb: int = 64,
    gpus: int = 1,
    gpus_per_slot: int = 1,
    idle_timeout_sec: int = 600,
    keep_alive: bool = False,
    signal_lead_sec: int = 3600,
    service_cmd: str | None = None,
    service_port_base: int = 18000,
    constraint: str | None = None,
    auto_chain: bool = False,
) -> Path:
    """Render a compliant Slurm pilot-worker sbatch script (never auto-submits)."""
    for label, val in (("account", account), ("name", name)):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", val):
            raise ValueError(f"Invalid {label}: {val}")
    for label, pval in (("pool_dir", pool_dir), ("workdir", workdir), ("hpc_pool_script", hpc_pool_script)):
        if not PurePosixPath(pval).is_absolute():
            raise ValueError(f"{label} must be an absolute remote POSIX path: {pval}")

    days, rem_hours = divmod(max(1, int(hours)), 24)
    wall = f"{days}-{rem_hours:02d}:00:00"
    out_file = Path(output_path).expanduser().resolve()
    lead = max(60, int(signal_lead_sec))

    lines = [
        "#!/usr/bin/env bash",
        f"#SBATCH --job-name={name}",
        f"#SBATCH --account={account}",
        "#SBATCH --nodes=1",
        "#SBATCH --ntasks=1",
        f"#SBATCH --cpus-per-task={int(cpus)}",
        f"#SBATCH --mem={int(mem_gb)}G",
        f"#SBATCH --time={wall}",
        f"#SBATCH --gres=gpu:{int(gpus)}",
        f"#SBATCH --signal=B:USR1@{lead}",
        "#SBATCH --output=%x-%j.out",
        "#SBATCH --error=%x-%j.err",
    ]
    if constraint:
        lines.append(f"#SBATCH --constraint={constraint}")

    eff_idle = 0 if keep_alive else int(idle_timeout_sec)
    chain_arg = f" --chain-sbatch {shlex.quote(str(out_file))}" if auto_chain else ""
    svc_arg = (
        f" --service-cmd {shlex.quote(service_cmd)} --service-port-base {int(service_port_base)}"
        if service_cmd
        else ""
    )
    lines.extend(
        [
            "",
            "set -euo pipefail",
            f"cd -- {shlex.quote(workdir)}",
            'export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"',
            'printf "PilotJob=%s Host=%s GPUs=%s Started=%s\\n" "${SLURM_JOB_ID:-unknown}" "$(hostname)" "${CUDA_VISIBLE_DEVICES:-none}" "$(date -u +%FT%TZ)"',
            (
                f"exec python3 {shlex.quote(hpc_pool_script)} worker "
                f"--pool-dir {shlex.quote(pool_dir)} "
                f"--gpus-per-slot {int(gpus_per_slot)} "
                f"--idle-timeout-sec {eff_idle}"
                f"{chain_arg}{svc_arg}"
            ),
            "",
        ]
    )
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text("\n".join(lines), encoding="utf-8")
    return out_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Compliant HPC Pilot-Job & GPU Worker Pool")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init")
    p_init.add_argument("--pool-dir", required=True)

    p_enq = sub.add_parser("enqueue")
    p_enq.add_argument("--pool-dir", required=True)
    p_enq.add_argument("--task-id")
    p_enq.add_argument("--workdir")
    p_enq.add_argument("--priority", type=int, default=100)
    p_enq.add_argument("--max-retries", type=int, default=1)
    p_enq.add_argument("--exclusive-gpu", action="store_true", help="Temporarily stop resident service (vLLM/SGLang) so this task gets full GPU VRAM")
    p_enq.add_argument("command", nargs=argparse.REMAINDER)

    p_batch = sub.add_parser("enqueue-jsonl")
    p_batch.add_argument("--pool-dir", required=True)
    p_batch.add_argument("--manifest", required=True, help="JSONL file with {task_id, command, workdir?, priority?, exclusive_gpu?}")

    p_wrk = sub.add_parser("worker")
    p_wrk.add_argument("--pool-dir", required=True)
    p_wrk.add_argument("--gpu-ids", help="Comma-separated GPU IDs (defaults to $CUDA_VISIBLE_DEVICES)")
    p_wrk.add_argument("--gpus-per-slot", type=int, default=1)
    p_wrk.add_argument("--slots", type=int)
    p_wrk.add_argument("--idle-timeout-sec", type=float, default=600.0, help="Seconds before idle exit (0 = keep alive)")
    p_wrk.add_argument("--keep-alive", action="store_true", help="Stay online across empty-queue gaps until walltime or drain")
    p_wrk.add_argument("--poll-interval-sec", type=float, default=5.0)
    p_wrk.add_argument("--max-tasks", type=int, default=0)
    p_wrk.add_argument("--chain-sbatch", help="Optional path to sbatch script to chain on walltime drain")
    p_wrk.add_argument("--service-cmd", help="Optional resident inference server command (e.g. 'vllm serve Model --port {port}')")
    p_wrk.add_argument("--service-port-base", type=int, default=18000)

    p_st = sub.add_parser("status")
    p_st.add_argument("--pool-dir", required=True)

    p_dr = sub.add_parser("drain")
    p_dr.add_argument("--pool-dir", required=True)

    p_res = sub.add_parser("resume")
    p_res.add_argument("--pool-dir", required=True)

    p_rec = sub.add_parser("requeue-stale")
    p_rec.add_argument("--pool-dir", required=True)
    p_rec.add_argument("--stale-sec", type=float, default=300.0)

    p_ren = sub.add_parser("render-sbatch")
    p_ren.add_argument("--output", required=True)
    p_ren.add_argument("--account", required=True)
    p_ren.add_argument("--pool-dir", required=True)
    p_ren.add_argument("--workdir", required=True)
    p_ren.add_argument("--hpc-pool-script", required=True)
    p_ren.add_argument("--name", default="eval-pilot")
    p_ren.add_argument("--hours", type=int, default=12)
    p_ren.add_argument("--cpus", type=int, default=16)
    p_ren.add_argument("--mem-gb", type=int, default=64)
    p_ren.add_argument("--gpus", type=int, default=1)
    p_ren.add_argument("--gpus-per-slot", type=int, default=1)
    p_ren.add_argument("--idle-timeout-sec", type=int, default=600)
    p_ren.add_argument("--keep-alive", action="store_true", help="Set idle-timeout-sec=0 so workers stay online across empty-queue gaps")
    p_ren.add_argument("--signal-lead-sec", type=int, default=3600, help="Seconds before walltime to send SIGUSR1 for early chaining (default 3600 = 1h)")
    p_ren.add_argument("--service-cmd", help="Optional resident inference server command with '{port}' placeholder")
    p_ren.add_argument("--service-port-base", type=int, default=18000)
    p_ren.add_argument("--constraint")
    p_ren.add_argument("--auto-chain", action="store_true")

    args = parser.parse_args()
    if args.cmd == "init":
        print(json.dumps({"pool_dir": str(init_pool(args.pool_dir))}, indent=2))
    elif args.cmd == "enqueue":
        cmd = args.command[1:] if args.command[:1] == ["--"] else args.command
        rec = enqueue_task(
            args.pool_dir,
            cmd,
            task_id=args.task_id,
            workdir=args.workdir,
            priority=args.priority,
            max_retries=args.max_retries,
            exclusive_gpu=args.exclusive_gpu,
        )
        print(json.dumps(rec, indent=2, ensure_ascii=False))
    elif args.cmd == "enqueue-jsonl":
        added = []
        for line in Path(args.manifest).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            rec = enqueue_task(
                args.pool_dir,
                item["command"],
                task_id=item.get("task_id"),
                workdir=item.get("workdir"),
                priority=item.get("priority", 100),
                max_retries=item.get("max_retries", 1),
                exclusive_gpu=bool(item.get("exclusive_gpu", False)),
                env_overrides=item.get("env_overrides"),
                metadata=item.get("metadata"),
            )
            added.append(rec["task_id"])
        print(json.dumps({"enqueued_count": len(added), "task_ids": added}, indent=2))
    elif args.cmd == "worker":
        eff_idle = 0.0 if args.keep_alive else args.idle_timeout_sec
        res = run_worker_pool(
            pool_dir=args.pool_dir,
            gpu_ids=args.gpu_ids,
            gpus_per_slot=args.gpus_per_slot,
            slots=args.slots,
            idle_timeout_sec=eff_idle,
            poll_interval_sec=args.poll_interval_sec,
            max_tasks=args.max_tasks,
            chain_sbatch=args.chain_sbatch,
            service_cmd=args.service_cmd,
            service_port_base=args.service_port_base,
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "status":
        print(json.dumps(pool_status(args.pool_dir), indent=2, ensure_ascii=False))
    elif args.cmd == "drain":
        f = set_drain_flag(args.pool_dir, True)
        print(json.dumps({"draining": True, "flag": str(f)}, indent=2))
    elif args.cmd == "resume":
        f = set_drain_flag(args.pool_dir, False)
        print(json.dumps({"draining": False, "flag": str(f)}, indent=2))
    elif args.cmd == "requeue-stale":
        rec_ids = requeue_stale_tasks(args.pool_dir, stale_sec=args.stale_sec)
        print(json.dumps({"recovered_tasks": rec_ids}, indent=2))
    elif args.cmd == "render-sbatch":
        out = render_pilot_sbatch(
            output_path=args.output,
            account=args.account,
            pool_dir=args.pool_dir,
            workdir=args.workdir,
            hpc_pool_script=args.hpc_pool_script,
            name=args.name,
            hours=args.hours,
            cpus=args.cpus,
            mem_gb=args.mem_gb,
            gpus=args.gpus,
            gpus_per_slot=args.gpus_per_slot,
            idle_timeout_sec=args.idle_timeout_sec,
            keep_alive=args.keep_alive,
            signal_lead_sec=args.signal_lead_sec,
            service_cmd=args.service_cmd,
            service_port_base=args.service_port_base,
            constraint=args.constraint,
            auto_chain=args.auto_chain,
        )
        print(json.dumps({"sbatch_path": str(out)}, indent=2))


if __name__ == "__main__":
    main()
