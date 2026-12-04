#!/usr/bin/env python3
"""Unit tests for Super-Agent Experiment Tracker (`exp_tracker.py`)."""
from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from argparse import Namespace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp_tracker  # noqa: E402


class TestExperimentTracker(unittest.TestCase):
    def test_ingest_sft_grpo_eval_and_idempotency(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            hub_dir = tmp_path / "hub"

            sft_log = tmp_path / "sft.log"
            sft_log.write_text(
                "\n".join(
                    [
                        "noise line",
                        '[Stage1-SFT] {"epoch": 1, "step": 1, "loss": 2.0959, "raw_loss": 2.1, "avg_weight": 0.9, "lr": 0.00001, "grad_norm": 1.2, "seq_len": 1400, "unmasked_tokens": 25, "elapsed_s": 10.2}',
                        '[Stage1-SFT] {"epoch": 2, "step": 2, "loss": 0.25905, "raw_loss": 0.25453, "avg_weight": 0.8333, "lr": 0.0, "grad_norm": 0.8164, "seq_len": 1464, "unmasked_tokens": 28, "elapsed_s": 20.5}',
                        '[Stage1-SFT] DONE: {"schema": "stage1_sft_summary_v1", "model_path": "Qwen2.5-VL-7B-Instruct", "global_steps": 2}',
                    ]
                ),
                encoding="utf-8",
            )

            grpo_log = tmp_path / "grpo.log"
            grpo_log.write_text(
                "\n".join(
                    [
                        '[Stage2-GRPO] {"iter": 1, "step": 1, "phase": "local_lock", "mean_reward": 0.1, "mean_proc_reward": 0.05, "mean_term_reward": 0.05, "finish_rate": 0.5, "false_finish_rate": 0.25, "not_found_rate": 0.0, "rej_rate": 0.0, "clip_frac": 0.01, "mean_ang_deg": 20.0, "mean_dt_s": 12.0, "kl": 0.001, "grad_norm": 0.1, "elapsed_s": 100.0}',
                        '[Stage2-GRPO] {"iter": 2, "step": 2, "phase": "mid_search", "mean_reward": -0.2, "mean_proc_reward": -0.1, "mean_term_reward": -0.1, "finish_rate": 0.2, "false_finish_rate": 0.1, "not_found_rate": 0.3, "rej_rate": 0.0, "clip_frac": 0.005, "mean_ang_deg": 45.0, "mean_dt_s": 80.0, "kl": 0.003, "grad_norm": 0.09, "elapsed_s": 220.0}',
                        '[Stage2-GRPO] {"iter": 3, "step": 3, "phase": "cold_start", "mean_reward": -0.34, "mean_proc_reward": -0.28, "mean_term_reward": -0.06, "finish_rate": 0.0, "false_finish_rate": 0.0, "not_found_rate": 0.188, "rej_rate": 0.0, "clip_frac": 0.003, "mean_ang_deg": 75.6, "mean_dt_s": 150.0, "kl": 0.006, "grad_norm": 0.12, "elapsed_s": 350.0}',
                        '[Stage2-GRPO] DONE: {"schema": "stage2_grpo_summary_v2", "protocol": "markov768", "model_path": "Stage1-v3", "global_steps": 3}',
                    ]
                ),
                encoding="utf-8",
            )

            eval_json = tmp_path / "summary.json"
            eval_json.write_text(
                json.dumps(
                    {
                        "schema": "markov_local_eval_v1",
                        "label": "s1_seen_s0",
                        "model_path": "Stage1-v3",
                        "backend": "erp_pack",
                        "split_group": "seen",
                        "budget": 40,
                        "num_tasks": 20,
                        "hit_rate_45deg_30s": 0.0,
                        "pose_near_rate_45deg_30s": 0.05,
                        "finish_rate": 0.4,
                        "not_found_rate": 0.3,
                        "rejection_rate": 0.0,
                        "mean_angular_err_deg": 81.72,
                        "mean_time_err_s": 2443.26,
                    }
                ),
                encoding="utf-8",
            )

            e_sft = exp_tracker.cmd_ingest(
                Namespace(
                    hub_dir=str(hub_dir),
                    source=str(sft_log),
                    format="auto",
                    run_id="sft_run_1",
                    name="SFT Run 1",
                    project="ActiveSupersensing",
                    category=None,
                    group="stage1_v3",
                    cluster="124",
                    model="Qwen2.5-VL-7B",
                    protocol="markov768",
                    tags="v3",
                    status="",
                )
            )
            self.assertEqual(e_sft["category"], "sft")
            self.assertEqual(e_sft["status"], "completed")
            self.assertEqual(e_sft["num_points"], 2)
            self.assertEqual(e_sft["latest_metrics"]["sft/loss"], 0.25905)

            # Re-ingesting the same run must update in place without duplicates
            exp_tracker.cmd_ingest(
                Namespace(
                    hub_dir=str(hub_dir),
                    source=str(sft_log),
                    format="auto",
                    run_id="sft_run_1",
                    name="SFT Run 1",
                    project="ActiveSupersensing",
                    category=None,
                    group="stage1_v3",
                    cluster="124",
                    model="Qwen2.5-VL-7B",
                    protocol="markov768",
                    tags="v3",
                    status="",
                )
            )

            e_rl = exp_tracker.cmd_ingest(
                Namespace(
                    hub_dir=str(hub_dir),
                    source=str(grpo_log),
                    format="auto",
                    run_id="rl_run_1",
                    name="RL Run 1",
                    project="ActiveSupersensing",
                    category=None,
                    group="stage2_v2",
                    cluster="124",
                    model="",
                    protocol="",
                    tags="",
                    status="",
                )
            )
            self.assertEqual(e_rl["category"], "rl")
            self.assertEqual(e_rl["num_points"], 3)
            self.assertEqual(e_rl["latest_metrics"]["rl/phase_id"], 2.0)
            self.assertEqual(e_rl["latest_metrics"]["rl/false_finish_rate"], 0.0)

            e_ev = exp_tracker.cmd_ingest(
                Namespace(
                    hub_dir=str(hub_dir),
                    source=str(eval_json),
                    format="auto",
                    run_id="eval_run_1",
                    name="Eval Run 1",
                    project="ActiveSupersensing",
                    category=None,
                    group="eval_b40",
                    cluster="124",
                    model="",
                    protocol="markov768",
                    tags="",
                    status="",
                )
            )
            self.assertEqual(e_ev["category"], "eval")
            self.assertEqual(e_ev["latest_metrics"]["eval/pose_near_rate_45deg_30s"], 0.05)

            listed = exp_tracker.cmd_list(Namespace(hub_dir=str(hub_dir), category=None, project=""))
            self.assertEqual(len(listed), 3)

            html_path = exp_tracker.cmd_build_hub(Namespace(hub_dir=str(hub_dir), output=""))
            html = html_path.read_text(encoding="utf-8")
            self.assertIn("Super-Agent Experiment Telemetry Hub", html)
            self.assertIn("CoreWeave Forge", html)
            self.assertIn("sft/loss", html)
            self.assertIn("rl/mean_reward", html)
            self.assertIn("SFT Run 1", html)
            self.assertIn("RL Run 1", html)
            self.assertIn("Eval Run 1", html)

    def test_sync_forge_mocked(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            hub_dir = tmp_path / "hub"
            log_p = tmp_path / "grpo.log"
            log_p.write_text(
                '[Stage2-GRPO] {"iter": 1, "step": 1, "phase": "local_lock", "mean_reward": 0.42, "kl": 0.002, "elapsed_s": 5.0}\n',
                encoding="utf-8",
            )
            exp_tracker.cmd_ingest(
                Namespace(
                    hub_dir=str(hub_dir),
                    source=str(log_p),
                    format="grpo_log",
                    run_id="grpo_test_1",
                    name="GRPO Test",
                    project="ActiveSupersensing",
                    category="rl",
                    group="stage2_v2",
                    cluster="124",
                    model="Qwen2.5-VL-7B",
                    protocol="markov768",
                    tags="smoke",
                    status="",
                )
            )

            calls: list[dict] = []

            class FakeRun:
                def __init__(self, kw: dict) -> None:
                    self.kw = kw
                    self.logged: list = []
                    self.summary: dict = {}
                    self.url = f"https://forge.coreweave.com/grady_team/{kw['project']}/runs/{kw['id']}"

                def log(self, metrics: dict, step: int | None = None) -> None:
                    self.logged.append((step, metrics))

                def finish(self) -> None:
                    pass

            def fake_init(**kwargs):
                r = FakeRun(kwargs)
                calls.append({"init": kwargs, "run": r})
                return r

            old_wandb = sys.modules.get("wandb")
            sys.modules["wandb"] = types.SimpleNamespace(init=fake_init)
            try:
                res = exp_tracker.cmd_sync_forge(
                    Namespace(
                        hub_dir=str(hub_dir),
                        run_id="",
                        all=True,
                        org="grady_team",
                        base_url="",
                        project_override="",
                        mode="online",
                        unset_proxy=False,
                        proxy="",
                    )
                )
            finally:
                if old_wandb is None:
                    sys.modules.pop("wandb", None)
                else:
                    sys.modules["wandb"] = old_wandb

            self.assertEqual(len(res), 1)
            self.assertEqual(res[0]["url"], "https://forge.coreweave.com/grady_team/ActiveSupersensing/runs/grpo_test_1")
            init_kw = calls[0]["init"]
            self.assertEqual(init_kw["entity"], "grady_team")
            self.assertEqual(init_kw["job_type"], "rl")
            self.assertEqual(init_kw["group"], "stage2_v2")
            self.assertEqual(init_kw["resume"], "allow")
            self.assertIn("cluster:124", init_kw["tags"])
            self.assertEqual(
                calls[0]["run"].logged,
                [(1, {"rl/phase_id": 0.0, "rl/mean_reward": 0.42, "rl/kl": 0.002, "rl/iter": 1.0, "sys/elapsed_s": 5.0})],
            )

            reg = json.loads((hub_dir / "registry.json").read_text(encoding="utf-8"))
            self.assertEqual(
                reg["runs"]["grpo_test_1"]["forge_url"],
                "https://forge.coreweave.com/grady_team/ActiveSupersensing/runs/grpo_test_1",
            )

    def test_eval_sharded_records_progression_and_table(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            hub_dir = tmp_path / "hub"
            s0 = tmp_path / "seen_s0.json"
            s1 = tmp_path / "seen_s1.json"
            s0.write_text(
                json.dumps(
                    {
                        "schema": "markov_local_eval_v1",
                        "model_path": "Stage1-v3",
                        "backend": "erp_pack",
                        "split_group": "seen",
                        "budget": 40,
                        "num_tasks": 1,
                        "unique_videos": 1,
                        "total_steps": 10,
                        "total_rejections": 0,
                        "records": [
                            {
                                "task_id": "t1",
                                "video_id": "v1",
                                "hit_45deg_30s": False,
                                "pose_near_45deg_30s": False,
                                "finished_by_model": True,
                                "ended_not_found": False,
                                "angular_err_deg": 50.0,
                                "time_err_s": 40.0,
                                "steps_used": 10,
                                "observations": 10,
                                "rejections": 0,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            s1.write_text(
                json.dumps(
                    {
                        "schema": "markov_local_eval_v1",
                        "model_path": "Stage1-v3",
                        "backend": "erp_pack",
                        "split_group": "seen",
                        "budget": 40,
                        "num_tasks": 1,
                        "unique_videos": 1,
                        "total_steps": 20,
                        "total_rejections": 1,
                        "records": [
                            {
                                "task_id": "t2",
                                "video_id": "v2",
                                "hit_45deg_30s": True,
                                "pose_near_45deg_30s": True,
                                "finished_by_model": True,
                                "ended_not_found": False,
                                "angular_err_deg": 10.0,
                                "time_err_s": 5.0,
                                "steps_used": 20,
                                "observations": 20,
                                "rejections": 1,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            entry = exp_tracker.cmd_ingest(
                Namespace(
                    hub_dir=str(hub_dir),
                    source=f"{s0},{s1}",
                    format="auto",
                    run_id="seen_merged",
                    name="Seen Merged",
                    project="ActiveSupersensing",
                    category="eval",
                    group="eval_b40",
                    cluster="124",
                    model="",
                    protocol="markov768",
                    tags="",
                    status="",
                )
            )
            self.assertEqual(entry["num_points"], 2)
            self.assertEqual(entry["latest_metrics"]["eval/hit_rate_45deg_30s"], 0.5)
            self.assertEqual(entry["latest_metrics"]["eval/mean_angular_err_deg"], 30.0)
            self.assertNotIn("eval/budget", entry["latest_metrics"])
            self.assertNotIn("eval/unique_videos", entry["latest_metrics"])
            self.assertNotIn("eval/total_steps", entry["latest_metrics"])
            self.assertEqual(entry["summary"]["num_tasks"], 2)
            self.assertEqual(entry["summary"]["budget"], 40)

            logged: list = []

            class FakeTable:
                def __init__(self, columns, data):
                    self.columns = columns
                    self.data = data

            class FakeRun:
                def __init__(self):
                    self.url = "https://forge.coreweave.com/org/proj/runs/seen_merged"

                def log(self, metrics, step=None):
                    logged.append((step, metrics))

                def finish(self):
                    pass

            old = sys.modules.get("wandb")
            sys.modules["wandb"] = types.SimpleNamespace(init=lambda **kw: FakeRun(), Table=FakeTable)
            try:
                exp_tracker.cmd_sync_forge(
                    Namespace(
                        hub_dir=str(hub_dir),
                        run_id="seen_merged",
                        all=False,
                        org="org",
                        base_url="",
                        project_override="",
                        mode="online",
                        unset_proxy=False,
                        proxy="",
                    )
                )
            finally:
                if old is None:
                    sys.modules.pop("wandb", None)
                else:
                    sys.modules["wandb"] = old

            self.assertEqual(len(logged), 3)  # step 1, step 2, + eval/tasks_table
            self.assertEqual(logged[0][0], 1)
            self.assertEqual(logged[1][0], 2)
            self.assertIn("eval/tasks_table", logged[2][1])
            self.assertEqual(len(logged[2][1]["eval/tasks_table"].data), 2)

    def test_eval_sharded_records_progression_and_table(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            hub_dir = tmp_path / "hub"
            s0 = tmp_path / "seen_s0.json"
            s1 = tmp_path / "seen_s1.json"
            s0.write_text(
                json.dumps(
                    {
                        "schema": "markov_local_eval_v1",
                        "model_path": "Stage1-v3",
                        "backend": "erp_pack",
                        "split_group": "seen",
                        "budget": 40,
                        "num_tasks": 1,
                        "unique_videos": 1,
                        "total_steps": 10,
                        "total_rejections": 0,
                        "records": [
                            {
                                "task_id": "t1",
                                "video_id": "v1",
                                "hit_45deg_30s": False,
                                "pose_near_45deg_30s": False,
                                "finished_by_model": True,
                                "ended_not_found": False,
                                "angular_err_deg": 50.0,
                                "time_err_s": 40.0,
                                "steps_used": 10,
                                "observations": 10,
                                "rejections": 0,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            s1.write_text(
                json.dumps(
                    {
                        "schema": "markov_local_eval_v1",
                        "model_path": "Stage1-v3",
                        "backend": "erp_pack",
                        "split_group": "seen",
                        "budget": 40,
                        "num_tasks": 1,
                        "unique_videos": 1,
                        "total_steps": 20,
                        "total_rejections": 1,
                        "records": [
                            {
                                "task_id": "t2",
                                "video_id": "v2",
                                "hit_45deg_30s": True,
                                "pose_near_45deg_30s": True,
                                "finished_by_model": True,
                                "ended_not_found": False,
                                "angular_err_deg": 10.0,
                                "time_err_s": 5.0,
                                "steps_used": 20,
                                "observations": 20,
                                "rejections": 1,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            entry = exp_tracker.cmd_ingest(
                Namespace(
                    hub_dir=str(hub_dir),
                    source=f"{s0},{s1}",
                    format="auto",
                    run_id="seen_merged",
                    name="Seen Merged",
                    project="ActiveSupersensing",
                    category="eval",
                    group="eval_b40",
                    cluster="124",
                    model="",
                    protocol="markov768",
                    tags="",
                    status="",
                )
            )
            self.assertEqual(entry["num_points"], 2)
            self.assertEqual(entry["latest_metrics"]["eval/hit_rate_45deg_30s"], 0.5)
            self.assertEqual(entry["latest_metrics"]["eval/mean_angular_err_deg"], 30.0)
            self.assertNotIn("eval/budget", entry["latest_metrics"])
            self.assertNotIn("eval/unique_videos", entry["latest_metrics"])
            self.assertNotIn("eval/total_steps", entry["latest_metrics"])
            self.assertEqual(entry["summary"]["num_tasks"], 2)
            self.assertEqual(entry["summary"]["budget"], 40)

            logged: list = []

            class FakeTable:
                def __init__(self, columns, data):
                    self.columns = columns
                    self.data = data

            class FakeRun:
                def __init__(self):
                    self.url = "https://forge.coreweave.com/org/proj/runs/seen_merged"

                def log(self, metrics, step=None):
                    logged.append((step, metrics))

                def finish(self):
                    pass

            old = sys.modules.get("wandb")
            sys.modules["wandb"] = types.SimpleNamespace(init=lambda **kw: FakeRun(), Table=FakeTable)
            try:
                exp_tracker.cmd_sync_forge(
                    Namespace(
                        hub_dir=str(hub_dir),
                        run_id="seen_merged",
                        all=False,
                        org="org",
                        base_url="",
                        project_override="",
                        mode="online",
                        unset_proxy=False,
                        proxy="",
                    )
                )
            finally:
                if old is None:
                    sys.modules.pop("wandb", None)
                else:
                    sys.modules["wandb"] = old

            self.assertEqual(len(logged), 3)  # step 1, step 2, + eval/tasks_table
            self.assertEqual(logged[0][0], 1)
            self.assertEqual(logged[1][0], 2)
            self.assertIn("eval/tasks_table", logged[2][1])
            self.assertEqual(len(logged[2][1]["eval/tasks_table"].data), 2)


if __name__ == "__main__":
    unittest.main()
