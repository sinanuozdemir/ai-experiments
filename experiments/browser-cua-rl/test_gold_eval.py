from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

import gold_eval  # noqa: E402


def test_gold_eval_excludes_training_seeds() -> None:
    assert len(gold_eval.GOLD_TASKS) == 30 == len(set(gold_eval.GOLD_TASKS))
    assert not set(gold_eval.GOLD_SEEDS) & set(range(0, 8))  # distill 0-5, RL rollouts 0-7
    assert len(gold_eval.GOLD_SEEDS) == 8


def test_pass_estimators() -> None:
    assert gold_eval.pass_at_k(8, 0, 1) == 0.0
    assert gold_eval.pass_at_k(8, 4, 1) == pytest.approx(0.5)
    assert gold_eval.pass_at_k(8, 4, 8) == 1.0
    assert gold_eval.pass_all_k(8, 4, 1) == pytest.approx(0.5)
    assert gold_eval.pass_all_k(8, 4, 2) == pytest.approx(6 / 28)
    assert gold_eval.pass_all_k(8, 8, 8) == 1.0


def test_run_gold_eval_aggregates_and_resumes(tmp_path: Path) -> None:
    # Task i solves its first (i % 9) seeds, so solve counts run 0..8 and repeat.
    def episode_fn(task, seeds):
        solves = gold_eval.GOLD_TASKS.index(task) % 9
        return [{"solved": i < solves, "steps": 3 + i} for i, _ in enumerate(seeds)]

    result = gold_eval.run_gold_eval("synthetic", episode_fn, checkpoint="ckpt-a", results_dir=tmp_path)
    counts = [i % 9 for i in range(30)]
    s = result["summary"]
    assert s["episodes"] == 240
    assert s["solved"] == sum(counts)
    assert s["pass_at_1"] == pytest.approx(sum(counts) / 240)
    assert s["tasks_at_zero"] == counts.count(0)
    assert s["tasks_at_full"] == counts.count(8)
    assert s["pass_at_8"] == pytest.approx(sum(c > 0 for c in counts) / 30)
    assert s["pass_all_8"] == pytest.approx(counts.count(8) / 30)
    assert json.loads((tmp_path / "synthetic.json").read_text())["summary"]["solved"] == s["solved"]

    # Resume: every task is already saved, so the policy must not be called again.
    def must_not_run(task, seeds):
        raise AssertionError("episode_fn called on resume")

    resumed = gold_eval.run_gold_eval("synthetic", must_not_run, checkpoint="ckpt-a", results_dir=tmp_path)
    assert resumed["summary"]["solved"] == s["solved"]
    assert resumed["checkpoint"] == "ckpt-a"

    # A different checkpoint under the same policy name must not reuse those rows.
    with pytest.raises(ValueError, match="holds results from checkpoint 'ckpt-a'"):
        gold_eval.run_gold_eval("synthetic", must_not_run, checkpoint="ckpt-b", results_dir=tmp_path)


def test_rows_without_a_checkpoint_are_not_reused(tmp_path: Path) -> None:
    (tmp_path / "legacy.progress.jsonl").write_text(
        json.dumps({"task": gold_eval.GOLD_TASKS[0], "seeds": gold_eval.GOLD_SEEDS,
                    "solved": [True] * 8, "steps": [1] * 8}) + "\n"
    )
    with pytest.raises(ValueError, match="holds results from checkpoint None"):
        gold_eval.run_gold_eval("legacy", lambda task, seeds: [], checkpoint="ckpt-a", results_dir=tmp_path)


def test_sampler_failures_stop_the_eval_and_are_not_saved(tmp_path: Path) -> None:
    def outage(task, seeds):
        return [{"solved": False, "steps": 0, "sampler_failures": 8} for _ in seeds]

    with pytest.raises(RuntimeError, match="8 sampler call"):
        gold_eval.run_gold_eval("outage", outage, checkpoint="ckpt-a", results_dir=tmp_path)
    progress = tmp_path / "outage.progress.jsonl"
    assert not progress.exists() or progress.read_text() == ""


def test_wrong_result_count_fails(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="expected 8 results"):
        gold_eval.run_gold_eval("bad", lambda task, seeds: [{"solved": True, "steps": 1}],
                                checkpoint="ckpt-a", results_dir=tmp_path)
