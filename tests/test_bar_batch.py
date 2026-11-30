"""`bar-batch` (src/microduck_nav/bar_batch.py): the plan's checks before anything runs, results written per arm, a stopped run resumed."""

import json
from pathlib import Path

import pytest
import torch

from microduck_nav import bar, bar_batch
from microduck_nav.nav_export import build_actor, export_actor
from microduck_nav.tasks import FULL


@pytest.fixture()
def root(tmp_path):
    torch.manual_seed(0)
    folder = tmp_path / "logs" / "rsl_rl" / "x" / "run"
    folder.mkdir(parents=True)
    model = build_actor()
    torch.save({"actor_state_dict": model.state_dict()}, folder / "model_7.pt")
    export_actor(model, folder / "model_7.onnx")
    return tmp_path


def write_plan(root: Path, arms: list[dict]) -> Path:
    path = root / "plan.json"
    path.write_text(json.dumps({"name": "t", "arms": arms}))
    return path


def model_arm(root: Path, **kw) -> dict:
    rel = "logs/rsl_rl/x/run/model_7.onnx"
    return {"name": "m", "task": FULL, "policy": rel, "sha256": bar.sha256_of(root / rel), "num_envs": 2, "seed": 1, "max_steps": 6, **kw}


def test_a_checkpoint_that_is_not_the_plans_is_refused_before_any_arm_runs(root):
    plan = write_plan(root, [{"name": "z", "task": FULL, "num_envs": 2, "max_steps": 6}, model_arm(root, sha256="0" * 64)])
    out = root / "out"
    assert bar_batch.run_plan(str(plan), "cpu", out, root=root, log=lambda s: None) == 2
    assert not out.exists(), "an arm ran although the plan was refused"
    missing = write_plan(root, [model_arm(root, policy="logs/rsl_rl/x/run/model_8.onnx")])
    assert any("missing" in p for p in bar_batch.check_checkpoints(bar_batch.load_plan(str(missing)), root))


def test_the_plan_is_checked_for_keys_names_and_hashes(root):
    with pytest.raises(ValueError, match="unknown keys"):
        bar_batch.load_plan(str(write_plan(root, [model_arm(root, horizon=3)])))
    with pytest.raises(ValueError, match="repeat"):
        bar_batch.load_plan(str(write_plan(root, [model_arm(root), model_arm(root)])))
    no_hash = model_arm(root)
    del no_hash["sha256"]
    with pytest.raises(ValueError, match="sha256"):
        bar_batch.load_plan(str(write_plan(root, [no_hash])))


def test_arms_run_in_order_write_whole_results_and_a_rerun_skips_the_done_ones(root, walker_path):
    plan = write_plan(root, [{"name": "z", "task": FULL, "num_envs": 2, "seed": 1, "max_steps": 6}, model_arm(root, hold=5, lateral=0.0, guards=True)])
    out, lines = root / "out", []
    assert bar_batch.run_plan(str(plan), "cpu", out, root=root, log=lines.append) == 0
    z, m = (json.loads((out / "t" / f"{n}.json").read_text()) for n in ("z", "m"))
    assert z["scene_hash"] == m["scene_hash"] and z["plan"] == {"name": "t", "arm": "z"}
    assert m["arm"]["hold"] == 5 and m["arm"]["guards"] is True and m["arm"]["policy"] == str(root / "logs/rsl_rl/x/run/model_7.onnx")
    assert not list((out / "t").glob("*.tmp"))
    (out / "t" / "m.json").unlink()
    lines.clear()
    assert bar_batch.run_plan(str(plan), "cpu", out, root=root, log=lines.append) == 0
    assert "z: done before, skipped" in lines and "m: start" in lines


def test_an_arm_that_fails_in_its_process_stops_the_plan_and_keeps_the_arms_before_it(root, walker_path):
    """Each arm runs in its own process (its GPU memory freed when it ends); a failure there is exit 1, not a crash of the batch."""
    (root / "logs/rsl_rl/x/run/model_7.onnx.json").write_text(json.dumps({"task": "Mjlab-Nav-10Hz-MicroDuck"}))  # run_arm refuses it
    plan = write_plan(root, [{"name": "z", "task": FULL, "num_envs": 2, "seed": 1, "max_steps": 6}, model_arm(root), {"name": "after", "task": FULL, "num_envs": 2, "max_steps": 6}])
    out, lines = root / "out", []
    assert bar_batch.run_plan(str(plan), "cpu", out, root=root, log=lines.append) == 1
    assert (out / "t" / "z.json").exists() and not (out / "t" / "m.json").exists() and not (out / "t" / "after.json").exists()
    assert any(line.startswith("m: failed (exit 1)") for line in lines), lines


def test_a_plan_that_says_one_process_runs_its_arms_in_this_process_and_records_it(root, walker_path, monkeypatch):
    """`one_process`: step2's way (every arm in one long process), kept to test whether an arm's place there changes its outcome
    (robotics-evals R5-PREREGISTRATION section 13, before step 2b: M2a200 collided 55 as step2's 11th arm and 79 alone)."""
    path = root / "plan.json"
    path.write_text(json.dumps({"name": "t", "one_process": True, "arms": [
        {"name": "z", "task": FULL, "num_envs": 2, "seed": 1, "max_steps": 6}, model_arm(root)]}))
    monkeypatch.setattr(bar_batch.multiprocessing, "get_context", lambda *a: pytest.fail("an arm was spawned in its own process"))
    out = root / "out"
    assert bar_batch.run_plan(str(path), "cpu", out, root=root, log=lambda s: None) == 0
    for n in ("z", "m"):
        assert json.loads((out / "t" / f"{n}.json").read_text())["plan"] == {"name": "t", "arm": n, "one_process": True}


def test_the_dgx_stacks_arguments_are_accepted(monkeypatch):
    seen = {}
    monkeypatch.setattr(bar_batch, "run_plan", lambda plan, device, out, log: seen.update(plan=plan, device=device) or 0)
    assert bar_batch.main(["step2", "--env.scene.num-envs", "4096", "--agent.logger", "tensorboard", "--device", "cpu"]) == 0
    assert seen == {"plan": "step2", "device": "cpu"}


def test_the_committed_plans_load_and_name_the_local_checkpoints_where_they_are_here():
    """plans/bar/*.json name DGX paths (logs/rsl_rl/...); the operator's copies are in /work/microduck-nav-runs. Where a copy is here,
    its sha256 must be the plan's."""
    runs = Path("/work/microduck-nav-runs")
    plans = sorted(bar_batch.PLANS.glob("*.json"))
    assert plans
    checked = 0
    for path in plans:
        plan = bar_batch.load_plan(str(path))
        for a in plan["arms"]:
            bar.arm_options(bar.Arm(**{k: v for k, v in a.items() if k in bar_batch.ARM_KEYS}))
            if a.get("policy", bar.ZERO) in bar.CONSTANT:
                continue
            parts = Path(a["policy"]).parts  # logs/rsl_rl/<experiment>/<run>/model_N.onnx
            local = [p for p in runs.glob(f"*/{parts[3]}/{parts[4]}")] if runs.exists() else []
            for copy in local:
                assert bar.sha256_of(copy) == a["sha256"], f"{path.name} {a['name']}: {copy}"
                checked += 1
    assert checked or not runs.exists(), "no plan checkpoint was found among the local copies: the check is vacuous"
