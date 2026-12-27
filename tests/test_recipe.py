"""recipe/train.py and recipe/smoke.py: what they leave for robotics-lab's fetch, what they refuse, and (slow) the real thing on CPU."""

import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from torch.utils.tensorboard import SummaryWriter

from microduck_nav import train_check
from microduck_nav.nav_export import build_actor, export_actor, nav_metadata

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("recipe_train", ROOT / "recipe" / "train.py")
recipe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(recipe)
TASK = "Mjlab-Nav-OneWall-MicroDuck"
ARGS = ["--task", TASK, "--num-envs", "16", "--iterations", "5", "--ckpt-every", "5", "--seed", "3"]


def logs(folder: Path, values=(1.0, 0.5), metadata=True, numbers=(0, 4)) -> Path:
    folder.mkdir()
    with SummaryWriter(str(folder)) as w:
        for i, v in enumerate(values):
            w.add_scalar("Loss/value", v, i)
    for n in numbers:
        torch.save({"n": n}, folder / f"model_{n}.pt")
        export_actor(build_actor(), folder / f"model_{n}.onnx", nav_metadata(TASK, 0.02, 0.12) if metadata else None)
    return folder


def test_the_command_is_the_projects_own_with_a_seed():
    a = recipe.options(["--out", "out", *ARGS])
    assert recipe.command(a)[3:] == [*train_check.train_command(TASK, 16, 5, 5)[1:], "--agent.seed", "3"]


def test_publish_leaves_the_newest_model_its_record_and_curves_as_pairs(tmp_path):
    out = tmp_path / "out"
    assert recipe.publish(logs(tmp_path / "log"), out) == "model_4.onnx"
    assert sorted(p.name for p in out.iterdir()) == ["curves.json", "model_4.onnx", "model_4.onnx.json", "model_4.pt"]
    assert json.loads((out / "model_4.onnx.json").read_text()) == {
        "task": TASK, "obs_layout": "nav-1343-v1", "policy_step_s": 0.02, "lateral_limit": 0.12, "robot": "duck", "layer": "local_controller"}
    assert json.loads((out / "curves.json").read_text()) == {"Loss/value": [[0, 1.0], [1, 0.5]]}


@pytest.mark.parametrize("kw, said", [({"values": (1.0, math.nan)}, "not finite: Loss/value"), ({"metadata": False}, "does not say its"), ({"numbers": ()}, "saved no model")])
def test_publish_refuses_and_leaves_nothing(tmp_path, kw, said):
    with pytest.raises(recipe.Failed, match=said):
        recipe.publish(logs(tmp_path / "log", **kw), tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("cut", ["model_4.onnx", "model_4.pt"])
def test_a_stop_during_a_save_keeps_the_last_whole_model_and_a_normal_end_does_not_fall_back(tmp_path, cut):
    log = logs(tmp_path / "log")
    whole = (log / cut).read_bytes()
    (log / cut).write_bytes(whole[: len(whole) // 2])
    with pytest.raises(recipe.Failed, match="model_4"):
        recipe.publish(log, tmp_path / "normal")
    assert not (tmp_path / "normal").exists()
    assert recipe.publish(log, tmp_path / "stopped", stopped=True) == "model_0.onnx"
    assert (tmp_path / "stopped" / "model_0.pt").read_bytes() == (log / "model_0.pt").read_bytes()


def test_a_stopped_smoke_does_not_pass(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.syspath_prepend(str(ROOT / "recipe"))
    import smoke

    monkeypatch.setattr(smoke.recipe, "run", lambda a: (logs(tmp_path / "log"), True))
    assert smoke.main(["--out", str(tmp_path / "out"), *ARGS]) == 1
    said = json.loads((tmp_path / "out" / "smoke.json").read_text())
    assert "stopped" in said["error"] and said["checks"] == {"trains_and_saves": False}


def test_a_pool_task_without_its_input_is_refused_and_with_it_gets_its_path(tmp_path, monkeypatch, walker_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    a = recipe.options(["--out", str(tmp_path / "out"), *ARGS, "--pool", "ours-v1.jsonl"])
    monkeypatch.setattr(recipe, "INPUTS", tmp_path)
    with pytest.raises(recipe.Failed, match="ours-v1.jsonl"):
        recipe.run(a, walker_path)
    (tmp_path / "ours-v1.jsonl").write_text("{}")
    assert recipe.environment(a, walker_path)["MICRODUCK_POOL"] == str(tmp_path / "ours-v1.jsonl")
    b = recipe.options(["--out", str(tmp_path / "out"), *ARGS])
    b.task = "Mjlab-Nav-Ours-MicroDuck"
    with pytest.raises(recipe.Failed, match="needs a pool"):
        recipe.run(b, walker_path)


def test_a_missing_walker_and_a_failed_train_are_failures(tmp_path, monkeypatch, walker_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    a = recipe.options(["--out", str(tmp_path / "out"), *ARGS])
    with pytest.raises(recipe.Failed, match="walker is not at"):
        recipe.run(a, tmp_path / "none.onnx")
    monkeypatch.setattr(recipe, "command", lambda a: [sys.executable, "-c", "raise SystemExit(7)"])
    with pytest.raises(recipe.Failed, match="ended with 7"):
        recipe.run(a, walker_path)


@pytest.mark.slow
def test_smoke_then_train_as_the_service_runs_them(tmp_path, walker_path):
    """The service's layout: <job>/{src,inputs,home}, only PATH, HOME, USER and LOGNAME, the checkout as the working folder."""
    job = tmp_path / "job"
    for d in ("home", "inputs", "src"):
        (job / d).mkdir(parents=True)
    (job / "inputs" / "velstand.onnx").write_bytes(walker_path.read_bytes())
    for d in ("src", "recipe"):
        subprocess.run(["cp", "-r", str(ROOT / d), str(job / "src" / d)], check=True)
    env = {"PATH": "/usr/bin:/bin", "HOME": str(job / "home"), "USER": "t", "LOGNAME": "t"}
    for script, word in (("smoke.py", "SMOKE PASS"), ("train.py", "RECIPE DONE model_4.onnx")):
        r = subprocess.run([sys.executable, f"recipe/{script}", "--out", "out", *ARGS], cwd=job / "src", env=env, capture_output=True, text=True, timeout=1800)
        assert r.returncode == 0 and word in r.stdout, (r.stdout + r.stderr)[-3000:]
    out = job / "src" / "out"
    assert sorted(p.name for p in out.iterdir()) == ["curves.json", "model_4.onnx", "model_4.onnx.json", "model_4.pt", "smoke.json"]
    assert train_check.check_onnx(out / "model_4.onnx")["output"] == (1, 3)
    assert all(len(p) == 2 for c in json.loads((out / "curves.json").read_text()).values() for p in c)
    print("\nsmoke", (out / "smoke.json").read_text())
