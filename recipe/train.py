"""The recipe robotics-lab's trainer service runs (its docs/guides/how-we-train.md): this project's own `train` command, contained, and its result put in `--out`.

    python recipe/train.py --out out --task Mjlab-Nav-OneWall-MicroDuck --num-envs 16 --iterations 5 --ckpt-every 5 --seed 1 [--device cpu|gpu]

It changes nothing about how the project trains: the command is train_check.train_command's, with a seed. It needs no network, reads the walker from `../inputs/velstand.onnx` (the
service holds each input to its sha256 before it starts this), and writes only under HOME, the temporary folder and `--out`. In `--out` it leaves what the lab's fetch reads:
model_<N>.onnx, model_<N>.onnx.json (from the ONNX's own metadata), model_<N>.pt and curves.json, each curve a list of [step, value] pairs. It fails when `train` fails, when no model was
saved or when a curve is not finite. Stopped with SIGTERM it leaves the last model that was saved whole and exits 0. A pool task also needs `--pool NAME`, a job input.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

CHECKOUT = Path(__file__).resolve().parents[1]
INPUTS = CHECKOUT.parent / "inputs"
WALKER = INPUTS / "velstand.onnx"
POOL_TASKS = ("Mjlab-Nav-Ours-MicroDuck",)      # they read an obstacle pool (docs/R7.md), which the checkout does not carry
RECORD = ("task", "obs_layout", "policy_step_s", "lateral_limit", "robot", "layer")
NUMBERS = ("policy_step_s", "lateral_limit")
# The checkout is not installed in the trainer's Python, so its tasks are registered by importing them, not by its `mjlab.tasks` entry point. The main is the `train` script's.
START = "import sys, mjlab.tasks, microduck_nav.tasks; from mjlab_microduck.train_cli import main; sys.argv[0] = 'train'; sys.exit(main())"


class Failed(Exception):
    pass


def options(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--num-envs", type=int, required=True)
    ap.add_argument("--iterations", type=int, required=True)
    ap.add_argument("--ckpt-every", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    ap.add_argument("--pool", help="the job input that is the obstacle pool, for a task that reads one")
    return ap.parse_args(argv)


def command(a: argparse.Namespace) -> list[str]:
    return [sys.executable, "-c", START, a.task, *(["--gpu-ids", "None"] if a.device == "cpu" else []), "--env.scene.num-envs", str(a.num_envs),
            "--agent.max-iterations", str(a.iterations), "--agent.save-interval", str(a.ckpt_every), "--agent.logger", "tensorboard", "--agent.seed", str(a.seed)]


def environment(a: argparse.Namespace, walker: Path) -> dict[str, str]:
    cache = Path.home() / ".cache"
    env = {**os.environ, "PYTHONPATH": str(CHECKOUT / "src"), "PYTHONUNBUFFERED": "1", "PYTHONDONTWRITEBYTECODE": "1", "MICRODUCK_WALKER_ONNX": str(walker),
           "WARP_CACHE_PATH": str(cache / "warp"), "MPLCONFIGDIR": str(cache / "matplotlib"), "MJLAB_WARP_QUIET": "1", "GIT_PYTHON_REFRESH": "quiet"}
    if a.device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    if a.pool:
        env["MICRODUCK_POOL"] = str(INPUTS / a.pool)
    return env


def curves(log_dir: Path) -> dict[str, list[list[float]]]:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    events = sorted(log_dir.glob("events.out.tfevents.*"))
    if not events:
        raise Failed(f"{log_dir} holds no TensorBoard file")
    acc = EventAccumulator(str(events[-1]), size_guidance={"scalars": 0})
    acc.Reload()
    found = {tag: [[s.step, s.value] for s in acc.Scalars(tag)] for tag in acc.Tags()["scalars"]}
    if not found:
        raise Failed("the TensorBoard file holds no curve")
    bad = sorted(tag for tag, points in found.items() if not all(math.isfinite(v) for _, v in points))
    if bad:
        raise Failed(f"not finite: {', '.join(bad)}")
    return found


def record(onnx_file: Path) -> dict:
    import onnx

    try:
        meta = {p.key: p.value for p in onnx.load(str(onnx_file)).metadata_props}
    except Exception as e:  # protobuf's own error for a file that is cut short
        raise Failed(f"{onnx_file.name} is not a whole ONNX: {type(e).__name__}") from None
    missing = [k for k in RECORD if k not in meta]
    if missing:
        raise Failed(f"{onnx_file.name} does not say its {', '.join(missing)}")
    return {k: float(meta[k]) if k in NUMBERS else meta[k] for k in RECORD}


def whole(onnx_file: Path) -> dict:
    """The record of a model whose ONNX and checkpoint are both complete; Failed otherwise. The checkpoint (a zip) is checked and never unpickled."""
    about = record(onnx_file)
    checkpoint = onnx_file.with_suffix(".pt")
    try:
        with zipfile.ZipFile(checkpoint) as z:
            bad = z.testzip()
    except zipfile.BadZipFile:
        bad = "its end"
    if bad:
        raise Failed(f"{checkpoint.name} is cut short or damaged at {bad}")
    return about


def publish(log_dir: Path, out: Path, stopped: bool = False) -> str:
    """Put the newest model that has both its checkpoint and its ONNX in `out`, with its record and the curves. Its name. A run that was stopped may have been stopped inside a save,
    so there the newest whole one is taken; a run that ended by itself fails on a newest model that is not whole."""
    saved = {int(m.group(1)): p for p in log_dir.glob("model_*.onnx") if (m := re.fullmatch(r"model_(\d+)\.onnx", p.name)) and p.with_suffix(".pt").exists()}
    if not saved:
        raise Failed(f"train saved no model with its ONNX in {log_dir}")
    newest = about = None
    for n in sorted(saved, reverse=True):
        try:
            newest, about = saved[n], whole(saved[n])
            break
        except Failed as e:
            if not stopped:
                raise
            print(f"skipped, the stop came inside its save: {e}", flush=True)
    if about is None:
        raise Failed("stopped before a model was saved whole")
    found = curves(log_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "curves.json").write_text(json.dumps(found, allow_nan=False))
    (out / f"{newest.name}.json").write_text(json.dumps(about, allow_nan=False))
    shutil.copyfile(newest.with_suffix(".pt"), out / newest.with_suffix(".pt").name)
    shutil.copyfile(newest, out / newest.name)
    return newest.name


def run(a: argparse.Namespace, walker: Path = WALKER) -> tuple[Path, bool]:
    """Run `train` in a new folder under HOME. (its log folder, whether it was stopped by SIGTERM)."""
    if not walker.is_file():
        raise Failed(f"the walker is not at {walker}: name it as the job's input velstand.onnx")
    if a.task in POOL_TASKS and not a.pool:
        raise Failed(f"{a.task} needs a pool: name the job's input with --pool")
    if a.pool and not (INPUTS / a.pool).is_file():
        raise Failed(f"the pool is not at {INPUTS / a.pool}: name it as the job's input {a.pool}")
    work = Path(tempfile.mkdtemp(prefix="train-", dir=Path.home()))
    stopped = []
    child = None

    def stop(*_):
        stopped.append(True)
        if child is not None and child.poll() is None:
            child.terminate()

    signal.signal(signal.SIGTERM, stop)
    child = subprocess.Popen(command(a), cwd=work, env=environment(a, walker))
    if stopped:
        child.terminate()
    code = child.wait()
    if code != 0 and not stopped:
        raise Failed(f"train ended with {code}")
    logs = sorted((work / "logs" / "rsl_rl").glob("*/*"))
    if not logs:
        raise Failed("train left no log folder")
    return logs[-1], bool(stopped)


def main(argv=None) -> int:
    a = options(argv)
    try:
        log_dir, stopped = run(a)
        name = publish(log_dir, a.out, stopped)
    except Failed as e:
        print(f"RECIPE FAIL {e}", flush=True)
        return 1
    print(f"RECIPE {'STOPPED, last saved' if stopped else 'DONE'} {name}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
