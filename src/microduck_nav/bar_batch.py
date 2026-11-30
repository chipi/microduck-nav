"""`bar-batch`: a committed plan of recipe-bar arms (docs/BAR.md), run one after another, as the DGX's training stack runs
an entry: `uv run bar-batch <plan> --env.scene.num-envs N --agent.logger L [--device D]` (agentic-ai-homelab infra/robotics/microduck/
docker-compose.yml passes the task slot and those two flags to every entry). The plan is `plans/bar/<plan>.json`; each arm names its own
environments, so `--env.scene.num-envs` and `--agent.logger` are accepted and not used.

Every checkpoint's sha256 is checked against the plan before the first arm runs: the files on the machine must be the ones the plan was
written from. Results go to `logs/bar/<plan>/<arm>.json`, written whole when an arm ends; an arm whose result is there is skipped, so a run
stopped by the stack's timeout resumes where it stopped. Each arm runs in its own process, unless the plan says `"one_process": true`
(step2's way, kept to test whether an arm's place in a long process changes its outcome).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import sys
import time
from dataclasses import fields
from pathlib import Path

import torch

from microduck_nav import bar

ROOT = Path(__file__).resolve().parents[2]
PLANS = ROOT / "plans" / "bar"
ARM_KEYS = {f.name for f in fields(bar.Arm)} - {"device"}


def load_plan(name: str, plans: Path = PLANS) -> dict:
    path = Path(name) if name.endswith(".json") else plans / f"{name}.json"
    plan = json.loads(path.read_text())
    names = [a["name"] for a in plan["arms"]]
    if len(set(names)) != len(names):
        raise ValueError(f"{path}: arm names repeat")
    for a in plan["arms"]:
        unknown = set(a) - ARM_KEYS - {"name", "sha256", "max_steps"}
        if unknown:
            raise ValueError(f"{path}: arm {a['name']}: unknown keys {sorted(unknown)}")
        if a.get("policy", bar.ZERO) not in bar.CONSTANT and not a.get("sha256"):
            raise ValueError(f"{path}: arm {a['name']}: a checkpoint needs its sha256")
    return plan


def resolve(policy: str, root: Path) -> str:
    return policy if policy in bar.CONSTANT or Path(policy).is_absolute() else str(root / policy)


def check_checkpoints(plan: dict, root: Path) -> list[str]:
    """Every problem with the plan's checkpoints on this machine: missing, or not the file the plan names (sha256)."""
    problems, seen = [], {}
    for a in plan["arms"]:
        if a.get("policy", bar.ZERO) in bar.CONSTANT:
            continue
        path = Path(resolve(a["policy"], root))
        if not path.exists():
            problems.append(f"{a['name']}: {path} is missing")
            continue
        digest = seen.setdefault(path, bar.sha256_of(path))
        if digest != a["sha256"]:
            problems.append(f"{a['name']}: {path} has sha256 {digest[:12]}, the plan names {a['sha256'][:12]}")
    return problems


def _run_one(spec: dict, max_steps, name: str, plan_name: str, target: str, one_process: bool = False) -> None:
    """One arm, in its own process: what the arm allocated on the GPU is freed when the process ends (2026-11-30: the 23rd arm of
    step2 ran out of device memory in one long process)."""
    result = bar.run_arm(bar.Arm(**spec), max_steps, log=lambda s: print(f"{name}: {s}", flush=True))
    result["plan"] = {"name": plan_name, "arm": name, **({"one_process": True} if one_process else {})}
    tmp = Path(target).with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=1))
    tmp.replace(target)


def run_plan(plan_name: str, device: str, out_root: Path, root: Path = ROOT, plans: Path = PLANS, log=print, isolate: bool = True) -> int:
    plan = load_plan(plan_name, plans)
    one_process = bool(plan.get("one_process"))  # step2's way: every arm in this process (to test the arm's place there)
    isolate = isolate and not one_process
    problems = check_checkpoints(plan, root)
    if problems:
        for p in problems:
            log(f"refused: {p}")
        return 2
    out = out_root / plan["name"]
    out.mkdir(parents=True, exist_ok=True)
    log(f"plan {plan['name']}: {len(plan['arms'])} arms on {device}, results in {out}")
    results, started = [], time.time()
    for a in plan["arms"]:
        target = out / f"{a['name']}.json"
        if target.exists():
            log(f"{a['name']}: done before, skipped")
            results.append(json.loads(target.read_text()))
            continue
        spec = {k: v for k, v in a.items() if k in ARM_KEYS}
        spec["policy"] = resolve(spec.get("policy", bar.ZERO), root)
        spec["device"] = device
        t0 = time.time()
        log(f"{a['name']}: start")
        args = (spec, a.get("max_steps"), a["name"], plan["name"], str(target), one_process)
        if isolate:
            proc = multiprocessing.get_context("spawn").Process(target=_run_one, args=args)
            proc.start()
            proc.join()
            if proc.exitcode != 0 or not target.exists():
                log(f"{a['name']}: failed (exit {proc.exitcode}); the arms before it are kept, a rerun starts here")
                return 1
        else:
            _run_one(*args)
        results.append(json.loads(target.read_text()))
        log(f"{a['name']}: {time.time() - t0:.0f} s")
    log(bar.table(results))
    log(f"plan {plan['name']}: all {len(results)} arms in {out}, {time.time() - started:.0f} s this run")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="bar-batch", description=__doc__.split("\n\n")[0])
    p.add_argument("plan", help="a plan in plans/bar/ (its name or a .json path)")
    p.add_argument("--env.scene.num-envs", dest="num_envs", type=int, default=None, help="accepted, not used: each arm names its own")
    p.add_argument("--agent.logger", dest="logger", default=None, help="accepted, not used")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", type=Path, default=ROOT / "logs" / "bar")
    args = p.parse_args(argv)
    return run_plan(args.plan, args.device, args.out, log=lambda s: print(s, flush=True))


if __name__ == "__main__":
    sys.exit(main())
