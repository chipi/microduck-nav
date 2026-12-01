"""The recipe bar: trained navigation policies and a zero-residual arm, measured in the training scenes under deployment conditions.

One arm is a policy (a checkpoint, or "zero": the requested command passed through), the task it was trained on (that decides the
observation layout and `policy_decimation`) and the conditions it runs under: `hold` (the command formed every 1 or 5 walker steps),
`lateral` (as trained, or none) and `guards` (the navigator's reflex and cliff stop between the command and the walker, as trained,
on or off). Every environment of an arm runs ONE episode, the first after the initial reset; what happens to it after it ends is
ignored. With a fixed seed and `num_envs` the initial reset draws the same scene for environment i in every arm (obstacles, start,
goal, speed request; `scene_snapshot`), so two arms are paired episode by episode, and `compare` refuses arms whose draws differ.

`hold` 5 mimics robotics-lab's navigator running a 50 Hz-trained model: the action is formed once every five walker steps (0.1 s,
`NavOptions.deploy_hold`, with the residual's slew step 0.1 s as `ResidualCommand(dt = tick_s)`) while the model's observation keeps
the spacing it was trained with. A 10 Hz-trained task (`policy_decimation` 5) already queries every five steps; hold stays 1 there.

Outcomes are read from the env's own signals so that they are the training's definitions, not a second copy: the terminations
(`obstacle_collision`, `fell_over`, `time_out`, `field_boundary`; terminations.py, env_cfg.py) and the goal-arrival reward's own event
and revoke (rewards.py `NavigationGoalArrival`: safe entry within `destination_tolerance` 0.2 m of the destination, revoked by a later
failure). mjlab resets a finished environment inside `step`, so its pose after that step is the next episode's: the last pose, the
clearance, the command and the guard flag of an episode are those of the step before its last, and the last step is not counted in
the shares. docs/BAR.md has each definition with its source.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch

from microduck_nav.action import COMMAND, walker_path
from microduck_nav.field import get_field, root_pose, yaw_of
from microduck_nav.nav_export import OBS_DIM, build_actor
from microduck_nav import nav_math

SCHEMA = "bar-v1"
ZERO = "zero"
BRAKE = "brake"
STAND = "stand"
CONSTANT = (ZERO, BRAKE, STAND)  # policies with no checkpoint
STAND_M = 0.10  # robotics-lab .claude/skills/challenge-batch/scripts/batch_scores.py:40: the pose never got this far from where it started
NO_PROGRESS_S = 5.0  # this harness's window (robotics-lab's navigator uses 15 s and 0.10 m, run.py:48-49, for its own stall)
NO_PROGRESS_M = 0.05
WALKER_MIN_SPEED = 0.2  # m/s: Pollen's walker does not walk below this (commands.py, docs/CHECKS.md C3)
GOAL_REWARD = "goal_arrival"
OUTCOMES = ("reached", "collided", "fell", "timed_out", "out_of_field", "other_terminated", "stand_still", "no_progress")


@dataclass(frozen=True)
class Arm:
    """What is run: the policy, its training task and the deployment conditions. `lateral` and `guards` None mean as the task trains."""

    task: str
    policy: str = ZERO  # a model_N.onnx or model_N.pt, "zero", "brake" or "stand"
    hold: int = 1
    lateral: float | None = None  # 0.0 sends no lateral, as the navigator does; None keeps the task's own limit
    guards: bool | None = None
    num_envs: int = 32
    seed: int = 0
    device: str = "cpu"
    backend: str = "auto"  # "auto": torch when the .pt is there, else onnxruntime; "torch"; "onnx"
    episode_s: float | None = None  # None keeps the task's own (NavOptions.episode_s); longer gives the walker's slow pace time to arrive (eval only)
    room: bool | None = None  # True puts M2d's four walls round every scene (NavOptions.room): far walls as in the lab's rooms
    trace: list[int] | None = None  # environments whose every walker step is recorded (`trace` in the result): what moved them
    draws: bool = False  # record every environment's randomised values (`draws` in the result): what the walker walks in under zero


def arm_options(arm: Arm):
    """The task's NavOptions with the arm's deployment conditions put over them."""
    from microduck_nav.tasks import TASK_OPTIONS

    if arm.task not in TASK_OPTIONS:
        raise ValueError(f"unknown task {arm.task!r}; the navigation tasks are {sorted(TASK_OPTIONS)}")
    opts = TASK_OPTIONS[arm.task]
    if arm.hold > 1 and opts.policy_decimation > 1:
        raise ValueError(f"hold {arm.hold} needs a 50 Hz-trained task: {arm.task} already acts every {opts.policy_decimation} walker steps")
    changes = {"deploy_hold": arm.hold}
    if arm.lateral is not None:
        changes["lateral_limit"] = arm.lateral
    if arm.guards is not None:
        changes["guards"] = arm.guards
    if arm.room is not None:
        changes["room"] = arm.room
    return replace(opts, **changes)


def build_env(arm: Arm, edit=None):
    """The task's play env (as replay.py loads it) with the arm's conditions, `num_envs` environments and the seed, reset once."""
    import mjlab.tasks  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv

    from microduck_nav.env_cfg import make_nav_env_cfg

    cfg = make_nav_env_cfg(arm_options(arm), play=True)
    cfg.scene.num_envs = arm.num_envs
    cfg.seed = arm.seed
    if arm.episode_s is not None:
        cfg.episode_length_s = arm.episode_s
    if edit is not None:  # tests only: a result file does not record it
        edit(cfg)
    env = ManagerBasedRlEnv(cfg, device=arm.device)
    env.reset()
    return env


def scene_snapshot(env) -> dict[str, torch.Tensor]:
    """The initial scene draws of every environment: obstacle poses, layout, start pose, the command's goal and speed request."""
    field, pose = get_field(env), root_pose(env)
    command = env.command_manager.get_term(COMMAND)
    return {
        "obstacle_pos": field.pos.clone(), "obstacle_yaw": field.yaw.clone(), "layout": field.layout.clone(),
        "start_pos": pose[0].clone(), "start_yaw": yaw_of(pose[1]).clone(),
        "goal": command.destination_w.clone(), "speed": command.destination_speed.clone(),
    }


def _varying(t: torch.Tensor) -> dict:
    """The entries of a per-environment tensor that differ between environments: their flat index and each environment's values."""
    flat = t.detach().reshape(t.shape[0], -1).float()
    keep = (flat != flat[:1]).any(dim=0).nonzero().flatten()
    return {"index": keep.tolist(), "values": flat[:, keep].cpu().tolist()}


def domain_draws(env) -> dict:
    """Every environment's randomised values after its reset: the model fields mjlab expanded per environment (the startup draws,
    friction, mass and inertia, centre of mass, and the reset draws written there, the coms, joint friction, armature), the encoder bias,
    the joints' reset positions and the start pose. Only entries that differ between environments are kept."""
    model = env.sim.model
    robot = env.scene["robot"].data
    pos, quat = root_pose(env)
    return {
        "model": {name: _varying(getattr(model, name)) for name in sorted(env.sim.expanded_fields)},
        "encoder_bias": _varying(robot.encoder_bias),
        "joint_pos": _varying(robot.joint_pos),
        "start": _varying(torch.cat((pos, yaw_of(quat).unsqueeze(-1)), dim=-1)),
    }


def scene_hash(snapshot: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for key in sorted(snapshot):
        t = snapshot[key].detach().cpu().contiguous()
        h.update(f"{key}|{t.dtype}|{tuple(t.shape)}".encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()


# the policy ---------------------------------------------------------------------------------------------------------------------------


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def declared_task(policy: Path) -> str | None:
    """The task the runner recorded next to the checkpoint (`model_N.onnx.json`, nav_export.nav_metadata), if there is one."""
    side = policy.with_suffix(".onnx.json") if policy.suffix == ".pt" else policy.with_name(policy.name + ".json")
    if not side.exists():
        return None
    return json.loads(side.read_text()).get("task")


class ZeroPolicy:
    """The zero residual: the command is the request, limited and slewed like any other (the navigator without a learned model)."""

    backend = ZERO

    def __call__(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.zeros(obs.shape[0], 3, device=obs.device)


class BrakePolicy:
    """Full brake on every tick, (-1, 0, 0): forward speed to zero. The harness's own negative control: it must never arrive."""

    backend = BRAKE

    def __call__(self, obs: torch.Tensor) -> torch.Tensor:
        out = torch.zeros(obs.shape[0], 3, device=obs.device)
        out[:, 0] = -1.0
        return out


class StandPolicy(ZeroPolicy):
    """(0, 0, 0) at the walker on every step: `_run` zeroes the residual's bounds, so no request gets through, turn included (the
    brake zeroes forward speed only and still steers; step 2's brake arm arrived once that way). Separates "the walker does not stop
    once stepping" from "the randomisation walks it" (robotics-evals R5-PREREGISTRATION section 13)."""

    backend = STAND


class TorchPolicy:
    """The .pt actor with its normaliser, deterministic as the ONNX export is (rsl_rl `as_onnx`: normaliser, MLP, the Beta head's mean),
    run on a whole batch in one call."""

    backend = "torch"

    def __init__(self, checkpoint: Path):
        sd = torch.load(checkpoint, map_location="cpu", weights_only=False)
        actor = build_actor()
        actor.load_state_dict(sd["actor_state_dict"])
        self.net = actor.as_onnx(verbose=False).to("cpu").eval()
        self.device = torch.device("cpu")

    @torch.no_grad()
    def __call__(self, obs: torch.Tensor) -> torch.Tensor:
        if obs.device != self.device:  # on a GPU env the batch stays on the GPU
            self.net, self.device = self.net.to(obs.device), obs.device
        return self.net(obs.float())


class OnnxPolicy:
    """The exported .onnx on onnxruntime. The runner exports a static batch of 1 (nav_export.export_actor), so rows run one by one then."""

    backend = "onnx"

    def __init__(self, path: Path):
        import onnxruntime as ort

        self.sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        spec = self.sess.get_inputs()[0]
        if spec.shape[-1] != OBS_DIM:
            raise ValueError(f"{path} takes {spec.shape} inputs, expected (n, {OBS_DIM})")
        self.name, self.rows = spec.name, spec.shape[0] if isinstance(spec.shape[0], int) else None

    def __call__(self, obs: torch.Tensor) -> torch.Tensor:
        x = obs.float().cpu().numpy()
        if self.rows is None:
            out = self.sess.run(None, {self.name: x})[0]
        else:
            out = np.concatenate([self.sess.run(None, {self.name: x[i : i + self.rows]})[0] for i in range(0, len(x), self.rows)], axis=0)
        return torch.from_numpy(out).to(obs.device)


def load_policy(policy: str, backend: str = "auto", check_rows: int = 8):
    """The policy object for an arm. A .onnx with its .pt beside it runs as the .pt in torch, after both agree on a probe batch."""
    if policy == ZERO:
        return ZeroPolicy()
    if policy == BRAKE:
        return BrakePolicy()
    if policy == STAND:
        return StandPolicy()
    path = Path(policy).expanduser()
    if not path.exists():
        raise FileNotFoundError(path)
    onnx_path = path if path.suffix == ".onnx" else path.with_suffix(".onnx")
    pt_path = path if path.suffix == ".pt" else path.with_suffix(".pt")
    if backend not in ("auto", "torch", "onnx"):
        raise ValueError(f"backend {backend!r}")
    if backend == "onnx" or (backend == "auto" and not pt_path.exists()):
        if not onnx_path.exists():
            raise FileNotFoundError(f"{onnx_path}: the onnx backend needs the .onnx")
        return OnnxPolicy(onnx_path)
    if not pt_path.exists():
        raise FileNotFoundError(f"{pt_path}: the torch backend needs the .pt")
    net = TorchPolicy(pt_path)
    if onnx_path.exists():  # the .onnx is what deploys: the .pt in hand must be what it was exported from
        probe = torch.randn(check_rows, OBS_DIM, generator=torch.Generator().manual_seed(0))
        worst = float((net(probe) - OnnxPolicy(onnx_path)(probe)).abs().max())
        if not worst < 1e-4:
            raise ValueError(f"{pt_path} and {onnx_path} disagree by {worst:.2e} on a probe batch; they are not one model")
    return net


# one arm ------------------------------------------------------------------------------------------------------------------------------


def train_episode_s(opts) -> float:
    """The task's training episode (NavOptions.episode_s); `reached_in_train_s` reads a longer run at this time."""
    return opts.episode_s


def git_state(here: Path | None = None) -> dict:
    """Untracked files do not count: a run writes its own (logs/, MUJOCO_LOG.TXT), and every step2 arm said dirty for them alone."""
    here = here or Path(__file__).resolve().parent
    try:
        run = lambda *a: subprocess.run(["git", "-C", str(here), *a], capture_output=True, text=True, check=True).stdout.strip()
        return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain", "--untracked-files=no"))}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def arm_record(arm: Arm, opts, policy_obj, hash_: str, nav) -> dict:
    path = None if arm.policy in CONSTANT else Path(arm.policy).expanduser().resolve()
    walker = walker_path()
    return {
        "task": arm.task, "policy": arm.policy if path is None else str(path), "policy_sha256": None if path is None else sha256_of(path),
        "backend": policy_obj.backend, "hold": arm.hold, "lateral": "trained" if arm.lateral is None else arm.lateral,
        "guards": "trained" if arm.guards is None else arm.guards, "resolved": {
            "policy_decimation": opts.policy_decimation, "deploy_hold": opts.deploy_hold, "lateral_limit": opts.lateral_limit,
            "guards": opts.guards, "room": opts.room, "period_walker_steps": nav.period,
        },
        "episode_s": arm.episode_s, "trace": list(arm.trace) if arm.trace else None, "draws": arm.draws, "train_episode_s": train_episode_s(opts), "num_envs": arm.num_envs, "seed": arm.seed, "device": arm.device, "microduck_nav": git_state(),
        "walker_sha256": sha256_of(walker) if walker.exists() else None,
    }


def run_arm(arm: Arm, max_steps: int | None = None, allow_task_mismatch: bool = False, log=lambda s: None, edit=None) -> dict:
    """Runs the arm; returns {schema, arm, scene_hash, summary, envs, wall_s}. `max_steps` cuts the episodes short (smoke runs: an
    environment still going then is `unfinished`, and none of the outcomes below is its)."""
    opts = arm_options(arm)  # fails before the policy and the env are built
    if arm.policy not in CONSTANT:
        declared = declared_task(Path(arm.policy).expanduser())
        if declared is not None and declared != arm.task and not allow_task_mismatch:
            raise ValueError(f"{arm.policy} was trained on {declared}, not {arm.task} (allow_task_mismatch to run it anyway)")
    policy = load_policy(arm.policy, arm.backend)
    started = time.time()
    env = build_env(arm, edit)
    try:
        return _run(arm, opts, env, policy, max_steps, started, log)
    finally:
        env.close()


def _run(arm: Arm, opts, env, policy, max_steps: int | None, started: float, log) -> dict:
    n, dev = env.num_envs, env.device
    nav = env.action_manager.get_term("nav")
    if arm.policy == STAND:
        nav.residual.limits.zero_()
    robot = env.scene["robot"].data
    command = env.command_manager.get_term(COMMAND)
    field = get_field(env)
    goal_col = env.reward_manager.active_terms.index(GOAL_REWARD)
    snapshot = scene_snapshot(env)
    draws = domain_draws(env) if arm.draws else None  # after the reset, before the first step
    record = arm_record(arm, opts, policy, scene_hash(snapshot), nav)
    step_dt = env.step_dt
    horizon = env.max_episode_length + 1 if max_steps is None else max_steps
    window = max(1, int(round(NO_PROGRESS_S / step_dt)))

    goal = command.destination_w[:, :2].clone()  # fixed for the episode (resampling_time_range 1e6, commands.py)
    start = robot.root_link_pos_w[:, :2].clone()
    pos = robot.root_link_pos_w.clone()
    goal_dist = torch.zeros(horizon + 1, n, device=dev)
    goal_dist[0] = (start - goal).norm(dim=-1)
    clearance = nav_math.obstacle_clearances(pos, field.geometry()).amin(dim=-1)
    min_clear = clearance.clone()
    reach = torch.zeros(n, device=dev)
    alive = torch.ones(n, dtype=torch.bool, device=dev)
    paid = torch.zeros_like(alive)
    arrived_at = torch.full((n,), -1, dtype=torch.long, device=dev)  # the step of the last arrival event, -1 none
    revoked_at = torch.full((n,), -1, dtype=torch.long, device=dev)
    steps = torch.zeros(n, dtype=torch.long, device=dev)
    valid_steps = torch.zeros_like(steps)
    ticks = torch.zeros_like(steps)
    guard_ticks = torch.zeros_like(steps)
    under_floor = torch.zeros_like(steps)
    flags = {k: torch.zeros_like(alive) for k in ("collided", "fell", "timed_out", "out_of_field", "other_terminated")}

    traced = torch.tensor(sorted(set(arm.trace or ())), dtype=torch.long, device=dev)
    if len(traced) and int(traced.max()) >= n:
        raise ValueError(f"trace names environment {int(traced.max())}; the arm has {n}")
    trace_rows = []

    obs = env.obs_buf
    action = torch.zeros(n, 3, device=dev)
    for t in range(horizon):
        if nav.at_tick:  # the steps of a tick hold the action the policy gave at its start (what the model's "previous action" reads too)
            action = policy(torch.cat((obs["policy"], obs["tof"]), dim=-1)).to(dev)
        tick = nav.at_tick
        obs, _, terminated, truncated, _ = env.step(action)
        done = terminated | truncated
        terms = env.termination_manager
        steps += alive
        collided, fell = terms.get_term("obstacle_collision"), terms.get_term("fell_over")
        flags["collided"] |= alive & collided
        flags["fell"] |= alive & fell
        flags["timed_out"] |= alive & terms.get_term("time_out")
        flags["out_of_field"] |= alive & terms.get_term("field_boundary")
        flags["other_terminated"] |= alive & terminated & ~collided & ~fell
        event = env.reward_manager._step_reward[:, goal_col]  # (event - revoke) * weight, before the reset (mjlab resets inside step)
        paid = (paid | (alive & (event > 0))) & ~(alive & (event < 0))
        arrived_at = torch.where(alive & (event > 0), t + 1, arrived_at)
        revoked_at = torch.where(alive & (event < 0), t + 1, revoked_at)
        counted = alive & ~done  # the pose, the command and the guard flag read now are this episode's, not the reset's
        pos = torch.where(counted[:, None], robot.root_link_pos_w, pos)
        valid_steps += counted
        d = (pos[:, :2] - goal).norm(dim=-1)
        goal_dist[t + 1] = torch.where(counted, d, goal_dist[t])
        reach = torch.where(counted, torch.maximum(reach, (pos[:, :2] - start).norm(dim=-1)), reach)
        clearance = nav_math.obstacle_clearances(pos, field.geometry()).amin(dim=-1)
        min_clear = torch.where(counted, torch.minimum(min_clear, clearance), min_clear)
        vx = nav.velocity_commands[:, 0]
        under_floor += counted & (vx > 0.0) & (vx < WALKER_MIN_SPEED)
        ticks += counted & tick
        if nav.guards is not None:
            guard_ticks += counted & nav.guard_event
        if len(traced):
            trace_rows.append(_trace_row(t + 1, tick, nav, env, robot, traced, d, clearance, counted))
        alive &= ~done
        if t % 100 == 99:
            log(f"step {t + 1}: {int(alive.sum())} of {n} episodes running, {time.time() - started:.0f} s")
        if not alive.any():
            break
    unfinished = alive.clone()
    final_dist = goal_dist[valid_steps, torch.arange(n, device=dev)]
    early = goal_dist[(valid_steps - window).clamp_min(0), torch.arange(n, device=dev)]
    flag = {k: v.cpu() for k, v in flags.items()}
    reached = paid.cpu()  # at the cut, for an unfinished environment
    train_steps = int(round(train_episode_s(opts) / step_dt))
    arrived_at, revoked_at = arrived_at.cpu(), revoked_at.cpu()
    # rows past an episode's end repeat its last counted distance; rows past the loop's last step were never written (zeros)
    rows = torch.arange(goal_dist.shape[0], device=dev)[:, None]
    min_dist = torch.where(rows <= valid_steps[None, :], goal_dist, torch.inf).amin(dim=0).cpu()
    dist_at_train = goal_dist[valid_steps.clamp_max(train_steps), torch.arange(n, device=dev)].cpu()
    tolerance = command.cfg.destination_tolerance
    envs = []
    for i in range(n):
        got = bool(reached[i])
        a, r = int(arrived_at[i]), int(revoked_at[i])
        counted_steps = int(valid_steps[i])
        envs.append({
            "env": i, "reached": got, **{k: bool(v[i]) for k, v in flag.items()}, "unfinished": bool(unfinished[i]),
            "steps": int(steps[i]), "time_s": float(steps[i]) * step_dt, "start_goal_dist": float(goal_dist[0, i]),
            "final_goal_dist": float(final_dist[i]), "min_clearance": float(min_clear[i]),
            "stand_still": bool(reach[i] < STAND_M),
            "no_progress": bool(not got and not unfinished[i] and (early[i] - final_dist[i]) < NO_PROGRESS_M),
            "under_floor_share": float(under_floor[i]) / counted_steps if counted_steps else 0.0,
            "guard_share": float(guard_ticks[i]) / float(ticks[i]) if nav.guards is not None and ticks[i] else 0.0,
            "ticks": int(ticks[i]),
            "arrived_s": a * step_dt if a >= 0 else None, "revoked_s": r * step_dt if r >= 0 else None,
            # the training episode's verdict from this run: arrived by then and not revoked by then (the reward pays once per episode)
            "reached_in_train_s": bool(0 <= a <= train_steps and not (a <= r <= train_steps)),
            "goal_dist_in_train_s": float(dist_at_train[i]), "min_goal_dist": float(min_dist[i]),
            # how much of the way to the tolerance circle the episode ever got: 1 at arrival distance, 0 never closer than the start
            "closed_fraction": min(1.0, max(0.0, float((goal_dist[0, i] - min_dist[i]) / max(float(goal_dist[0, i]) - tolerance, 1e-6)))),
        })
    out = {
        "schema": SCHEMA, "arm": record, "scene_hash": scene_hash(snapshot), "max_steps": max_steps,
        "summary": summarise(envs), "envs": envs, "wall_s": time.time() - started,
    }
    if len(traced):
        out["trace"] = _trace_out(trace_rows, traced, step_dt)
    if draws is not None:
        out["draws"] = draws
    return out


TRACE_FIELDS = ("step", "tick", "counted", "raw", "requested", "sent", "vel_b", "yaw_rate", "xy", "yaw", "goal_dist", "clearance", "guard")


def _trace_row(step: int, tick: bool, nav, env, robot, traced, goal_dist, clearance, counted) -> dict:
    """One walker step of the traced environments, read after env.step: the policy's raw action, the request, what the walker was
    sent (nav._command: the residual's command after the guards, held over the tick), and how the body moved."""
    i = traced
    guard = nav.guard_event[i] if nav.guards is not None else torch.zeros(len(i), dtype=torch.bool, device=i.device)
    return {
        "step": step, "tick": bool(tick), "counted": counted[i], "raw": nav.raw_action[i], "requested": env.command_manager.get_command(COMMAND)[i],
        "sent": nav._command[i], "vel_b": robot.root_link_lin_vel_b[i, :2], "yaw_rate": robot.root_link_ang_vel_b[i, 2],
        "xy": robot.root_link_pos_w[i, :2], "yaw": yaw_of(robot.root_link_quat_w[i]), "goal_dist": goal_dist[i], "clearance": clearance[i],
        "guard": guard,
    }


def _trace_out(rows: list[dict], traced, step_dt: float) -> dict:
    """{env id: {"step_dt", field: [one value or list per step]}}; the rows of a reset episode are kept, `counted` False."""
    out = {}
    for k, env_id in enumerate(traced.tolist()):
        per = {"step_dt": step_dt}
        for f in TRACE_FIELDS:
            vals = [r[f] if f in ("step", "tick") else r[f][k] for r in rows]
            per[f] = [v.tolist() if isinstance(v, torch.Tensor) else v for v in vals]
        out[str(env_id)] = per
    return out


def summarise(envs: list[dict]) -> dict:
    n = len(envs)
    mean = lambda key, rows=envs: float(np.mean([r[key] for r in rows])) if rows else None
    out = {"n": n, "unfinished": sum(r["unfinished"] for r in envs)}
    for k in OUTCOMES:
        out[k] = sum(r[k] for r in envs)
        out[k + "_rate"] = out[k] / n if n else None
    out["reached_in_train_s"] = sum(r.get("reached_in_train_s", False) for r in envs)
    out["mean_time_s"] = mean("time_s")
    out["mean_time_s_reached"] = mean("time_s", [r for r in envs if r["reached"]])
    out["mean_arrived_s"] = mean("arrived_s", [r for r in envs if r["reached"] and r.get("arrived_s") is not None])
    out["mean_closed_fraction"] = mean("closed_fraction") if envs and "closed_fraction" in envs[0] else None
    out["mean_min_clearance"] = mean("min_clearance")
    out["mean_final_goal_dist"] = mean("final_goal_dist")
    out["mean_under_floor_share"] = mean("under_floor_share")
    out["mean_guard_share"] = mean("guard_share")
    return out


def short_task(task: str) -> str:
    return "Full" if task == "Mjlab-Nav-MicroDuck" else task.removeprefix("Mjlab-Nav-").removesuffix("-MicroDuck")


def table(results: list[dict]) -> str:
    head = f"{'arm':<44} {'n':>4} {'reach':>6} {'@20s':>5} {'coll':>5} {'fell':>5} {'tout':>5} {'oof':>4} {'stand':>5} {'nopro':>5} {'time_s':>7} {'<0.2':>6} {'guard':>6}"
    rows = [head]
    for r in results:
        a, s = r["arm"], r["summary"]
        lat = a["lateral"] if a["lateral"] == "trained" else f"{a['lateral']:g}"
        name = f"{Path(a['policy']).parent.name[:10]}/{Path(a['policy']).name}" if a["policy"] not in CONSTANT else a["policy"]
        label = f"{short_task(a['task'])} {name} h{a['hold']} l={lat} g={a['guards']}{' room' if a.get('resolved', {}).get('room') else ''}"
        rows.append(
            f"{label[:44]:<44} {s['n']:>4} {s['reached']:>6} {s.get('reached_in_train_s', '-'):>5} {s['collided']:>5} {s['fell']:>5} {s['timed_out']:>5} {s['out_of_field']:>4} "
            f"{s['stand_still']:>5} {s['no_progress']:>5} {s['mean_time_s']:>7.2f} {s['mean_under_floor_share']:>6.3f} {s['mean_guard_share']:>6.3f}"
        )
    return "\n".join(rows)


# comparison ---------------------------------------------------------------------------------------------------------------------------


def exact_sign_test(a_only: int, b_only: int) -> float:
    """Two-sided exact McNemar: the discordant pairs split 50/50 under no difference, a binomial(n, 1/2) sign test, in integers."""
    n = a_only + b_only
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(a_only, b_only) + 1))
    return min(1.0, 2.0 * tail / 2**n)


def compare(a: dict, b: dict) -> dict:
    """Paired comparison of two arms' result files; refuses arms whose scenes were not drawn the same."""
    for key in ("schema",):
        if a.get(key) != SCHEMA or b.get(key) != SCHEMA:
            raise ValueError(f"not {SCHEMA} result files")
    for key in ("seed", "num_envs", "episode_s"):
        if a["arm"].get(key) != b["arm"].get(key):
            raise ValueError(f"{key} differs: {a['arm'][key]} against {b['arm'][key]}")
    if a["scene_hash"] != b["scene_hash"]:
        raise ValueError(f"the scene draws differ (hash {a['scene_hash'][:12]} against {b['scene_hash'][:12]}): the arms are not paired")
    if [r["env"] for r in a["envs"]] != [r["env"] for r in b["envs"]]:
        raise ValueError("the arms' environments differ")
    out = {"n": len(a["envs"]), "outcomes": {}, "discordant": {}}
    for k in OUTCOMES:
        out["outcomes"][k] = (a["summary"][k], b["summary"][k])
    out["outcomes"]["reached_in_train_s"] = (a["summary"].get("reached_in_train_s"), b["summary"].get("reached_in_train_s"))
    for k in ("reached", "reached_in_train_s", "collided", "fell", "timed_out", "stand_still", "no_progress"):
        only_a = sum(x.get(k, False) and not y.get(k, False) for x, y in zip(a["envs"], b["envs"]))
        only_b = sum(y.get(k, False) and not x.get(k, False) for x, y in zip(a["envs"], b["envs"]))
        out["discordant"][k] = {"a_only": only_a, "b_only": only_b}
    d = out["discordant"]["reached"]
    out["reached_p"] = exact_sign_test(d["a_only"], d["b_only"])
    return out


def format_compare(a: dict, b: dict, c: dict) -> str:
    lines = [f"paired envs {c['n']}, seed {a['arm']['seed']}, scene hash {a['scene_hash'][:12]}", "", table([a, b]), "", "outcome counts (A, B):"]
    lines += [f"  {k:<17} {x:>4} {y:>4}" for k, (x, y) in c["outcomes"].items()]
    lines += ["", "discordant pairs (A only, B only):"]
    lines += [f"  {k:<17} {v['a_only']:>4} {v['b_only']:>4}" for k, v in c["discordant"].items()]
    d = c["discordant"]["reached"]
    lines += ["", f"reached: A only {d['a_only']}, B only {d['b_only']}, exact two-sided McNemar (binomial sign test) p = {c['reached_p']:.4g}"]
    return "\n".join(lines)


# command line -------------------------------------------------------------------------------------------------------------------------


def _lateral(text: str) -> float | None:
    if text == "trained":
        return None
    if float(text) != 0.0:
        raise argparse.ArgumentTypeError("lateral is 'trained' or 0")
    return 0.0


def _guards(text: str) -> bool | None:
    return {"trained": None, "on": True, "off": False}[text]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="bar", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="run one arm and write its result")
    r.add_argument("--task", required=True, help="the task the policy was trained on, e.g. Mjlab-Nav-MicroDuck")
    r.add_argument("--policy", required=True, help="model_N.onnx or model_N.pt, or 'zero'")
    r.add_argument("--hold", type=int, choices=(1, 5), default=1, help="walker steps the command is held; 5 is the navigator's 10 Hz tick")
    r.add_argument("--lateral", type=_lateral, default=None, help="'trained' (the task's limit) or 0")
    r.add_argument("--guards", choices=("trained", "on", "off"), default="trained")
    r.add_argument("--num-envs", type=int, default=32)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--device", default="cpu")
    r.add_argument("--backend", choices=("auto", "torch", "onnx"), default="auto")
    r.add_argument("--episode-s", type=float, default=None, help="episode length in seconds (default: the task's own)")
    r.add_argument("--max-steps", type=int, default=None, help="cut the episodes after this many walker steps (smoke runs only)")
    r.add_argument("--allow-task-mismatch", action="store_true", help="run a checkpoint whose recorded task is not --task")
    r.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("compare", help="paired comparison of two result files")
    c.add_argument("a", type=Path)
    c.add_argument("b", type=Path)
    args = p.parse_args(argv)
    if args.command == "compare":
        a, b = (json.loads(f.read_text()) for f in (args.a, args.b))
        try:
            result = compare(a, b)
        except ValueError as e:
            print(f"refused: {e}", file=sys.stderr)
            return 2
        print(format_compare(a, b, result))
        return 0
    arm = Arm(args.task, args.policy, args.hold, args.lateral, _guards(args.guards), args.num_envs, args.seed, args.device, args.backend, args.episode_s)
    result = run_arm(arm, args.max_steps, args.allow_task_mismatch, log=lambda s: print(s, file=sys.stderr, flush=True))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    print(table([result]))
    print(f"scene hash {result['scene_hash'][:12]}  wall {result['wall_s']:.0f} s  -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
