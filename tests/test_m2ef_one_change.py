"""M2e and M2f split M2b's two changes against M2a: each changes exactly one thing against its parent M2a, proven here (docs/M2EF.md).

M2e (`Mjlab-Nav-10Hz-MicroDuck`) is M2a with the 10 Hz rate only; M2f (`Mjlab-Nav-NoLateral-MicroDuck`) is M2a with no lateral only.
With M2a (50 Hz, lateral) and M2b (10 Hz, no lateral) they make a 2x2. A difference outside the sets below fails with its path."""

import pytest
import torch

from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from microduck_nav.field import root_pose, yaw_of
from microduck_nav.obstacles import SLOT_NAMES
from microduck_nav.rl_cfg import runner_metadata
from microduck_nav.tasks import DEPLOY, DEPLOY_DECIMATION, FULL, NO_LATERAL, TEN_HZ

from cfg_diff import diff
from nav_env import make_env

N = DEPLOY_DECIMATION
HELD = "microduck_nav.observations.held_action"
NAV = ".actions['nav']"
OBS = ".observations"

# what follows from policy_decimation 1 -> 5, by design (env_cfg.py `_observations`, `make_nav_env_cfg`): the action the nav term holds, the
# held-action observation, the joint_vel lag of one tick, the sensor history one entry per tick (not mjlab's history_length), the ToF terms that read it
FROM_THE_RATE = {
    f"{NAV}.policy_decimation": (1, N),
    f"{OBS}['critic'].terms['actions'].func": ("mjlab.envs.mdp.observations.last_action", HELD),
    f"{OBS}['policy'].terms['actions'].func": ("mjlab.envs.mdp.observations.last_action", HELD),
    f"{OBS}['policy'].terms['joint_vel'].delay_max_lag": (1, N),
    f"{OBS}['policy'].terms['joint_vel'].delay_min_lag": (1, N),
    f"{OBS}['tof'].history_length": (10, None),
    f"{OBS}['tof'].terms['age'].func": ("microduck_nav.observations.tof_age", "microduck_nav.observations.tof_age_history"),
    f"{OBS}['tof'].terms['ranges_and_validity'].func": (
        "microduck_nav.observations.tof_ranges_and_validity", "microduck_nav.observations.tof_ranges_history"),
}
FROM_THE_LATERAL = {f"{NAV}.limits[1]": (0.12, 0.0)}


def cfgs(task):
    return load_env_cfg(task), load_rl_cfg(task)


def assert_differs_only_by(a, b, allowed, what):
    found = diff(a, b)
    assert found == allowed, (
        f"{what}: unexpected {sorted(set(found) - set(allowed))}, missing {sorted(set(allowed) - set(found))}, "
        f"changed {sorted(p for p in set(found) & set(allowed) if found[p] != allowed[p])}")


def rl_diff(a, b):
    return {k: v for k, v in diff(a, b).items() if k != ".experiment_name"}


def test_m2f_differs_from_m2a_only_in_the_lateral_limit():
    (full, full_rl), (m2f, m2f_rl) = cfgs(FULL), cfgs(NO_LATERAL)
    assert_differs_only_by(full, m2f, FROM_THE_LATERAL, "M2f env cfg against M2a")
    assert rl_diff(full_rl, m2f_rl) == {}, "the PPO settings are M2a's"
    assert (full_rl.experiment_name, m2f_rl.experiment_name) == ("microduck_nav", "microduck_nav_nolateral")


def test_m2e_differs_from_m2a_only_in_what_follows_from_the_rate():
    (full, full_rl), (m2e, m2e_rl) = cfgs(FULL), cfgs(TEN_HZ)
    assert_differs_only_by(full, m2e, FROM_THE_RATE, "M2e env cfg against M2a")
    found = rl_diff(full_rl, m2e_rl)
    assert set(found) == {".algorithm.gamma"}, found
    assert found[".algorithm.gamma"] == (0.998, 0.998**N)  # the same discount per second
    assert (full_rl.experiment_name, m2e_rl.experiment_name) == ("microduck_nav", "microduck_nav_10hz")
    assert m2e.actions["nav"].limits == (0.35, 0.12, 0.75)  # the lateral is M2a's


def test_m2b_differs_from_m2f_in_the_same_fields_as_m2e_from_m2a():
    """The 2x2: moving the rate is the same edit from either lateral setting, and so is moving the lateral."""
    (full, full_rl), (m2e, m2e_rl), (m2f, m2f_rl), (m2b, m2b_rl) = cfgs(FULL), cfgs(TEN_HZ), cfgs(NO_LATERAL), cfgs(DEPLOY)
    assert diff(m2f, m2b) == diff(full, m2e) == FROM_THE_RATE
    assert diff(m2e, m2b) == diff(full, m2f) == FROM_THE_LATERAL
    assert rl_diff(m2f_rl, m2b_rl) == rl_diff(full_rl, m2e_rl) == {".algorithm.gamma": (0.998, 0.998**N)}
    assert rl_diff(m2e_rl, m2b_rl) == rl_diff(full_rl, m2f_rl) == {}


def test_the_diff_sees_a_change_it_is_not_told_about():
    """The control: the comparison is not vacuous (a top-level and a nested edit each show, with their path)."""
    a, b = load_env_cfg(FULL), load_env_cfg(FULL)
    assert diff(a, b) == {}
    b.rewards["progress"].weight += 1.0
    b.scene.sensors[-1].impairments = not b.scene.sensors[-1].impairments
    assert set(diff(a, b)) == {".rewards['progress'].weight", f".scene.sensors[{len(a.scene.sensors) - 1}].impairments"}


@pytest.mark.parametrize(
    "task, experiment, step_s, lateral",
    [(FULL, "microduck_nav", 0.02, 0.12), (TEN_HZ, "microduck_nav_10hz", 0.1, 0.12), (NO_LATERAL, "microduck_nav_nolateral", 0.02, 0.0),
     (DEPLOY, "microduck_nav_deploy", 0.1, 0.0)],
)
def test_the_onnx_metadata_names_the_task_the_step_and_the_lateral_bound(task, experiment, step_s, lateral):
    cfg, rl = cfgs(task)
    assert rl.experiment_name == experiment
    meta = runner_metadata(cfg.actions["nav"], cfg.decimation * cfg.sim.mujoco.timestep, rl.experiment_name)
    assert meta["task"] == task and float(meta["policy_step_s"]) == pytest.approx(step_s) and float(meta["lateral_limit"]) == lateral


SEED, ENVS, RESETS = 5, 64, 3


def draws(task):
    env = make_env(task, num_envs=ENVS, seed=SEED)
    try:
        rows = []
        for _ in range(RESETS):
            env.reset()
            field, pos = env.nav_field, root_pose(env)
            first = len(SLOT_NAMES)
            command = env.command_manager.get_term("twist")
            rows.append({
                "obstacle_xy": field.pos[:, :first, :2].clone(), "obstacle_yaw": field.yaw[:, :first].clone(), "layout": field.layout.clone(),
                "start_pos": pos[0].clone(), "start_yaw": yaw_of(pos[1]).clone(), "goal": command.destination_w.clone(),
                "speed": command.destination_speed.clone(),
            })
        return rows, env.action_manager.get_term("nav").decimation, env.step_dt
    finally:
        env.close()


def test_the_rate_and_the_lateral_leave_every_obstacle_the_start_and_the_command_bit_identical_to_m2a(walker_path):
    base, base_n, _ = draws(FULL)
    assert base_n == 1
    for task, n in ((TEN_HZ, N), (NO_LATERAL, 1)):
        other, other_n, step_dt = draws(task)
        assert other_n == n and step_dt == pytest.approx(0.02)  # the walker step is 0.02 s at either rate: only the policy's is 0.1 s
        for i, (a, b) in enumerate(zip(base, other)):
            for key in a:
                assert torch.equal(a[key], b[key]), f"{task}, reset {i}: {key} differs from M2a's"
