"""M2h (`Mjlab-Nav-Lift-MicroDuck`) is M2a with one change: a forward command above 0 and under 0.2 m/s reaches the walker as 0.2, as robotics-lab's
learned driver sends it with `floor` on. The policy, its observation and its rewards keep the policy's own command."""

import pytest
import torch

from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from microduck_nav.bar import WALKER_MIN_SPEED
from microduck_nav.residual_action import lifted
from microduck_nav.rl_cfg import runner_metadata
from microduck_nav.tasks import LIFT

from cfg_diff import diff
from nav_env import FULL, make_env


def test_m2h_differs_from_m2a_only_in_the_lift():
    found = diff(load_env_cfg(FULL), load_env_cfg(LIFT))
    assert found == {".actions['nav'].lift_slow": (0.0, WALKER_MIN_SPEED)}, found
    rl = {k: v for k, v in diff(load_rl_cfg(FULL), load_rl_cfg(LIFT)).items() if k != ".experiment_name"}
    assert rl == {}, "the PPO settings are M2a's"


def test_m2hs_onnx_metadata_names_its_task():
    cfg, rl = load_env_cfg(LIFT), load_rl_cfg(LIFT)
    assert runner_metadata(cfg.actions["nav"], cfg.decimation * cfg.sim.mujoco.timestep, rl.experiment_name)["task"] == LIFT


def test_only_a_slow_forward_speed_is_lifted_and_the_command_itself_is_left_alone():
    given = torch.tensor([[0.0, 0.0, 0.5], [0.01, 0.003, -0.4], [0.199, 0.0, 0.0], [0.2, 0.05, 0.0], [0.33, 0.1, 0.7]])
    was = given.clone()
    out = lifted(given, 0.2)
    assert torch.equal(given, was)
    assert torch.allclose(out[:, 0], torch.tensor([0.0, 0.2, 0.2, 0.2, 0.33]))
    assert torch.equal(out[:, 1:], given[:, 1:])


@pytest.mark.parametrize("task", [FULL, LIFT])
def test_what_the_walker_gets_and_what_the_policy_reads(task, walker_path):
    """The action asks for a slow start, as in the drives that marched on the spot: the walker's observation carries 0.2 with the lift and the policy's own speed without it."""
    e = make_env(task, num_envs=4, seed=3, edit=lambda cfg: cfg.events["reset_base"].params["pose_range"].__setitem__("yaw", (0.0, 0.0)))
    try:
        nav, got = e.action_manager.get_term("nav"), []
        real = nav.walker_observation
        nav.walker_observation = lambda proprio, command: (got.append(command.clone()), real(proprio, command))[1]
        e.reset()
        for _ in range(25):
            e.step(torch.tensor([[-0.45, 0.0, 0.0]] * 4))
            own = nav.velocity_commands[:, 0]
            slow = (own > 0.0) & (own < 0.2)
            seen = got[-1][:, 0]
            assert torch.allclose(seen, torch.where(slow, torch.full_like(own, 0.2), own) if task == LIFT else own)
        assert slow.any(), "the case never came up"
    finally:
        e.close()


def test_the_lift_beside_the_guards_is_refused(walker_path):
    def both(cfg):
        cfg.actions["nav"].guards = True
    with pytest.raises(ValueError, match="lift_slow with guards"):
        make_env(LIFT, num_envs=2, edit=both)
