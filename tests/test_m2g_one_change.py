"""M2g (`Mjlab-Nav-10Hz-Long-MicroDuck`) is M2e with 60 s training episodes instead of 20 s, and nothing else (robotics-evals
R5-PREREGISTRATION section 14: in step 2's harness 60 to 81 % of the arrivals came after 20 s, so a 20 s episode rarely pays the arrival)."""

from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from microduck_nav import bar
from microduck_nav.rl_cfg import runner_metadata
from microduck_nav.tasks import TASK_OPTIONS, TEN_HZ, TEN_HZ_LONG

from cfg_diff import diff


def test_m2g_differs_from_m2e_only_in_the_episode_length():
    found = diff(load_env_cfg(TEN_HZ), load_env_cfg(TEN_HZ_LONG))
    assert found == {".episode_length_s": (20.0, 60.0)}, found
    rl = {k: v for k, v in diff(load_rl_cfg(TEN_HZ), load_rl_cfg(TEN_HZ_LONG)).items() if k != ".experiment_name"}
    assert rl == {}, "the PPO settings are M2e's"
    assert load_rl_cfg(TEN_HZ_LONG).experiment_name == "microduck_nav_10hz_long"


def test_m2gs_onnx_metadata_names_its_task():
    """robotics-lab's learned plugin records the ONNX metadata's task (learned.py); it must be the task id, not the experiment name."""
    cfg, rl = load_env_cfg(TEN_HZ_LONG), load_rl_cfg(TEN_HZ_LONG)
    meta = runner_metadata(cfg.actions["nav"], cfg.decimation * cfg.sim.mujoco.timestep, rl.experiment_name)
    assert meta["task"] == TEN_HZ_LONG and float(meta["policy_step_s"]) == 0.1


def test_the_harness_reads_the_training_episode_from_the_task():
    """`reached_in_train_s` reads a longer evaluation at the task's own training episode, 20 s for M2e and 60 s for M2g."""
    assert bar.train_episode_s(TASK_OPTIONS[TEN_HZ]) == 20.0
    assert bar.train_episode_s(TASK_OPTIONS[TEN_HZ_LONG]) == 60.0
