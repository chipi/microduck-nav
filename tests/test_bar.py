"""The recipe bar harness (docs/BAR.md): the deploy-only hold, paired scenes, batched inference equal to the ONNX, outcome bookkeeping."""

import json
from dataclasses import replace
import math
import subprocess

import numpy as np
import onnxruntime as ort
import pytest
import torch

from mjlab.tasks.registry import load_env_cfg

from microduck_nav import bar
from microduck_nav.bar import Arm, arm_options, build_env, compare, exact_sign_test, load_policy, scene_hash, scene_snapshot
from microduck_nav.env_cfg import NavOptions, make_nav_env_cfg
from microduck_nav.nav_export import OBS_DIM, build_actor, export_actor
from microduck_nav.residual_action import ResidualCommand
from microduck_nav.tasks import DEPLOY, DEPLOY_DECIMATION, FULL, NO_LATERAL, ONE_WALL, TASK_OPTIONS, TEN_HZ

from cfg_diff import diff

N = DEPLOY_DECIMATION


def random_actions(steps: int, envs: int, seed: int = 0) -> list[torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return [torch.rand(envs, 3, generator=g) * 2 - 1 for _ in range(steps)]


# the hold -----------------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("task", sorted(TASK_OPTIONS))
def test_rebuilding_a_task_from_its_options_is_the_registered_play_cfg(task):
    """bar.py builds an arm's env from TASK_OPTIONS and make_nav_env_cfg: with no override that is the registered task, field by field."""
    assert diff(load_env_cfg(task, play=True), make_nav_env_cfg(TASK_OPTIONS[task], play=True)) == {}


def test_hold_1_forms_the_command_every_step_as_before(walker_path):
    """Against the residual the term has always used: the same request and action, the slew step one walker step."""
    env = build_env(Arm(FULL, num_envs=4, seed=3))
    try:
        nav = env.action_manager.get_term("nav")
        assert nav.hold == 1 and nav.period == 1 and nav.tof_history is None and nav.residual.dt == pytest.approx(0.02)
        reference = ResidualCommand(4, env.step_dt, nav.cfg.limits, nav.cfg.slew, nav.cfg.max_age, nav.cfg.max_lateral_ratio)
        sensor = env.scene["head_tof"]
        for action in random_actions(8, 4):
            requested = env.command_manager.get_command("twist").clone()
            expected = reference.process(requested, action.clone(), sensor.available, sensor.sample_age)
            env.step(action)
            assert nav.at_tick
            assert torch.equal(nav.velocity_commands, expected), "a command differs from the every-step residual"
    finally:
        env.close()


def test_hold_5_forms_the_command_every_fifth_step_and_keeps_the_50_hz_observation(walker_path):
    env = build_env(Arm(FULL, hold=N, num_envs=4, seed=3))
    try:
        nav = env.action_manager.get_term("nav")
        assert nav.hold == N and nav.decimation == 1 and nav.period == N
        assert nav.residual.dt == pytest.approx(0.1) and env.step_dt == pytest.approx(0.02)
        assert nav.tof_history is None  # the observation path is the 50 Hz one
        cfg = env.cfg
        assert cfg.observations["tof"].history_length == 10
        assert cfg.observations["tof"].terms["ranges_and_validity"].func.__name__ == "tof_ranges_and_validity"
        assert cfg.observations["policy"].terms["actions"].func.__name__ == "last_action"
        assert cfg.observations["policy"].terms["joint_vel"].delay_max_lag == 1
        assert env.observation_manager.group_obs_dim["tof"] == (1290,)
        formed, held = [], []
        before = nav.velocity_commands.clone()
        for step, action in enumerate(random_actions(3 * N, 4, seed=1)):
            assert nav.at_tick == (step % N == 0)
            env.step(action)
            after = nav.velocity_commands.clone()
            (formed if step % N == 0 else held).append(not torch.equal(after, before))
            if step % N != 0:
                assert torch.equal(after, tick_command), "the command changed inside a tick"
            else:
                tick_command = after
            before = after
        assert all(formed[1:]) and not any(held)  # the first tick has no ToF frame yet, so it forms a zero command, which is no change
        assert torch.equal(nav.raw_action, random_actions(3 * N, 4, seed=1)[2 * N]), "the action taken is the tick's first"
    finally:
        env.close()


def test_hold_needs_a_50_hz_task():
    assert arm_options(Arm(FULL, hold=N)).deploy_hold == N
    for task in (TEN_HZ, DEPLOY):
        with pytest.raises(ValueError, match="already acts every"):
            arm_options(Arm(task, hold=N))
    with pytest.raises(ValueError, match="deploy_hold"):
        make_nav_env_cfg(NavOptions(policy_decimation=N, deploy_hold=N))


def test_the_overrides_change_only_what_they_name():
    base = TASK_OPTIONS[FULL]
    changed = arm_options(Arm(FULL, hold=N, lateral=0.0, guards=True))
    assert (changed.deploy_hold, changed.lateral_limit, changed.guards) == (N, 0.0, True)
    assert diff(make_nav_env_cfg(base, play=True), make_nav_env_cfg(arm_options(Arm(FULL)), play=True)) == {}
    assert arm_options(Arm("Mjlab-Nav-Ours-MicroDuck")).guards and not arm_options(Arm("Mjlab-Nav-Ours-MicroDuck", guards=False)).guards


# paired scenes ------------------------------------------------------------------------------------------------------------------------


def test_arms_with_different_policies_conditions_and_rates_draw_the_same_scene(walker_path):
    arms = [
        Arm(FULL, num_envs=16, seed=5),
        Arm(FULL, hold=N, lateral=0.0, guards=True, num_envs=16, seed=5),
        Arm(TEN_HZ, num_envs=16, seed=5),
        Arm(DEPLOY, guards=True, num_envs=16, seed=5),
        Arm(NO_LATERAL, num_envs=16, seed=5),
    ]
    shots = []
    for arm in arms:
        env = build_env(arm)
        try:
            shots.append(scene_snapshot(env))
        finally:
            env.close()
    for arm, shot in zip(arms[1:], shots[1:]):
        for key in shots[0]:
            assert torch.equal(shots[0][key], shot[key]), f"{arm.task} hold {arm.hold}: {key} differs from the first arm's"
        assert scene_hash(shot) == scene_hash(shots[0])
    other_seed = build_env(Arm(FULL, num_envs=16, seed=6))
    try:
        assert scene_hash(scene_snapshot(other_seed)) != scene_hash(shots[0]), "the hash does not see the seed"
    finally:
        other_seed.close()


# the policy ---------------------------------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    """A random actor with a non-trivial normaliser, saved as the runner saves it: model_N.pt and model_N.onnx beside it."""
    torch.manual_seed(0)
    model = build_actor()
    model.obs_normalizer._mean.copy_(torch.randn(1, OBS_DIM) * 0.3)
    model.obs_normalizer._std.copy_(torch.rand(1, OBS_DIM) * 2.0 + 0.5)
    folder = tmp_path_factory.mktemp("run")
    torch.save({"actor_state_dict": model.state_dict()}, folder / "model_7.pt")
    export_actor(model, folder / "model_7.onnx")
    return folder


def test_the_batched_torch_policy_equals_the_onnx_row_by_row(checkpoint):
    obs = torch.randn(16, OBS_DIM, generator=torch.Generator().manual_seed(2)) * 2.0
    sess = ort.InferenceSession(str(checkpoint / "model_7.onnx"), providers=["CPUExecutionProvider"])
    reference = np.concatenate([sess.run(None, {"obs": obs[i : i + 1].numpy()})[0] for i in range(16)])
    for given, backend in ((checkpoint / "model_7.pt", "auto"), (checkpoint / "model_7.onnx", "auto"), (checkpoint / "model_7.onnx", "torch")):
        policy = load_policy(str(given), backend)
        assert policy.backend == "torch"
        out = policy(obs).numpy()
        assert out.shape == (16, 3) and np.abs(out - reference).max() < 1e-5, f"{given.name} {backend}"
    assert np.abs(reference).max() > 0.05, "the check is not vacuous"
    onnx_policy = load_policy(str(checkpoint / "model_7.onnx"), "onnx")
    assert onnx_policy.backend == "onnx" and np.abs(onnx_policy(obs).numpy() - reference).max() < 1e-6


def test_a_pt_that_is_not_the_onnx_beside_it_is_refused(checkpoint, tmp_path):
    torch.manual_seed(9)
    other = build_actor()
    other.obs_normalizer._mean.copy_(torch.randn(1, OBS_DIM))
    torch.save({"actor_state_dict": other.state_dict()}, tmp_path / "model_7.pt")
    (tmp_path / "model_7.onnx").write_bytes((checkpoint / "model_7.onnx").read_bytes())
    with pytest.raises(ValueError, match="not one model"):
        load_policy(str(tmp_path / "model_7.pt"))


def test_a_checkpoint_of_another_task_is_refused_before_the_env_is_built(checkpoint, tmp_path):
    onnx = tmp_path / "model_1.onnx"
    onnx.write_bytes((checkpoint / "model_7.onnx").read_bytes())
    (tmp_path / "model_1.onnx.json").write_text(json.dumps({"task": TEN_HZ}))
    with pytest.raises(ValueError, match="was trained on"):
        bar.run_arm(Arm(FULL, str(onnx), num_envs=2))


# a run --------------------------------------------------------------------------------------------------------------------------------


def test_a_short_run_counts_steps_ticks_and_guard_ticks(walker_path, checkpoint):
    steps = 20
    hold1 = bar.run_arm(Arm(FULL, str(checkpoint / "model_7.pt"), num_envs=4, seed=3), max_steps=steps)
    hold5 = bar.run_arm(Arm(FULL, str(checkpoint / "model_7.onnx"), hold=N, guards=True, num_envs=4, seed=3), max_steps=steps)
    assert hold1["scene_hash"] == hold5["scene_hash"]
    assert hold1["arm"]["policy_sha256"] != hold5["arm"]["policy_sha256"] and hold1["arm"]["backend"] == hold5["arm"]["backend"] == "torch"
    for r in hold1["envs"]:
        if r["unfinished"]:
            assert r["steps"] == steps and r["ticks"] == steps and r["guard_share"] == 0.0
    for r in hold5["envs"]:
        if r["unfinished"]:
            assert r["ticks"] == math.ceil(steps / N) and 0.0 <= r["guard_share"] <= 1.0
    assert hold5["arm"]["resolved"]["period_walker_steps"] == N and hold5["arm"]["guards"] is True
    assert hold1["summary"]["n"] == 4 and all(0.0 <= r["under_floor_share"] <= 1.0 for r in hold1["envs"])


def test_a_zero_arm_into_a_wall_collides_and_the_goal_is_not_reached(walker_path):
    """OneWall puts a wall 0.6 to 1.0 m ahead with the goal beyond it: a request passed straight through walks into it."""
    result = bar.run_arm(Arm(ONE_WALL, num_envs=4, seed=1), max_steps=500)
    envs = result["envs"]
    assert any(r["collided"] for r in envs), [r["final_goal_dist"] for r in envs]
    for r in envs:
        assert r["min_goal_dist"] <= r["final_goal_dist"] and r["min_goal_dist"] <= r["start_goal_dist"], r
        if not r["reached"]:  # a cut run leaves rows past its last step unwritten; they must not count as distance 0
            assert r["min_goal_dist"] > 0.19 and r["closed_fraction"] < 1.0, r
        assert not (r["reached"] and r["collided"])
        assert r["collided"] <= (not r["unfinished"])
        assert r["min_clearance"] < r["start_goal_dist"]
        if r["collided"]:
            assert not r["timed_out"] and r["steps"] < 500


def test_a_zero_arm_in_the_open_over_a_whole_episode_times_out_and_reached_agrees_with_the_distance(walker_path):
    """The positive control for `reached` and `timed_out`: no obstacle in the way, a full 20 s episode. The walker is slower than the
    request (docs/CHECKS.md C3), so a short run stops 0.5 to 1 m short; `reached`, read from the goal reward, must agree with the distance."""
    def open_field(cfg):
        cfg.events["obstacle_field"].params["layout"] = "open"
        cfg.commands["twist"].speed_range = (0.35, 0.35)

    result = bar.run_arm(Arm(FULL, num_envs=4, seed=2), edit=open_field)
    assert [r["reached_in_train_s"] for r in result["envs"]] == [r["reached"] for r in result["envs"]]
    for r in result["envs"]:
        assert r["timed_out"] and not (r["collided"] or r["fell"] or r["unfinished"] or r["stand_still"]) and r["steps"] == 1000, r
        assert r["start_goal_dist"] == pytest.approx(2.6, abs=0.3)
        assert r["final_goal_dist"] <= 0.25 if r["reached"] else r["final_goal_dist"] > 0.19, r
        assert not (r["reached"] and r["no_progress"]), r
    assert result["summary"]["reached"] >= 1, result["summary"]


def test_the_brake_arm_never_arrives_and_stands(walker_path):
    """The harness's own negative control: full brake every tick, in the open field where the zero arm arrives."""
    def open_field(cfg):
        cfg.events["obstacle_field"].params["layout"] = "open"
        cfg.commands["twist"].speed_range = (0.35, 0.35)

    result = bar.run_arm(Arm(FULL, bar.BRAKE, num_envs=4, seed=2), max_steps=400, edit=open_field)
    assert result["arm"]["backend"] == bar.BRAKE and result["arm"]["policy_sha256"] is None
    for r in result["envs"]:
        assert not r["reached"] and r["stand_still"] and r["under_floor_share"] == 0.0, r


def test_a_traced_environment_records_every_step_and_the_brake_sends_no_forward_speed(walker_path):
    """`trace` records what the walker was sent and how the body moved, step by step, for the named environments only."""
    result = bar.run_arm(Arm(FULL, bar.BRAKE, num_envs=3, seed=2, trace=[2, 0]), max_steps=60)
    assert result["arm"]["trace"] == [2, 0] and sorted(result["trace"]) == ["0", "2"]
    for env_id, tr in result["trace"].items():
        assert set(bar.TRACE_FIELDS) <= set(tr) and tr["step"] == list(range(1, 61)), env_id
        assert all(len(tr[f]) == 60 for f in bar.TRACE_FIELDS)
        assert len(tr["sent"][0]) == 3 and len(tr["xy"][0]) == 2
        assert all(row[0] <= 0.0 for row in tr["sent"]), "a full brake sent a forward speed"
    with pytest.raises(ValueError, match="trace names environment 5"):
        bar.run_arm(Arm(FULL, bar.BRAKE, num_envs=3, trace=[5]), max_steps=2)


def test_the_stand_arm_sends_the_walker_exactly_zero_from_the_first_step(walker_path):
    """`stand`: (0, 0, 0) at the walker on every step, turn included, whatever the request (the brake still steers)."""
    result = bar.run_arm(Arm(FULL, bar.STAND, num_envs=3, seed=2, trace=[0, 1, 2]), max_steps=120)
    assert result["arm"]["backend"] == bar.STAND and result["arm"]["policy_sha256"] is None
    for env_id, tr in result["trace"].items():
        assert any(abs(r[2]) > 0 or r[0] > 0 for r in tr["requested"]), f"{env_id}: no request to refuse"
        assert all(r == [0.0, 0.0, 0.0] for r in tr["sent"]), env_id


def test_room_puts_walls_round_the_scene_and_only_that(walker_path):
    base, room = arm_options(Arm(FULL)), arm_options(Arm(FULL, room=True))
    assert room.room and not base.room and replace(room, room=False) == base
    env = build_env(Arm(FULL, room=True, num_envs=2, seed=1))
    try:
        from microduck_nav.obstacles import room_slot_names

        assert set(room_slot_names()) <= set(env.scene.entities)
    finally:
        env.close()


def test_a_longer_episode_keeps_the_scene_and_its_first_20_s_give_the_training_verdict(walker_path):
    """`episode_s` only moves the time limit: the same draws, and the 20 s verdict read from a 60 s run is the 20 s run's `reached`."""
    def open_field(cfg):
        cfg.events["obstacle_field"].params["layout"] = "open"
        cfg.commands["twist"].speed_range = (0.25, 0.25)  # 2.4 m at the walker's 46 % takes about 21 s: past 20 s, inside 60 s

    short = bar.run_arm(Arm(FULL, num_envs=4, seed=2), edit=open_field)
    long = bar.run_arm(Arm(FULL, num_envs=4, seed=2, episode_s=60.0), edit=open_field)
    assert long["scene_hash"] == short["scene_hash"] and long["arm"]["episode_s"] == 60.0
    assert [r["reached_in_train_s"] for r in long["envs"]] == [r["reached"] for r in short["envs"]]
    for s, r in zip(short["envs"], long["envs"]):
        assert r["reached"] >= s["reached"] and not r["unfinished"], r
        if r["reached"]:
            assert r["arrived_s"] <= r["time_s"] and r["revoked_s"] is None
        if s["reached"]:
            assert r["arrived_s"] <= 20.0
    assert long["summary"]["reached"] > short["summary"]["reached"], "the check is vacuous: 60 s reached no more than 20 s"
    with pytest.raises(ValueError, match="episode_s differs"):
        compare(short, long)


# the comparison -----------------------------------------------------------------------------------------------------------------------


def test_the_exact_sign_test():
    assert exact_sign_test(0, 0) == 1.0
    assert exact_sign_test(5, 0) == pytest.approx(2 / 32)
    assert exact_sign_test(3, 3) == 1.0
    assert exact_sign_test(10, 2) == pytest.approx(158 / 4096)
    assert exact_sign_test(2, 10) == exact_sign_test(10, 2)
    assert exact_sign_test(300, 200) == pytest.approx(2 * sum(math.comb(500, k) for k in range(201)) / 2**500)


def fake(reached, seed=0, hash_="h"):
    envs = [
        {"env": i, "reached": r, "collided": not r, "fell": False, "timed_out": False, "stand_still": False, "no_progress": False}
        for i, r in enumerate(reached)
    ]
    summary = {k: sum(e[k] for e in envs) for k in bar.OUTCOMES if k in envs[0]}
    summary.update({k: 0 for k in bar.OUTCOMES if k not in summary})
    return {"schema": bar.SCHEMA, "arm": {"seed": seed, "num_envs": len(envs)}, "scene_hash": hash_, "summary": summary, "envs": envs}


def test_compare_counts_the_discordant_pairs_and_refuses_unpaired_arms():
    a, b = fake([1, 1, 1, 1, 0, 0, 1, 0]), fake([1, 0, 0, 0, 0, 1, 1, 0])
    result = compare(a, b)
    assert result["discordant"]["reached"] == {"a_only": 3, "b_only": 1}
    assert result["discordant"]["collided"] == {"a_only": 1, "b_only": 3}
    assert result["reached_p"] == pytest.approx(exact_sign_test(3, 1))
    with pytest.raises(ValueError, match="scene draws differ"):
        compare(a, fake([1] * 8, hash_="other"))
    with pytest.raises(ValueError, match="seed differs"):
        compare(a, fake([1] * 8, seed=1))
    with pytest.raises(ValueError, match="num_envs differs"):
        compare(a, fake([1] * 4))


def test_git_state_is_dirty_for_a_changed_tracked_file_not_for_the_runs_own_untracked_output(tmp_path):
    """The DGX checkout of noise_check (2026-11-30) had an empty `git diff` and only logs/ and MUJOCO_LOG.TXT untracked, yet said dirty."""
    git = lambda *a: subprocess.run(["git", "-C", str(tmp_path), *a], check=True, capture_output=True)
    git("init", "-q")
    (tmp_path / "a.py").write_text("x = 1\n")
    git("add", "a.py")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "a")
    (tmp_path / "MUJOCO_LOG.TXT").write_text("warning\n")
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "out.json").write_text("{}")
    assert bar.git_state(tmp_path)["dirty"] is False
    (tmp_path / "a.py").write_text("x = 2\n")
    assert bar.git_state(tmp_path)["dirty"] is True


def test_draws_records_every_environments_randomised_values_that_differ_between_environments(walker_path):
    """`draws` (step 2b+, docs/wip/LEARNING-ARC-PLAN.md in robotics-lab): the per-environment draws, to compare the environments the
    walker walks in under a zero command with those it stands in. Only the entries that differ between environments are kept."""
    result = bar.run_arm(Arm(FULL, bar.STAND, num_envs=4, seed=2, draws=True), max_steps=2)
    d = result["draws"]
    assert result["arm"]["draws"] is True and {"model", "encoder_bias", "joint_pos", "start"} <= set(d)
    assert d["model"], "no randomised model field was recorded"
    for name, f in [*d["model"].items(), ("encoder_bias", d["encoder_bias"]), ("joint_pos", d["joint_pos"])]:
        assert len(f["values"]) == 4 and all(len(row) == len(f["index"]) for row in f["values"]), name
        for j in range(len(f["index"])):
            assert len({row[j] for row in f["values"]}) > 1, f"{name}[{f['index'][j]}] does not vary but was kept"
    assert "draws" not in bar.run_arm(Arm(FULL, bar.STAND, num_envs=2, seed=2), max_steps=1)
