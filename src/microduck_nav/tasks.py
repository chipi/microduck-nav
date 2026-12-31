"""Registers the navigation tasks with mjlab, the way Pollen's tasks.__init__ does (entry point mjlab.tasks)."""

from mjlab.tasks.registry import register_mjlab_task

from microduck_nav.env_cfg import NavOptions, make_nav_env_cfg
from microduck_nav.rl_cfg import NavOnPolicyRunner, make_rl_cfg

FULL = "Mjlab-Nav-MicroDuck"
ONE_WALL = "Mjlab-Nav-OneWall-MicroDuck"
DEPLOY = "Mjlab-Nav-Deploy-MicroDuck"
OURS = "Mjlab-Nav-Ours-MicroDuck"
DEPLOY_ROOM = "Mjlab-Nav-Deploy-Room-MicroDuck"
TEN_HZ = "Mjlab-Nav-10Hz-MicroDuck"
NO_LATERAL = "Mjlab-Nav-NoLateral-MicroDuck"
LIFT = "Mjlab-Nav-Lift-MicroDuck"
TEN_HZ_LONG = "Mjlab-Nav-10Hz-Long-MicroDuck"

# Milestone M1: one wall across the approach, no impairments.
_ONE_WALL = NavOptions(layout="one_wall", impairments=False)
# Trained as robotics-lab's duck navigator runs it: the model is asked at 10 Hz (a 0.1 s tick, five walker steps) and no lateral
# velocity is sent. Layouts and impairments are the full task's.
DEPLOY_DECIMATION = 5
_DEPLOY = NavOptions(policy_decimation=DEPLOY_DECIMATION, lateral_limit=0.0)
# R7 (docs/R7.md): the deploy task trained on our own challenge families (a lab-scenarios pool, one family held out) with the navigator's
# reflex and cliff stop in the loop and a cost for each time one fires.
_OURS = NavOptions(policy_decimation=DEPLOY_DECIMATION, lateral_limit=0.0, pool=True, holdout_family="doorway", guards=True)

# M2d (docs/M2D.md): the deploy task with a room round each scene: the far walls the navigator's rooms have and the open training fields do not.
_DEPLOY_ROOM = NavOptions(policy_decimation=DEPLOY_DECIMATION, lateral_limit=0.0, room=True)

# M2e and M2f (docs/M2EF.md) split the deploy task's two changes against the full task, one each: the rate only, and the lateral only.
_TEN_HZ = NavOptions(policy_decimation=DEPLOY_DECIMATION)
_NO_LATERAL = NavOptions(lateral_limit=0.0)
_TEN_HZ_LONG = NavOptions(policy_decimation=DEPLOY_DECIMATION, episode_s=60.0)
# M2h: the full task with the lab's lift of slow speeds: the walker does not walk under 0.2 m/s, so a slower forward command reaches it as 0.2 (robotics-lab
# `floor`, driven 2026-12-31). The policy still reads its own command.
_LIFT = NavOptions(lift_slow=0.2)

TASK_OPTIONS: dict[str, NavOptions] = {}  # what each task id fixes, for bar.py to rebuild a task's env with a deployment condition changed

for _task, _opts, _name in (
    (FULL, NavOptions(), "microduck_nav"),
    (ONE_WALL, _ONE_WALL, "microduck_nav_one_wall"),
    (DEPLOY, _DEPLOY, "microduck_nav_deploy"),
    (OURS, _OURS, "microduck_nav_ours"),
    (DEPLOY_ROOM, _DEPLOY_ROOM, "microduck_nav_deploy_room"),
    (TEN_HZ, _TEN_HZ, "microduck_nav_10hz"),
    (NO_LATERAL, _NO_LATERAL, "microduck_nav_nolateral"),
    (TEN_HZ_LONG, _TEN_HZ_LONG, "microduck_nav_10hz_long"),
    (LIFT, _LIFT, "microduck_nav_lift"),
):
    TASK_OPTIONS[_task] = _opts
    register_mjlab_task(
        task_id=_task,
        env_cfg=make_nav_env_cfg(_opts),
        play_env_cfg=make_nav_env_cfg(_opts, play=True),
        rl_cfg=make_rl_cfg(_name, _opts.policy_decimation),
        runner_cls=NavOnPolicyRunner,
    )
