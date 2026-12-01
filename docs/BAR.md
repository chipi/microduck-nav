# The training-scene test (code name `bar`): measuring navigation policies in the training scenes

Formerly "the recipe bar" (renamed 2026-12-01 by the operator). The code, the `bar` and `bar-batch` commands, `plans/bar/` and
the run folders keep the code name `bar`. It measures a policy in the scenes it was trained in, not the lab's: on 2026-12-01 its
ranking of trained lines disagreed with the lab's (robotics-lab `docs/wip/LEARNING-ARC-PLAN.md`, G2a), so it checks a change
against its own parent and does not choose between lines.

`src/microduck_nav/bar.py` runs trained navigation policies, and a zero-residual arm, over many paired episodes of a training task under
chosen deployment conditions. It answers three questions: which of two checkpoints or arms does better (paired, same scenes); how a policy
compares with passing the requested command straight through, with and without the navigator's guards; and what a 50 Hz-trained model does
when robotics-lab's navigator runs it at its 0.1 s tick. It is a measurement tool: it trains nothing and changes no task's behaviour.

## An arm

| Field | Values | Meaning |
| --- | --- | --- |
| `task` | a navigation task id | the task the policy was trained on: it decides the observation layout and `policy_decimation` |
| `policy` | `model_N.onnx`, `model_N.pt`, `zero`, `brake` or `stand` | `zero` is a zero residual action: the request, limited and slewed like any other; `brake` is (-1, 0, 0) every tick, forward speed to zero, but the yaw request still steers (step 2's brake arm arrived once that way); `stand` sends the walker exactly (0, 0, 0) on every step (the residual's bounds zeroed), the stand control |
| `room` | none or true | true puts M2d's four walls round every scene (`NavOptions.room`, `docs/M2D.md`): far walls as in the lab's rooms; scenes differ from the open ones, so room arms pair only with room arms |
| `trace` | none or a list of environment ids | records every walker step of those environments in the result's `trace`: the policy's raw action, the request, what the walker was sent (after the residual and the guards), the body's velocity, yaw rate, position, yaw, goal distance, clearance and guard events; for diagnosing one episode (the brake's arrival, 2026-11-30); a 60 s episode is 3000 rows per environment |
| `draws` | `false` or `true` | records every environment's randomised values after its reset in the result's `draws`: the model fields mjlab expanded per environment (friction, mass and inertia, centres of mass, joint friction, armature), the encoder bias, the joints' reset positions and the start pose, only the entries that differ between environments; about 3.6 KB per environment; to compare the environments the walker walks in under a zero command with those it stands in (robotics-lab `docs/wip/LEARNING-ARC-PLAN.md`, step 2b+) |
| `hold` | 1 or 5 | walker steps one command is held for (below); 5 needs a 50 Hz-trained task |
| `lateral` | `trained` or 0 | the task's lateral limit, or none (the navigator sends no lateral velocity) |
| `guards` | `trained`, `on`, `off` | the navigator's reflex and cliff stop between the command and the walker (`guards.py`); `trained` is the task's own setting |
| `num_envs`, `seed` | | environments (one episode each) and the seed of the scene draws |
| `episode_s` | none or seconds | the episode's time limit; none keeps the task's own (`NavOptions.episode_s`: 20 s, 60 s for M2g's `Mjlab-Nav-10Hz-Long-MicroDuck`). Eval only (below) |

### `episode_s`: a longer time limit, eval only

At 20 s the training scenes rarely end in an arrival, whatever the policy: the destination is 2.6 m away (`layouts.py:56`), the request is
0.2 to 0.35 m/s scaled by the heading error and by `min(1, d/0.5)` near the goal (`commands.py:35, 128`), the residual can only lower it,
and Pollen's walker moves at about 46 % of the request and not below 0.2 m/s (`docs/CHECKS.md` C3). A straight 2.4 m then takes 15 to
26 s. Training's own `Episode_Reward/goal_arrival` puts arrivals at 2 to 5 % of episodes in M2a, M2e and M2f (30 per arrival in the
episode sum, logged over 20 s). `episode_s` moves only `cfg.episode_length_s`: nothing else in the env reads the episode length (the
`time_out` term and the reward logger's normaliser in mjlab; no curriculum, interval event or command timer here), so the scene draws
are the same (`scene_hash`) and the first 1000 steps are the 20 s run's. `reached_in_train_s` reads the 20 s verdict from a longer run;
`tests/test_bar.py` checks it env by env against a 20 s run. A reached episode is not ended by the arrival: the request goes to zero and
it stands until `time_out`, so it is also `timed_out`; `reached` takes precedence when reading the outcomes.

The env is the task's play env (`make_nav_env_cfg(TASK_OPTIONS[task] + overrides, play=True)`, the same cfg `load_env_cfg(task, play=True)`
gives with no override; `tests/test_bar.py` diffs the two for every task). Play means the start yaw is 0 and there are no pushes
(`env_cfg.py`, `if play`), as in `replay.py`. The walker is Pollen's (`MICRODUCK_WALKER_ONNX` or `~/.cache/duck-sim/policies/current/velstand.onnx`).

### `hold`: the deploy-only option `NavOptions.deploy_hold`

`policy_decimation` (`docs/M2.md`) does two things: it holds the action for N walker steps and it switches the observation to the per-tick
history. `deploy_hold` (`action.py`, `env_cfg.py`) does only the first. The action term takes an action and forms the command (residual, limits,
slew, stale-frame and zero-request stops, guards) every `deploy_hold` walker steps, holds it in between, and the residual's slew step is
`step_dt * deploy_hold` = 0.1 s, as `ResidualCommand(dt = tick_s)` in the navigator. The history, the `joint_vel` lag, the previous-action slot
stay as `policy_decimation` 1 makes them: what a model trained at 50 Hz reads when robotics-lab's navigator, which ticks at 10 Hz, runs it with
`MODEL_STEP_S` unchanged. It needs `policy_decimation` 1 (a `ValueError` otherwise), defaults to 1, and with 1 the action term is the one every
task had (`tests/test_bar.py`: the command equals an every-step `ResidualCommand` step by step; `tests/test_m2ef_one_change.py` unchanged).
Rewards and terminations run every walker step.

The harness queries the policy when `nav.at_tick` (every `period` walker steps, `period` = `policy_decimation` or `deploy_hold`) and passes the
same action on the steps between, so the model's previous-action slot reads its last output as it does at the navigator. A 10 Hz-trained task
(`policy_decimation` 5) is queried at its ticks, as `ActionRepeatVecEnv` does in training.

## Pairing

Each environment runs one episode: the first after the initial `env.reset()`. Everything after its first termination or truncation is ignored.
With the same `seed` and `num_envs` environment i draws the same obstacles, start pose, goal and speed request in every arm, whatever the
policy, `hold`, `lateral`, `guards` or rate (`tests/test_bar.py` compares them across 50 Hz and 10 Hz tasks and the overrides; M2a, M2e, M2f
draw bit-identically, `docs/M2EF.md`). `scene_hash` is the SHA-256 of those draws (`bar.py` `scene_snapshot`, `scene_hash`); `bar compare`
refuses arms whose hash, seed or `num_envs` differ. After the first step the arms diverge (their sensor noise, the walker's response); only
the scene is shared. A room task and a non-room task, or a pool task and an NVIDIA-layout task, do not share a scene and are refused.

## Outcomes, one record per environment

mjlab resets a finished environment inside `step` (`manager_based_rl_env.py`, the reset block after the reward compute), so its pose after the
step that ended it is the next episode's. The termination and reward buffers keep that step's values, so the flags and `reached` are read from
them; positions, clearance, the command and guard flag are read after each step an episode is still running, so for a finished episode they are
those of the step before its last. That step is also not counted in the shares.

| Field | Definition | Source |
| --- | --- | --- |
| `reached` | the goal-arrival reward paid and not revoked: a safe entry within `destination_tolerance` 0.2 m of the destination (planar), where safe is not terminated and not out of the field, revoked by a later termination. Tracked from the reward's own event (+) and revoke (-) in `reward_manager._step_reward`, so it is the training's definition, not a copy | `rewards.py:87-110` (`NavigationGoalArrival`), `commands.py:38` (tolerance), `bar.py:305-306` |
| `collided` | `obstacle_collision` terminated the episode: any robot part touching an obstacle with more than 0.1 N in a physics step | `terminations.py:27-29`, `env_cfg.py:262-266` |
| `fell` | `fell_over` terminated it (Pollen's term) | `env_cfg.py:260` |
| `timed_out` | the `time_out` truncation: the task's episode (20 s, 1000 walker steps; 60 s for M2g), or `episode_s` | `env_cfg.py`, `episode_length_s = opts.episode_s` |
| `arrived_s`, `revoked_s` | time of the arrival event and of its revoke, none if there was none | `bar.py` |
| `reached_in_train_s` | arrived by the task's training episode (20 s; 60 s for M2g, where it equals `reached` at `episode_s` 60) and not revoked by then: read from this run; not comparable across tasks with different episodes, use `arrived_s` | `bar.py` `train_episode_s` |
| `goal_dist_in_train_s` | the goal distance at the training episode's end (20 s; 60 s for M2g), or at the end of an episode that ended sooner | `bar.py` |
| `min_goal_dist` | the smallest goal distance over the episode | `bar.py` |
| `closed_fraction` | (`start_goal_dist` - `min_goal_dist`) / (`start_goal_dist` - 0.2), clipped to [0, 1]: 1 at the arrival distance | `bar.py` |
| `out_of_field` | `field_boundary` truncated it: more than 5 m from the environment origin (a truncation, not a collision; it revokes a paid arrival) | `terminations.py:32-35`, `env_cfg.py:267` |
| `other_terminated` | terminated by something else (`nan_state`) | `env_cfg.py:261` |
| `unfinished` | still running when `--max-steps` stopped the run; none of the outcome flags is its (always false without `--max-steps`) | `bar.py` |
| `steps`, `time_s` | walker steps of the episode including the one that ended it; `steps * 0.02` | `bar.py:336` |
| `start_goal_dist` | planar distance start to destination (the destination is fixed for the episode: `resampling_time_range` 1e6) | `commands.py:34` |
| `final_goal_dist` | planar distance to the destination at the last step the episode was running | `bar.py:311, 326` |
| `min_clearance` | smallest signed planar obstacle clearance over the episode, with the reward's maths and robot radius 0.12 (`nav_math.obstacle_clearances`, all the field's slots incl. a room's walls) | `nav_math.py:39`, `bar.py:314` |
| `stand_still` | the pose never got 0.10 m (planar) from where it started | robotics-lab `.claude/skills/challenge-batch/scripts/batch_scores.py:40, 78, 92` (`STAND_M`, `reach < STAND_M`), `bar.py:44, 312, 338` |
| `no_progress` | ended without reaching, and the goal distance fell by less than 0.05 m over the last 5 s of the episode (its whole length if shorter). This harness's own definition; robotics-lab's stall is 0.10 m in 15 s on a planned path (`run.py:48-49`) | `bar.py:45-46, 327, 339` |
| `under_floor_share` | share of the episode's walker steps whose command sent to the walker has 0 < vx < 0.2 m/s: Pollen's walker does not walk below 0.2 m/s | `commands.py` docstring, `docs/CHECKS.md` C3; `bar.py:47, 316` |
| `guard_share` | share of policy ticks at which a guard (reflex or cliff stop) changed the command; 0 when guards are off | `action.py` `guard_event`, `guards.py`; `bar.py:317-319` |
| `ticks` | policy ticks of the episode (one per `period` walker steps) | `bar.py:317` |

`collided`, `fell` and `out_of_field` are not exclusive in principle (two terminations can fire in one step): each flag is its own termination's, none is cleared by another.

The per-arm summary has the count and rate of each outcome, the mean `time_s` (and of the `reached` ones), the mean `min_clearance`,
`final_goal_dist`, `under_floor_share` and `guard_share`. The JSON also holds the raw per-env records, the arm's full configuration (task,
checkpoint path and SHA-256, `hold`, `lateral`, `guards`, what they resolved to, seed, `num_envs`, device, the policy backend, the walker's
SHA-256, the microduck-nav commit and a dirty flag) and `scene_hash`.

## The policy

`.pt` actors run in torch, batched, as the ONNX export computes them (rsl_rl `as_onnx`: the normaliser, the MLP, the Beta head's mean). Given a
`.onnx`, the `.pt` beside it is used if there is one, after both agree on a probe batch to 1e-4 (else the run stops: they are not one model);
without a `.pt`, onnxruntime runs it (the runner exports a static batch of 1, so row by row). `--backend torch|onnx` forces one. A checkpoint
whose `model_N.onnx.json` names another task than `--task` is refused (`--allow-task-mismatch`).
`tests/test_bar.py` checks the batched torch output against onnxruntime row by row to 1e-5 on a freshly exported random actor with a non-trivial
normaliser.

## Command line

```bash
export MICRODUCK_WALKER_ONNX=~/.cache/duck-sim/policies/current/velstand.onnx
python -m microduck_nav.bar run --task Mjlab-Nav-MicroDuck --policy zero --hold 5 --lateral 0 --guards on --num-envs 512 --seed 0 --out zero_h5.json
python -m microduck_nav.bar run --task Mjlab-Nav-MicroDuck --policy runs/m2a/2026-11-26_16-15-00/model_1499.onnx --hold 5 --lateral 0 --guards on --num-envs 512 --seed 0 --out m2a_h5.json
python -m microduck_nav.bar compare zero_h5.json m2a_h5.json
```

`bar run` (the `bar` console script after `uv sync`) takes `--task`, `--policy`, `--hold 1|5` (default 1), `--lateral trained|0` (default
`trained`), `--guards trained|on|off` (default `trained`), `--episode-s` (default the task's own episode), `--num-envs`, `--seed`, `--device`, `--backend`, `--max-steps` (smoke runs only),
`--allow-task-mismatch`, `--out`. It prints the arm's table row. `bar compare a.json b.json` prints both rows, the outcome counts, the discordant
pairs (A only, B only) for `reached`, `reached_in_train_s`, `collided`, `fell`, `timed_out`, `stand_still`, `no_progress`, and an exact two-sided McNemar test on
`reached`: the discordant pairs split 50/50 under no difference, so p = min(1, 2 P(Binomial(n, 1/2) <= min(a, b))), computed in integers
(`bar.py` `exact_sign_test`; no scipy). It exits 2 and refuses when the arms are not paired or their `episode_s` differs.

## On the DGX: `bar-batch`

`bar-batch <plan>` runs a committed plan (`plans/bar/<plan>.json`: named arms, each with its task, checkpoint, conditions, `num_envs`,
`seed`, `episode_s`) one arm after another, each in its own spawned process unless the plan says `"one_process": true` (step 2's way,
kept to test whether an arm's place in a long process changes its outcome) (the 23rd arm of step 2 ran out of device memory in one long
process, 2026-11-30), on CUDA when there is one. It fits the DGX training stack as an entry
(agentic-ai-homelab `infra/robotics/microduck/docker-compose.yml` runs `uv run <entry> <task> --env.scene.num-envs N --agent.logger L
<args>`): `ROBOTICS_TRAIN_ENTRY=bar-batch`, `ROBOTICS_TASK=<plan>`; the two flags are accepted and not used. A checkpoint is named by its
path in the checkout (`logs/rsl_rl/<experiment>/<run>/model_N.onnx`, where training left it) and its sha256, taken from the local copy the
plan was written from; every hash is checked before the first arm runs, and a mismatch or a missing file refuses the whole plan (exit 2).
Each arm's result is written whole to `logs/bar/<plan>/<arm>.json` when it ends; a rerun skips the arms already there, so a run cut by the
stack's timeout resumes. `tests/test_bar_batch.py` covers the refusal, the resume and the stack's arguments, and checks the committed
plans' hashes against `/work/microduck-nav-runs` where the copies are present.

The GPU path ran on the DGX on 2026-11-30 (step 2: 27 arms at `d4e812d` and `0d65b35`, `/work/microduck-nav-runs/bar/step2-rerun/`); this
workstation has no GPU, so the tests cover the CPU path only. The scene draws on CUDA are not the CPU's (another generator), so CPU and
GPU arms are never paired with each other, and a plan's `check_*` arms repeat a CPU run on the device to compare outcome rates. The GPU is
not deterministic: two runs of one arm differ in every trajectory and in the outcome of 28 of 2048 environments (the brake arm,
robotics-evals R5-PREREGISTRATION section 13), so a rerun is not a replica.

## Cost

CPU, this workstation (32 cores, no GPU), zero arm on `Mjlab-Nav-MicroDuck`, smoke figures only:

| Run | Wall |
| --- | --- |
| 32 envs, full 1000 steps, zero arm | 236 s |
| 32 envs, full 1000 steps, `model_200.onnx` of m2a | 226 s |
| 128 envs, 50 steps | 38 s |
| 512 envs, 50 steps | 149 s |

Setup (env build, kernel load) is about 10 s of each. The per-step cost at 128 and 512 envs is about 0.6 s and 2.7 s, so 512 envs for 1000
steps is estimated at about 45 minutes per arm; it was not run. Only about 1.3 to 3 cores were busy in these runs, so several arms as separate
processes would probably overlap; not measured. A 10 Hz-trained task costs the same per walker step. At 60 s (`episode_s`, 3000 steps)
the same per-step figure gives about 2.3 h per 512-env arm, also not run.

## Not covered

- Not a result: nothing here says any checkpoint is better. The runs above were 32 envs of two arms, for timing; the one trained arm is an
  early (iteration 200 of 1500) checkpoint.
- The reward manager's `_step_reward` is a private attribute of mjlab 1.3.0; `reached` depends on it and on the term being named `goal_arrival`.
- The last walker step of an episode is not in the pose, clearance, `under_floor_share` or guard figures (the env resets it away). The error is
  at most one step (0.02 s, about 7 mm); a collision's deepest penetration can be in that step, so `min_clearance` of a collided episode is
  the clearance one step before contact.
- `min_clearance` and the goal distance are planar from the trunk's root; a part of the robot nearer than its 0.12 m radius is not seen.
- `no_progress`'s 5 s and 0.05 m are this harness's choice, not robotics-lab's scorer; `stand_still` is robotics-lab's rule on the sim pose, not
  a run of its scorer. Neither was validated against a navigator log.
- Play env: start yaw 0, no pushes (the training task draws the yaw over a full circle and pushes every 5 to 10 s). A scene that depends on
  the heading, such as `ring`, is therefore not the training's distribution.
- `hold` 5 is the navigator's tick, not its latency: command and observation are formed at the same instant, the walker still sees 50 Hz
  proprioception, and the navigator's transport and compute delays are not modelled. The observation of a 50 Hz-trained model keeps its 0.02 s
  history spacing, which is what `MODEL_STEP_S` does at the navigator today.
- `lateral` 0 changes the residual's bound only; a model trained with lateral still sees its lateral output in the previous-action slot.
- `guards` on a task not trained with them adds the guard layer and its intervention reward term to the env (the reward is not read here).
  The guards are the training's port of the navigator's reflex and cliff stop (`guards.py`, "Not here"), not the navigator itself.
- The scene is shared between arms, nothing else: after the first step arms differ in sensor noise draws. Pairing removes scene variance, not
  the walker's and the sensor's own randomness, so a re-run at another seed can move a verdict; the sign test counts discordant scenes only.
- One episode per environment, so `num_envs` is the sample size; 512 envs gives a 95 % half-width of about 4 percentage points on a rate near 50 %,
  and the exact test needs enough discordant pairs to reach small p.
- The GPU path is not covered by the tests (no GPU here); it ran once, on the DGX (above).
- The pool task (`Mjlab-Nav-Ours-MicroDuck`) and the room task are accepted by the harness and covered only by the env-cfg diff test and the
  scene draws of the 50 Hz and deploy tasks; no episode was run on them.
