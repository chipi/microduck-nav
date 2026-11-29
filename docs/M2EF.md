# Milestones M2e and M2f: M2b's two changes, one each

M2b (`Mjlab-Nav-Deploy-MicroDuck`, `docs/M2.md`) differs from M2a (`Mjlab-Nav-MicroDuck`) in two things at once: the policy rate (10 Hz, not 50 Hz) and the lateral
residual (none, not 0.12 m/s). M2b scored 10/40 on avoidance_v2 where M2a scored 21/40; with two changes in the arm the gap cannot be assigned to either.
M2e and M2f change one each against M2a, so the four make a 2x2:

| | lateral 0.12 m/s | no lateral |
| --- | --- | --- |
| **50 Hz** | M2a `Mjlab-Nav-MicroDuck` (`microduck_nav`) | **M2f** `Mjlab-Nav-NoLateral-MicroDuck` (`microduck_nav_nolateral`) |
| **10 Hz** | **M2e** `Mjlab-Nav-10Hz-MicroDuck` (`microduck_nav_10hz`) | M2b `Mjlab-Nav-Deploy-MicroDuck` (`microduck_nav_deploy`) |

- **M2e, the rate only:** `NavOptions(policy_decimation=DEPLOY_DECIMATION)`. The lateral limit stays 0.12.
- **M2f, the lateral only:** `NavOptions(lateral_limit=0.0)`. 50 Hz as M2a.

## What differs from M2a (complete)

Found by a recursive diff of the registered env cfgs and rl cfgs (`tests/cfg_diff.py`, used by `tests/test_m2ef_one_change.py`); any other difference fails the test with its path.

**M2f** (env cfg, 1 field; rl cfg, none but the experiment name):

1. `actions['nav'].limits[1]`: 0.12 -> 0.0. (`NavOptions.lateral_limit` is the same edit, one level up.)
2. The ONNX metadata: `task` = `Mjlab-Nav-NoLateral-MicroDuck`, `lateral_limit` = 0.0 (`policy_step_s` stays 0.02).
3. `experiment_name`: `microduck_nav_nolateral` (a log directory, not a training setting).

**M2e** (env cfg, 8 fields, all from `policy_decimation` 1 -> 5, the same ones by which M2b differs from M2f; rl cfg, gamma):

1. `actions['nav'].policy_decimation`: 1 -> 5 (the action is held for five walker steps).
2. `observations['policy'].terms['actions'].func` and 3. `observations['critic'].terms['actions'].func`: `last_action` -> `held_action`.
4. `observations['policy'].terms['joint_vel'].delay_min_lag` and 5. `.delay_max_lag`: 1 -> 5 (the lag of the navigator's previous tick).
6. `observations['tof'].history_length`: 10 -> None (the history is kept one entry per tick by the terms below, not by mjlab's per-step history).
7. `observations['tof'].terms['ranges_and_validity'].func` and 8. `['age'].func`: `tof_ranges_and_validity`, `tof_age` -> `tof_ranges_history`, `tof_age_history`.
9. rl cfg `algorithm.gamma`: 0.998 -> 0.998**5 = 0.99004 (the same discount per second).
10. At run time, `NavOnPolicyRunner` wraps the env in `ActionRepeatVecEnv(env, 5)` (one PPO transition per policy action); `policy_step_s` in the ONNX metadata is 0.1.
11. `experiment_name`: `microduck_nav_10hz`.

The lateral limit (0.12), layouts, impairments, rewards and weights, terminations, 20 s episodes and the walker (0.02 s steps) are M2a's in both.
`tests/test_m2ef_one_change.py` also proves the 2x2 closes: M2b against M2f and M2e against M2a differ in exactly these fields, and M2b against M2e and M2f against M2a in exactly the lateral limit.

## Same draws

For seed 5, 3 resets x 64 envs, the eight obstacle poses, layout ids, the start pose and the command's goal and speed are `torch.equal` between M2a, M2e and M2f (the rate does not change the reset draws).

## The training command

```bash
MICRODUCK_WALKER_ONNX=/path/to/velstand.onnx uv run train Mjlab-Nav-10Hz-MicroDuck --env.scene.num-envs 4096 --agent.max-iterations 400 --agent.save-interval 50 --agent.logger tensorboard
MICRODUCK_WALKER_ONNX=/path/to/velstand.onnx uv run train Mjlab-Nav-NoLateral-MicroDuck --env.scene.num-envs 4096 --agent.max-iterations 400 --agent.save-interval 50 --agent.logger tensorboard
```

400 iterations is the operator's budget (M2 uses 1,500). Checkpoints every 50 (0, 50, ..., 350, and the last, `model_399`) are the selection rule's candidates. Logs go to `logs/rsl_rl/microduck_nav_10hz/` and `logs/rsl_rl/microduck_nav_nolateral/`.

Iteration counts across rates do not compare as "equally trained" (`docs/M2.md`, "Iteration time and which iterations compare"): compare the replayed behaviour.

### The first 400 iterations do not depend on `max_iterations`

`rl_cfg.py` sets `schedule="fixed"`. In rsl_rl 5.0.1, `algorithms/ppo.py:269` changes the learning rate only `if self.desired_kl is not None and self.schedule == "adaptive"`, so with "fixed" the rate stays 3e-4. In `runners/on_policy_runner.py` `learn()`, `total_it = start_it + num_learning_iterations` is used only as the loop bound and passed to `logger.log` (`rsl_rl/utils/logger.py:213, 248`: the progress text and the time left). mjlab's `scripts/train.py:174` passes `max_iterations` only as `num_learning_iterations`. So a 400-iteration run is the first 400 iterations of a 1,500-iteration run under the same seed. Not verified by running both on the same seed (no training was run; this is from reading the code), and the save at the last iteration (`model_399`) is the only artifact a longer run would not have.

## Not verified

- No training was run for M2e or M2f; nothing says either is better than M2a or M2b.
- Bit-identity of the draws was checked for 3 resets of all 64 envs at one seed, not with partial resets or other seeds.
- The runtime items 10 (the wrapper) and the metadata are checked as config and metadata only here; the real `train` command was not run on these two tasks (CPU).
