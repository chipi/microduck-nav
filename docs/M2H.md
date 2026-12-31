# Milestone M2h: M2a with the lift of slow speeds

Pollen's walker does not walk under 0.2 m/s: asked for less, it marches on the spot. M2a asks for less in one walking tick of ten in robotics-lab's rooms (2026-12-31), and
two of its 81 counted drives ended marching. The lab now lifts such a command to 0.2 on its way to the legs (`floor` in its learned driver; 188 drives, kept: no slow second left, no
harm; a gain in arrivals was not shown). M2h trains with the same lift inside, so that the policy learns with the speeds the legs really get.

## What differs from M2a (complete)

Found by the recursive diff of the registered cfgs (`tests/test_m2h_one_change.py`):

1. `actions['nav'].lift_slow`: 0.0 -> 0.2.
2. The ONNX metadata's `task`, and `experiment_name`: `microduck_nav_lift`.

The policy reads its own command, not the lifted one, in the observation and in the rewards, as in the lab. A model of this task is driven there with `floor` on.

## Not covered

- Whether the trained policy is better for it. No training has run.
- The lift beside the guards (the R7 tasks): refused.
