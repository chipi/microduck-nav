"""The navigation action term: three residuals -> command -> Pollen's walker -> joint targets.

Mirrors NVIDIA's MicroDuckWalkingAction (mdp/actions.py, Isaac Lab exp/microduck 802b8d5, BSD-3-Clause):
the residual maths is `ResidualCommand` (C5), the frozen walker is `Walker` (C3, batched torch rebuilt
from Pollen's ONNX), and the 14 outputs go through mjlab's own joint position term, so the targets are
default pose + output, as in Pollen's task. The walker sees its proprioception group, its own last output,
the command after the residual, and zero head and body pose commands.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import torch

from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg

from microduck_nav.field import yaw_of
from microduck_nav.guards import GuardLayer
from microduck_nav.residual_action import ResidualCommand, lifted
from microduck_nav.tick_history import TOF_HISTORY, TickHistory
from microduck_nav.walker import Walker

WALKER_ENV = "MICRODUCK_WALKER_ONNX"
DEFAULT_WALKER = "~/.cache/duck-sim/policies/current/velstand.onnx"
WALKER_PROPRIO_DIM = 34
WALKER_OBS_DIM = 61
WALKER_GROUP = "walker_proprio"
SENSOR = "head_tof"
COMMAND = "twist"


def walker_path() -> Path:
    return Path(os.environ.get(WALKER_ENV, DEFAULT_WALKER)).expanduser()


@dataclass(kw_only=True)
class NavigationActionCfg(ActionTermCfg):
    walker_onnx: str | None = None
    joint_action: JointPositionActionCfg = field(
        default_factory=lambda: JointPositionActionCfg(
            entity_name="robot", actuator_names=(".*",), scale=1.0, use_default_offset=True
        )
    )
    limits: tuple[float, float, float] = (0.35, 0.12, 0.75)
    slew: tuple[float, float, float] = (1.0, 1.0, 3.0)
    max_age: float = 0.25
    max_lateral_ratio: float = 0.35
    policy_decimation: int = 1  # walker steps per policy action; 1 is the 50 Hz of NVIDIA's recipe, 5 the navigator's 10 Hz
    deploy_hold: int = 1  # deploy only (bar.py): the command is formed every this many walker steps and held, the observation stays 50 Hz; needs policy_decimation 1
    rate_scale: tuple[float, float, float] = (0.35, 0.12, 0.75)  # command_rate's normaliser; not the limits, which may be 0
    guards: bool = False  # the navigator's reflex and cliff stop between the command and the walker (guards.py): on for the R7 tasks

    lift_slow: float = 0.0  # m/s: a forward command above 0 and under this reaches the walker as this; 0 sends every command as it is

    def build(self, env) -> "NavigationAction":
        return NavigationAction(self, env)


class NavigationAction(ActionTerm):
    cfg: NavigationActionCfg

    def __init__(self, cfg: NavigationActionCfg, env):
        super().__init__(cfg, env)
        path = Path(cfg.walker_onnx).expanduser() if cfg.walker_onnx else walker_path()
        if not path.exists():
            raise FileNotFoundError(f"walker ONNX not found at {path}; set {WALKER_ENV}")
        self.walker = Walker.from_onnx(path).to(self.device).eval()
        if self.walker.obs_dim != WALKER_OBS_DIM:
            raise ValueError(f"the walker takes {self.walker.obs_dim} inputs, expected {WALKER_OBS_DIM}")
        self._joints = cfg.joint_action.build(env)
        self.decimation = cfg.policy_decimation
        if self.decimation < 1:
            raise ValueError(f"policy_decimation must be at least 1, got {self.decimation}")
        self.hold = cfg.deploy_hold
        if self.hold < 1:
            raise ValueError(f"deploy_hold must be at least 1, got {self.hold}")
        if self.hold > 1 and self.decimation > 1:
            raise ValueError(f"deploy_hold {self.hold} needs policy_decimation 1, got {self.decimation}: one of the two holds the action")
        # a tick is the steps one action is held for: policy_decimation (a model trained at 10 Hz, its observation one entry per tick) or
        # deploy_hold (a 50 Hz-trained model run at the navigator's tick, its observation unchanged); at most one is above 1
        self.period = max(self.decimation, self.hold)
        if cfg.lift_slow and cfg.guards:
            raise ValueError("lift_slow with guards: a stop they send would have to stay a stop, and nothing here says which commands are theirs")
        # the residual runs once per policy tick, so its slew moves a tick's worth: the navigator's ResidualCommand(dt = tick_s)
        self.residual = ResidualCommand(
            self.num_envs, env.step_dt * self.period, cfg.limits, cfg.slew, cfg.max_age, cfg.max_lateral_ratio, self.device
        )
        self._limits = torch.tensor(cfg.rate_scale, device=self.device)
        self._phase = 0
        self._command = torch.zeros(self.num_envs, 3, device=self.device)
        self.tof_history = TickHistory(self.num_envs, TOF_HISTORY, 128, self.device) if self.decimation > 1 else None
        self._raw = torch.zeros(self.num_envs, 3, device=self.device)
        self.previous_velocity_commands = torch.zeros(self.num_envs, 3, device=self.device)
        self._last_walker = torch.zeros(self.num_envs, self._joints.action_dim, device=self.device)
        self._zeros10 = torch.zeros(self.num_envs, 10, device=self.device)
        self.guards = GuardLayer(self.num_envs, self.device, env.scene[SENSOR].cfg.impairments) if cfg.guards else None
        self.guard_event = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)  # a guard changed the command at this tick
        self.guard_reflex = torch.zeros_like(self.guard_event)
        self.guard_cliff = torch.zeros_like(self.guard_event)

    @property
    def action_dim(self) -> int:
        return 3

    @property
    def raw_action(self) -> torch.Tensor:
        return self._raw

    @property
    def velocity_commands(self) -> torch.Tensor:
        """The policy's command after the residual (and the guards) [m/s, m/s, rad/s]: what the walker gets, before `lift_slow`."""
        return self.residual.previous

    @property
    def velocity_limits(self) -> torch.Tensor:
        return self._limits

    def walker_observation(self, proprio: torch.Tensor, command: torch.Tensor) -> torch.Tensor:
        return torch.cat((proprio, self._last_walker, command, self._zeros10), dim=-1)

    @property
    def at_tick(self) -> bool:
        """True when the walker step just taken completed a policy tick (decimation or deploy_hold steps), so the policy reads its observation next."""
        return self._phase == 0

    @torch.no_grad()
    def process_actions(self, actions: torch.Tensor) -> None:
        env = self._env
        self.previous_velocity_commands.copy_(self.residual.previous)
        if self._phase == 0:  # a policy tick: take the action and form the command; the next period - 1 steps hold both
            self._raw[:] = actions
            requested = env.command_manager.get_command(COMMAND)
            sensor = env.scene[SENSOR]
            self._command = self.residual.process(requested, actions, sensor.available, sensor.sample_age)
            if self.guards is not None:
                self._command = self._guard(self._command, sensor)
        elif self.guards is not None:
            for flag in (self.guard_event, self.guard_reflex, self.guard_cliff):
                flag.zero_()  # an intervention is one tick's: the held steps of the tick do not pay again
        self._phase = (self._phase + 1) % self.period
        command = lifted(self._command, self.cfg.lift_slow) if self.cfg.lift_slow else self._command
        proprio = env.obs_buf[WALKER_GROUP]
        walker_out = self.walker(self.walker_observation(proprio.float(), command))
        self._last_walker.copy_(walker_out)
        self._joints.process_actions(walker_out)

    def _guard(self, command: torch.Tensor, sensor) -> torch.Tensor:
        """The guards between the policy's command and the walker, the navigator's order (run.py `_control`, then the stops, then
        `move`). What they send is what the navigator records as applied and what the policy reads next tick, so it replaces the
        residual's previous command: the slew starts from it too (learned.py `_command`: `self.residual.previous = app`)."""
        env = self._env
        robot = env.scene["robot"].data
        sent, reflex, cliff = self.guards(
            command, sensor, robot.root_link_pos_w[:, :2], yaw_of(robot.root_link_quat_w), env.scene.env_origins[:, 2]
        )
        self.guard_reflex, self.guard_cliff = reflex, cliff
        self.guard_event = reflex | cliff
        self.residual.previous.copy_(sent)
        return sent

    @torch.no_grad()
    def apply_actions(self) -> None:
        self._joints.apply_actions()

    def reset(self, env_ids=None) -> dict:
        rows = slice(None) if env_ids is None else env_ids
        self.residual.reset(rows)
        if self.guards is not None:
            self.guards.reset(rows)
            self.guard_event[rows] = False
            self.guard_reflex[rows] = False
            self.guard_cliff[rows] = False
        self._raw[rows] = 0.0
        self._command[rows] = 0.0
        if self.tof_history is not None:
            self.tof_history.reset(rows)
        self.previous_velocity_commands[rows] = 0.0
        self._last_walker[rows] = 0.0
        self._joints.reset(env_ids)
        return {}
