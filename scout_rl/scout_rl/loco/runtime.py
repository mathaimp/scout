"""Deployment runtime: one robot, real time, no physics.

    rt = Runtime("checkpoints/<run>/ckpt_<steps>.npz")   # or Runtime(): the default policy
    rt.reset(gyro, grav, yaw)                         # robot standing still
    every 20 ms (50 Hz), with a fresh IMU reading:
        targets = rt.step(gyro, grav, yaw, cmd, hold)  # (10, 12) joint targets

Inputs are what the robot has: BNO055 gyro (rad/s, body frame), gravity
unit vector (body frame), compass yaw (rad), the stick command
[vx, vy, wz] and whether heading hold is on. The output is the per-
substep joint-target stream for the next control period (10 targets at
500 Hz; send all of them, or at least the last one, to the servos —
calibration offsets are subtracted downstream, not here).

The robot-side pipeline is loco/controller.py — the exact code the
training env runs — plus the deterministic actor (mean action).
"""

import jax
import jax.numpy as jp
import mujoco
import numpy as np

from scout_rl import constants as C
from scout_rl.loco import networks as nets
from scout_rl.loco.config import LocoConfig, gait_from_ckpt
from scout_rl.loco.controller import Controller


def f32(x) -> np.ndarray:
    """Input for a jitted function. NumPy on purpose: converting the few numbers of a
    reading to JAX arrays one by one takes several times longer than the control step."""
    return np.asarray(x, np.float32)


class Runtime:
    def __init__(
        self,
        ckpt: str | None = None,
        cfg: LocoConfig | None = None,
        params=None,
        norm=None,
        act_wz_weight: float | None = None,
    ):
        """Policy from `ckpt` (with the gait it was trained with; relative paths
        and the default as in constants.resolve_ckpt), or from (params, norm)
        directly (tests). act_wz_weight: see config.gait_from_ckpt."""
        if params is None:
            ckpt = C.resolve_ckpt(ckpt)
        if cfg is None:
            cfg = (
                gait_from_ckpt(LocoConfig(), ckpt, act_wz_weight)
                if ckpt is not None
                else LocoConfig()
            )
        self.cfg = cfg
        self.ctrl = Controller(self.cfg, mujoco.MjModel.from_xml_path(C.SCENE_XML))
        if params is None:
            params, norm, _ = nets.load(ckpt)
        self.ckpt = ckpt
        self.n_sub = self.ctrl.n_sub
        self.dt = self.ctrl.dt
        ctrl = self.ctrl

        def tick(state, out, gyro, grav, yaw, cmd, hold, fresh):
            # finish last period's observation, unless the history was just
            # initialised from this very reading
            _, hist = ctrl.observe(state["hist"], gyro, grav, out)
            hist = jax.tree_util.tree_map(lambda a, b: jp.where(fresh, a, b), state["hist"], hist)
            state = {**state, "hist": hist}
            action = nets.actor_forward(params, norm, hist.reshape(-1))[0]
            targets, out = ctrl.command(state, action, cmd, hold, yaw)
            state = {**state, **{k: v for k, v in out.items() if k != "f"}}
            return state, out, targets, action

        self._tick = jax.jit(tick)
        self._init = jax.jit(ctrl.init_state)
        self.state = None
        self.out = None
        self.action = None  # last policy output (diagnostics)

    def reset(self, gyro, grav, yaw, phi=0.0):
        """Start (or restart) from standing still, latching the heading on `yaw`."""
        self.state = self._init(f32(gyro), f32(grav), f32(yaw), f32(phi))
        # observe() needs last period's command output; at reset it is the
        # standing state, and the first tick skips it anyway (fresh=True)
        s = self.state
        self.out = {
            "cmd_s": s["cmd_s"],
            "phi": s["phi"],
            "f": f32(self.cfg.gait.f0),
            "last_action": s["last_action"],
            "q_target": s["q_target"],
        }
        self._fresh = True
        self._hold = None

    def step(self, gyro, grav, yaw, cmd, hold: bool = True) -> np.ndarray:
        """One 50 Hz control period -> (n_sub, 12) joint targets."""
        assert self.state is not None, "call reset() first"
        if hold and self._hold is False:  # hold switched on: latch the current heading
            self.state = {**self.state, "heading": f32(yaw)}
        self._hold = bool(hold)
        self.state, out, targets, self.action = self._tick(
            self.state,
            self.out,
            f32(gyro),
            f32(grav),
            f32(yaw),
            f32(cmd),
            np.bool_(hold),
            np.bool_(self._fresh),
        )
        self.out = {k: out[k] for k in ("cmd_s", "phi", "f", "last_action", "q_target")}
        self._fresh = False
        return np.asarray(targets)
