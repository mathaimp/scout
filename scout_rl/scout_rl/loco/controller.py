"""Robot-side half of the locomotion pipeline (pure jax, single robot).

Everything the robot's computer does each 50 Hz control period, shared
verbatim by the training env (loco/env.py) and the deployment runtime
(loco/runtime.py) so the two cannot drift apart:

  command(): steering (or, for older policies, heading hold on the compass
             yaw) -> rate limit (joystick shaping) -> action filter ->
             gait activation -> trot generator -> exact IK -> per-substep
             joint targets
  observe(): BNO055 gyro/gravity + own state -> actor obs history

It needs only the CPU MjModel (geometry, joint ranges, stand keyframe);
no physics. State lives in a dict with the keys of `init_state`.
"""

import jax
import jax.numpy as jp
import mujoco

from scout_rl import constants as C
from scout_rl.loco import gait as gait_fn
from scout_rl.loco import heading as heading_fn
from scout_rl.loco import kinematics as kin
from scout_rl.loco import steering
from scout_rl.loco.config import LocoConfig

ACTION_SIZE = 14  # [df, dh, 4 x (dx, dy, dz)]
OBS_SIZE = 38


def command_speed(cmd, gait):
    """Motion a command asks for (m/s-like), for gait activation and the reward's
    "moving" flag: |v_xy| + act_wz_weight * |wz|. cmd: (..., 3)."""
    return jp.linalg.norm(cmd[..., :2], axis=-1) + gait.act_wz_weight * jp.abs(cmd[..., 2])


class Controller:
    def __init__(self, cfg: LocoConfig, mj_model: mujoco.MjModel):
        self.cfg = cfg
        g = cfg.gait
        self.geo = kin.geometry_from_model(mj_model)
        q_key = jp.array(mj_model.key_qpos[0, C.QPOS_JOINT_START :])
        feet = kin.legs_fk(q_key, self.geo)
        outward = jp.sign(feet).at[:, 2].set(-1.0) * jp.array([g.longer, g.wider, g.taller])
        self.feet0 = feet + outward  # (4, 3) base frame
        self.q_stand = kin.legs_ik(self.feet0, self.geo) if outward.any() else q_key
        self.r_xy = self.feet0[:, :2]
        self.offsets = jp.array(g.offsets)
        self.res_scale = jp.array(g.res_scale)
        self.alpha = cfg.sim.control_dt / (g.action_tau + cfg.sim.control_dt)
        self.n_sub = cfg.sim.n_substeps
        self.dt = cfg.sim.control_dt
        self.dt_phys = cfg.sim.physics_dt

    def init_state(self, gyro, grav, yaw, phi=0.0, heading=None):
        """Standing still at the stand pose; history full of the first reading."""
        zeros_a = jp.zeros(ACTION_SIZE)
        now = self.actor_obs(gyro, grav, jp.zeros(3), phi, self.cfg.gait.f0, zeros_a, self.q_stand)
        return {
            **self.init_steering(yaw),
            "cmd_s": jp.zeros(3),
            "heading": yaw if heading is None else heading,
            "yaw_meas": yaw,
            "phi": jp.asarray(phi, jp.float32),
            "act_level": jp.zeros(()),
            "act_filt": zeros_a,
            "last_action": zeros_a,
            "prev_action": zeros_a,
            "q_target": self.q_stand,
            "hist": jp.tile(now, (self.cfg.history, 1)),
        }

    def init_steering(self, yaw) -> dict:
        """The steering's part of the state, empty for policies on the heading hold."""
        steer = self.cfg.steer
        return {"steer": steering.init(yaw, steer)} if steer.enabled else {}

    def actor_obs(self, gyro, grav, cmd_s, phi, f, last_action, q_target):
        g = self.cfg.gait
        clock = jp.array([jp.sin(2 * jp.pi * phi), jp.cos(2 * jp.pi * phi)])
        f_n = jp.array([f - g.f0 - 0.5])  # ~[-0.8, 1.4]
        return jp.concatenate([gyro, grav, cmd_s, clock, f_n, last_action, q_target])

    def observe(self, hist, gyro, grav, out):
        """Append this period's reading to the history. `out` = command()'s result."""
        now = self.actor_obs(
            gyro, grav, out["cmd_s"], out["phi"], out["f"], out["last_action"], out["q_target"]
        )
        return now, jp.concatenate([hist[1:], now[None]], axis=0)

    def command(self, state, action, cmd, hold, yaw_meas):
        """One control period: -> (targets (n_sub, 12), updated state keys + "f").

        cmd: raw (stick) [vx, vy, wz]; hold: heading hold on (steering is always
        on and ignores it); yaw_meas: compass yaw at the start of the period.
        """
        cfg, g = self.cfg, self.cfg.gait
        a = jp.clip(action, -1.0, 1.0)
        act_new = state["act_filt"] + self.alpha * (a - state["act_filt"])

        # turn rate: steering or heading hold, then the rate limit
        if cfg.steer.enabled:
            wz, steer = self._steer(state, cmd, yaw_meas)
            cmd_eff, heading, extra = cmd.at[2].set(wz), state["heading"], {"steer": steer}
        else:
            wz_hold, heading = heading_fn.hold_step(
                state["heading"],
                yaw_meas,
                state["yaw_meas"],
                cmd[2],
                jp.linalg.norm(cmd[:2]),
                cfg.cmd,
            )
            cmd_eff, extra = jp.where(hold, cmd.at[2].set(wz_hold), cmd), {}
            heading = jp.where(hold, heading, state["heading"])
        ramp = jp.array([cfg.cmd.ramp_v, cfg.cmd.ramp_v, cfg.cmd.ramp_wz]) * self.dt
        cmd_s = state["cmd_s"] + jp.clip(cmd_eff - state["cmd_s"], -ramp, ramp)

        # gait activation: lift feet only when motion is commanded
        lvl_target = jp.clip(command_speed(cmd_s, g) / g.act_on, 0.0, 1.0)
        lvl = state["act_level"] + jp.clip(
            lvl_target - state["act_level"], -g.act_rate * self.dt, g.act_rate * self.dt
        )

        targets, phi, f = self.targets(state, act_new, cmd_s, lvl)
        return targets, {
            **extra,
            "cmd_s": cmd_s,
            "heading": heading,
            "yaw_meas": yaw_meas,
            "phi": phi,
            "f": f,
            "act_level": lvl,
            "act_filt": act_new,
            "last_action": a,
            "prev_action": state["last_action"],
            "q_target": targets[-1],
        }

    def _steer(self, state, cmd, yaw_meas):
        cfg = self.cfg
        last = state["hist"][-1]  # opens with the newest gyro and gravity reading
        # commands are given, not chosen: when a policy is trained by differentiating
        # through this code, it gets no credit for changing its own command
        return jax.lax.stop_gradient(
            steering.step(
                state["steer"],
                last[:3],
                last[3:6],
                yaw_meas,
                cmd[2],
                command_speed(cmd, cfg.gait) > heading_fn.STAND_EPS,
                cfg.cmd.ramp_wz * self.dt,
                cfg.steer,
                self.dt,
            )
        )

    def targets(self, state, act_new, cmd_new, lvl_new):
        """Per-substep joint targets, linearly interpolating everything the
        policy/commands set at 50 Hz so the servo stream has no steps."""
        g = self.cfg.gait
        w = (jp.arange(1, self.n_sub + 1) / self.n_sub)[:, None]  # (n, 1)
        acts = state["act_filt"] + w * (act_new - state["act_filt"])  # (n, 14)
        cmds = state["cmd_s"] + w * (cmd_new - state["cmd_s"])  # (n, 3)
        lvls = state["act_level"] + w[:, 0] * (lvl_new - state["act_level"])  # (n,)

        # cadence follows foot speed (0.15 m: the foot radius), not the activation weight
        speed = jp.linalg.norm(cmds[:, :2], axis=-1) + 0.15 * jp.abs(cmds[:, 2])
        f = g.f0 + g.f_gain * speed + g.df_max * acts[:, 0]
        phis = state["phi"] + jp.cumsum(f) * self.dt_phys
        a_h = acts[:, 1]  # step height: separate authority up (rough ground) and down
        h = g.h0 * (1.0 + jp.where(a_h > 0, g.dh_up, g.dh_frac) * a_h) * lvls
        # residual authority shrinks with gait activation: at zero command the
        # feet may only trim the stance (sag, calibration), not re-pose it
        res_frac = g.stand_res_frac + (1.0 - g.stand_res_frac) * lvls
        res = acts[:, 2:].reshape(-1, 4, 3) * self.res_scale * res_frac[:, None, None]

        curves = (g.gentle_swing, g.soft_landing, g.still_landing)

        def one(phi, f_k, h_k, cmd_k, res_k):
            d = gait_fn.stride_vectors(cmd_k, self.r_xy, g.duty / f_k)
            phases = gait_fn.leg_phases(phi, self.offsets)
            off = gait_fn.foot_offsets(phases, d, h_k, g.duty, *curves)
            return kin.legs_ik(self.feet0 + off + res_k, self.geo)

        q = jax.vmap(one)(phis, f, h, cmds, res)
        return q, jp.mod(phis[-1], 1.0), f[-1]
