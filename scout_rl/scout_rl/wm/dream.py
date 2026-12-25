"""The locomotion env with learned physics, differentiable from action to reward.

Everything LocoEnv.step does around the physics is done here by the same code (controller,
delay line, IMU and compass models, reward terms); only Sim.step is replaced by the world
model. A policy can therefore be improved by differentiating its imagined reward.

A dream follows a recording of what its robot did in the simulator from the same start: it
gets the same commands and pushes, and the model's errors along the recording are added back
(`model.corrections`). Under the recorded actions it therefore repeats the recording, and
under others the model only has to predict the difference.

A step has two halves with the physics between them, so that test_wm can put the
simulator's own next state in the middle and compare the rest with LocoEnv:

    goals, plan = before(dream, action, rng)
    physics:      next state = model.predict(params, state, goals, domain) + correction
    dream, out  = after(dream, plan, next state, rng)

All functions are for one robot; vmap them for a batch.
"""

from typing import NamedTuple

import jax
import jax.numpy as jp

from scout_rl.loco.config import LocoConfig
from scout_rl.loco.env import LocoEnv, LocoState
from scout_rl.sim import domain as dom_fn
from scout_rl.sim import imu as imu_fn
from scout_rl.sim import servo as servo_fn
from scout_rl.wm import model as wm
from scout_rl.wm import state as ws

# what the controller and the rewards read from LocoEnv's info
INFO_KEYS = (
    "cmd", "cmd_s", "mode", "heading", "yaw_meas", "steer", "phi", "act_level", "act_filt",
    "last_action", "prev_action", "q_target", "speed_err", "hist",
)  # fmt: skip


class Dream(NamedTuple):
    """One robot between two control periods: LocoState without the MuJoCo data."""

    state: jax.Array  # (STATE_SIZE,)
    yaw: jax.Array  # rad, true
    target_buf: jax.Array  # as in SimState, like the next three
    imu_buf: jax.Array
    grav_filt: jax.Array
    yaw_err: jax.Array
    delay: jax.Array
    domain: dict
    info: dict
    est: jax.Array  # (EST_SIZE,) estimator target for the newest observation


class Outcome(NamedTuple):
    reward: jax.Array  # as LocoState.reward
    fell: jax.Array  # 0 or 1, with a gradient (see `_fell`)
    terms: dict  # unweighted reward terms


class DreamEnv:
    def __init__(self, env: LocoEnv, cfg: LocoConfig):
        """env: the env the dreams start from; cfg: the config to train for, which sets
        the fall limits (the collector's env has looser ones)."""
        self.env = env
        self.cfg = cfg
        self.dt = env.dt

    def start(self, state: LocoState) -> Dream:
        """Continue from where a simulated robot is."""
        sim = state.sim
        qpos = sim.data.qpos
        q = qpos[3:7]
        yaw = jp.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
        return Dream(
            state=ws.robot_state(qpos, sim.data.qvel),
            yaw=yaw,
            target_buf=sim.target_buf,
            imu_buf=sim.imu_buf,
            grav_filt=sim.grav_filt,
            yaw_err=sim.yaw_err,
            delay=sim.delay,
            domain=sim.domain,
            info={k: state.info[k] for k in INFO_KEYS if k in state.info},
            est=state.obs["est"],
        )

    def follow(self, dream: Dream, recorded: wm.Steps, valid: jax.Array) -> Dream:
        """Start of a period: the push and any new command the recorded robot got.

        valid: False once the recorded episode has ended (what follows is another robot's).
        """
        cmd, mode, heading = recorded.order[:3], recorded.order[3], recorded.order[4]
        info = dream.info
        # between changes the heading target belongs to the dream: it moves with its own yaw
        new = valid & (jp.any(cmd != info["cmd"]) | (mode != info["mode"]))
        info = {
            **info,
            "cmd": jp.where(new, cmd, info["cmd"]),
            "mode": jp.where(new, mode.astype(info["mode"].dtype), info["mode"]),
            "heading": jp.where(new, heading, info["heading"]),
        }
        if "steer" in info:  # here the heading is how far the target jumps aside
            steer = info["steer"]
            aside = jp.where(new, heading, 0.0)
            info["steer"] = steer._replace(target=steer.target + aside)
        return dream._replace(info=info, state=wm.push(dream.state, valid * recorded.kick))

    def before(self, dream: Dream, action: jax.Array, rng: jax.Array):
        """Robot side of a period -> (goals (3, 12) for the model, plan for `after`)."""
        env, info, domain = self.env, dream.info, dream.domain
        yaw_meas = imu_fn.compass_read(dream.yaw, dream.yaw_err, domain["compass_noise"], rng)
        # commands are given, not chosen: no credit for steering them through the heading hold
        yaw_meas = jax.lax.stop_gradient(yaw_meas)
        targets, ctl = env.ctrl.command(info, action, info["cmd"], info["mode"] == 3, yaw_meas)
        lower, upper = env.sim.joint_lower, env.sim.joint_upper
        goals = ws.servo_goals(
            dream.target_buf,
            dream.delay,
            env.cfg.sim.n_substeps,
            domain["joint_offset"],
            lower,
            upper,
        )
        issued = jp.clip(targets, lower, upper)[::-1]  # the buffer has the newest first
        buf = jp.concatenate([issued, dream.target_buf])[: len(dream.target_buf)]
        return goals, {"ctl": ctl, "target_buf": buf, "goals": goals, "action": action}

    def after(self, dream: Dream, plan: dict, nxt: jax.Array, contact, joint_acc, rng):
        """Sensors, observation and reward once the physics is known.

        nxt: state after the period; contact: (4,) in [0, 1]; joint_acc: Steps.joint_acc.
        -> (Dream, Outcome)
        """
        k_imu, k_compass = jax.random.split(rng)
        domain, ctl = dream.domain, plan["ctl"]
        imu_buf, grav_filt = self._imu(dream, nxt)
        gyro, grav = imu_fn.read(
            imu_buf,
            domain["imu_delay"],
            imu_fn.tilt_matrix(domain["imu_tilt"][0], domain["imu_tilt"][1]),
            domain["gyro_bias"],
            k_imu,
            self.cfg.sim.imu.gyro_noise,
            self.cfg.sim.imu.gravity_noise,
        )
        dr = self.cfg.sim.domain
        yaw_err = imu_fn.compass_update(
            dream.yaw_err,
            domain["compass_wander"],
            domain["compass_jump_rate"],
            dr.compass_jump_size,
            dr.compass_wander_tau,
            self.dt,
            k_compass,
        )
        _, hist = self.env.ctrl.observe(dream.info["hist"], gyro, grav, ctl)
        priv = self._privileged(dream, plan["goals"], nxt, contact)
        fell = self._fell(nxt)
        terms = self.env.reward_terms(
            priv,
            joint_acc,
            ctl["cmd_s"],
            ctl["last_action"],
            plan["action"],
            dream.info,
            fell,
        )
        keep = {k: dream.info[k] for k in ("cmd", "mode")}
        keep["speed_err"] = self.env.mean_speed_error(priv, ctl["cmd_s"], dream.info)
        dream = dream._replace(
            state=nxt,
            yaw=dream.yaw + 0.5 * self.dt * (ws.yaw_rate(dream.state) + ws.yaw_rate(nxt)),
            target_buf=plan["target_buf"],
            imu_buf=imu_buf,
            grav_filt=grav_filt,
            yaw_err=yaw_err,
            info={**{k: v for k, v in ctl.items() if k in INFO_KEYS}, **keep, "hist": hist},
            est=self.env.est_target(priv),
        )
        return dream, Outcome(self.env.total_reward(terms), fell, terms)

    def step(
        self,
        params: dict,
        dream: Dream,
        action: jax.Array,
        recorded: wm.Steps,
        fix: wm.Correction,
        valid: jax.Array,
        rng: jax.Array,
    ):
        """One imagined period -> (Dream, Outcome). recorded, fix, valid: the same period of
        the recording, its model error, and whether its episode was still running."""
        k_before, k_after = jax.random.split(rng)
        dream = self.follow(dream, recorded, valid)
        goals, plan = self.before(dream, action, k_before)
        out = wm.predict(
            params, dream.state, goals, ws.domain_vector(dream.domain), self.env.ctrl.geo
        )
        nxt = out.state + fix.state
        gravity = nxt[ws.GRAVITY]
        nxt = nxt.at[ws.GRAVITY].set(gravity / jp.linalg.norm(gravity))
        contact = jp.clip(jax.nn.sigmoid(out.contact_logits) + fix.contact, 0.0, 1.0)
        joint_acc = jp.exp(out.log_joint_acc + fix.log_joint_acc)
        return self.after(dream, plan, nxt, contact, joint_acc, k_after)

    def _imu(self, dream: Dream, nxt: jax.Array):
        """The sensor's delay and lag work at the physics rate: feed them the straight line
        between the two states. The simulator's sensors read the state each physics step
        starts from, hence the weights 0 .. (n - 1) / n."""
        n = self.env.cfg.sim.n_substeps
        w = (jp.arange(n) / n)[:, None]
        path = dream.state + w * (nxt - dream.state)

        def one(carry, s):
            alpha = dream.domain["gravity_alpha"]
            return imu_fn.update(*carry, s[ws.ANGVEL], s[ws.GRAVITY], alpha), None

        return jax.lax.scan(one, (dream.imu_buf, dream.grav_filt), path)[0]

    def _privileged(self, dream: Dream, goals: jax.Array, nxt: jax.Array, contact) -> dict:
        """Sim.privileged, from the model's state."""
        domain, sim_cfg = dream.domain, self.env.cfg.sim
        kp, stall, _ = dom_fn.servo_params(domain, sim_cfg)
        # torque of the last physics step, which started one step before `nxt`
        q = nxt[ws.JOINT_POS] - sim_cfg.physics_dt * nxt[ws.JOINT_VEL]
        torque = kp * servo_fn.dead_zone(goals[-1] - q, domain["deadband"])
        return {
            "base_linvel": nxt[ws.LINVEL],
            "base_angvel": nxt[ws.ANGVEL],
            "gravity": nxt[ws.GRAVITY],
            "base_height": nxt[ws.HEIGHT][0],
            "joint_pos": nxt[ws.JOINT_POS],
            "joint_vel": nxt[ws.JOINT_VEL],
            "torque": jp.clip(torque, -stall, stall),
            "foot_contact": contact,
            "foot_height": ws.foot_clearance(nxt, self.env.ctrl.geo),
            "foot_vel": ws.foot_velocity(nxt, self.env.ctrl.geo),
        }

    def _fell(self, state: jax.Array) -> jax.Array:
        """1 past the fall limits, else 0. The step itself has no slope, so its gradient is
        borrowed from a sigmoid around the limit: getting closer to a fall already costs."""
        tilt = (state[ws.GRAVITY][2] + jp.cos(self.cfg.max_tilt)) / 0.05
        low = (self.cfg.min_height - state[ws.HEIGHT][0]) / 0.01
        worst = jp.maximum(tilt, low)
        soft = jax.nn.sigmoid(worst)
        return (worst > 0.0).astype(soft.dtype) + soft - jax.lax.stop_gradient(soft)
