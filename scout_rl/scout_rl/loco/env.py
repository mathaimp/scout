"""Phase-2 locomotion env: policy modulates a smooth foot-space trot.

Per 50 Hz control step:
  action (14) -> clip -> first-order filter -> linear interpolation over
  the 10 physics substeps -> [frequency, step height, 4x xyz foot
  residual] -> trot generator (stance feet at the commanded body
  velocity) -> exact IK -> per-substep joint targets -> Sim (servo delay,
  deadband, DR) -> IMU model.

Observations
  actor  (history x 38, deployable): gyro, gravity (BNO055 model),
         smoothed command, gait clock, frequency, last action, last
         joint targets
  critic (privileged): actor obs + true state + domain parameters
         (+ on terrain: ground heights on a 3 x 3 grid around each foot)
  est    (8, supervised targets): base velocity, foot contacts, height
"""

from typing import NamedTuple

import jax
import jax.numpy as jp
import mujoco
import numpy as np

from scout_rl import constants as C
from scout_rl.loco import heading as heading_fn
from scout_rl.loco.config import LocoConfig
from scout_rl.loco.controller import ACTION_SIZE, OBS_SIZE, Controller, command_speed
from scout_rl.sim.core import Sim, SimState

EST_SIZE = 8
FOOT_GEOMS = ("fl_foot", "fr_foot", "bl_foot", "br_foot")


def sole_depths(m: mujoco.MjModel) -> np.ndarray:
    """(4,) height of each foot site above that foot's lowest collision
    point at the stand pose (m) — the foot's "radius" for any shape.

    The feet are the TPU caps' convex hulls (left/right STLs differ by
    ~1 mm), so this replaces the old single 19 mm sphere radius.
    """
    d = mujoco.MjData(m)
    d.qpos[:] = m.key_qpos[0]
    d.qpos[:3], d.qpos[3:7] = 0.0, [1.0, 0.0, 0.0, 0.0]
    mujoco.mj_kinematics(m, d)
    out = []
    for geom, site in zip(FOOT_GEOMS, C.FOOT_SITES, strict=True):
        g = m.geom(geom).id
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE:
            low = d.geom_xpos[g][2] - m.geom_size[g][0]
        else:
            mid = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mid] : m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            low = (v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])[:, 2].min()
        out.append(d.site(site).xpos[2] - low)
    return np.array(out)


class LocoState(NamedTuple):
    sim: SimState
    obs: dict  # actor (H*38,), critic (P,), est (8,)
    reward: jax.Array
    done: jax.Array  # termination (no bootstrap)
    truncation: jax.Array  # time limit (bootstrap from final critic obs)
    info: dict


class LocoEnv:
    def __init__(self, cfg: LocoConfig, n_envs: int):
        self.cfg = cfg
        self.sim = Sim(cfg.sim, n_envs)
        # robot-side pipeline (command shaping, heading hold, gait, IK, obs):
        # shared verbatim with the deployment runtime
        self.ctrl = Controller(cfg, self.sim.mj_model)
        self.q_stand = self.ctrl.q_stand
        self.feet0 = self.ctrl.feet0
        self.sole = jp.array(sole_depths(self.sim.mj_model))  # (4,) site -> sole
        self.h_nom = float(-self.feet0[:, 2].mean() + self.sole.mean())
        self.dt = self.ctrl.dt

        lo, hi = self.sim.joint_lower, self.sim.joint_upper
        c, r = (lo + hi) / 2, (hi - lo) / 2
        self.soft_lo, self.soft_hi = c - cfg.soft_limit * r, c + cfg.soft_limit * r

        self.obs_size = OBS_SIZE * cfg.history
        self.action_size = ACTION_SIZE
        self.est_size = EST_SIZE
        self.terrain = cfg.sim.terrain is not None
        self.critic_size = OBS_SIZE + 102 + (36 if self.terrain else 0)
        self.curriculum = self.terrain and cfg.curriculum.enabled
        self.n_levels = cfg.sim.terrain.levels if self.terrain else 1

    def sample_command(self, rng):
        """-> (command (3,), mode, heading offset, periods until the next one)."""
        c = self.cfg.cmd
        k = jax.random.split(rng, 8)
        vx = jax.random.uniform(k[0], minval=c.vx_range[0], maxval=c.vx_range[1])
        vy = jax.random.uniform(k[1], minval=c.vy_range[0], maxval=c.vy_range[1])
        wz = jax.random.uniform(k[2], minval=c.wz_range[0], maxval=c.wz_range[1])
        # heading mode latches on the measured yaw plus this offset (the
        # error a disturbance leaves right after latching)
        offset = jax.random.uniform(k[3], minval=-c.heading_offset, maxval=c.heading_offset)
        u = jax.random.uniform(k[4])
        # modes: 0 free, 1 zero, 2 straight, 3 heading, 4 turn in place
        edges = jp.cumsum(jp.array([c.p_zero, c.p_straight, c.p_heading, c.p_turn]))
        mode = jp.where(u < edges[-1], jp.searchsorted(edges, u, side="right") + 1, 0)
        log_lo, log_hi = jp.log(c.turn_wz[0]), jp.log(c.turn_wz[1])
        wz_turn = jp.exp(jax.random.uniform(k[6], minval=log_lo, maxval=log_hi))
        wz_turn = jp.where(jax.random.bernoulli(k[7]), wz_turn, -wz_turn)
        cmd = jp.array([vx, vy, wz])
        cmd = jp.where(mode == 1, 0.0, cmd)
        cmd = jp.where(mode == 2, cmd * jp.array([1.0, 0.0, 0.0]), cmd)
        cmd = jp.where(mode == 3, cmd * jp.array([1.0, 1.0, 0.0]), cmd)  # user doesn't steer
        cmd = jp.where(mode == 4, jp.array([0.0, 0.0, wz_turn]), cmd)
        steps = jax.random.uniform(k[5], minval=c.resample_s[0], maxval=c.resample_s[1]) / self.dt
        return cmd, mode, offset, steps.astype(jp.int32)

    def _critic_obs(self, actor_now, priv, info):
        d = priv["domain"]
        cfg = self.cfg.sim
        domain = jp.concatenate(
            [
                jp.stack(
                    [
                        d["floor_friction"],
                        d["mass_scale"],
                        d["base_mass_delta"],
                        d["frictionloss_scale"],
                        (d["voltage"] - 6.2) / 1.2,
                        d["kp_factor"],
                        jp.mean(d["deadband"]) * 100.0,
                        d["action_delay"] / cfg.max_action_delay_steps,
                        d["imu_delay"] / max(cfg.max_imu_delay_steps, 1),
                        d["gravity_alpha"],
                    ]
                ),
                d["com_shift"] * 50.0,
                d["joint_offset"] * 20.0,
                d["gyro_bias"] * 50.0,
                d["imu_tilt"] * 30.0,
            ]
        )  # 10 + 3 + 12 + 3 + 2 = 30
        return jp.concatenate(
            [
                actor_now,  # 38
                priv["base_linvel"],
                priv["base_angvel"],
                priv["gravity"],  # 9
                jp.array([priv["base_height"] - self.h_nom]) * 10.0,  # 1
                priv["joint_pos"] - self.q_stand,
                priv["joint_vel"] * 0.1,  # 24
                priv["torque"] / 3.0,
                priv["foot_contact"],  # 16
                (priv["foot_height"] - self.sole) * 10.0,  # 4
                info["act_filt"],
                jp.array([info["act_level"]]),
                info["cmd"],  # 18
                domain,  # 30
                # sole bottom above the ground around each foot (terrain only)
                *(
                    [((priv["foot_scan"] - self.sole[:, None]) * 10.0).ravel()]
                    if self.terrain
                    else []
                ),  # 36
            ]
        )  # 38 + 102 (+ 36)

    def est_target(self, priv):
        return jp.concatenate(
            [
                priv["base_linvel"],
                priv["foot_contact"],
                jp.array([priv["base_height"] - self.h_nom]) * 10.0,
            ]
        )

    def reset(self, rng, level=None, yaw=None):
        """level / yaw: terrain spawn tile level and heading (Sim.reset). With
        the curriculum, level None = a starting level (0..init_max_level) and
        the auto-resets inside step() use each env's updated level; without
        it, None = a random tile."""
        k = jax.random.split(rng, 6)
        if self.curriculum and level is None:
            level = jax.random.randint(
                jax.random.fold_in(rng, 7), (), 0, self.cfg.curriculum.init_max_level + 1
            )
        sim_state = self.sim.reset(
            k[0],
            joint_pos=self.q_stand,
            base_height=self.sim.stand_height + self.cfg.gait.taller,
            level=level,
            yaw=yaw,
        )
        cmd, mode, offset, timer = self.sample_command(k[1])
        yaw_meas = self.sim.measure_yaw(sim_state, k[5])
        # steering starts on the robot's own heading; `heading` then holds the offset that
        # step() gives it with a new command
        steer = self.cfg.steer.enabled
        heading = jp.zeros(()) if steer else heading_fn.wrap(yaw_meas + offset)
        phi = jax.random.uniform(k[2])
        priv = self.sim.privileged(sim_state)
        gyro, grav = self.sim.measure_imu(sim_state, k[3])
        zeros_a = jp.zeros(ACTION_SIZE)
        info = {
            "rng": k[4],
            "cmd": cmd,
            "cmd_s": jp.zeros(3),
            "mode": mode,
            "heading": heading,
            "yaw_meas": yaw_meas,
            **self.ctrl.init_steering(yaw_meas),
            "timer": timer,
            "phi": phi,
            "act_level": jp.zeros(()),
            "act_filt": zeros_a,
            "last_action": zeros_a,
            "prev_action": zeros_a,
            "q_target": self.q_stand,
            "speed_err": jp.zeros(2),
            "step": jp.zeros((), jp.int32),
            "rewards": {k_: jp.zeros(()) for k_ in self.cfg.rewards},
            "final_critic": jp.zeros(self.critic_size),
            # curriculum: level, commanded distance, distance covered along the command
            "level": jp.asarray(0 if level is None else level, jp.int32),
            "cmd_dist": jp.zeros(()),
            "prog_dist": jp.zeros(()),
        }
        now = self.ctrl.actor_obs(
            gyro, grav, info["cmd_s"], phi, self.cfg.gait.f0, zeros_a, self.q_stand
        )
        hist = jp.tile(now, (self.cfg.history, 1))
        info["hist"] = hist
        critic = self._critic_obs(now, priv, info)
        info["final_critic"] = critic
        obs = {"actor": hist.reshape(-1), "critic": critic, "est": self.est_target(priv)}
        z = jp.zeros(())
        return LocoState(sim_state, obs, z, jp.zeros((), bool), jp.zeros((), bool), info)

    def step(self, state: LocoState, action: jax.Array) -> LocoState:
        cfg, info = self.cfg, state.info
        rng, k_sim, k_imu, k_cmd, k_reset, k_yaw = jax.random.split(info["rng"], 6)

        # robot side: heading hold on the compass yaw, joystick shaping,
        # action filter, gait activation, trot generator, IK
        yaw_meas = self.sim.measure_yaw(state.sim, k_yaw)
        targets, ctl = self.ctrl.command(info, action, info["cmd"], info["mode"] == 3, yaw_meas)
        sim_state = self.sim.step(state.sim, targets, k_sim)
        priv = self.sim.privileged(sim_state)
        gyro, grav = self.sim.measure_imu(sim_state, k_imu)

        # observations
        now, hist = self.ctrl.observe(info["hist"], gyro, grav, ctl)

        # termination
        tilt_bad = priv["gravity"][2] > -jp.cos(cfg.max_tilt)
        low = priv["base_height"] < cfg.min_height
        nan = jp.any(jp.isnan(sim_state.data.qpos))
        done = tilt_bad | low | nan
        step = info["step"] + 1
        # leaving the terrain map ends the episode like a time-out (bootstrapped,
        # not a failure): beyond the heightfield there is no ground
        trunc = ((step >= cfg.episode_steps) | self.sim.near_edge(sim_state.data.qpos)) & ~done

        rewards = self.reward_terms(
            priv, sim_state.qacc_sq, ctl["cmd_s"], ctl["last_action"], action, info, done
        )
        reward = self.total_reward(rewards)

        # command resample
        timer = info["timer"] - 1
        new_cmd, new_mode, new_offset, new_timer = self.sample_command(k_cmd)
        resample = timer <= 0
        if cfg.steer.enabled:
            # practise corrections: in heading mode the target jumps aside
            new_heading = jp.where(new_mode == 3, new_offset, 0.0)
            steer = ctl["steer"]
            aside = jp.where(resample, new_heading, 0.0)
            steering = {"steer": steer._replace(target=steer.target + aside)}
        else:
            new_heading, steering = heading_fn.wrap(yaw_meas + new_offset), {}
        new_info = {
            "rng": rng,
            "cmd": jp.where(resample, new_cmd, info["cmd"]),
            "cmd_s": ctl["cmd_s"],
            "mode": jp.where(resample, new_mode, info["mode"]),
            "heading": jp.where(resample, new_heading, ctl["heading"]),
            "yaw_meas": yaw_meas,
            **steering,
            "timer": jp.where(resample, new_timer, timer),
            "phi": ctl["phi"],
            "act_level": ctl["act_level"],
            "act_filt": ctl["act_filt"],
            "last_action": ctl["last_action"],
            "prev_action": ctl["prev_action"],
            "q_target": ctl["q_target"],
            "speed_err": self.mean_speed_error(priv, ctl["cmd_s"], info),
            "step": step,
            "rewards": rewards,
            "hist": hist,
        }
        critic = self._critic_obs(now, priv, new_info)
        new_info["final_critic"] = critic
        obs = {"actor": hist.reshape(-1), "critic": critic, "est": self.est_target(priv)}

        # curriculum: progress along the applied (ramped) command, body frame
        c = ctl["cmd_s"][:2]
        speed = jp.linalg.norm(c)
        cmd_dist = info["cmd_dist"] + speed * self.dt
        prog_dist = (
            info["prog_dist"]
            + jp.dot(priv["base_linvel"][:2], c) / jp.maximum(speed, 1e-6) * self.dt
        )
        new_info.update(level=info["level"], cmd_dist=cmd_dist, prog_dist=prog_dist)
        level = (
            self._next_level(info["level"], done, cmd_dist, prog_dist, k_reset)
            if self.curriculum
            else None
        )

        # auto-reset (brax style): swap in a fresh episode, keep terminal
        # reward/done/truncation and the final critic obs for bootstrap
        reset = self.reset(k_reset, level=level)
        end = done | trunc
        sim_out = Sim.select(end, reset.sim, sim_state)

        def sel(r_, c_):
            return jax.lax.select(end, r_, c_)

        info_out = jax.tree_util.tree_map(sel, reset.info, new_info)
        info_out["final_critic"] = critic
        info_out["rewards"] = rewards
        obs_out = jax.tree_util.tree_map(sel, reset.obs, obs)
        return LocoState(sim_out, obs_out, reward, done, trunc, info_out)

    def _next_level(self, level, fell, cmd_dist, prog_dist, rng):
        """The level an env's next episode starts on (CurriculumConfig)."""
        cc = self.cfg.curriculum
        ratio = prog_dist / jp.maximum(cmd_dist, 1e-6)
        judged = cmd_dist >= cc.min_cmd_dist
        up = ~fell & judged & (ratio >= cc.promote)
        down = fell | (judged & (ratio < cc.demote))
        nxt = level + up.astype(jp.int32) - down.astype(jp.int32)
        random = jax.random.randint(jax.random.fold_in(rng, 8), (), 0, self.n_levels)
        return jp.where(nxt >= self.n_levels, random, jp.maximum(nxt, 0))

    def total_reward(self, terms: dict) -> jax.Array:
        """Weighted sum of `reward_terms` for one control period, never negative before
        the termination penalty."""
        w = self.cfg.rewards
        pos = sum(w[k] * v for k, v in terms.items() if k != "termination") * self.dt
        return jp.maximum(pos, 0.0) + w["termination"] * terms["termination"]

    def mean_speed_error(self, priv, cmd_s, info) -> jax.Array:
        """(2,) low-pass of the horizontal velocity error, including this period."""
        error = priv["base_linvel"][:2] - cmd_s[:2]
        alpha = self.dt / (self.cfg.mean_speed_tau + self.dt)
        return info["speed_err"] + alpha * (error - info["speed_err"])

    def reward_terms(self, priv, qacc_sq, cmd_s, a, raw, info, done) -> dict:
        """Unweighted terms (keys of LocoConfig.rewards).

        priv: Sim.privileged; qacc_sq: (12,) mean squared joint acceleration; a: the
        clipped action the robot executed; raw: the policy output; info: the env's info
        before the step.
        """
        cfg = self.cfg
        v, w = priv["base_linvel"], priv["base_angvel"]
        moving = command_speed(cmd_s, cfg.gait) > 0.02
        q = priv["joint_pos"]
        contact = priv["foot_contact"]
        foot_speed = jp.linalg.norm(priv["foot_vel"][:, :2], axis=-1)
        clearance = jp.maximum(priv["foot_height"] - self.sole, 0.0)
        return {
            "track_lin": jp.exp(-jp.sum(jp.square(cmd_s[:2] - v[:2])) / cfg.track_sigma_lin),
            "track_ang": jp.exp(-jp.square(cmd_s[2] - w[2]) / cfg.track_sigma_ang),
            # heavy tails: a pushed robot still gains by getting back to speed
            "mean_speed": 1.0
            / (
                1.0
                + jp.sum(jp.square(self.mean_speed_error(priv, cmd_s, info)))
                / cfg.mean_speed_scale**2
            ),
            "lin_vel_z": jp.square(v[2]),
            "ang_vel_xy": jp.sum(jp.square(w[:2])),
            "orientation": jp.sum(jp.square(priv["gravity"][:2])),
            "base_height": jp.square(priv["base_height"] - self.h_nom),
            "torques": jp.sum(jp.square(priv["torque"])),
            "joint_acc": jp.sum(qacc_sq),
            "action_rate": jp.sum(jp.square(a - info["last_action"])),
            "action_acc": jp.sum(jp.square(a - 2 * info["last_action"] + info["prev_action"])),
            # on the raw output: beyond the +-1 clip the robot no longer changes,
            # so a clipped penalty would go flat there too
            "residual": jp.sum(jp.square(raw[2:])),
            "feet_slip": jp.sum(contact * foot_speed),
            "foot_scuff": jp.sum(foot_speed * jp.exp(-clearance / cfg.scuff_height)),
            "joint_limits": jp.sum(jp.clip(self.soft_lo - q, 0.0) + jp.clip(q - self.soft_hi, 0.0)),
            "stand_still": jp.sum(jp.abs(priv["joint_vel"])) * ~moving,
            # standing: all four feet down, at the nominal height; otherwise a still
            # three-legged or too-tall stance goes unpenalised, and it rocks with
            # calibration offsets
            "stand_contact": jp.sum(1.0 - contact) * ~moving,
            "stand_height": jp.abs(priv["base_height"] - self.h_nom) * ~moving,
            "stand_wobble": jp.sum(jp.square(w[:2])) * ~moving,
            "termination": done.astype(jp.float32),
        }
