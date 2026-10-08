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
  est    (8, supervised targets): base velocity, foot contacts, height
"""

from typing import NamedTuple

import jax
import jax.numpy as jp

from scout_rl.loco import gait as gait_fn
from scout_rl.loco import heading as heading_fn
from scout_rl.loco import kinematics as kin
from scout_rl.loco.config import LocoConfig
from scout_rl.sim.core import Sim, SimState

ACTION_SIZE = 14  # [df, dh, 4 x (dx, dy, dz)]
OBS_SIZE = 38
EST_SIZE = 8
FOOT_RADIUS = 0.019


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
        m = self.sim.mj_model
        self.geo = kin.geometry_from_model(m)

        g = cfg.gait
        self.q_stand = self.sim.stand_pose
        self.feet0 = kin.legs_fk(self.q_stand, self.geo)  # (4, 3) base frame
        self.r_xy = self.feet0[:, :2]
        self.h_nom = float(-self.feet0[:, 2].mean() + FOOT_RADIUS)
        self.offsets = jp.array(g.offsets)
        self.res_scale = jp.array(g.res_scale)
        self.alpha = cfg.sim.control_dt / (g.action_tau + cfg.sim.control_dt)
        self.n_sub = cfg.sim.n_substeps
        self.dt = cfg.sim.control_dt
        self.dt_phys = cfg.sim.physics_dt

        lo, hi = self.sim.joint_lower, self.sim.joint_upper
        c, r = (lo + hi) / 2, (hi - lo) / 2
        self.soft_lo, self.soft_hi = c - cfg.soft_limit * r, c + cfg.soft_limit * r

        self.obs_size = OBS_SIZE * cfg.history
        self.action_size = ACTION_SIZE
        self.est_size = EST_SIZE
        self.critic_size = OBS_SIZE + 102

    # -------------------------------------------------------------- commands
    def _sample_command(self, rng):
        c = self.cfg.cmd
        k = jax.random.split(rng, 6)
        vx = jax.random.uniform(k[0], minval=c.vx_range[0], maxval=c.vx_range[1])
        vy = jax.random.uniform(k[1], minval=c.vy_range[0], maxval=c.vy_range[1])
        wz = jax.random.uniform(k[2], minval=c.wz_range[0], maxval=c.wz_range[1])
        # heading mode latches on the measured yaw plus this offset (the
        # error a disturbance leaves right after latching)
        offset = jax.random.uniform(k[3], minval=-c.heading_offset, maxval=c.heading_offset)
        u = jax.random.uniform(k[4])
        # modes: 0 free, 1 zero, 2 straight, 3 heading
        mode = jp.where(u < c.p_zero, 1,
               jp.where(u < c.p_zero + c.p_straight, 2,
               jp.where(u < c.p_zero + c.p_straight + c.p_heading, 3, 0)))
        cmd = jp.array([vx, vy, wz])
        cmd = jp.where(mode == 1, 0.0, cmd)
        cmd = jp.where(mode == 2, cmd * jp.array([1.0, 0.0, 0.0]), cmd)
        cmd = jp.where(mode == 3, cmd * jp.array([1.0, 1.0, 0.0]), cmd)  # user doesn't steer
        steps = jax.random.uniform(k[5], minval=c.resample_s[0], maxval=c.resample_s[1]) / self.dt
        return cmd, mode, offset, steps.astype(jp.int32)

    # -------------------------------------------------------------- obs
    def _actor_obs(self, gyro, grav, cmd_s, phi, f, last_action, q_target):
        g = self.cfg.gait
        clock = jp.array([jp.sin(2 * jp.pi * phi), jp.cos(2 * jp.pi * phi)])
        f_n = jp.array([f - g.f0 - 0.5])  # ~[-0.8, 1.4]
        return jp.concatenate([gyro, grav, cmd_s, clock, f_n, last_action, q_target])

    def _critic_obs(self, actor_now, priv, info):
        d = priv["domain"]
        cfg = self.cfg.sim
        domain = jp.concatenate([
            jp.stack([
                d["floor_friction"], d["mass_scale"], d["base_mass_delta"],
                d["frictionloss_scale"], (d["voltage"] - 6.2) / 1.2, d["kp_factor"],
                jp.mean(d["deadband"]) * 100.0,
                d["action_delay"] / cfg.max_action_delay_steps,
                d["imu_delay"] / max(cfg.max_imu_delay_steps, 1),
                d["gravity_alpha"],
            ]),
            d["com_shift"] * 50.0, d["joint_offset"] * 20.0,
            d["gyro_bias"] * 50.0, d["imu_tilt"] * 30.0,
        ])  # 10 + 3 + 12 + 3 + 2 = 30
        return jp.concatenate([
            actor_now,  # 38
            priv["base_linvel"], priv["base_angvel"], priv["gravity"],  # 9
            jp.array([priv["base_height"] - self.h_nom]) * 10.0,  # 1
            priv["joint_pos"] - self.q_stand, priv["joint_vel"] * 0.1,  # 24
            priv["torque"] / 3.0, priv["foot_contact"],  # 16
            (priv["foot_height"] - FOOT_RADIUS) * 10.0,  # 4
            info["act_filt"], jp.array([info["act_level"]]), info["cmd"],  # 18
            domain,  # 30
        ])  # 38 + 102

    def _est_target(self, priv):
        return jp.concatenate([
            priv["base_linvel"], priv["foot_contact"],
            jp.array([priv["base_height"] - self.h_nom]) * 10.0,
        ])

    # -------------------------------------------------------------- reset
    def reset(self, rng):
        k = jax.random.split(rng, 6)
        sim_state = self.sim.reset(k[0], joint_pos=self.q_stand)
        cmd, mode, offset, timer = self._sample_command(k[1])
        yaw_meas = self.sim.measure_yaw(sim_state, k[5])
        heading = heading_fn.wrap(yaw_meas + offset)
        phi = jax.random.uniform(k[2])
        priv = self.sim.privileged(sim_state)
        gyro, grav = self.sim.measure_imu(sim_state, k[3])
        zeros_a = jp.zeros(ACTION_SIZE)
        info = {
            "rng": k[4],
            "cmd": cmd, "cmd_s": jp.zeros(3), "mode": mode, "heading": heading,
            "yaw_meas": yaw_meas, "timer": timer, "phi": phi, "act_level": jp.zeros(()),
            "act_filt": zeros_a, "last_action": zeros_a, "prev_action": zeros_a,
            "q_target": self.q_stand, "step": jp.zeros((), jp.int32),
            "rewards": {k_: jp.zeros(()) for k_ in self.cfg.rewards},
            "final_critic": jp.zeros(self.critic_size),
        }
        now = self._actor_obs(gyro, grav, info["cmd_s"], phi, self.cfg.gait.f0,
                              zeros_a, self.q_stand)
        hist = jp.tile(now, (self.cfg.history, 1))
        info["hist"] = hist
        critic = self._critic_obs(now, priv, info)
        info["final_critic"] = critic
        obs = {"actor": hist.reshape(-1), "critic": critic, "est": self._est_target(priv)}
        z = jp.zeros(())
        return LocoState(sim_state, obs, z, jp.zeros((), bool), jp.zeros((), bool), info)

    # -------------------------------------------------------------- gait
    def _targets(self, info, act_new, cmd_new, lvl_new):
        """Per-substep joint targets, linearly interpolating everything the
        policy/commands set at 50 Hz so the servo stream has no steps."""
        g = self.cfg.gait
        w = (jp.arange(1, self.n_sub + 1) / self.n_sub)[:, None]  # (n, 1)
        acts = info["act_filt"] + w * (act_new - info["act_filt"])  # (n, 14)
        cmds = info["cmd_s"] + w * (cmd_new - info["cmd_s"])  # (n, 3)
        lvls = info["act_level"] + w[:, 0] * (lvl_new - info["act_level"])  # (n,)

        speed = jp.linalg.norm(cmds[:, :2], axis=-1) + 0.15 * jp.abs(cmds[:, 2])
        f = g.f0 + g.f_gain * speed + g.df_max * acts[:, 0]
        phis = info["phi"] + jp.cumsum(f) * self.dt_phys
        h = g.h0 * (1.0 + g.dh_frac * acts[:, 1]) * lvls
        res = acts[:, 2:].reshape(-1, 4, 3) * self.res_scale

        def one(phi, f_k, h_k, cmd_k, res_k):
            d = gait_fn.stride_vectors(cmd_k, self.r_xy, g.duty / f_k)
            off = gait_fn.foot_offsets(gait_fn.leg_phases(phi, self.offsets), d, h_k, g.duty)
            return kin.legs_ik(self.feet0 + off + res_k, self.geo)

        q = jax.vmap(one)(phis, f, h, cmds, res)
        return q, jp.mod(phis[-1], 1.0), f[-1]

    # -------------------------------------------------------------- step
    def step(self, state: LocoState, action: jax.Array) -> LocoState:
        cfg, g, info = self.cfg, self.cfg.gait, state.info
        rng, k_sim, k_imu, k_cmd, k_reset, k_yaw = jax.random.split(info["rng"], 6)

        a = jp.clip(action, -1.0, 1.0)
        act_new = info["act_filt"] + self.alpha * (a - info["act_filt"])

        # command: heading hold on the compass yaw (mode 3), then the rate
        # limit (joystick shaping) — both identical on the robot
        cmd = info["cmd"]
        yaw_meas = self.sim.measure_yaw(state.sim, k_yaw)
        wz_hold, heading = heading_fn.hold_step(
            info["heading"], yaw_meas, info["yaw_meas"], cmd[2],
            jp.linalg.norm(cmd[:2]), cfg.cmd)
        hold = info["mode"] == 3
        cmd_eff = jp.where(hold, cmd.at[2].set(wz_hold), cmd)
        heading = jp.where(hold, heading, info["heading"])
        ramp = jp.array([cfg.cmd.ramp_v, cfg.cmd.ramp_v, cfg.cmd.ramp_wz]) * self.dt
        cmd_s = info["cmd_s"] + jp.clip(cmd_eff - info["cmd_s"], -ramp, ramp)

        # gait activation: lift feet only when motion is commanded
        speed = jp.linalg.norm(cmd_s[:2]) + 0.15 * jp.abs(cmd_s[2])
        lvl_target = jp.clip(speed / g.act_on, 0.0, 1.0)
        lvl = info["act_level"] + jp.clip(lvl_target - info["act_level"],
                                          -g.act_rate * self.dt, g.act_rate * self.dt)

        targets, phi, f = self._targets(info, act_new, cmd_s, lvl)
        sim_state = self.sim.step(state.sim, targets, k_sim)
        priv = self.sim.privileged(sim_state)
        gyro, grav = self.sim.measure_imu(sim_state, k_imu)

        # observations
        now = self._actor_obs(gyro, grav, cmd_s, phi, f, a, targets[-1])
        hist = jp.concatenate([info["hist"][1:], now[None]], axis=0)

        # termination
        tilt_bad = priv["gravity"][2] > -jp.cos(cfg.max_tilt)
        low = priv["base_height"] < cfg.min_height
        nan = jp.any(jp.isnan(sim_state.data.qpos))
        done = tilt_bad | low | nan
        step = info["step"] + 1
        trunc = (step >= cfg.episode_steps) & ~done

        rewards = self._rewards(priv, sim_state, cmd_s, a, info, done)
        w = cfg.rewards
        pos = sum(w[k_] * v for k_, v in rewards.items() if k_ != "termination") * self.dt
        reward = jp.maximum(pos, 0.0) + w["termination"] * rewards["termination"]

        # command resample
        timer = info["timer"] - 1
        new_cmd, new_mode, new_offset, new_timer = self._sample_command(k_cmd)
        new_heading = heading_fn.wrap(yaw_meas + new_offset)
        resample = timer <= 0
        new_info = {
            "rng": rng,
            "cmd": jp.where(resample, new_cmd, cmd),
            "cmd_s": cmd_s,
            "mode": jp.where(resample, new_mode, info["mode"]),
            "heading": jp.where(resample, new_heading, heading),
            "yaw_meas": yaw_meas,
            "timer": jp.where(resample, new_timer, timer),
            "phi": phi, "act_level": lvl, "act_filt": act_new,
            "last_action": a, "prev_action": info["last_action"],
            "q_target": targets[-1], "step": step, "rewards": rewards,
            "hist": hist,
        }
        critic = self._critic_obs(now, priv, new_info)
        new_info["final_critic"] = critic
        obs = {"actor": hist.reshape(-1), "critic": critic, "est": self._est_target(priv)}

        # auto-reset (brax style): swap in a fresh episode, keep terminal
        # reward/done/truncation and the final critic obs for bootstrap
        reset = self.reset(k_reset)
        end = done | trunc
        sim_out = Sim.select(end, reset.sim, sim_state)
        sel = lambda r_, c_: jax.lax.select(end, r_, c_)
        info_out = jax.tree_util.tree_map(sel, reset.info, new_info)
        info_out["final_critic"] = critic
        info_out["rewards"] = rewards
        obs_out = jax.tree_util.tree_map(sel, reset.obs, obs)
        return LocoState(sim_out, obs_out, reward, done, trunc, info_out)

    # -------------------------------------------------------------- rewards
    def _rewards(self, priv, sim_state, cmd_s, a, info, done):
        cfg = self.cfg
        v, w = priv["base_linvel"], priv["base_angvel"]
        moving = (jp.linalg.norm(cmd_s[:2]) + 0.15 * jp.abs(cmd_s[2])) > 0.02
        q = priv["joint_pos"]
        contact = priv["foot_contact"]
        return {
            "track_lin": jp.exp(-jp.sum(jp.square(cmd_s[:2] - v[:2])) / cfg.track_sigma_lin),
            "track_ang": jp.exp(-jp.square(cmd_s[2] - w[2]) / cfg.track_sigma_ang),
            "lin_vel_z": jp.square(v[2]),
            "ang_vel_xy": jp.sum(jp.square(w[:2])),
            "orientation": jp.sum(jp.square(priv["gravity"][:2])),
            "base_height": jp.square(priv["base_height"] - self.h_nom),
            "torques": jp.sum(jp.square(priv["torque"])),
            "joint_acc": jp.sum(sim_state.qacc_sq),
            "action_rate": jp.sum(jp.square(a - info["last_action"])),
            "action_acc": jp.sum(jp.square(a - 2 * info["last_action"] + info["prev_action"])),
            "residual": jp.sum(jp.square(a[2:])),
            "feet_slip": jp.sum(contact * jp.linalg.norm(priv["foot_vel"][:, :2], axis=-1)),
            "joint_limits": jp.sum(jp.clip(self.soft_lo - q, 0.0) + jp.clip(q - self.soft_hi, 0.0)),
            "stand_still": jp.sum(jp.abs(priv["joint_vel"])) * ~moving,
            "termination": done.astype(jp.float32),
        }
