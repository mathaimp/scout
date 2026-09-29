import numpy as np
import jax
import jax.numpy as jp
import mujoco
from mujoco import mjx
import mujoco.mjx.warp as mjxw

from scout_rl import constants as C
from scout_rl.state import State
from scout_rl.configs.base import LocomotionConfig
from scout_rl import observations as obs_fn
from scout_rl import rewards as rew_fn
from scout_rl import termination as term_fn
from scout_rl import commands as cmd_fn
from scout_rl import gait as gait_fn
from scout_rl import kinematics as kin
from scout_rl import randomization as rand_fn

# Fixes for warp wierdness with cuda and numpy over 1.24
np.bool = np.bool_

# TODO: unused sensors (accelerometer, orientation)


class ScoutEnv:
    def __init__(self, cfg: LocomotionConfig, n_envs: int = 4096):
        self._cfg = cfg
        self._n_envs = n_envs

        # load model
        self._mj_model = mujoco.MjModel.from_xml_path(C.SCENE_XML)
        self._mj_model.opt.timestep = cfg.physics_dt

        # DS3235MG servo model: position actuator driven by the servo's
        # internal P gain, torque saturated at the stall limit, and
        # back-EMF speed limiting applied as joint damping (tau/omega).
        # With torque clamped at stall, the terminal joint speed is
        # exactly the servo's no-load speed (9.5 rad/s at 7.4 V).
        servo = cfg.servo
        self._mj_model.actuator_gainprm[:, 0] = servo.kp
        self._mj_model.actuator_biasprm[:, 1] = -servo.kp
        self._mj_model.actuator_biasprm[:, 2] = 0.0
        self._mj_model.actuator_forcerange[:, 0] = -servo.stall_torque
        self._mj_model.actuator_forcerange[:, 1] = servo.stall_torque
        self._mj_model.dof_damping[C.QVEL_JOINT_START :] = servo.emf_damping

        # gait-prior geometry: default body-to-foot targets and hip
        # origins from the stand keyframe FK; joint limits for IK clips
        key_data = mujoco.MjData(self._mj_model)
        mujoco.mj_resetDataKeyframe(self._mj_model, key_data, 0)
        mujoco.mj_forward(self._mj_model, key_data)
        base_pos = key_data.qpos[:3]
        self._default_feet = jp.array(
            [key_data.site(n).xpos - base_pos for n in C.FOOT_SITES]
        )
        self._hip_pos = jp.array(
            [self._mj_model.body(n).pos for n in C.HIP_BODIES]
        )
        self._leg_left = jp.array([True, False, True, False])
        self._joint_lowers = jp.array(self._mj_model.jnt_range[1:, 0])
        self._joint_uppers = jp.array(self._mj_model.jnt_range[1:, 1])

        # MJX alloc
        self._naconmax = cfg.naconmax_per_env * n_envs
        self._njmax = cfg.njmax

        # put model on GPU
        self._mjx_model = mjx.put_model(
            self._mj_model,
            impl="warp",
            graph_mode=mjxw.types.GraphMode.WARP_STAGED,
        )

        # data template: allocate once and reuse in reset — calling
        # mjx.make_data inside a traced step leaks tracers through the
        # warp allocation cache
        self._reset_data = mjx.make_data(
            self._mj_model,
            impl="warp",
            naconmax=self._naconmax,
            njmax=self._njmax,
        )

        # look up IDs
        self._imu_site_id = self._mj_model.site("imu").id

        self._foot_site_ids = jp.array(
            [self._mj_model.site(name).id for name in C.FOOT_SITES]
        )

        self._floor_geom_id = self._mj_model.geom("floor").id

        # sensor addresses
        def sensor_adr(name):
            sid = self._mj_model.sensor(name).id
            return self._mj_model.sensor_adr[sid]

        def _make_slice(adr, dim):
            return jp.arange(adr, adr + dim)

        def _make_batch_slice(adrs, dim):
            return jp.array([[adr + i for i in range(dim)] for adr in adrs])

        self._gyro_idx = _make_slice(sensor_adr(C.GYRO_SENSOR), 3)
        self._linvel_idx = _make_slice(sensor_adr(C.LINVEL_SENSOR), 3)

        foot_force_adrs_list = [sensor_adr(n) for n in C.FOOT_FORCE_SENSORS]
        foot_linvel_adrs_list = [sensor_adr(n) for n in C.FOOT_LINVEL_SENSORS]

        self._foot_force_idx = _make_batch_slice(foot_force_adrs_list, 3)  # (4, 3)
        self._foot_linvel_idx = _make_batch_slice(foot_linvel_adrs_list, 3)  # (4, 3)

        # soft joint limits (95% of hard limits)
        lowers = C.JOINT_LIMITS[:, 0]
        uppers = C.JOINT_LIMITS[:, 1]
        center = (lowers + uppers) / 2
        radius = (uppers - lowers) / 2
        self._soft_lowers = center - 0.95 * radius
        self._soft_uppers = center + 0.95 * radius

    @property
    def obs_size(self) -> int:
        return 25

    @property
    def action_size(self) -> int:
        return 14

    @property
    def mjx_model(self) -> mjx.Model:
        return self._mjx_model

    def reset(self, rng: jax.Array) -> State:
        rng, rng_pose, rng_vel, rng_cmd, rng_obs, rng_dom = jax.random.split(rng, 6)

        # initial joint angles: stand pose + small noise
        noise = jax.random.uniform(
            rng_pose, shape=(C.NUM_JOINTS,), minval=-0.05, maxval=0.05
        )
        qpos = jp.zeros(self._mj_model.nq)
        qpos = qpos.at[0].set(0.0)  # x
        qpos = qpos.at[1].set(0.0)  # y
        qpos = qpos.at[2].set(self._cfg.stand_height)  # z
        qpos = qpos.at[3].set(1.0)  # quat w
        qpos = qpos.at[4].set(0.0)  # quat x
        qpos = qpos.at[5].set(0.0)  # quat y
        qpos = qpos.at[6].set(0.0)  # quat z
        qpos = qpos.at[C.QPOS_JOINT_START :].set(self._cfg.stand_pose + noise)

        # initial velocities: tiny noise to break symmetry
        qvel = jax.random.uniform(
            rng_vel, shape=(self._mj_model.nv,), minval=-0.01, maxval=0.01
        )

        # ctrl: hold stand pose so actuators don't fight reset
        ctrl = self._cfg.stand_pose

        # gait state: clock at zero, no previous steps, unfiltered action
        t_td = jp.zeros(())
        prev_steps = jp.zeros((C.NUM_FEET, 3))
        filtered_action = jp.zeros(14)

        # build mjx data from the pre-allocated template
        data = self._reset_data.replace(qpos=qpos, qvel=qvel, ctrl=ctrl)
        data = mjx.forward(self._mjx_model, data)

        # sample command
        command = cmd_fn.sample_command(rng_cmd, self._cfg)

        # domain randomization draw (resampled every episode — the
        # auto-reset info swap picks up the fresh reset values)
        domain = rand_fn.sample_domain(rng_dom, self._cfg.domain_rand)

        # initial obs
        observation = obs_fn.get_obs(
            data=data,
            command=command,
            last_action=jp.zeros(14),
            imu_site_id=self._imu_site_id,
            gyro_idx=self._gyro_idx,
            phase=jp.zeros(()),
            rng=rng_obs,
            gyro_noise=self._cfg.gyro_noise,
            gravity_noise=self._cfg.gravity_noise,
        )

        # info
        info = {
            "rng": rng,
            "command": command,
            "last_action": jp.zeros(14),
            "filtered_action": jp.zeros(14),
            "t_td": t_td,
            "prev_steps": prev_steps,
            "domain": domain,
            "action_buffer": jp.zeros((2, 14)),
            "step": jp.zeros((), dtype=jp.int32),
            "gstep": jp.zeros((), dtype=jp.int32),
            "feet_air_time": jp.zeros(C.NUM_FEET),
            "swing_peak": jp.zeros(C.NUM_FEET),
            "last_contact": jp.zeros(C.NUM_FEET, dtype=bool),
            "truncation": jp.zeros((), dtype=bool),
            # placeholder so info trees match for brax-style auto-reset
            "final_observation": observation,
            # instrumentation placeholders (real values filled in step)
            "rewards": {k: jp.zeros(()) for k in rew_fn.DEFAULT_WEIGHTS},
            "linvel": jp.zeros(3),
            "base_height": jp.zeros(()),
            "contact_frac": jp.zeros(()),
            "phase": jp.zeros(()),
        }

        return State(
            data=data,
            obs=observation,
            reward=jp.zeros(()),
            done=jp.zeros((), dtype=bool),
            info=info,
        )

    def step(self, state: State, action: jax.Array) -> State:
        # curriculum scale (kept from the v5 machinery; only the tracking
        # kernel schedule is active now)
        gstep = state.info["gstep"] + 1
        s = jp.clip(gstep / self._cfg.curriculum_steps, 0.0, 1.0)

        # transport latency: buffer holds two steps of history; the
        # domain draw selects 10 ms (buffer[0], previous action) or
        # 20 ms (buffer[1]) per episode. ZOH like PWM frames.
        applied_action = jp.where(
            state.info["domain"]["delay2"],
            state.info["action_buffer"][1],
            state.info["action_buffer"][0],
        )
        action_buffer = jp.concatenate(
            [action[None], state.info["action_buffer"][:-1]], axis=0
        )

        # low-pass filter the modulation (upstream alpha = 0.7) so gait
        # parameters move smoothly
        filtered_action = self._cfg.gait_alpha * state.info[
            "filtered_action"
        ] + (1.0 - self._cfg.gait_alpha) * applied_action

        # gait parameters from the filtered modulations (upstream scales)
        clearance = self._cfg.gait_clearance + filtered_action[0] * self._cfg.gait_cd_scale
        z_body = -filtered_action[1] * self._cfg.gait_z_scale  # feet down == body up
        residuals = filtered_action[2:].reshape(4, 3) * self._cfg.gait_residual_scale

        # advance the Bezier gait one control step
        step_coords, t_td, prev_steps, phase = gait_fn.gait_step(
            command=state.info["command"],
            default_feet=self._default_feet,
            t_td=state.info["t_td"],
            prev_steps=state.info["prev_steps"],
            dt=self._cfg.control_dt,
            tswing=self._cfg.gait_tswing,
            stride_gain=self._cfg.gait_stride_gain,
            max_stride=self._cfg.gait_max_stride,
            clearance=clearance,
            penetration=self._cfg.gait_penetration,
        )

        # foot targets -> IK -> joint targets (clipped to joint ranges)
        foot_targets = self._default_feet + step_coords + residuals
        foot_targets = foot_targets + jp.array([0.0, 0.0, z_body])
        motor_targets = kin.legs_ik(foot_targets - self._hip_pos, self._leg_left)
        motor_targets = jp.clip(motor_targets, self._joint_lowers, self._joint_uppers)

        # per-env domain model: only the randomized leaves are batched
        # under vmap; the rest of the model tree stays shared static
        # (playground pattern). Disabled -> nominal model.
        if self._cfg.randomize:
            m = rand_fn.apply_domain(
                self._mjx_model,
                state.info["domain"],
                self._cfg.servo,
                floor_geom_id=self._floor_geom_id,
            )
        else:
            m = self._mjx_model

        # step physics n times
        def substep(data, _):
            data = data.replace(ctrl=motor_targets)
            return mjx.step(m, data), None

        data, _ = jax.lax.scan(substep, state.data, None, length=self._cfg.n_substeps)

        # get current state
        gravity_vec = obs_fn.get_gravity_vector(data, self._imu_site_id)
        foot_contacts = obs_fn.get_foot_contacts(
            data, self._foot_force_idx, self._cfg.contact_threshold
        )

        # update feet air time
        # first_contact: foot just touched down this step
        first_contact = (~state.info["last_contact"]) & foot_contacts.astype(bool)
        # increment air time for feet in air, reset for feet on ground
        feet_air_time = (
            state.info["feet_air_time"] + self._cfg.control_dt
        ) * ~foot_contacts.astype(bool)

        # swing duration at the moment of touchdown: air time accumulated
        # in previous steps plus the control step that just elapsed
        # (feet_air_time above is already zeroed by this step's contact)
        air_time_at_contact = state.info["feet_air_time"] + self._cfg.control_dt

        # foot world-z and per-foot swing apex (peak height since liftoff)
        foot_z = data.site_xpos[self._foot_site_ids][:, 2]
        swing_peak = jp.maximum(state.info["swing_peak"], foot_z)

        # observation
        rng, cmd_rng, obs_rng, reset_rng = jax.random.split(state.info["rng"], 4)
        observation = obs_fn.get_obs(
            data=data,
            command=state.info["command"],
            last_action=action,
            imu_site_id=self._imu_site_id,
            gyro_idx=self._gyro_idx,
            phase=phase,
            rng=obs_rng,
            gyro_noise=self._cfg.gyro_noise,
            gravity_noise=self._cfg.gravity_noise,
        )

        # termination
        done = term_fn.is_done(
            data=data,
            gravity_vec=gravity_vec,
            min_height=self._cfg.min_base_height,
            max_tilt=self._cfg.max_base_tilt,
        )

        # rewards
        gyro = data.sensordata[self._gyro_idx]
        local_linvel = obs_fn.get_local_linvel(
            data, self._imu_site_id, self._linvel_idx
        )

        rewards = {
            "tracking_lin_vel": rew_fn.tracking_lin_vel(
                state.info["command"],
                local_linvel,
                # kernel tightens gradually (v2's 0.25 -> sigma_end)
                sigma=self._cfg.sigma_start
                + (self._cfg.sigma_end - self._cfg.sigma_start) * s,
            ),
            "tracking_ang_vel": rew_fn.tracking_ang_vel(state.info["command"], gyro),
            "orientation": rew_fn.orientation(gravity_vec),
            "base_height": rew_fn.base_height(data.qpos, self._cfg.stand_height),
            "pose": rew_fn.pose(
                data.qpos[C.QPOS_JOINT_START :], self._cfg.stand_pose
            ),
            "lin_vel_z": rew_fn.lin_vel_z(data),
            "ang_vel_xy": rew_fn.ang_vel_xy(gyro),
            "torques": rew_fn.torques(data),
            "action_rate": rew_fn.action_rate(action, state.info["last_action"]),
            "joint_vel": rew_fn.joint_vel(data),
            "feet_air_time": rew_fn.feet_air_time(
                air_time_at_contact,
                first_contact.astype(jp.float32),
                state.info["command"],
            ),
            "gait_contact": rew_fn.gait_contact(
                foot_contacts, phase, state.info["command"]
            ),
            "feet_clearance": rew_fn.feet_clearance(
                foot_z,
                data.sensordata[self._foot_linvel_idx],
                foot_contacts,
                self._cfg.max_foot_height,
            ),
            "feet_height": rew_fn.feet_height(
                swing_peak,
                first_contact.astype(jp.float32),
                self._cfg.max_foot_height,
                state.info["command"],
            ),
            "feet_slip": rew_fn.feet_slip(data, foot_contacts, self._foot_linvel_idx),
            "joint_limits": rew_fn.joint_limits(
                data, self._soft_lowers, self._soft_uppers
            ),
            "stand_still": rew_fn.stand_still(
                state.info["command"], data, self._cfg.stand_pose
            ),
            "termination": rew_fn.termination(done),
        }

        # weight and sum rewards. Gait-shaping terms ramp with the
        # curriculum so t=0 is exactly the v2 landscape. Only_positive_
        # rewards (legged_gym / playground convention): the per-step total
        # is floored at zero, so a failing policy can never profit by
        # ending its episode — death's cost is the forfeited future
        # reward flow, not a fine
        weights = dict(self._cfg.reward_weights)
        for ramped in ("feet_clearance", "feet_height"):
            weights[ramped] = weights.get(ramped, 0.0) * s

        reward = jp.clip(
            sum(weights.get(k, 0.0) * v for k, v in rewards.items())
            * self._cfg.control_dt,
            0.0,
        )

        # reset swing apex for feet that touched down this step
        swing_peak = swing_peak * ~foot_contacts.astype(bool)

        # update step counter, check episode end, resample command
        step = state.info["step"] + 1
        truncation = step >= self._cfg.episode_steps
        should_reset = done | truncation

        # rng was split from state.info["rng"] at the observation block
        command = cmd_fn.maybe_resample_command(
            cmd_rng,
            state.info["command"],
            step,
            self._cfg,
            self._cfg.cmd_resample_every,
        )

        # build new info
        info = {
            "rng": rng,
            "command": command,
            "last_action": action,
            "filtered_action": filtered_action,
            "t_td": t_td,
            "prev_steps": prev_steps,
            "domain": state.info["domain"],
            "action_buffer": action_buffer,
            "step": step,
            "gstep": gstep,
            "feet_air_time": feet_air_time,
            "swing_peak": swing_peak,
            "last_contact": foot_contacts.astype(bool),
            "truncation": truncation,
            "final_observation": observation,
            # instrumentation (swapped to zeros on terminal steps by auto-reset)
            "rewards": rewards,
            "linvel": local_linvel,
            "base_height": data.qpos[2],
            "contact_frac": jp.mean(foot_contacts),
            "phase": phase,
        }

        # brax-style auto-reset: on done/truncation swap in a fresh episode,
        # but return the terminal reward/done of the finished one; terminal
        # obs is kept in info["final_observation"] for value bootstrapping
        reset_state = self.reset(reset_rng)

        # only qpos/qvel/ctrl need swapping: mjx.step recomputes all derived
        # fields each step, and tree-selecting the whole warp Data pytree
        # leaks tracers through the warp buffer registry
        def _select(reset, current):
            return jax.lax.select(should_reset, reset, current)

        data = data.replace(
            qpos=_select(reset_state.data.qpos, data.qpos),
            qvel=_select(reset_state.data.qvel, data.qvel),
            ctrl=_select(reset_state.data.ctrl, data.ctrl),
        )
        info = jax.tree_util.tree_map(
            lambda r, c: jax.lax.select(should_reset, r, c), reset_state.info, info
        )
        info["final_observation"] = observation
        info["truncation"] = truncation
        # keep terminal-step per-term rewards for logging — the tree_map
        # above swaps in the reset (zeros) on terminal steps, which hid
        # the termination cost from the per-term TB curves
        info["rewards"] = rewards
        # curriculum counter is global — must survive the episode swap
        info["gstep"] = gstep
        observation = jax.lax.select(should_reset, reset_state.obs, observation)

        return State(
            data=data,
            obs=observation,
            reward=reward,
            done=done,
            info=info,
        )
