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

        # apply PD gains from config to the position actuators
        # (equivalent to <position kp=... kv=...> in MJCF)
        self._mj_model.actuator_gainprm[:, 0] = cfg.kp
        self._mj_model.actuator_biasprm[:, 1] = -cfg.kp
        self._mj_model.actuator_biasprm[:, 2] = -cfg.kd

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
        return 49

    @property
    def action_size(self) -> int:
        return 12

    @property
    def mjx_model(self) -> mjx.Model:
        return self._mjx_model

    def reset(self, rng: jax.Array) -> State:
        rng, rng_pose, rng_vel, rng_cmd = jax.random.split(rng, 4)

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

        # build mjx data from the pre-allocated template
        data = self._reset_data.replace(qpos=qpos, qvel=qvel, ctrl=ctrl)
        data = mjx.forward(self._mjx_model, data)

        # sample command
        command = cmd_fn.sample_command(rng_cmd, self._cfg)

        # initial obs
        observation = obs_fn.get_obs(
            data=data,
            command=command,
            last_action=jp.zeros(C.NUM_ACTUATORS),
            stand_pose=self._cfg.stand_pose,
            imu_site_id=self._imu_site_id,
            gyro_idx=self._gyro_idx,
            foot_force_idx=self._foot_force_idx,
            contact_threshold=self._cfg.contact_threshold,
        )

        # info
        info = {
            "rng": rng,
            "command": command,
            "last_action": jp.zeros(C.NUM_ACTUATORS),
            "step": jp.zeros((), dtype=jp.int32),
            "feet_air_time": jp.zeros(C.NUM_FEET),
            "last_contact": jp.zeros(C.NUM_FEET, dtype=bool),
            "truncation": jp.zeros((), dtype=bool),
            # placeholder so info trees match for brax-style auto-reset
            "final_observation": observation,
        }

        return State(
            data=data,
            obs=observation,
            reward=jp.zeros(()),
            done=jp.zeros(()),
            info=info,
        )

    def step(self, state: State, action: jax.Array) -> State:
        # action is delta on top of stand pose, scaled
        # policy outputs ~[-1, 1], scale brings it to reasonable joint range
        motor_targets = self._cfg.stand_pose + action * self._cfg.action_scale

        # step physics n times
        def substep(data, _):
            data = data.replace(ctrl=motor_targets)
            return mjx.step(self._mjx_model, data), None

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

        # observation
        observation = obs_fn.get_obs(
            data=data,
            command=state.info["command"],
            last_action=action,
            stand_pose=self._cfg.stand_pose,
            imu_site_id=self._imu_site_id,
            gyro_idx=self._gyro_idx,
            foot_force_idx=self._foot_force_idx,
            contact_threshold=self._cfg.contact_threshold,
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
                state.info["command"], local_linvel
            ),
            "tracking_ang_vel": rew_fn.tracking_ang_vel(state.info["command"], gyro),
            "orientation": rew_fn.orientation(gravity_vec),
            "base_height": rew_fn.base_height(data.qpos, self._cfg.stand_height),
            "ang_vel_xy": rew_fn.ang_vel_xy(gyro),
            "torques": rew_fn.torques(data),
            "action_rate": rew_fn.action_rate(action, state.info["last_action"]),
            "joint_vel": rew_fn.joint_vel(data),
            "feet_air_time": rew_fn.feet_air_time(
                air_time_at_contact,
                first_contact.astype(jp.float32),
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

        # weight and sum rewards
        reward = (
            sum(self._cfg.reward_weights.get(k, 0.0) * v for k, v in rewards.items())
            * self._cfg.control_dt
        )

        # update step counter, check episode end, resample command
        step = state.info["step"] + 1
        truncation = step >= self._cfg.episode_steps
        should_reset = done | truncation

        rng, cmd_rng, reset_rng = jax.random.split(state.info["rng"], 3)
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
            "step": step,
            "feet_air_time": feet_air_time,
            "last_contact": foot_contacts.astype(bool),
            "truncation": truncation,
            "final_observation": observation,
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
        observation = jax.lax.select(should_reset, reset_state.obs, observation)

        return State(
            data=data,
            obs=observation,
            reward=reward,
            done=done,
            info=info,
        )
