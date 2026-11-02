"""Scout simulator layer: MJX/Warp physics + servo, IMU and DR models.

Policy-agnostic. One `step` = one control period: the joint targets the
robot's computer would send are pushed through the transport delay into
the servo torque law every physics step. The env layer above decides
what produces those targets (gait generator, IK, policy) and what the
actor/critic observe (`measure_imu` vs `privileged`).

All per-env functions are written single-env; vmap them for batches.
"""

from typing import NamedTuple

import jax
import jax.numpy as jp
import mujoco
import mujoco.mjx.warp as mjxw
import numpy as np
from mujoco import mjx

from scout_rl import constants as C
from scout_rl.sim import domain as dom_fn
from scout_rl.sim import imu as imu_fn
from scout_rl.sim import servo as servo_fn
from scout_rl.sim.config import SimConfig
from scout_rl.sim.terrain import Terrain

# warp + numpy >= 1.24 compatibility
np.bool = np.bool_


class SimState(NamedTuple):
    data: mjx.Data
    target_buf: jax.Array  # (action_delay_max + 1, 12) commanded targets
    imu_buf: jax.Array  # (imu_delay_max + 1, 6) [gyro, lpf gravity]
    grav_filt: jax.Array  # (3,) fusion low-pass state
    domain: dict  # per-episode randomization draw
    torque: jax.Array  # (12,) servo torque on the last physics step
    qacc_sq: jax.Array  # (12,) joint accel², mean over the last control period
    yaw_err: jax.Array  # (2,) compass error state [wander, jumps]
    delay: jax.Array  # current transport delay (physics steps; varies with jitter)
    step: jax.Array  # control steps since reset


class Sim:
    def __init__(self, cfg: SimConfig, n_envs: int = 1):
        self.cfg = cfg
        self.terrain = Terrain(cfg.terrain) if cfg.terrain is not None else None
        m = (
            self.terrain.build_model()
            if self.terrain
            else mujoco.MjModel.from_xml_path(C.SCENE_XML)
        )
        m.opt.timestep = cfg.physics_dt

        # actuators become pure torque motors: the servo law (sim/servo.py)
        # computes the torque each physics step from the delayed target.
        # The clamp here is only a safety net above the max stall torque;
        # per-env stall limits are applied in the law itself.
        tau_max = cfg.servo.max_stall_torque
        m.actuator_gaintype[:] = mujoco.mjtGain.mjGAIN_FIXED
        m.actuator_gainprm[:] = 0.0
        m.actuator_gainprm[:, 0] = 1.0
        m.actuator_biastype[:] = mujoco.mjtBias.mjBIAS_NONE
        m.actuator_biasprm[:] = 0.0
        m.actuator_ctrllimited[:] = 1
        m.actuator_ctrlrange[:] = [-tau_max, tau_max]
        m.actuator_forcelimited[:] = 1
        m.actuator_forcerange[:] = [-tau_max, tau_max]
        # nominal back-EMF (overridden per env when randomizing)
        m.dof_damping[C.QVEL_JOINT_START :] = cfg.servo.emf_damping
        self.mj_model = m

        self.mjx_model = mjx.put_model(m, impl="warp", graph_mode=mjxw.types.GraphMode.WARP_STAGED)
        # allocate once; mjx.make_data inside traced code leaks tracers
        # through the warp allocation cache
        nacon = cfg.terrain.naconmax_per_env if self.terrain else cfg.naconmax_per_env
        njmax = cfg.terrain.njmax if self.terrain else cfg.njmax
        self._data_template = mjx.make_data(m, impl="warp", naconmax=nacon * n_envs, njmax=njmax)

        # ids / addresses
        # the plane's "floor", or the terrain's heightfield blocks "floor_<i>"
        self.floor_geom_ids = jp.array(
            [
                i
                for i in range(m.ngeom)
                if m.geom(i).name == "floor" or m.geom(i).name.startswith("floor_")
            ]
        )
        self.foot_geom_ids = jp.array(
            [m.geom(n).id for n in ("fl_foot", "fr_foot", "bl_foot", "br_foot")]
        )
        # foot_contact_scale assumes direct-mode (negative) foot solref
        assert (m.geom_solref[np.asarray(self.foot_geom_ids)] < 0).all(), "feet need solref=(-k,-b)"
        self.imu_site_id = m.site("imu").id
        self.foot_site_ids = jp.array([m.site(n).id for n in C.FOOT_SITES])

        def adr(name, dim=3):
            a = m.sensor_adr[m.sensor(name).id]
            return jp.arange(a, a + dim)

        self.gyro_idx = adr(C.GYRO_SENSOR)
        self.linvel_idx = adr(C.LINVEL_SENSOR)
        self.foot_force_idx = jp.stack([adr(n) for n in C.FOOT_FORCE_SENSORS])
        self.foot_linvel_idx = jp.stack([adr(n) for n in C.FOOT_LINVEL_SENSORS])

        self.joint_lower = jp.array(m.jnt_range[1:, 0])
        self.joint_upper = jp.array(m.jnt_range[1:, 1])
        self.stand_pose = jp.array(m.key_qpos[0, C.QPOS_JOINT_START :])
        self.stand_height = float(m.key_qpos[0, 2])
        if self.terrain:
            # ground scan around each foot (critic): 3 x 3 grid in the yaw frame
            g = cfg.terrain.scan_spacing * jp.array([-1.0, 0.0, 1.0])
            self._scan = jp.stack(jp.meshgrid(g, g, indexing="ij"), -1).reshape(9, 2)
            # spawning: tile table, and the feet's xy offsets from the base at the keyframe
            self._tile_centre = jp.asarray(self.terrain.tiles["centre"], jp.float32)
            self._tile_level = jp.asarray(self.terrain.tiles["level"], jp.int32)
            d = mujoco.MjData(m)
            d.qpos[:] = m.key_qpos[0]
            d.qpos[:3] = 0.0
            mujoco.mj_kinematics(m, d)
            self._feet_xy = jp.asarray(
                d.site_xpos[[m.site(n).id for n in C.FOOT_SITES], :2], jp.float32
            )

        self._max_act_delay = cfg.max_action_delay_steps
        self._max_imu_delay = cfg.max_imu_delay_steps
        self._push_prob = cfg.control_dt / cfg.domain.push_interval_s if cfg.pushes else 0.0

    # ------------------------------------------------------------------
    def ground(self, x, y):
        """Ground height under (x, y): 0 on the plane, the terrain surface otherwise."""
        if self.terrain is None:
            return jp.zeros(jp.broadcast_shapes(jp.shape(x), jp.shape(y)))
        return self.terrain.ground(x, y, xp=jp)

    def near_edge(self, qpos):
        """Base within TerrainConfig.edge_stop of the heightfield's edge (False on the plane)."""
        if self.terrain is None:
            return jp.zeros((), bool)
        t, m = self.terrain, self.cfg.terrain.edge_stop
        x, y = qpos[0], qpos[1]
        return (x < t.x[0] + m) | (x > t.x[-1] - m) | (y < t.y[0] + m) | (y > t.y[-1] - m)

    def _spawn(self, rng, level, yaw=None):
        """Terrain spawn: (x, y, yaw, ground) on a tile of `level` (None: any
        tile), anywhere inside its margin, random heading (or `yaw` where it is
        not NaN; the position does not depend on it); ground = the highest
        point under the base and the four feet, so nothing starts buried."""
        k_t, k_p, k_y = jax.random.split(rng, 3)
        n = self._tile_level.shape[0]
        if level is None:
            tile = jax.random.randint(k_t, (), 0, n)
        else:  # uniform among the tiles of that level
            p = (self._tile_level == level).astype(jp.float32)
            tile = jax.random.choice(k_t, n, p=p / jp.sum(p))
        half = self.cfg.terrain.tile / 2 - self.cfg.terrain.spawn_margin
        xy = self._tile_centre[tile] + jax.random.uniform(k_p, (2,), minval=-half, maxval=half)
        drawn = jax.random.uniform(k_y, (), minval=-jp.pi, maxval=jp.pi)
        yaw = drawn if yaw is None else jp.where(jp.isnan(yaw), drawn, yaw)
        c, s = jp.cos(yaw), jp.sin(yaw)
        pts = (
            jp.concatenate([jp.zeros((1, 2)), self._feet_xy @ jp.array([[c, s], [-s, c]])], 0) + xy
        )
        return xy, yaw, jp.max(self.ground(pts[:, 0], pts[:, 1]))

    def reset(
        self,
        rng: jax.Array,
        joint_pos: jax.Array | None = None,
        base_height: float | None = None,
        level: jax.Array | None = None,
        yaw: jax.Array | None = None,
    ) -> SimState:
        """Fresh episode at `joint_pos` (default: stand keyframe).

        The joints start where the servos would actually hold them
        (command + calibration offset), and every history buffer starts
        full of the initial values — no startup transients. On terrain the
        robot spawns on a random tile (of `level`, if given) with a random
        heading (`yaw` overrides it where not NaN; evaluation only),
        `base_height` above the highest ground under it.
        """
        domain = dom_fn.sample_domain(rng, self.cfg)
        target = self.stand_pose if joint_pos is None else joint_pos
        target = jp.clip(target, self.joint_lower, self.joint_upper)
        q0 = jp.clip(target + domain["joint_offset"], self.joint_lower, self.joint_upper)

        qpos = jp.array(self.mj_model.key_qpos[0])
        qpos = qpos.at[2].set(self.stand_height if base_height is None else base_height)
        if self.terrain:  # separate key: the plane's draws stay exactly as before
            xy, yaw, g = self._spawn(jax.random.fold_in(rng, 1), level, yaw)
            qpos = qpos.at[:2].set(xy).at[2].add(g)
            qpos = qpos.at[3:7].set(jp.array([jp.cos(yaw / 2), 0.0, 0.0, jp.sin(yaw / 2)]))
        qpos = qpos.at[C.QPOS_JOINT_START :].set(q0)
        data = self._data_template.replace(
            qpos=qpos, qvel=jp.zeros(self.mj_model.nv), ctrl=jp.zeros(self.mj_model.nu)
        )
        data = mjx.forward(self.mjx_model, data)

        gyro = imu_fn.true_gyro(data, self.gyro_idx)
        gravity = imu_fn.true_gravity(data, self.imu_site_id)
        return SimState(
            data=data,
            target_buf=servo_fn.init_target_buffer(target, self._max_act_delay),
            imu_buf=imu_fn.init_buffer(gyro, gravity, self._max_imu_delay),
            grav_filt=gravity,
            domain=domain,
            torque=jp.zeros(C.NUM_JOINTS),
            qacc_sq=jp.zeros(C.NUM_JOINTS),
            yaw_err=jp.zeros(2),
            delay=domain["action_delay"],
            step=jp.zeros((), jp.int32),
        )

    # ------------------------------------------------------------------
    def model_for(self, domain: dict) -> mjx.Model:
        if not self.cfg.randomize:
            return self.mjx_model
        return dom_fn.apply_domain(
            self.mjx_model,
            domain,
            self.cfg,
            floor_geom_ids=self.floor_geom_ids,
            foot_geom_ids=self.foot_geom_ids,
        )

    def _push(self, data: mjx.Data, rng: jax.Array) -> mjx.Data:
        """Random xy base-velocity kick (Bernoulli per control step)."""
        rng_p, rng_v = jax.random.split(rng)
        do = jax.random.bernoulli(rng_p, self._push_prob)
        v = self.cfg.domain.push_vel_range
        kick = jax.random.uniform(rng_v, (2,), minval=-v, maxval=v)
        return data.replace(qvel=data.qvel.at[:2].add(jp.where(do, kick, 0.0)))

    def step(self, state: SimState, target: jax.Array, rng: jax.Array) -> SimState:
        """Advance one control period.

        target: (12,) held for the whole period (zero-order hold), or
        (n_substeps, 12) — one command per physics step, for controllers
        that stream a continuous trajectory to the servos.
        """
        cfg, domain = self.cfg, state.domain
        model = self.model_for(domain)
        kp, stall, _ = dom_fn.servo_params(domain, cfg)
        target = jp.clip(target, self.joint_lower, self.joint_upper)
        if target.ndim == 1:
            target = jp.broadcast_to(target, (cfg.n_substeps, C.NUM_JOINTS))

        rng_push, rng_compass = jax.random.split(rng)
        # comms: this period's delay target (jitter) and whether its packet
        # is lost (fold_in keeps the push/compass random streams unchanged)
        extra = jax.random.randint(jax.random.fold_in(rng, 11), (), 0, domain["delay_jitter"] + 1)
        delay_target = jp.minimum(domain["action_delay"] + extra, self._max_act_delay)
        drop = jax.random.bernoulli(jax.random.fold_in(rng, 12), domain["drop_prob"])
        data = state.data
        if cfg.pushes:
            data = self._push(data, rng_push)
        dr = cfg.domain
        yaw_err = imu_fn.compass_update(
            state.yaw_err,
            domain["compass_wander"],
            domain["compass_jump_rate"],
            dr.compass_jump_size,
            dr.compass_wander_tau,
            cfg.control_dt,
            rng_compass,
        )

        def substep(carry, target):
            data, buf, imu_buf, grav_filt, delay, tau_prev = carry
            # voltage sag: this step's stall torque from the bus voltage under
            # the previous step's load (identical to before when sag = 0)
            stall_now = cfg.servo.stall_torque_at(
                servo_fn.sagged_voltage(
                    domain["voltage"],
                    domain["voltage_sag"],
                    tau_prev,
                    stall * domain["joint_strength"],
                )
            )
            target = jp.where(drop, buf[0], target)  # lost packet: servo keeps the last one
            buf = servo_fn.push_target(buf, target)
            delay = servo_fn.next_delay(delay, delay_target)
            seen = servo_fn.delayed_target(buf, delay)
            tau = servo_fn.servo_torque(
                seen,
                data.qpos[C.QPOS_JOINT_START :],
                kp,
                stall_now * domain["joint_strength"],
                domain["deadband"],
                domain["joint_offset"],
                self.joint_lower,
                self.joint_upper,
            )
            data = mjx.step(model, data.replace(ctrl=tau))
            imu_buf, grav_filt = imu_fn.update(
                imu_buf,
                grav_filt,
                imu_fn.true_gyro(data, self.gyro_idx),
                imu_fn.true_gravity(data, self.imu_site_id),
                domain["gravity_alpha"],
            )
            return (data, buf, imu_buf, grav_filt, delay, tau), (
                tau,
                jp.square(data.qacc[C.QVEL_JOINT_START :]),
            )

        (data, buf, imu_buf, grav_filt, delay, _), (taus, qacc_sq) = jax.lax.scan(
            substep,
            (data, state.target_buf, state.imu_buf, state.grav_filt, state.delay, state.torque),
            target,
        )
        return state._replace(
            data=data,
            target_buf=buf,
            imu_buf=imu_buf,
            grav_filt=grav_filt,
            torque=taus[-1],
            qacc_sq=jp.mean(qacc_sq, axis=0),
            yaw_err=yaw_err,
            delay=delay,
            step=state.step + 1,
        )

    # ------------------------------------------------------------------
    def measure_imu(self, state: SimState, rng: jax.Array):
        """(gyro, gravity) exactly as the robot's BNO055 would report them."""
        d = state.domain
        return imu_fn.read(
            state.imu_buf,
            d["imu_delay"],
            imu_fn.tilt_matrix(d["imu_tilt"][0], d["imu_tilt"][1]),
            d["gyro_bias"],
            rng,
            self.cfg.imu.gyro_noise,
            self.cfg.imu.gravity_noise,
        )

    def measure_yaw(self, state: SimState, rng: jax.Array) -> jax.Array:
        """Heading as the BNO055 NDOF fusion would report it (rad)."""
        q = state.data.qpos[3:7]
        true_yaw = jp.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
        return imu_fn.compass_read(true_yaw, state.yaw_err, state.domain["compass_noise"], rng)

    def privileged(self, state: SimState) -> dict:
        """True state for the critic / estimator targets (never the actor)."""
        data = state.data
        rot = data.site_xmat[self.imu_site_id].reshape(3, 3)
        foot_force = data.sensordata[self.foot_force_idx]  # (4, 3)
        feet = data.site_xpos[self.foot_site_ids]  # (4, 3)
        return {
            "base_linvel": rot.T @ data.sensordata[self.linvel_idx],
            "base_angvel": imu_fn.true_gyro(data, self.gyro_idx),
            "gravity": imu_fn.true_gravity(data, self.imu_site_id),
            "base_height": data.qpos[2]
            - self.ground(data.qpos[0], data.qpos[1]),  # above the ground below
            "joint_pos": data.qpos[C.QPOS_JOINT_START :],
            "joint_vel": data.qvel[C.QVEL_JOINT_START :],
            "torque": state.torque,
            "foot_contact": (foot_force[:, 2] < -1.0).astype(jp.float32),
            "foot_height": feet[:, 2] - self.ground(feet[:, 0], feet[:, 1]),
            "foot_vel": data.sensordata[self.foot_linvel_idx],
            "domain": state.domain,
            **({"foot_scan": self.foot_scan(data)} if self.terrain else {}),
        }

    def foot_scan(self, data):
        """(4, 9) foot site height above the ground at a 3 x 3 grid
        (TerrainConfig.scan_spacing, axes along the base's heading) around each foot."""
        q = data.qpos[3:7]
        yaw = jp.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
        c, s = jp.cos(yaw), jp.sin(yaw)
        off = self._scan @ jp.array([[c, s], [-s, c]])  # (9, 2) in the world frame
        feet = data.site_xpos[self.foot_site_ids]  # (4, 3)
        pts = feet[:, None, :2] + off[None]
        return feet[:, None, 2] - self.ground(pts[..., 0], pts[..., 1])

    @staticmethod
    def select(cond: jax.Array, on_true: SimState, on_false: SimState) -> SimState:
        """Per-env SimState select for auto-reset.

        Only qpos/qvel/ctrl of the warp Data are swapped: mjx.step
        recomputes every derived field, and tree-selecting the whole
        warp Data pytree leaks tracers through its buffer registry.
        """

        def sel(a, b):
            return jax.lax.select(cond, a, b)

        data = on_false.data.replace(
            qpos=sel(on_true.data.qpos, on_false.data.qpos),
            qvel=sel(on_true.data.qvel, on_false.data.qvel),
            ctrl=sel(on_true.data.ctrl, on_false.data.ctrl),
        )
        rest = jax.tree_util.tree_map(
            sel, on_true._replace(data=None), on_false._replace(data=None)
        )
        return rest._replace(data=data)
