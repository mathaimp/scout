"""Checks for the simulator layer (scout_rl/sim).

    python -m scout_rl.test_sim

CPU checks always run; MJX checks need a GPU visible to JAX.
"""

from dataclasses import replace

import mujoco
import numpy as np
import warp as wp

wp.config.log_level = wp.LOG_WARNING  # no init banner or per-module "load ... took X ms" lines
wp.init()
import jax
import jax.numpy as jp

from scout_rl import constants as C
from scout_rl.sim import domain as dom_fn
from scout_rl.sim import imu as imu_fn
from scout_rl.sim import servo as servo_fn
from scout_rl.sim.config import SimConfig


# ---------------------------------------------------------------- model
def check_floor_friction_priority():
    # floor has priority=1, so ITS friction is used even below the feet's
    # default 1.0 (MuJoCo otherwise mixes with max -> DR was a no-op)
    m = mujoco.MjModel.from_xml_path(C.SCENE_XML)
    floor = m.geom("floor").id
    for mu in (0.3, 1.2):
        m.geom_friction[floor, 0] = mu
        d = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, d, 0)
        for _ in range(200):
            mujoco.mj_step(m, d)
        used = {round(float(d.contact[i].friction[0]), 4) for i in range(d.ncon)}
        assert d.ncon > 0 and used == {mu}, (mu, used)
    print("floor friction priority check ok: contacts use the floor's mu")


def check_hip_com():
    # hip COM must lie between the abduction axis and the upper-leg joint
    # plane (where the two shoulder servos sit), not 7.5 cm outboard
    m = mujoco.MjModel.from_xml_path(C.SCENE_XML)
    for name in C.HIP_BODIES:
        b = m.body(name).id
        y = abs(m.body_ipos[b][1])
        child = [c for c in range(m.nbody) if m.body_parentid[c] == b][0]
        assert 0.0 < y < abs(m.body_pos[child][1]), (name, m.body_ipos[b])
    assert abs(m.body_mass.sum() - 2.96) < 1e-6, m.body_mass.sum()
    print("hip COM check ok: inboard of the upper-leg joint, mass unchanged (2.96 kg)")


def check_foot_symmetry():
    # the foot SITES (gait/IK reference points) are mirror-symmetric. The
    # collision caps are the exported LEFT/RIGHT_FOOT.stl (the right one sits
    # 1.6 mm further forward along the shin, like the right shin mesh) — see
    # check_foot_geoms
    m = mujoco.MjModel.from_xml_path(C.SCENE_XML)
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    feet = np.array([d.site(n).xpos - d.qpos[:3] for n in C.FOOT_SITES])
    for left, right in ((0, 1), (2, 3)):  # FL/FR, BL/BR
        assert np.allclose(feet[left, 0], feet[right, 0], atol=1e-6), "x asymmetry"
        assert np.allclose(feet[left, 2], feet[right, 2], atol=1e-6), "z asymmetry"
        assert np.allclose(feet[left, 1], -feet[right, 1], atol=1e-6), "y asymmetry"
    print("foot symmetry check ok")


def check_foot_geoms():
    # feet collide as the TPU caps' convex hulls (<= 32 vertices), with
    # their soles 15-18 mm below the foot sites; the sole depths replace
    # the old 19 mm sphere radius in the env (nominal height, clearance obs)
    from scout_rl.loco.env import FOOT_GEOMS, sole_depths

    m = mujoco.MjModel.from_xml_path(C.SCENE_XML)
    for g in FOOT_GEOMS:
        gid = m.geom(g).id
        assert m.geom_type[gid] == mujoco.mjtGeom.mjGEOM_MESH, g
        mid = m.geom_dataid[gid]
        assert 0 < m.mesh_graph[m.mesh_graphadr[mid]] <= 32, (g, "hull vertices")
    sole = sole_depths(m)
    assert np.all((sole > 0.015) & (sole < 0.018)), sole
    print(
        f"foot geom check ok: convex hulls, sole depth below site {np.round(sole * 1000, 1)} mm (FL FR BL BR)"
    )


# ---------------------------------------------------------------- servo
def check_delay_buffer():
    buf = servo_fn.init_target_buffer(jp.zeros(2), 10)
    for t in range(1, 21):  # push targets 1..20
        buf = servo_fn.push_target(buf, jp.full(2, float(t)))
    for d in (0, 3, 10):
        got = float(servo_fn.delayed_target(buf, jp.array(d))[0])
        assert got == 20 - d, (d, got)
    # fresh buffer reads the initial target at any delay (no transient)
    buf = servo_fn.init_target_buffer(jp.full(2, 0.7), 10)
    assert float(servo_fn.delayed_target(buf, jp.array(10))[0]) == np.float32(0.7)
    # in-order delivery: delay drops at once, grows <= 1 step per step
    d = jp.array(10)
    seq = []
    for target in (10, 15, 15, 15, 12, 4, 4):
        d = servo_fn.next_delay(d, jp.array(target))
        seq.append(int(d))
    assert seq == [10, 11, 12, 13, 12, 4, 4], seq
    print("delay buffer check ok (incl. in-order jitter rule)")


def check_servo_law():
    lo, hi = jp.full(1, -1.0), jp.full(1, 1.0)
    kw = dict(kp=40.0, stall=3.0, lower=lo, upper=hi)
    z = jp.zeros(1)
    # inside the deadband: no torque
    t = servo_fn.servo_torque(jp.full(1, 0.004), z, deadband=0.005, offset=z, **kw)
    assert float(t[0]) == 0.0, t
    # outside: kp on the excess only (continuous dead zone)
    t = servo_fn.servo_torque(jp.full(1, 0.015), z, deadband=0.005, offset=z, **kw)
    assert np.isclose(float(t[0]), 40.0 * 0.010), t
    # saturation at stall
    t = servo_fn.servo_torque(jp.full(1, 0.5), z, deadband=0.0, offset=z, **kw)
    assert float(t[0]) == 3.0, t
    # offset moves the equilibrium: target 0 holds at +offset
    t = servo_fn.servo_torque(z, jp.full(1, 0.02), deadband=0.0, offset=jp.full(1, 0.02), **kw)
    assert abs(float(t[0])) < 1e-6, t
    # goal is clipped at the joint stop
    t = servo_fn.servo_torque(jp.full(1, 5.0), jp.full(1, 1.0), deadband=0.0, offset=z, **kw)
    assert float(t[0]) == 0.0, t
    # per-joint stall (weak / limp servo): each joint saturates at its own limit
    stall = 3.0 * jp.array([1.0, 0.5, 0.0])
    t = servo_fn.servo_torque(
        jp.full(3, 0.5),
        jp.zeros(3),
        kp=40.0,
        stall=stall,
        deadband=0.0,
        offset=jp.zeros(3),
        lower=jp.full(3, -1.0),
        upper=jp.full(3, 1.0),
    )
    assert jp.allclose(t, jp.array([3.0, 1.5, 0.0])), t
    # voltage sag: proportional to the mean fraction of stall used, clipped to [0, 1]
    st3 = jp.full(3, 3.0)
    assert np.isclose(float(servo_fn.sagged_voltage(7.4, 1.0, jp.zeros(3), st3)), 7.4)
    assert np.isclose(
        float(servo_fn.sagged_voltage(7.4, 1.0, jp.array([3.0, -1.5, 0.0]), st3)), 6.9
    )
    assert np.isclose(float(servo_fn.sagged_voltage(7.4, 1.0, jp.full(3, 9.0), st3)), 6.4)
    print(
        "servo law check ok: deadband, saturation, offset, joint-stop clip, per-joint strength, sag"
    )


def check_servo_speed_cpu():
    # suspended leg, unloaded 60° step on an upper-leg joint at each
    # datasheet voltage: peak speed must sit just under no-load, and
    # 60° should take a little longer than the datasheet's best case
    cfg = SimConfig(randomize=False, pushes=False)
    rows = []
    for v, t_sheet in ((5.0, 0.13), (6.0, 0.12), (7.4, 0.11)):
        servo = replace(cfg.servo, voltage=v)
        m = mujoco.MjModel.from_xml_path(C.SCENE_XML)
        m.opt.timestep = cfg.physics_dt
        m.opt.gravity[:] = 0.0
        m.actuator_biastype[:] = mujoco.mjtBias.mjBIAS_NONE
        m.actuator_biasprm[:] = 0.0
        m.actuator_gainprm[:, 0] = 1.0
        m.actuator_ctrlrange[:] = [-4.0, 4.0]
        m.actuator_forcerange[:] = [-4.0, 4.0]
        m.dof_damping[6:] = servo.emf_damping
        d = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, d, 0)
        lo, hi = m.jnt_range[1:, 0], m.jnt_range[1:, 1]
        target = d.qpos[7:].copy()
        j = 1  # fl_upper
        q0 = target[j]
        target[j] += np.radians(60)
        t, vmax = 0.0, 0.0
        while d.qpos[7 + j] < q0 + np.radians(59) and t < 1.0:
            d.qpos[:7] = [0, 0, 1.0, 1, 0, 0, 0]
            d.qvel[:6] = 0.0
            d.ctrl[:] = np.asarray(
                servo_fn.servo_torque(
                    target,
                    d.qpos[7:],
                    servo.kp,
                    servo.stall_torque,
                    0.0,
                    np.zeros(12),
                    lo,
                    hi,
                )
            )
            mujoco.mj_step(m, d)
            t += cfg.physics_dt
            vmax = max(vmax, d.qvel[6 + j])
        rows.append((v, t, t_sheet, vmax, servo.no_load_speed))
        assert vmax <= 1.02 * servo.no_load_speed, (v, vmax)
        assert t_sheet <= t <= 1.5 * t_sheet, (v, t, t_sheet)
    for v, t, ts, vm, vn in rows:
        print(
            f"  {v:.1f} V: 60° in {t * 1000:.0f} ms (datasheet {ts * 1000:.0f}), "
            f"peak {vm:.2f} rad/s (no-load {vn:.2f})"
        )
    print("servo speed check ok")


def check_voltage_extrapolation():
    # 5.0-7.4 V follows the datasheet points; below 5.0 V the 5-6 V segment
    # extends linearly (stress tests only); above 7.4 V it is clipped
    s = SimConfig().servo
    for v, tau, w in ((5.0, 2.84, 8.06), (6.0, 3.14, 8.73), (7.4, 3.43, 9.52)):
        assert np.isclose(float(s.stall_torque_at(v)), tau) and np.isclose(
            float(s.no_load_speed_at(v)), w
        )
    slope = (3.14 - 2.84) / 1.0
    assert np.isclose(float(s.stall_torque_at(4.5)), 2.84 - 0.5 * slope)
    assert float(s.no_load_speed_at(4.0)) < float(s.no_load_speed_at(4.5)) < 8.06
    assert np.isclose(float(s.stall_torque_at(3.0)), float(s.stall_torque_at(4.0)))  # V_MIN clip
    assert np.isclose(float(s.stall_torque_at(9.0)), 3.43)
    print(
        f"voltage extrapolation check ok: 4.5 V -> {float(s.stall_torque_at(4.5)):.2f} N·m, "
        f"{float(s.no_load_speed_at(4.5)):.2f} rad/s"
    )


# ---------------------------------------------------------------- imu
def check_imu_model():
    g_true, w_true = jp.array([0.0, 0.0, -1.0]), jp.array([0.1, -0.2, 0.3])
    buf = imu_fn.init_buffer(w_true, g_true, 5)
    # alpha=1 passes gravity straight through
    buf, gf = imu_fn.update(buf, g_true, w_true, jp.array([0.0, 1.0, 0.0]), 1.0)
    assert jp.allclose(gf, jp.array([0.0, 1.0, 0.0]))
    # lag: alpha<1 moves only part way
    _, gf2 = imu_fn.update(buf, g_true, w_true, jp.array([0.0, 1.0, 0.0]), 0.25)
    assert jp.allclose(gf2, jp.array([0.0, 0.25, -0.75]))
    # delay: newest sample at 0, old one at 1
    gyro0, grav0 = imu_fn.read(
        buf, jp.array(0), jp.eye(3), jp.zeros(3), jax.random.PRNGKey(0), 0.0, 0.0
    )
    gyro1, grav1 = imu_fn.read(
        buf, jp.array(1), jp.eye(3), jp.zeros(3), jax.random.PRNGKey(0), 0.0, 0.0
    )
    assert jp.allclose(grav0, jp.array([0.0, 1.0, 0.0])) and jp.allclose(grav1, g_true)
    # bias + tilt: a 0.1 rad roll mount error shows up in level gravity
    tilt = imu_fn.tilt_matrix(0.1, 0.0)
    g, gr = imu_fn.read(
        imu_fn.init_buffer(w_true, g_true, 0),
        jp.array(0),
        tilt,
        jp.full(3, 0.01),
        jax.random.PRNGKey(0),
        0.0,
        0.0,
    )
    assert jp.allclose(g, tilt @ w_true + 0.01, atol=1e-6)
    assert np.isclose(float(jp.arctan2(-gr[1], -gr[2])), -0.1, atol=1e-5), gr
    assert np.isclose(float(jp.linalg.norm(gr)), 1.0)
    print("IMU model check ok: lag, delay, tilt, bias, unit gravity")


def check_compass_model():
    # perfect when the levels are 0; OU wander has the configured
    # stationary std; jumps arrive at ~rate; readings wrap to [-pi, pi)
    dt, tau, n = 0.02, 2.0, 4000
    step = jax.jit(jax.vmap(lambda e, k, w, r: imu_fn.compass_update(e, w, r, 0.17, tau, dt, k)))
    err = jp.zeros((n, 2))
    w_std = jp.full(n, 0.05)
    rate = jp.full(n, 0.05)
    keys = jax.random.split(jax.random.PRNGKey(0), 1500)
    for k in keys:  # 30 s per env
        err = step(err, jax.random.split(k, n), w_std, rate)
    wander = float(jp.std(err[:, 0]))
    jumped = float(jp.mean(err[:, 1] != 0.0))
    expect_jumped = 1.0 - np.exp(-0.05 * 30.0)
    assert abs(wander - 0.05) < 0.005, wander
    assert abs(jumped - expect_jumped) < 0.04, (jumped, expect_jumped)
    zero = imu_fn.compass_update(jp.zeros(2), 0.0, 0.0, 0.17, tau, dt, jax.random.PRNGKey(1))
    assert jp.all(zero == 0.0)
    y = imu_fn.compass_read(jp.pi - 0.01, jp.array([0.02, 0.0]), 0.0, jax.random.PRNGKey(2))
    assert np.isclose(float(y), -jp.pi + 0.01, atol=1e-5), y
    print(
        f"compass model check ok: wander std {wander:.3f} (cfg 0.05), "
        f"jumped within 30 s {jumped:.2f} (expect {expect_jumped:.2f}), wraps"
    )


# ---------------------------------------------------------------- domain
def check_domain_sampling():
    cfg = SimConfig()
    dr = cfg.domain
    nominal = dom_fn.nominal_domain(cfg)
    draws = jax.vmap(lambda k: dom_fn.sample_domain(k, cfg))(
        jax.random.split(jax.random.PRNGKey(0), 4096)
    )
    # identical pytree structure + dtypes (required by select / vmap)
    assert jax.tree_util.tree_structure(nominal) == jax.tree_util.tree_structure(
        dom_fn.sample_domain(jax.random.PRNGKey(1), cfg)
    )
    for k in nominal:
        assert draws[k].dtype == nominal[k].dtype, k

    def within(k, lo, hi):
        x = np.asarray(draws[k])
        assert x.min() >= lo - 1e-6 and x.max() <= hi + 1e-6, (k, x.min(), x.max())

    within("floor_friction", *dr.floor_friction_range)
    within("voltage", *dr.voltage_range)
    within("deadband", *dr.deadband_range)
    within("joint_offset", -dr.joint_offset_range, dr.joint_offset_range)
    within("foot_contact_scale", *dr.foot_contact_scale_range)
    fcs = np.asarray(draws["foot_contact_scale"])
    geo_mid = np.sqrt(dr.foot_contact_scale_range[0] * dr.foot_contact_scale_range[1])
    assert abs(np.median(fcs) / geo_mid - 1.0) < 0.05, np.median(fcs)  # log-uniform
    lo, hi = cfg.steps(dr.action_delay_range_s[0]), cfg.steps(dr.action_delay_range_s[1])
    delays = np.asarray(draws["action_delay"])
    assert delays.min() == lo and delays.max() == hi, (delays.min(), delays.max())
    assert (lo, hi) == (33, 43), (lo, hi)  # Mini Pupper 2: 76 ms ± 10 ms
    # randomize=False -> nominal, exactly
    off = dom_fn.sample_domain(jax.random.PRNGKey(3), replace(cfg, randomize=False))
    assert all(jp.array_equal(off[k], nominal[k]) for k in nominal)
    print(
        f"domain sampling check ok: action delay {lo}-{hi} steps "
        f"({lo * cfg.physics_dt * 1000:.0f}-{hi * cfg.physics_dt * 1000:.0f} ms)"
    )


# ---------------------------------------------------------------- mjx
def check_terrain():
    # terrain generator: the ground lookup is MuJoCo's own heightfield surface,
    # the floor keeps the plane's contact settings, the border is flat, and
    # roughness / undulation grow with the level as configured
    import jax.numpy as jnp
    from numpy.lib.stride_tricks import sliding_window_view

    from scout_rl.sim.config import TerrainConfig
    from scout_rl.sim.terrain import Terrain

    cfg = TerrainConfig(levels=4, copies=3, tile=3.0, border=1.0, seed=3, block=4.0)
    T = Terrain(cfg)
    m = T.build_model()
    d = mujoco.MjData(m)
    d.qpos[:3] = [0.0, 0.0, 50.0]  # robot out of the way of the rays
    mujoco.mj_forward(m, d)
    rng = np.random.default_rng(0)
    px = np.concatenate([rng.uniform(T.x[0] + 0.01, T.x[-1] - 0.01, 600), T.tiles["centre"][:, 0]])
    py = np.concatenate([rng.uniform(T.y[0] + 0.01, T.y[-1] - 0.01, 600), T.tiles["centre"][:, 1]])
    ray = np.empty_like(px)
    for i in range(len(px)):
        gid = np.array([-1], np.int32)
        ray[i] = 10.0 - mujoco.mj_ray(
            m, d, np.array([px[i], py[i], 10.0]), np.array([0.0, 0.0, -1.0]), None, 1, -1, gid
        )
    err = np.abs(ray - T.ground(px, py)).max()
    assert err < 1e-5, err
    assert (
        np.abs(
            np.asarray(T.ground(jnp.asarray(px), jnp.asarray(py), xp=jnp)) - T.ground(px, py)
        ).max()
        < 1e-5
    )
    # every block heightfield: contact settings copied from the plane, and no
    # point farther than block * 0.75 from its geom centre (float32 contacts)
    plane = mujoco.MjModel.from_xml_path(C.SCENE_XML)
    fp = plane.geom("floor").id
    blocks = [i for i in range(m.ngeom) if m.geom(i).name.startswith("floor_")]
    assert len(blocks) == len(T.blocks()) > 1
    for ft in blocks:
        for attr in (
            "geom_friction",
            "geom_priority",
            "geom_contype",
            "geom_conaffinity",
            "geom_solref",
            "geom_solimp",
        ):
            assert np.allclose(getattr(plane, attr)[fp], getattr(m, attr)[ft]), attr
        hf = m.hfield_size[m.geom_dataid[ft]]
        assert np.hypot(hf[0], hf[1]) <= 0.75 * cfg.block, hf
    edge = int(round((cfg.border - cfg.blend) / cfg.res))
    assert (
        max(
            np.abs(T.H[:edge]).max(),
            np.abs(T.H[-edge:]).max(),
            np.abs(T.H[:, :edge]).max(),
            np.abs(T.H[:, -edge:]).max(),
        )
        == 0.0
    )
    # per row: roughness (deviation from a 25 cm average) and undulation slope
    rough, slope = [], []
    for r in range(cfg.levels):
        rows = np.abs(T.y - r * cfg.tile) < cfg.tile / 2 - 0.5
        cols = (T.x > -cfg.tile / 2 + 0.5) & (T.x < (cfg.copies - 0.5) * cfg.tile - 0.5)
        h = T.H[np.ix_(rows, cols)]
        hs = sliding_window_view(h, (5, 5)).mean((-1, -2))
        rough.append((h[2:-2, 2:-2] - hs).std())
        gy, gx = np.gradient(hs, cfg.res)
        slope.append(np.degrees(np.arctan(np.percentile(np.hypot(gx, gy), 95))))
    assert np.all(np.diff(rough) > 0) and np.all(np.diff(slope) > 0), (rough, slope)
    assert abs(slope[-1] - cfg.slope_deg[1]) < 2.0, slope
    print(
        f"terrain check ok: lookup = ray to {err * 1000:.4f} mm across {len(blocks)} blocks, plane contact "
        f"settings, flat border, "
        f"roughness / slope grow with the level (top: undulation p95 {slope[-1]:.1f}°)"
    )


def gpu_available() -> bool:
    try:
        return len(jax.devices("gpu")) > 0
    except RuntimeError:
        return False


def check_mjx_delay_response():
    # control_dt == physics_dt -> one Sim.step per physics step, so the
    # torque response to a target step can be timed to the step
    from scout_rl.sim.core import Sim

    # Paired twins: env 0 keeps the stand target, env 1 gets a step.
    # Warp's parallel contact solve makes worlds differ at float32
    # round-off (~1e-6 N·m) once in contact; the step itself is N·m-scale,
    # so a 0.5 N·m gap marks the instant the command leaves the delay line.
    cfg = SimConfig(control_dt=0.002, randomize=False, pushes=False)
    sim = Sim(cfg, n_envs=2)
    delay = cfg.steps(cfg.nominal_action_delay_s)
    step = jax.jit(jax.vmap(sim.step))
    st = jax.vmap(sim.reset)(jax.random.split(jax.random.PRNGKey(0), 2))
    rngs = jax.random.split(jax.random.PRNGKey(1), 2)
    stand = jp.broadcast_to(sim.stand_pose, (2, 12))
    for _ in range(500):  # 1 s: drop onto the floor and settle
        st = step(st, stand, rngs)
    stepped = stand.at[1, 1].add(0.3)
    first = None
    for k in range(delay + 5):
        st = step(st, stepped, rngs)
        diff = float(jp.abs(st.torque[1] - st.torque[0]).max())
        if first is None and diff > 0.5:
            first = k
    assert first == delay, (first, delay)
    print(
        f"MJX delay check ok: torque responds {first} physics steps "
        f"({first * cfg.physics_dt * 1000:.0f} ms) after the command"
    )


def check_mjx_cpu_parity():
    # nominal robot holding stand: MJX/warp vs CPU MuJoCo with the same
    # servo law and delay must agree (sim-to-sim sanity)
    from scout_rl.sim.core import Sim

    cfg = SimConfig(randomize=False, pushes=False)
    sim = Sim(cfg, n_envs=1)
    step = jax.jit(sim.step)
    st = sim.reset(jax.random.PRNGKey(0))
    # squat 0.2 rad on knees after 0.5 s to excite dynamics
    squat = sim.stand_pose.at[C.LOWER_JOINTS].add(-0.2).at[C.UPPER_JOINTS].add(0.1)
    n_ctrl = int(2.0 / cfg.control_dt)
    for i in range(n_ctrl):
        st = step(st, sim.stand_pose if i < n_ctrl // 4 else squat, jax.random.PRNGKey(i))
    q_mjx = np.asarray(st.data.qpos)

    m = sim.mj_model
    d = mujoco.MjData(m)
    d.qpos[:] = np.asarray(sim.reset(jax.random.PRNGKey(0)).data.qpos)
    nom = dom_fn.nominal_domain(cfg)
    kp, stall, _ = dom_fn.servo_params(nom, cfg)
    delay = int(nom["action_delay"])
    buf = np.tile(np.asarray(sim.stand_pose), (delay + 1, 1))
    lo, hi = m.jnt_range[1:, 0], m.jnt_range[1:, 1]
    for i in range(n_ctrl):
        tgt = np.asarray(sim.stand_pose if i < n_ctrl // 4 else squat)
        for _ in range(cfg.n_substeps):
            buf = np.concatenate([tgt[None], buf[:-1]])
            d.ctrl[:] = np.asarray(
                servo_fn.servo_torque(
                    buf[delay], d.qpos[7:], kp, stall, nom["deadband"], np.zeros(12), lo, hi
                )
            )
            mujoco.mj_step(m, d)
    dz = abs(q_mjx[2] - d.qpos[2])
    dq = np.abs(q_mjx[7:] - d.qpos[7:]).max()
    assert dz < 2e-3 and dq < 2e-2, (dz, dq)
    print(f"MJX/CPU parity check ok: |dz| {dz * 1000:.2f} mm, max |dq| {np.degrees(dq):.2f}°")


def check_mjx_friction_effect():
    # behavioral check that per-env floor friction reaches MJX contacts:
    # a steady 0.25·m·g forward push slides the robot on mu=0.2 but not
    # on mu=1.1. Without floor priority both would hold (feet mu 1.0 wins).
    from scout_rl.sim.core import Sim

    cfg = SimConfig(pushes=False)
    sim = Sim(cfg, n_envs=2)
    reset = jax.vmap(sim.reset)
    step = jax.jit(jax.vmap(sim.step))
    st = reset(jax.random.split(jax.random.PRNGKey(0), 2))
    nom = dom_fn.nominal_domain(cfg)
    dom = jax.tree_util.tree_map(lambda x: jp.stack([x, x]), nom)
    dom["floor_friction"] = jp.array([0.2, 1.1])
    st = st._replace(domain=dom)
    stand = jp.broadcast_to(sim.stand_pose, (2, 12))
    rngs = jax.random.split(jax.random.PRNGKey(1), 2)
    for _ in range(50):  # settle 1 s
        st = step(st, stand, rngs)
    x0 = np.asarray(st.data.qpos[:, 0])
    f = 0.25 * float(sim.mj_model.body_mass.sum()) * 9.81
    xfrc = jp.zeros_like(st.data.xfrc_applied).at[:, 1, 0].set(f)
    st = st._replace(data=st.data.replace(xfrc_applied=xfrc))
    for _ in range(50):  # push 1 s
        st = step(st, stand, rngs)
    dx = np.asarray(st.data.qpos[:, 0]) - x0
    assert dx[0] > 0.05 and abs(dx[1]) < 0.02, dx
    print(
        f"MJX friction check ok: 0.25·m·g push slides {dx[0] * 100:.1f} cm "
        f"on mu=0.2, {dx[1] * 100:.2f} cm on mu=1.1"
    )


def check_mjx_limp_servo():
    # domain joint_strength reaches the servo law: a limp joint outputs no
    # torque while the rest hold the robot up
    from scout_rl.sim.core import Sim

    cfg = SimConfig(randomize=False, pushes=False)
    sim = Sim(cfg, n_envs=1)
    step = jax.jit(sim.step)
    st = sim.reset(jax.random.PRNGKey(0))
    dom = dict(st.domain)
    dom["joint_strength"] = jp.ones(12).at[2].set(0.0)  # FL knee limp
    st = st._replace(domain=dom)
    for i in range(50):
        st = step(st, sim.stand_pose, jax.random.PRNGKey(i))
    tau = np.asarray(st.torque)
    assert tau[2] == 0.0 and np.abs(tau[5]) > 0.05, tau  # FL knee 0, FR knee loaded
    print(f"MJX limp-servo check ok: FL knee torque 0, FR knee {tau[5]:+.2f} N·m")


def check_mjx_jitter_drops():
    # all packets lost -> the servo never sees the new command; 20 ms jitter
    # -> the step response lands within [delay, delay + jitter]
    from scout_rl.sim.core import Sim

    cfg = SimConfig(control_dt=0.002, randomize=False, pushes=False)
    sim = Sim(cfg, n_envs=3)
    step = jax.jit(jax.vmap(sim.step))
    st = jax.vmap(sim.reset)(jax.random.split(jax.random.PRNGKey(0), 3))
    dom = dict(st.domain)
    dom["drop_prob"] = jp.array([0.0, 1.0, 0.0])
    dom["delay_jitter"] = jp.array([0, 0, cfg.steps(0.020)], jp.int32)
    st = st._replace(domain=dom)
    stand = jp.broadcast_to(sim.stand_pose, (3, 12))
    seen_delays = set()
    for i in range(500):  # settle (identical while the command is unchanged)
        st = step(st, stand, jax.random.split(jax.random.PRNGKey(10_000 + i), 3))
        seen_delays.add(int(st.delay[2]))
    base = np.asarray(st.torque[:, 1])
    delay0 = cfg.steps(cfg.nominal_action_delay_s)
    assert min(seen_delays) >= delay0 and max(seen_delays) <= delay0 + cfg.steps(0.020), seen_delays
    assert len(seen_delays) > 3, seen_delays  # jitter actually varies the delay
    first = [None, None, None]
    delay = cfg.steps(cfg.nominal_action_delay_s)
    for k in range(delay + cfg.steps(0.020) + 10):
        st = step(st, stand.at[:, 1].add(0.3), jax.random.split(jax.random.PRNGKey(100 + k), 3))
        for i in range(3):
            if first[i] is None and abs(float(st.torque[i, 1]) - base[i]) > 0.5:
                first[i] = k
    assert first[0] == delay, first
    assert first[1] is None, first  # every packet dropped: never responds
    assert delay <= first[2] <= delay + cfg.steps(0.020), first
    print(
        f"MJX jitter/drop check ok: response at {first[0]} steps nominal, never with all "
        f"packets dropped, {first[2]} steps with 0-20 ms jitter (delays seen "
        f"{min(seen_delays)}-{max(seen_delays)} steps)"
    )


def check_mjx_voltage_sag():
    # a large step command saturates the servo: with no sag it reaches the
    # 7.4 V stall (3.43 N·m); with extreme sag the bus collapses toward the
    # 4.0 V floor and the torque caps lower
    from scout_rl.sim.core import Sim

    cfg = SimConfig(randomize=False, pushes=False)
    sim = Sim(cfg, n_envs=2)
    step = jax.jit(jax.vmap(sim.step))
    st = jax.vmap(sim.reset)(jax.random.split(jax.random.PRNGKey(0), 2))
    dom = dict(st.domain)
    dom["voltage_sag"] = jp.array([0.0, 20.0])
    st = st._replace(domain=dom)
    stand = jp.broadcast_to(sim.stand_pose, (2, 12))
    rngs = jax.random.split(jax.random.PRNGKey(1), 2)
    for _ in range(50):
        st = step(st, stand, rngs)
    peak = np.zeros(2)
    big = stand + 0.8  # every joint far from its target -> all saturate
    for _ in range(10):
        st = step(st, big, rngs)
        peak = np.maximum(peak, np.abs(np.asarray(st.torque)).max(axis=1))
    s = cfg.servo
    assert np.isclose(peak[0], float(s.stall_torque_at(7.4)), atol=1e-3), peak
    assert (
        peak[1] < float(s.stall_torque_at(5.0)) and peak[1] >= float(s.stall_torque_at(4.0)) - 1e-3
    ), peak
    print(
        f"MJX voltage-sag check ok: peak torque {peak[0]:.2f} N·m without sag, {peak[1]:.2f} N·m "
        f"with the bus collapsed (4.0 V floor: {float(s.stall_torque_at(4.0)):.2f})"
    )


def check_mjx_foot_contact():
    # foot_contact_scale reaches Warp's contacts (via the FEET's solref, which
    # Warp uses over the floor's): softer feet sink deeper, harder ones less
    from scout_rl.sim.core import Sim

    cfg = SimConfig(pushes=False)  # randomize=True: per-env model from the domain
    sim = Sim(cfg, n_envs=3)
    step = jax.jit(jax.vmap(sim.step))
    st = jax.vmap(sim.reset)(jax.random.split(jax.random.PRNGKey(0), 3))
    nom = dom_fn.nominal_domain(cfg)
    dom = jax.tree_util.tree_map(lambda x: jp.stack([x, x, x]), nom)
    dom["foot_contact_scale"] = jp.array([0.25, 1.0, 4.0])
    st = st._replace(domain=dom)
    for i in range(150):
        st = step(
            st, jp.broadcast_to(sim.stand_pose, (3, 12)), jax.random.split(jax.random.PRNGKey(i), 3)
        )
    from scout_rl.loco.env import sole_depths

    sole = sole_depths(sim.mj_model)
    pen = 1000 * (sole - np.asarray(jax.vmap(sim.privileged)(st)["foot_height"])).mean(1)
    # x0.25 sinks ~1.9x deeper than nominal on the cap hulls (spheres: ~4x —
    # a hull shares the load over several contact points)
    assert pen[0] > 1.5 * pen[1] > 0 and pen[2] < pen[1], pen
    print(
        f"MJX foot-contact check ok: stand penetration soft x0.25 {pen[0]:.2f} mm, "
        f"nominal {pen[1]:.2f} mm, hard x4 {pen[2]:.2f} mm"
    )


def check_mjx_batch_stand():
    # full DR + pushes + 66-86 ms delay: a batch holding the stand pose
    # for 5 s must stay finite and (almost entirely) upright
    from scout_rl.sim.core import Sim

    n = 512
    cfg = SimConfig()
    sim = Sim(cfg, n_envs=n)
    reset = jax.jit(jax.vmap(sim.reset))
    step = jax.jit(jax.vmap(sim.step))
    measure = jax.jit(jax.vmap(sim.measure_imu))
    priv = jax.jit(jax.vmap(sim.privileged))

    st = reset(jax.random.split(jax.random.PRNGKey(0), n))
    targets = jp.broadcast_to(sim.stand_pose, (n, 12))
    rng = jax.random.PRNGKey(1)
    max_tau = np.zeros(n)
    for _ in range(int(5.0 / cfg.control_dt)):
        rng, k = jax.random.split(rng)
        st = step(st, targets, jax.random.split(k, n))
        max_tau = np.maximum(max_tau, np.abs(np.asarray(st.torque)).max(axis=1))

    p = priv(st)
    gyro, grav = measure(st, jax.random.split(rng, n))
    finite = bool(jp.all(jp.isfinite(st.data.qpos)) & jp.all(jp.isfinite(grav)))
    upright = np.asarray(p["gravity"][:, 2] < -np.cos(0.5))
    h = np.asarray(p["base_height"])
    stall = np.asarray(jax.vmap(lambda d: dom_fn.servo_params(d, cfg)[1])(st.domain))
    assert finite, "NaN in batch"
    assert (max_tau <= stall + 1e-4).all(), "torque exceeded per-env stall"
    assert upright.mean() >= 0.95, upright.mean()
    imu_err = np.degrees(np.arccos(np.clip(-np.asarray(grav[:, 2]), -1, 1))) - np.degrees(
        np.arccos(np.clip(-np.asarray(p["gravity"][:, 2]), -1, 1))
    )
    print(
        f"MJX batch stand check ok ({n} envs, full DR, pushes, 5 s): "
        f"upright {upright.mean():.3f}, height {h.mean():.3f}±{h.std():.3f} m "
        f"[{h.min():.3f}, {h.max():.3f}], peak torque {max_tau.max():.2f} N·m, "
        f"IMU tilt error |mean| {np.abs(imu_err).mean():.2f}°"
    )


def main():
    check_floor_friction_priority()
    check_hip_com()
    check_foot_symmetry()
    check_foot_geoms()
    check_delay_buffer()
    check_servo_law()
    check_servo_speed_cpu()
    check_voltage_extrapolation()
    check_imu_model()
    check_compass_model()
    check_domain_sampling()
    check_terrain()

    if not gpu_available():
        print("\nno GPU visible to JAX — skipping MJX checks")
        return
    check_mjx_delay_response()
    check_mjx_cpu_parity()
    check_mjx_friction_effect()
    check_mjx_limp_servo()
    check_mjx_jitter_drops()
    check_mjx_voltage_sag()
    check_mjx_foot_contact()
    check_mjx_batch_stand()
    print("\nall sim checks passed")


if __name__ == "__main__":
    main()
