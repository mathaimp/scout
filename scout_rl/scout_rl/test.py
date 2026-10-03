import time
import types

import mujoco
import numpy as np
import warp as wp

wp.init()
import jax
import jax.numpy as jp

from scout_rl import constants as C
from scout_rl import observations as obs_fn
from scout_rl import rewards as rew_fn
from scout_rl import termination as term_fn
from scout_rl.configs.base import LocomotionConfig
from scout_rl.configs.walking import baseline
from scout_rl.env import ScoutEnv


def check_feet_air_time_reward():
    # swing of 0.3s ending in touchdown with nonzero command
    air_time = jp.array([0.3, 0.0, 0.0, 0.0])
    first_contact = jp.array([1.0, 0.0, 0.0, 0.0])
    command = jp.array([0.5, 0.0, 0.0])
    reward = rew_fn.feet_air_time(air_time, first_contact, command)
    expected = jp.clip(0.3 - 0.05, 0.0, 0.5 - 0.05)
    assert jp.allclose(reward, expected), f"{reward} != {expected}"
    print("feet_air_time reward check ok")


def check_local_linvel():
    # yawed 90 degrees: world x velocity is base -y (lateral) velocity
    yaw = jp.pi / 2
    rot = jp.array(
        [
            [jp.cos(yaw), -jp.sin(yaw), 0.0],
            [jp.sin(yaw), jp.cos(yaw), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    data = types.SimpleNamespace(
        site_xmat=rot.reshape(1, 9), sensordata=jp.array([1.0, 0.0, 0.0])
    )
    local = obs_fn.get_local_linvel(data, 0, jp.array([0, 1, 2]))
    assert jp.allclose(local, jp.array([0.0, -1.0, 0.0]), atol=1e-6), local
    print("local linvel frame check ok")


def check_fallen_threshold():
    # gravity z is -cos(tilt); fallen past cfg.max_base_tilt
    max_tilt = baseline.max_base_tilt
    boundary = -jp.cos(max_tilt)
    upright = jp.array([0.0, 0.0, -1.0])
    tilted_past = jp.array([0.0, jp.sin(max_tilt), boundary + 1e-6])
    tilted_inside = jp.array([0.0, jp.sin(max_tilt), boundary - 1e-6])
    assert not term_fn.fallen(upright, max_tilt)
    assert term_fn.fallen(tilted_past, max_tilt)
    assert not term_fn.fallen(tilted_inside, max_tilt)
    print("fallen threshold check ok")


def check_pose_reward():
    stand = baseline.stand_pose
    assert jp.allclose(rew_fn.pose(stand, stand), 1.0)
    # hip deviation (weight 1.0) costs more than the same lower-leg
    # deviation (weight 0.1) — foot placement stays free
    shifted_hip = stand.at[0].add(0.5)
    shifted_lower = stand.at[2].add(0.5)
    r_hip = rew_fn.pose(shifted_hip, stand)
    r_lower = rew_fn.pose(shifted_lower, stand)
    assert r_hip < r_lower < 1.0, (r_hip, r_lower)
    print(f"pose reward check ok: hip {float(r_hip):.3f} < lower {float(r_lower):.3f}")


def check_gait_contact_gating():
    # anti-phase contacts at phase 0: trot-correct pattern
    contacts = jp.array([0.0, 1.0, 1.0, 0.0])
    phase = jp.zeros(())
    moving = rew_fn.gait_contact(contacts, phase, jp.array([0.5, 0.0, 0.0]))
    standing = rew_fn.gait_contact(contacts, phase, jp.zeros(3))
    assert standing == 0.0, standing
    assert moving > 0.0, moving
    print(f"gait_contact gating check ok: moving {float(moving):.2f}, standing 0")


def check_feet_height_reward():
    h = baseline.max_foot_height
    peak_ok = jp.full((4,), h)
    peak_drag = jp.zeros(4)
    fc = jp.ones(4)
    cmd = jp.array([0.5, 0.0, 0.0])
    # swing apex exactly at target -> no penalty (float32 tolerance:
    # x/x - 1 can leave ~1e-7 residue per foot)
    assert jp.allclose(rew_fn.feet_height(peak_ok, fc, h, cmd), 0.0, atol=1e-5)
    # no lift at all -> (0/h - 1)^2 = 1 per foot
    assert jp.allclose(rew_fn.feet_height(peak_drag, fc, h, cmd), 4.0)
    # zero command -> gated off
    assert rew_fn.feet_height(peak_drag, fc, h, jp.zeros(3)) == 0.0
    print("feet_height reward check ok")


def check_feet_clearance_stance_mask():
    h = 0.06
    foot_z = jp.array([0.02, 0.02, 0.06, 0.06])
    vels = jp.array([[0.3, 0.0, 0.0]] * 4)
    contacts = jp.array([0.0, 1.0, 0.0, 1.0])
    r = rew_fn.feet_clearance(foot_z, vels, contacts, h)
    # foot 0: swinging, low, moving -> pays |0.02-h|*sqrt(0.3)
    # foot 1: same state but stance -> exempt (the v4 fix)
    # foot 2: swinging at apex -> free; foot 3: stance -> exempt
    expected = 0.04 * jp.sqrt(0.3)
    assert jp.allclose(r, expected), (r, expected)
    print("feet_clearance stance-mask check ok")


def check_total_mass():
    # upstream spot_mini_mini: 1.42 kg base + 4x(0.2 hip + 0.13 upper
    # + 0.055 lower+foot) = 2.96 kg total
    m = mujoco.MjModel.from_xml_path(C.SCENE_XML)
    assert abs(m.body_mass[1] - 1.42) < 1e-6, m.body_mass[1]
    assert abs(sum(m.body_mass) - 2.96) < 1e-2, sum(m.body_mass)
    print(f"total mass check ok: {sum(m.body_mass):.3f} kg")


def check_servo_model():
    # CPU mujoco replica of what ScoutEnv applies: large step command,
    # robot suspended in the air (no ground contact) so joint speeds
    # come only from the actuators. Peak joint speed must sit just
    # under the DS3235MG no-load speed, and actuator force must never
    # exceed stall torque.
    cfg = LocomotionConfig()
    servo = cfg.servo

    m = mujoco.MjModel.from_xml_path(C.SCENE_XML)
    m.opt.timestep = cfg.physics_dt
    m.actuator_gainprm[:, 0] = servo.kp
    m.actuator_biasprm[:, 1] = -servo.kp
    m.actuator_biasprm[:, 2] = 0.0
    m.actuator_forcerange[:, 0] = -servo.stall_torque
    m.actuator_forcerange[:, 1] = servo.stall_torque
    m.dof_damping[C.QVEL_JOINT_START :] = servo.emf_damping

    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    d.qpos[2] = 0.5  # suspend in air
    d.ctrl[:] = m.key_ctrl[0] + 0.9  # large step from stand pose

    peak_speed = 0.0
    peak_force = 0.0
    for _ in range(300):  # 0.6 s
        mujoco.mj_step(m, d)
        peak_speed = max(peak_speed, np.abs(d.qvel[C.QVEL_JOINT_START :]).max())
        peak_force = max(peak_force, np.abs(d.actuator_force).max())

    assert peak_force <= servo.stall_torque + 1e-6, (
        f"actuator force {peak_force:.3f} exceeds stall {servo.stall_torque}"
    )
    assert peak_speed <= 1.05 * servo.no_load_speed, (
        f"joint speed {peak_speed:.2f} exceeds no-load {servo.no_load_speed:.2f}"
    )
    assert peak_speed >= 0.5 * servo.no_load_speed, (
        f"joint speed {peak_speed:.2f} far below no-load "
        f"{servo.no_load_speed:.2f} — speed cap not reachable?"
    )
    print(
        f"servo model check ok: peak speed {peak_speed:.2f} rad/s "
        f"(no-load {servo.no_load_speed:.2f}), peak force "
        f"{peak_force:.2f} N·m (stall {servo.stall_torque:.2f})"
    )


def check_foot_symmetry():
    # the real robot's feet are mirror-symmetric (measured); the sim
    # must match — asymmetric feet excite yaw hunting every stride
    m = mujoco.MjModel.from_xml_path(C.SCENE_XML)
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    base = d.qpos[:3]
    feet = np.array([d.site(n).xpos - base for n in C.FOOT_SITES])
    for L, R in ((0, 1), (2, 3)):  # FL/FR, BL/BR
        assert np.allclose(feet[L, 0], feet[R, 0], atol=1e-6), "x asymmetry"
        assert np.allclose(feet[L, 2], feet[R, 2], atol=1e-6), "z asymmetry"
        assert np.allclose(feet[L, 1], -feet[R, 1], atol=1e-6), "y asymmetry"
    print("foot symmetry check ok")


def check_ik_roundtrip():
    # FK at the stand keyframe -> IK -> should recover the stand joints
    # (hip exact; elbow/wrist carry the planar-chain approximation)
    m = mujoco.MjModel.from_xml_path(C.SCENE_XML)
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    base = d.qpos[:3]
    feet = np.array([d.site(n).xpos - base for n in C.FOOT_SITES])
    hips = np.array([m.body(n).pos for n in C.HIP_BODIES])
    stand = np.array(d.qpos[7:])

    from scout_rl.kinematics import legs_ik

    q = np.array(legs_ik(jp.asarray(feet - hips), jp.array([1, 0, 1, 0])))
    err = np.abs(q - stand).reshape(4, 3)
    assert err[:, 0].max() < 0.01, f"hip err {err[:, 0]}"
    assert err.max() < 0.15, f"worst joint err {err.max():.3f}"
    print(f"IK round-trip ok: hip {err[:, 0].max():.4f}, worst {err.max():.3f} rad")


def check_wrap_to_pi():
    from scout_rl.gait import wrap_to_pi

    xs = jp.array([0.3, 2 * jp.pi + 0.25, -(2 * jp.pi + 0.25), 3.0])
    expect = jp.array([0.3, 0.25, -0.25, 3.0])
    assert jp.allclose(wrap_to_pi(xs), expect, atol=1e-6), wrap_to_pi(xs)
    print("wrap_to_pi check ok")


def check_gait_shape():
    from scout_rl import gait as gait_fn

    # default foot targets like the env computes them
    m = mujoco.MjModel.from_xml_path(C.SCENE_XML)
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    base = d.qpos[:3]
    default_feet = jp.asarray(
        np.array([d.site(n).xpos - base for n in C.FOOT_SITES])
    )

    dt, tswing, tswing_min, gain, lmax = 0.01, 0.2, 0.1, 0.1, 0.05
    clr, pen = 0.045, 0.003

    # walk forward at 0.5 m/s for one full stride: swing apex must lift
    # ~clearance above the default, stance must sweep ~ +-L in x
    cmd = jp.array([0.5, 0.0, 0.0])
    L = gain * 0.5
    tstride = 2 * L / 0.5 + tswing
    t_td = jp.zeros(())
    zs, xs = [], []
    for _ in range(int(tstride / dt) + 2):
        coords, t_td, phase = gait_fn.gait_step(
            cmd, default_feet, t_td, dt, tswing, tswing_min, gain, lmax, clr, pen
        )
        zs.append(np.asarray(coords[:, 2]))
        xs.append(np.asarray(coords[:, 0]))
    zs, xs = np.stack(zs), np.stack(xs)
    lift = zs.max(axis=0)  # per-leg apex
    sweep = xs.max(axis=0) - xs.min(axis=0)
    assert lift.min() > 0.02, f"swing lift too small: {lift}"
    assert sweep.min() > 1.5 * L, f"stance sweep too small: {sweep} vs L={L}"

    # zero command -> stand (no step coords)
    coords, _, _ = gait_fn.gait_step(
        jp.zeros(6), default_feet, jp.zeros(()), dt, tswing, tswing_min, gain, lmax, clr, pen
    )
    assert np.abs(np.asarray(coords)).max() < 1e-6
    print(f"gait shape ok: lift {lift.min():.3f} m, sweep {sweep.min():.3f} m")


def check_domain_randomization():
    from mujoco import mjx
    from scout_rl import randomization as rand_fn
    from scout_rl.configs.base import DomainRandConfig

    dr = DomainRandConfig()
    d1 = rand_fn.sample_domain(jax.random.PRNGKey(0), dr)
    d2 = rand_fn.sample_domain(jax.random.PRNGKey(1), dr)

    # in-range and actually random
    for k, rng_ in [
        ("voltage", dr.voltage_range),
        ("floor_friction", dr.floor_friction_range),
        ("mass_scale", dr.mass_scale_range),
        ("frictionloss_scale", dr.frictionloss_scale_range),
    ]:
        assert rng_[0] <= float(d1[k]) <= rng_[1], (k, float(d1[k]))
        assert abs(float(d1[k]) - float(d2[k])) > 1e-6
    assert d1["com_shift"].shape == (3,)

    # apply on a CPU mjx model: servo leaves must follow the voltage
    m = mujoco.MjModel.from_xml_path(C.SCENE_XML)
    mx = mjx.put_model(m)
    out = rand_fn.apply_domain(mx, d1, baseline.servo)
    v = float(d1["voltage"])
    assert jp.allclose(
        out.actuator_forcerange[0, 1], baseline.servo.stall_torque_at(v)
    )
    assert jp.allclose(
        out.dof_damping[6],
        baseline.servo.stall_torque_at(v) / baseline.servo.no_load_speed_at(v),
    )
    assert float(out.geom_friction[0, 0]) == float(d1["floor_friction"])
    assert float(out.body_mass[1]) != float(mx.body_mass[1])
    print(
        f"domain randomization check ok: V={v:.2f} -> stall "
        f"{float(out.actuator_forcerange[0, 1]):.2f} N·m, friction "
        f"{float(d1['floor_friction']):.2f}"
    )


def check_gru_policy():
    from scout_rl.networks import GruActorCritic

    net = GruActorCritic(27, 13, hidden_size=64, gru_hidden=32)
    h = net.initial_carry(4)
    h2, mean, log_std, value = net(h, jp.zeros((4, 27)))
    assert h2.shape == (4, 32) and mean.shape == (4, 13)
    assert value.shape == (4,)
    # recurrence is live: the carry evolves with input
    h3, _, _, _ = net(h2, jp.zeros((4, 27)) + 0.1)
    assert not jp.allclose(h2, h3)
    # boundary-reset semantics used by the rollout
    done = jp.array([True, False, False, False])
    h4 = jp.where(done[:, None], 0.0, h3)
    assert jp.allclose(h4[0], 0.0) and jp.allclose(h4[1], h3[1])
    print("GRU policy check ok")


def gpu_available() -> bool:
    try:
        return len(jax.devices("gpu")) > 0
    except RuntimeError:
        return False


def main():
    check_feet_air_time_reward()
    check_local_linvel()
    check_fallen_threshold()
    check_pose_reward()
    check_gait_contact_gating()
    check_feet_height_reward()
    check_feet_clearance_stance_mask()
    check_total_mass()
    check_servo_model()
    check_foot_symmetry()
    check_ik_roundtrip()
    check_gait_shape()
    check_wrap_to_pi()
    check_gru_policy()
    check_domain_randomization()

    if not gpu_available():
        print("\nno GPU visible to JAX — skipping MJX env checks "
              "(run on the GPU box to exercise them)")
        return

    env = ScoutEnv(cfg=baseline, n_envs=4 * 1024)

    print("testing single env...")
    rng = jax.random.PRNGKey(0)

    state = env.reset(rng)
    print("reset ok")
    print("  obs shape:  ", state.obs.shape)  # (27,)
    print("  reward:     ", state.reward)
    print("  done:       ", state.done)
    print("  command:    ", state.info["command"])

    # step with zero action
    action = jp.zeros(env.action_size)  # 13 gait modulations
    state = env.step(state, action)
    print("step ok")
    print("  obs shape:  ", state.obs.shape)
    print("  reward:     ", state.reward)
    print("  done:       ", state.done)
    assert int(state.info["gstep"]) == 1, "gstep should be 1 after first step"
    print("  gstep:      ", int(state.info["gstep"]))

    # anchored stand: zero command + zero modulation commands the
    # authored stand pose up to the tiny heading-hold correction
    # (P/D terms act even at stand; the old exact anchor caught ~0.1 rad
    # bugs, 5e-3 still does)
    state2 = env.reset(jax.random.PRNGKey(1))
    state2.info["command"] = jp.zeros(6)
    state2 = env.step(state2, jp.zeros(env.action_size))
    assert jp.allclose(state2.data.ctrl, baseline.stand_pose, atol=5e-3), (
        "zero action should command the authored stand pose"
    )
    print("stand anchor check ok (ctrl == stand_pose)")

    print("\ntesting vmapped env...")
    n_envs = 1024 * 4

    reset_fn = jax.jit(jax.vmap(env.reset))
    step_fn = jax.jit(jax.vmap(env.step))

    rngs = jax.random.split(rng, n_envs)
    states = reset_fn(rngs)
    print("vmapped reset ok")
    print("  obs shape:  ", states.obs.shape)  # should be (4096, 27)

    actions = jp.zeros((n_envs, env.action_size))
    states = step_fn(states, actions)
    print("vmapped step ok")
    print("  obs shape:  ", states.obs.shape)
    print("  reward mean:", jp.mean(states.reward))
    print("  done sum:   ", jp.sum(states.done))

    print("\ntesting auto-reset...")
    states = reset_fn(rngs)
    steps = []
    gsteps = []
    done_count = 0
    trunc_count = 0
    for _ in range(baseline.episode_steps + 10):
        states = step_fn(states, actions)
        steps.append(states.info["step"])
        gsteps.append(states.info["gstep"])
        done_count += int(jp.sum(states.done))
        trunc_count += int(jp.sum(states.info["truncation"]))

    steps = jp.stack(steps)
    gsteps = jp.stack(gsteps)
    print(f"  episode ends (done):  {done_count}")
    print(f"  episode ends (trunc): {trunc_count}")
    print(f"  step counter range:   [{int(jp.min(steps))}, {int(jp.max(steps))}]")
    assert done_count + trunc_count > 0, "no episode ended"
    assert jp.max(steps) <= baseline.episode_steps, "step counter exceeded limit"
    assert not jp.any(jp.isnan(states.obs)), "obs NaN after auto-reset"
    print("auto-reset check ok")

    # curriculum counter is global: increments every step and must NOT
    # reset with the episodes. gsteps is (T, n_envs) — all envs share it
    t = gsteps.shape[0]
    assert jp.all(gsteps == gsteps[:, :1]), "envs must share the global gstep"
    assert jp.array_equal(gsteps[:, 0], jp.arange(1, t + 1)), (
        "gstep must survive auto-reset"
    )
    print("curriculum counter check ok")

    print("\ntesting open-loop gait (untrained, zero modulation)...")

    def quat_to_yaw(q):
        w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        return jp.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

    def rollout(cmd_vec, n=300):
        st = reset_fn(rngs)
        c = jp.broadcast_to(jp.asarray(cmd_vec), (n_envs, 6))
        st.info["command"] = c
        x0, y0 = st.data.qpos[:, 0], st.data.qpos[:, 1]
        yaw0 = quat_to_yaw(st.data.qpos[:, 3:7])
        fallen = jp.zeros((n_envs,), dtype=bool)
        cf_sum = 0.0
        for _ in range(n):
            st = step_fn(st, jp.zeros((n_envs, env.action_size)))
            # re-pin the command (env resampling keeps changing it)
            st.info["command"] = c
            fallen = fallen | st.done
            cf_sum = cf_sum + jax.device_get(jp.mean(st.info["contact_frac"]))
        return (
            st,
            float(jax.device_get(jp.mean(st.data.qpos[:, 0] - x0))),
            float(jax.device_get(jp.mean(st.data.qpos[:, 1] - y0))),
            float(jax.device_get(jp.mean(quat_to_yaw(st.data.qpos[:, 3:7]) - yaw0))),
            float(jax.device_get(jp.mean(fallen))),
            cf_sum / n,
        )

    st, dx, dy, dyaw, ff, duty = rollout([0.5, 0, 0, 0, 0, 0])
    print(f"  fwd    [.5,0,0,0,0,0]:  dx={dx:+.3f} dy={dy:+.3f} dyaw={dyaw:+.3f} duty={duty:.2f} fallen={ff:.2f}")
    assert dx > 0.05 and ff < 0.5, "forward gait should progress open-loop"
    assert abs(dyaw) < 0.15, (
        f"PID hold should keep the mean heading centered (dyaw={dyaw:.3f}); "
        "the residual +-0.12 rad wander is a lightly-damped walking mode — "
        "the trained policy (tight ang/lat kernels) is its final damper"
    )
    assert abs(dy) < 0.10, (
        f"lateral drift should stay small with the tight sigma (dy={dy:.3f})"
    )

    st, dx, dy, dyaw, ff, duty = rollout([0.6, 0, 0, 0, 0, 0])
    print(f"  fast   [.6,0,0,0,0,0]:  dx={dx:+.3f} duty={duty:.2f} fallen={ff:.2f}")
    assert dx > 0.75 and ff < 0.2, (
        f"fast walk should track >=0.25 m/s open-loop (got {dx/3:.2f} m/s)"
    )
    assert 0.3 <= duty <= 0.65, f"duty factor should stay ~50% (got {duty:.2f})"

    st, dx, dy, dyaw, ff, _ = rollout([-0.3, 0, 0, 0, 0, 0])
    print(f"  back  [-.3,0,0,0,0,0]:  dx={dx:+.3f} fallen={ff:.2f}")
    assert dx < -0.03 and ff < 0.5, "backward gait should reverse"

    st, dx, dy, dyaw, ff, _ = rollout([0, 0.25, 0, 0, 0, 0])
    print(f"  left  [0,.25,0,0,0,0]:  dy={dy:+.3f} fallen={ff:.2f}")
    assert dy > 0.02 and ff < 0.6, "lateral gait should move left"

    st, dx, dy, dyaw, ff, _ = rollout([0.15, 0, 0, 0, 0, 0])
    print(f"  slow  [.15,0,0,0,0,0]: dx={dx:+.3f} fallen={ff:.2f}")
    assert dx > 0.15 and ff < 0.3, (
        "slow gait should track ~0.15 m/s without skidding"
    )

    st, dx, dy, dyaw, ff, _ = rollout([0, 0, 0.4, 0, 0, 0])
    print(f"  yaw   [0,0,.4,0,0,0]: dyaw={dyaw:+.3f} fallen={ff:.2f}")
    assert 0.95 <= dyaw <= 1.45 and ff < 0.6, (
        f"yaw should track the heading reference ~1.12 rad (got {dyaw:.2f})"
    )

    st_hi, *_ = rollout([0, 0, 0, 0.03, 0, 0], n=200)
    h_hi = float(jax.device_get(jp.mean(st_hi.data.qpos[:, 2])))
    st_lo, *_ = rollout([0, 0, 0, -0.04, 0, 0], n=200)
    h_lo = float(jax.device_get(jp.mean(st_lo.data.qpos[:, 2])))
    print(f"  height: dh=+0.03 -> {h_hi:.3f} m, dh=-0.04 -> {h_lo:.3f} m")
    assert h_hi - h_lo > 0.03, "commanded height must move the body"

    def quat_to_roll(q):
        w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        return jp.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))

    st_rp, *_ = rollout([0, 0, 0, 0, 0.15, 0], n=250)
    r_hi = float(jax.device_get(jp.mean(quat_to_roll(st_rp.data.qpos[:, 3:7]))))
    st_rm, *_ = rollout([0, 0, 0, 0, -0.15, 0], n=250)
    r_lo = float(jax.device_get(jp.mean(quat_to_roll(st_rm.data.qpos[:, 3:7]))))
    print(f"  roll: cmd +0.15 -> {r_hi:+.3f} rad, cmd -0.15 -> {r_lo:+.3f} rad")
    assert r_hi - r_lo > 0.15, "commanded attitude must lean the body"
    print("open-loop direction/height/attitude checks ok")

    print("\ntesting rollout speed...")
    # warmup
    states = reset_fn(rngs)
    states = step_fn(states, actions)
    states.obs.block_until_ready()

    # time 100 steps
    start = time.time()
    for _ in range(100):
        states = step_fn(states, actions)
    states.obs.block_until_ready()
    elapsed = time.time() - start

    steps_per_sec = (100 * n_envs) / elapsed
    print(f"  steps/sec: {steps_per_sec:,.0f}")
    print(f"  time per step: {elapsed / 100 * 1000:.2f} ms")


if __name__ == "__main__":
    main()
