"""Checks for the Phase-2 locomotion stack (scout_rl/loco).

    python -m scout_rl.test_loco

CPU checks always run; the env check needs a GPU visible to JAX.
"""

import os

import mujoco
import numpy as np
import warp as wp

wp.config.log_level = wp.LOG_WARNING  # no init banner or per-module "load ... took X ms" lines
wp.init()
import jax
import jax.numpy as jp

from scout_rl import constants as C
from scout_rl.loco import gait as gait_fn
from scout_rl.loco import kinematics as kin


def _site_feet(m, d, q):
    d.qpos[:] = 0.0
    d.qpos[3] = 1.0
    d.qpos[7:] = q
    mujoco.mj_kinematics(m, d)
    return np.array([d.site_xpos[m.site(s).id] for s in C.FOOT_SITES])


def check_kinematics_exact():
    # FK must equal MuJoCo; IK must round-trip through MuJoCo's FK
    m = mujoco.MjModel.from_xml_path(C.SCENE_XML)
    d = mujoco.MjData(m)
    geo = kin.geometry_from_model(m)
    lo, hi = m.jnt_range[1:, 0], m.jnt_range[1:, 1]
    stand = m.key_qpos[0, 7:]
    rng = np.random.default_rng(0)
    fk_err = ik_err = 0.0
    for _ in range(500):
        q = np.clip(stand + rng.uniform(-0.5, 0.5, 12), lo, hi)
        feet = _site_feet(m, d, q)
        fk_err = max(fk_err, np.abs(np.asarray(kin.legs_fk(jp.array(q), geo)) - feet).max())
        q_ik = np.asarray(kin.legs_ik(jp.array(feet), geo))
        ik_err = max(ik_err, np.abs(_site_feet(m, d, q_ik) - feet).max())
    assert fk_err < 1e-6 and ik_err < 1e-6, (fk_err, ik_err)
    print(f"kinematics check ok: FK err {fk_err:.1e} m, IK->FK err {ik_err:.1e} m")


def check_ik_gradient():
    # against finite differences where the foot is in reach; finite where it is not
    m = mujoco.MjModel.from_xml_path(C.SCENE_XML)
    geo = kin.geometry_from_model(m)
    feet = kin.legs_fk(jp.array(m.key_qpos[0, 7:]), geo)

    def height(dz):  # some scalar of the joint angles, as a function of the leg extension
        return jp.sum(jp.sin(kin.legs_ik(feet + jp.array([0.01, 0.0, 1.0]) * dz, geo)))

    eps = 1e-3
    for dz in (-0.03, 0.0, 0.03):
        fd = (height(dz + eps) - height(dz - eps)) / (2 * eps)
        ad = jax.grad(height)(dz)
        assert abs(ad - fd) < 0.02 * max(abs(fd), 1.0), (dz, ad, fd)
    for dz in (-0.5, 0.149):  # far below the workspace; foot at the hip
        q = kin.legs_ik(feet + jp.array([0.0, 0.0, dz]), geo)
        assert jp.isfinite(q).all() and jp.isfinite(jax.grad(height)(dz)), dz
    print("IK gradient check ok: matches finite differences, finite out of reach")


def check_gait_continuity(**curves):
    # one leg over a full cycle at fine resolution: position and velocity
    # continuous everywhere (incl. lift-off / touch-down), apex = h
    duty, h, f = 0.6, 0.035, 2.0
    d = jp.array([[0.12, 0.03]] * 4)
    phases = jp.linspace(0.0, 1.0, 20001)[:-1]
    pos = jax.vmap(lambda p: gait_fn.foot_offsets(jp.full(4, p), d, h, duty, **curves)[0])(phases)
    pos = np.asarray(pos)
    dt = (1.0 / f) / len(phases)
    vel = np.diff(pos, axis=0) / dt
    acc_jump = np.abs(np.diff(vel, axis=0)).max()
    assert np.abs(np.diff(pos, axis=0)).max() < 1e-4, "position jump"
    assert acc_jump < 0.05, f"velocity jump {acc_jump:.3f} m/s"  # C1
    assert abs(pos[:, 2].max() - h) < 1e-6 and pos[:, 2].min() >= -1e-9
    overshoot = max(pos[:, 0].max() - 0.06, -0.06 - pos[:, 0].min())
    assert overshoot < 0.15 * 0.12, overshoot
    # speed over the ground when 95% of the swing is done
    late = int((duty + 0.95 * (1.0 - duty)) * len(phases))
    skid = np.hypot(*(vel[late, :2] + np.array([0.12, 0.03]) * f / duty))
    assert not curves.get("still_landing") or skid < 0.06, skid
    print(
        f"gait continuity check ok ({', '.join(curves) or 'default'}): max |dv| per sample {acc_jump:.4f} m/s, "
        f"apex {pos[:, 2].max() * 100:.1f} cm, swing overshoot {overshoot * 1000:.1f} mm, "
        f"{skid:.2f} m/s over the ground before landing"
    )


def check_stance_velocity():
    # stance feet move (in the base frame) at -(v + w x r): no skid
    duty, f = 0.6, 2.0
    r = jp.array([[0.13, 0.11], [0.13, -0.11], [-0.15, 0.11], [-0.15, -0.11]])
    cmd = jp.array([0.4, -0.1, 0.5])
    d = gait_fn.stride_vectors(cmd, r, duty / f)
    p0, p1 = 0.10, 0.11  # both inside stance
    x0 = gait_fn.foot_offsets(jp.full(4, p0), d, 0.03, duty)[:, :2]
    x1 = gait_fn.foot_offsets(jp.full(4, p1), d, 0.03, duty)[:, :2]
    v_feet = (x1 - x0) / ((p1 - p0) / f)
    expect = -jp.stack([cmd[0] - cmd[2] * r[:, 1], cmd[1] + cmd[2] * r[:, 0]], -1)
    assert jp.allclose(v_feet, expect, atol=1e-4), (v_feet, expect)
    print("stance velocity check ok: feet sweep at exactly -(v + w x r)")


def check_heading_hold():
    from scout_rl.loco import heading as hd
    from scout_rl.loco.config import CommandConfig

    c = CommandConfig()
    walk = 0.4
    # small error inside the deadband: no correction
    wz, t = hd.hold_step(0.0, 0.02, 0.02, 0.0, walk, c)
    assert float(wz) == 0.0 and float(t) == 0.0
    # outside: kp on the excess, sign turns back toward the target
    wz, _ = hd.hold_step(0.0, 0.135, 0.135, 0.0, walk, c)
    assert np.isclose(float(wz), -c.heading_kp * (0.135 - c.heading_deadband), atol=1e-6), wz
    # large error: capped
    wz, _ = hd.hold_step(0.0, 1.5, 1.5, 0.0, walk, c)
    assert np.isclose(float(wz), -c.heading_wz_max), wz
    # standing: no correction, target kept
    wz, t = hd.hold_step(0.0, 0.5, 0.5, 0.0, 0.0, c)
    assert float(wz) == 0.0 and float(t) == 0.0
    # steering: user wz passes through, target follows the robot
    wz, t = hd.hold_step(0.0, 0.7, 0.7, 0.3, walk, c)
    assert np.isclose(float(wz), 0.3) and np.isclose(float(t), 0.7)
    # compass jump: re-latch instead of turning toward a bogus error
    wz, t = hd.hold_step(0.0, 0.3, 0.0, 0.0, walk, c)
    assert float(wz) == 0.0 and np.isclose(float(t), 0.3)
    # wrap-around: target +178.5°, yaw -178.5° is a 3° error the short
    # way (negative turn), not 357° the long way
    e = 0.026
    wz, _ = hd.hold_step(jp.pi - e, -jp.pi + e, -jp.pi + e, 0.0, walk, c)
    assert np.isclose(float(wz), -c.heading_kp * (2 * e - c.heading_deadband), atol=1e-5), wz
    print("heading hold check ok: deadband, gain, cap, standing, steering, re-latch, wrap")


def check_steering():
    # the steering loop on a robot that is only a turn rate: it lags, turns too slowly and
    # drifts to one side, and is seen through the simulator's sensor errors
    from scout_rl.loco import steering
    from scout_rl.sim import imu as imu_fn
    from scout_rl.sim.config import DomainConfig

    cfg, dom = steering.SteerConfig(enabled=True), DomainConfig()
    dt, ramp, gravity = 0.02, 0.04, jp.array([0.0, 0.0, -1.0])

    def heading_error(key, wz, gain, seconds=10.0):
        k = jax.random.split(key, 7)
        wander, noise, jumps = (
            jax.random.uniform(k[i], maxval=top[1])
            for i, top in enumerate(
                (dom.compass_wander_range, dom.compass_noise_range, dom.compass_jump_rate_range)
            )
        )
        bias = jax.random.uniform(k[3], minval=-1, maxval=1) * dom.gyro_bias_range
        drift = 0.03 * jax.random.uniform(k[4], minval=-1, maxval=1)

        def period(carry, key):
            state, yaw, rate, err, asked = carry
            k = jax.random.split(key, 3)
            compass = imu_fn.compass_read(yaw, err, noise, k[0])
            gyro = jp.array([0.0, 0.0, rate + bias + 0.02 * jax.random.normal(k[1])])
            want, state = steering.step(state, gyro, gravity, compass, wz, True, ramp, cfg, dt)
            step = jp.clip(want - asked[0], -ramp, ramp)
            asked = jp.concatenate([asked[:1] + step, asked[:-1]])  # 0.16 s of lag
            rate = gain * asked[-1] + drift
            err = imu_fn.compass_update(
                err, wander, jumps, dom.compass_jump_size, dom.compass_wander_tau, dt, k[2]
            )
            return (state, yaw + rate * dt, rate, err, asked), rate

        start = noise * jax.random.normal(k[5])
        carry = (steering.init(start, cfg), 0.0, 0.0, jp.zeros(2), jp.zeros(8))
        steps = int(seconds / dt)
        (_, yaw, *_), rates = jax.lax.scan(period, carry, jax.random.split(k[6], steps))
        return jp.abs(steering.wrap(yaw - wz * seconds)), jp.mean(rates[150:])

    keys = jax.random.split(jax.random.PRNGKey(0), 400)
    errors = []
    for wz, gain in ((0.0, 1.0), (0.05, 0.7), (-0.5, 0.95)):
        err, rate = jax.jit(jax.vmap(heading_error, (0, None, None)))(keys, wz, gain)
        errors.append(np.degrees(float(err.mean())))
        assert errors[-1] < 1.8, (wz, errors)
        assert abs(float(rate.mean()) - wz) < 0.05 * max(abs(wz), 0.05), (wz, float(rate.mean()))

    def run(compass, wz, moving, periods, state=None):
        state = steering.init(jp.array(compass(0)), cfg) if state is None else state
        for t in range(periods):
            asked, state = one(state, jp.zeros(3), gravity, compass(t), wz, moving)
        return float(asked), state

    one = jax.jit(lambda *a: steering.step(*a, ramp, cfg, dt))
    # a 6 deg compass jump on a robot that does not turn: no reaction to speak of
    asked, _ = run(lambda t: 0.1 * (t > 50), 0.0, True, 100)
    assert abs(asked) < 0.02, asked
    # standing: nothing asked, and a shove is not turned back when it walks again
    asked, state = run(lambda t: 0.002 * t, 0.0, False, 200)
    assert asked == 0.0
    asked, _ = run(lambda t: 0.4, 0.0, True, 1, state)
    assert abs(asked) < 0.02, asked
    print(
        "steering check ok: heading error after 10 s "
        f"{' / '.join(f'{e:.1f}' for e in errors)} deg at 0 / 0.05 / -0.5 rad/s, jumps, standing"
    )


def check_joystick():
    from scout_rl.loco import joystick as js
    from scout_rl.loco.config import CommandConfig

    c = CommandConfig()
    lim = (c.vx_range, c.vy_range, c.wz_range)

    def cmd(lx, ly, rx, s=1.0):
        return js.stick_command(lx, ly, rx, s, *lim)

    # centered / inside the deadzone -> exactly zero (heading hold must see "not steering")
    assert np.all(cmd(0.0, 0.0, 0.0) == 0.0) and np.all(cmd(0.08, -0.08, 0.1) == 0.0)
    # stick up = forward at the trained limit; down = reverse at its (smaller) limit
    assert np.allclose(cmd(0.0, -1.0, 0.0), [c.vx_range[1], 0, 0])
    assert np.allclose(cmd(0.0, 1.0, 0.0), [c.vx_range[0], 0, 0])
    # stick left = +vy (leftward step); right-stick left = +wz (left turn)
    assert np.allclose(cmd(-1.0, 0.0, 0.0), [0, c.vy_range[1], 0])
    assert np.allclose(cmd(0.0, 0.0, -1.0), [0, 0, c.wz_range[1]])
    assert np.allclose(cmd(0.0, 0.0, 1.0), [0, 0, -c.wz_range[1]])
    # deadzone rescales smoothly (no jump at the edge), speed scale multiplies everything
    just_out = cmd(0.0, -(js.STICK_DEADZONE + 0.01), 0.0)[0]
    assert 0.0 < just_out < 0.05 * c.vx_range[1], just_out
    assert np.allclose(cmd(-1.0, -1.0, -1.0, 0.5), 0.5 * cmd(-1.0, -1.0, -1.0))
    # a full diagonal never exceeds the per-axis limits
    assert np.all(
        np.abs(cmd(-1.0, -1.0, 0.0)) <= np.array([c.vx_range[1], c.vy_range[1], 0.0]) + 1e-6
    )

    # Gamepad on a fake backend: edge-detected buttons, B held, hot-plug
    class Fake:
        reading = None

        def read(self):
            return self.reading

    S = js.PadState
    fake, pad = Fake(), js.Gamepad(Fake(), verbose=False)
    pad.backend = fake
    assert pad.poll() is None  # no pad
    fake.reading = ("Test Pad", S(0, 0, 0, False, False, False, False))
    assert pad.poll().scale_step == 0
    fake.reading = ("Test Pad", S(0, 0, 0, True, True, False, True))  # B, Start, RB down
    i = pad.poll()
    assert i.stand and i.reset and i.scale_step == 1
    i = pad.poll()  # still held: B stays, Start/RB do NOT repeat
    assert i.stand and not i.reset and i.scale_step == 0
    fake.reading = ("Test Pad", S(0, 0, 0, False, False, True, False))  # LB pressed
    i = pad.poll()
    assert not i.stand and i.scale_step == -1
    fake.reading = None
    assert pad.poll() is None  # unplugged
    fake.reading = ("Test Pad", S(0, 0, 0, False, True, False, False))  # replug, Start held
    assert pad.poll().reset  # fresh press after reconnect counts

    # real GLFW backend: must not crash with no pad (or no display)
    reading = js.GlfwBackend().read()
    note = "no pad connected" if reading is None else f"found {reading[0]!r}"
    print(f"joystick check ok: mapping, deadzones, edges, hot-plug; GLFW backend: {note}")


def check_stress_scenarios():
    from scout_rl.loco import stress as S

    # A1: per-env latency lands in the right slices, as int physics steps,
    # and the group config's delay buffer is big enough for 150 ms
    g = S.GROUPS["A1"]
    cfg = S.group_config(g)
    labels, cmds, hold, dom = S.build_constant(g, cfg, per=2)
    per_scen = len(g["cmds"]) * 2
    assert len(labels) == len(g["scen"]) * per_scen == dom["action_delay"].shape[0]
    assert dom["action_delay"].dtype == jp.int32
    i150 = [s for s, _ in g["scen"]].index("150 ms")
    assert np.all(np.asarray(dom["action_delay"][i150 * per_scen : (i150 + 1) * per_scen]) == 75)
    assert np.all(np.asarray(dom["action_delay"][:per_scen]) == 38)  # nominal 76 ms
    assert cfg.sim.max_action_delay_steps >= 75 and cfg.sim.randomize
    # A4 friction, A5 offsets (fixed magnitude, mixed signs), everything else nominal
    labels, _, _, dom = S.build_constant(S.GROUPS["A4"], S.group_config(S.GROUPS["A4"]), per=1)
    k = labels.index("mu 0.2 | fwd .5 hdg")
    assert np.isclose(float(dom["floor_friction"][k]), 0.2) and np.isclose(
        float(dom["voltage"][k]), 7.4
    )
    labels, _, _, dom = S.build_constant(S.GROUPS["A5"], S.group_config(S.GROUPS["A5"]), per=1)
    off = np.asarray(dom["joint_offset"][labels.index("offset ±5.0° | back .3")])
    assert np.allclose(np.abs(off), 5.0 * np.pi / 180) and (off > 0).any() and (off < 0).any()
    # static groups: pushes and IMU noise go through the config, not the domain
    assert S.group_config(S.GROUPS["A8_0.8"]).sim.domain.push_vel_range == 0.8
    assert S.group_config(S.GROUPS["A6b"]).sim.imu.gyro_noise == 2.5 * 0.02
    # C: schedule shapes; reversal alternates +0.6 / -0.4 every 3 s; twitchy varies per env
    gc = S.GROUPS["C"]
    labels, sched, hold = S.build_schedule(gc, S.group_config(gc), per=3)
    assert sched.shape == (3000, 3 * len(S.C_SCHEDULES), 3)
    r = labels.index("reversal ±")
    assert sched[0, r, 0] == np.float32(0.6) and sched[150, r, 0] == np.float32(-0.4)
    tw = labels.index("twitchy 0.2s")
    assert not np.allclose(sched[0, tw], sched[0, tw + 1]) and np.allclose(
        sched[0, tw], sched[9, tw]
    )
    assert hold[labels.index("straight 60s hdg")] and not hold[r]
    # D1: exactly one weakened joint per scenario, at the named strength
    labels, _, _, dom = S.build_constant(S.GROUPS["D1"], S.group_config(S.GROUPS["D1"]), per=1)
    js = np.asarray(dom["joint_strength"])
    k = labels.index("BL knee limp | back .3")
    assert js[k, 8] == 0.0 and np.sum(js[k] != 1.0) == 1
    k = labels.index("FL upper 50% | stand")
    assert np.isclose(js[k, 1], 0.5) and np.sum(js[k] != 1.0) == 1
    assert np.all(js[labels.index("nominal | stand")] == 1.0)
    # D2: jitter in physics steps, drops as probability; combined scenario sets both
    labels, _, _, dom = S.build_constant(S.GROUPS["D2"], S.group_config(S.GROUPS["D2"]), per=1)
    k = labels.index("jitter 40 ms + drops 20% | fwd .5 hdg")
    assert int(dom["delay_jitter"][k]) == 20 and np.isclose(float(dom["drop_prob"][k]), 0.2)
    assert dom["delay_jitter"].dtype == jp.int32
    cfg = S.group_config(S.GROUPS["D2"]).sim
    assert cfg.steps(cfg.nominal_action_delay_s) + 20 <= cfg.max_action_delay_steps  # buffer fits
    labels, _, _, dom = S.build_constant(S.GROUPS["D3"], S.group_config(S.GROUPS["D3"]), per=1)
    k = labels.index("6.0 V + sag 1.5 | yaw .5")
    assert np.isclose(float(dom["voltage"][k]), 6.0) and np.isclose(
        float(dom["voltage_sag"][k]), 1.5
    )
    assert float(dom["voltage_sag"][labels.index("nominal | stand")]) == 0.0
    labels, _, _, dom = S.build_constant(S.GROUPS["D4"], S.group_config(S.GROUPS["D4"]), per=1)
    k = labels.index("soft x0.25 mu 1.5 | left .25")
    assert np.isclose(float(dom["foot_contact_scale"][k]), 0.25) and np.isclose(
        float(dom["floor_friction"][k]), 1.5
    )
    assert np.isclose(
        float(dom["foot_contact_scale"][labels.index("authored mu 1.5 | stand")]), 1.0
    )
    print(
        f"stress scenario check ok: {len(S.GROUPS)} groups; overrides, buffers, schedules, weak servo, "
        f"comms, sag, contact"
    )


def gpu_available() -> bool:
    try:
        return len(jax.devices("gpu")) > 0
    except RuntimeError:
        return False


def check_env():
    from dataclasses import replace

    from scout_rl.loco.config import LocoConfig
    from scout_rl.loco.env import LocoEnv

    cfg = LocoConfig()
    cfg = replace(cfg, sim=replace(cfg.sim, randomize=False, pushes=False))
    env = LocoEnv(cfg, 2)
    st = jax.vmap(env.reset)(jax.random.split(jax.random.PRNGKey(0), 2))
    assert st.obs["actor"].shape == (2, env.obs_size)
    assert st.obs["critic"].shape == (2, env.critic_size), st.obs["critic"].shape
    assert st.obs["est"].shape == (2, env.est_size)
    # zero command + zero action: feet never lift, targets stay at stand
    info = dict(st.info)
    info["cmd"] = jp.zeros((2, 3))
    info["mode"] = jp.zeros_like(info["mode"])
    info["timer"] = jp.full_like(info["timer"], 10**6)
    st = st._replace(info=info)
    step = jax.jit(jax.vmap(env.step))
    for _ in range(50):
        st = step(st, jp.zeros((2, env.action_size)))
    dq = float(jp.abs(st.info["q_target"] - env.q_stand).max())
    assert dq < 1e-5, dq
    assert not bool(st.done.any())
    print(
        f"env check ok: obs {env.obs_size}, critic {env.critic_size}, est {env.est_size}; "
        f"zero command holds the stand pose (max dq {dq:.1e})"
    )


def check_stance_settings():
    """Taller, longer and wider than the keyframe: the robot starts in that stance and keeps
    it, with each foot further out."""
    from dataclasses import replace

    from scout_rl.loco.config import LocoConfig
    from scout_rl.loco.env import LocoEnv

    cfg = LocoConfig()
    base = replace(cfg, sim=replace(cfg.sim, randomize=False, pushes=False))
    heights = {}
    feet = {}
    for taller in (0.0, 0.02):
        gait = replace(base.gait, taller=taller, longer=taller / 2, wider=taller / 4)
        env = LocoEnv(replace(base, gait=gait), 1)
        feet[taller] = kin.legs_fk(env.q_stand, env.ctrl.geo)
        st = jax.vmap(env.reset)(jax.random.split(jax.random.PRNGKey(0), 1))
        info = dict(st.info, cmd=jp.zeros((1, 3)), timer=jp.full_like(st.info["timer"], 10**6))
        info["mode"] = jp.zeros_like(info["mode"])
        st = st._replace(info=info)
        step = jax.jit(jax.vmap(env.step))
        for _ in range(50):
            st = step(st, jp.zeros((1, env.action_size)))
        assert not bool(st.done.any())
        heights[taller] = float(st.sim.data.qpos[0, 2])
    # the difference, because the servos let the body sag by the same few mm in both
    assert abs(heights[0.02] - heights[0.0] - 0.02) < 0.003, heights
    grown = jp.abs(feet[0.02]) - jp.abs(feet[0.0])
    assert jp.allclose(grown, jp.array([0.01, 0.005, 0.02]), atol=1e-5), grown
    print(f"stance settings ok: base at {heights[0.0]:.3f} m, {heights[0.02]:.3f} m with +20 mm")


def check_terrain_env():
    # terrain in the env: (1) a terrain with zero amplitudes behaves like the
    # plane (spawning, relative heights, contacts at 5 cm resolution), (2) on
    # the real terrain nothing spawns buried and spawns stay inside their
    # tiles, (3) floor-friction randomization reaches the heightfield
    from dataclasses import replace

    from scout_rl.loco.config import LocoConfig
    from scout_rl.loco.env import LocoEnv
    from scout_rl.sim.config import TerrainConfig

    base = LocoConfig()
    nominal = replace(base, sim=replace(base.sim, randomize=False, pushes=False))
    flat = TerrainConfig(rough_amp=(0.0, 0.0), slope_deg=(0.0, 0.0))
    n, res = 32, {}
    for name, cfg in (
        ("plane", nominal),
        ("flat terrain", replace(nominal, sim=replace(nominal.sim, terrain=flat))),
    ):
        env = LocoEnv(cfg, n)
        reset, step, priv = (
            jax.jit(jax.vmap(env.reset)),
            jax.jit(jax.vmap(env.step)),
            jax.jit(jax.vmap(env.sim.privileged)),
        )
        st = reset(jax.random.split(jax.random.PRNGKey(0), n))
        cmd = jp.tile(jp.array([0.3, 0.0, 0.0]), (n, 1))
        h, c, vx, fell = [], [], [], np.zeros(n, bool)
        for t in range(300):  # bare generator (zero action), 6 s forward at 0.3 m/s
            info = dict(
                st.info,
                cmd=cmd,
                mode=jp.zeros_like(st.info["mode"]),
                timer=jp.full_like(st.info["timer"], 10**6),
            )
            st = step(st._replace(info=info), jp.zeros((n, env.action_size)))
            fell |= np.asarray(st.done)
            if t >= 100:
                p = priv(st.sim)
                h.append(np.asarray(p["base_height"]))
                c.append(np.asarray(p["foot_contact"]))
                vx.append(np.asarray(p["base_linvel"][:, 0]))
        res[name] = (np.mean(h), np.mean(c), np.mean(vx), fell.sum())
    (h0, c0, v0, f0), (h1, c1, v1, f1) = res["plane"], res["flat terrain"]
    # the bare generator is a marginal open-loop walker: on a flat 5 cm heightfield it
    # occasionally falls where the plane never makes it (triangle edges under a
    # sliding foot; seen 1/8 to 1/32 in the spike, before the map was split
    # into blocks: some of that was the float32 corner problem); after it, runs of
    # this check gave 0-2 (GPU run-to-run noise), so allow two in 32
    assert (
        f0 == 0 and f1 <= 2 and abs(h1 - h0) < 0.003 and abs(c1 - c0) < 0.05 and abs(v1 - v0) < 0.03
    ), res

    env = LocoEnv(replace(base, sim=replace(base.sim, terrain=TerrainConfig())), 256)
    st = jax.jit(jax.vmap(env.reset))(jax.random.split(jax.random.PRNGKey(1), 256))
    p = jax.vmap(env.sim.privileged)(st.sim)
    sole = np.asarray(p["foot_height"]) - np.asarray(
        env.sole
    )  # sole bottom above the ground below it
    assert sole.min() > -1e-3, sole.min()  # nothing starts buried
    q = np.asarray(st.sim.data.qpos)
    T = env.sim.terrain
    off = (
        np.abs(q[:, None, :2] - T.tiles["centre"][None]).max(-1).min(-1)
    )  # distance to the nearest tile centre
    assert off.max() <= T.cfg.tile / 2 - T.cfg.spawn_margin + 1e-4, off.max()
    floor = np.asarray(env.sim.floor_geom_ids)
    assert len(floor) == len(T.blocks())
    mf = jax.vmap(env.sim.model_for)(st.sim.domain).geom_friction[:, floor, 0]
    assert np.allclose(mf, st.sim.domain["floor_friction"][:, None]), (
        "floor friction randomization misses the heightfield"
    )
    print(
        f"terrain env check ok: flat terrain = plane (falls {f1} vs {f0} of {n}, height {h1 * 1000:.1f} vs {h0 * 1000:.1f} mm, contact "
        f"{c1:.2f} vs {c0:.2f}, vx {v1:.3f} vs {v0:.3f}); terrain spawns: lowest sole {sole.min() * 1000:.1f} mm "
        f"above ground, inside tiles; floor friction randomized"
    )


def check_curriculum():
    # terrain curriculum: (1) level rules on synthetic episode ends, (2) the
    # auto-reset spawns an env on its new level, (3) the critic's ground scan
    # matches the terrain lookup
    from dataclasses import replace

    from scout_rl.loco.config import LocoConfig
    from scout_rl.loco.env import LocoEnv
    from scout_rl.sim.config import TerrainConfig

    base = LocoConfig()
    env = LocoEnv(
        replace(
            base, sim=replace(base.sim, randomize=False, pushes=False, terrain=TerrainConfig())
        ),
        6,
    )
    assert env.curriculum and env.critic_size == LocoEnv(base, 1).critic_size + 36
    L = env.n_levels
    # level, fell, commanded m, covered m -> expected
    cases = [
        (3, True, 5.0, 5.0, 2),
        (3, False, 5.0, 4.5, 4),
        (3, False, 5.0, 1.0, 2),
        (3, False, 5.0, 3.0, 3),
        (3, False, 0.5, 0.0, 3),
        (0, True, 5.0, 0.0, 0),
        (0, False, 5.0, 1.0, 0),
    ]
    nxt = jax.jit(env._next_level)
    for lv, fell, cd, pd, want in cases:
        got = int(
            nxt(
                jp.int32(lv), jp.bool_(fell), jp.float32(cd), jp.float32(pd), jax.random.PRNGKey(lv)
            )
        )
        assert got == want, (lv, fell, cd, pd, got, want)
    tops = {
        int(
            nxt(
                jp.int32(L - 1),
                jp.bool_(False),
                jp.float32(5.0),
                jp.float32(5.0),
                jax.random.PRNGKey(i),
            )
        )
        for i in range(40)
    }
    assert tops <= set(range(L)) and len(tops) > 3, tops  # past the top: a random level

    # (2) six envs on level 3, all at their last step: promote / demote / keep
    n = 6
    st = jax.jit(jax.vmap(lambda k: env.reset(k, level=3)))(
        jax.random.split(jax.random.PRNGKey(0), n)
    )
    starts = np.asarray(
        jax.vmap(env.reset)(jax.random.split(jax.random.PRNGKey(1), 64)).info["level"]
    )
    assert (
        starts.min() >= 0
        and starts.max() <= base.curriculum.init_max_level
        and len(set(starts)) > 2
    )
    info = dict(
        st.info,
        step=jp.full(n, base.episode_steps - 1, jp.int32),
        cmd_dist=jp.full(n, 5.0),
        prog_dist=jp.array([4.5, 4.5, 1.0, 1.0, 3.0, 3.0]),
    )
    st = jax.jit(jax.vmap(env.step))(st._replace(info=info), jp.zeros((n, env.action_size)))
    assert np.asarray(st.truncation).all() and not np.asarray(st.done).any()
    lv = np.asarray(st.info["level"])
    assert list(lv) == [4, 4, 2, 2, 3, 3], lv
    T = env.sim.terrain
    y = np.asarray(st.sim.data.qpos[:, 1])
    assert np.all(np.abs(y - lv * T.cfg.tile) <= T.cfg.tile / 2), (y, lv)  # spawned on that row
    assert np.all(np.asarray(st.info["cmd_dist"]) == 0) and np.all(
        np.asarray(st.info["prog_dist"]) == 0
    )

    # (3) scan = foot site height above the terrain at the grid points (numpy lookup)
    p = jax.vmap(env.sim.privileged)(st.sim)
    q = np.asarray(st.sim.data.qpos)
    feet = np.asarray(st.sim.data.site_xpos)[:, np.asarray(env.sim.foot_site_ids)]
    yaw = np.arctan2(
        2 * (q[:, 3] * q[:, 6] + q[:, 4] * q[:, 5]), 1 - 2 * (q[:, 5] ** 2 + q[:, 6] ** 2)
    )
    g = T.cfg.scan_spacing * np.array([-1.0, 0.0, 1.0])
    grid = np.stack(np.meshgrid(g, g, indexing="ij"), -1).reshape(9, 2)
    rot = np.stack(
        [np.stack([np.cos(yaw), -np.sin(yaw)], -1), np.stack([np.sin(yaw), np.cos(yaw)], -1)], -2
    )
    pts = feet[:, :, None, :2] + np.einsum("nij,kj->nki", rot, grid)[:, None]
    want = feet[:, :, None, 2] - T.ground(pts[..., 0], pts[..., 1])
    err = np.abs(np.asarray(p["foot_scan"]) - want).max()
    assert err < 1e-4, err
    assert np.allclose(
        np.asarray(p["foot_scan"])[:, :, 4], np.asarray(p["foot_height"]), atol=1e-5
    )  # centre = under the foot
    print(
        f"curriculum check ok: promote / demote / keep / random past the top, auto-reset spawns on the new level, "
        f"starts 0..{base.curriculum.init_max_level}; critic +36 ground scan (err {err * 1000:.4f} mm)"
    )


def check_stand_rewards():
    # standing terms: zero on four feet at the nominal height; one lifted foot
    # or a 12 mm too-tall stance is penalised — only at zero command
    from scout_rl.loco.config import LocoConfig
    from scout_rl.loco.env import LocoEnv

    env = LocoEnv(LocoConfig(), 1)
    st = jax.jit(env.reset)(jax.random.PRNGKey(0))
    priv = dict(env.sim.privileged(st.sim))
    zero_a = jp.zeros(env.action_size)

    def terms(contact, height, cmd):
        p = dict(priv, foot_contact=jp.asarray(contact, jp.float32), base_height=jp.asarray(height))
        r = env.reward_terms(
            p,
            st.sim.qacc_sq,
            jp.asarray(cmd, jp.float32),
            zero_a,
            zero_a,
            st.info,
            jp.zeros((), bool),
        )
        return float(r["stand_contact"]), float(r["stand_height"])

    stand, walk = [0.0, 0.0, 0.0], [0.3, 0.0, 0.0]
    assert terms([1, 1, 1, 1], env.h_nom, stand) == (0.0, 0.0)
    c, h = terms([1, 1, 1, 0], env.h_nom + 0.012, stand)
    assert c == 1.0 and abs(h - 0.012) < 1e-6, (c, h)
    assert terms([1, 1, 1, 0], env.h_nom + 0.012, walk) == (0.0, 0.0)  # walking: off
    slow_turn = [0.0, 0.0, 0.05]  # the gait steps for it, so it is not standing
    assert terms([1, 1, 1, 0], env.h_nom + 0.012, slow_turn) == (0.0, 0.0)
    w = env.cfg.rewards
    print(
        f"stand reward check ok: one foot up {w['stand_contact']:+.2f}/s, 12 mm too tall {w['stand_height'] * 0.012:+.2f}/s, "
        f"off while walking or turning in place"
    )


def check_command_modes():
    # command sampling: mode shares as configured; turn mode is a pure turn in place
    # with |wz| log-uniform over CommandConfig.turn_wz
    from scout_rl.loco.config import LocoConfig
    from scout_rl.loco.env import LocoEnv

    env = LocoEnv(LocoConfig(), 1)
    c = env.cfg.cmd
    n = 20000
    cmd, mode, _, _ = jax.jit(jax.vmap(env.sample_command))(
        jax.random.split(jax.random.PRNGKey(0), n)
    )
    cmd, mode = np.asarray(cmd), np.asarray(mode)
    shares = [np.mean(mode == m) for m in range(5)]
    want = [1 - c.p_zero - c.p_straight - c.p_heading - c.p_turn, c.p_zero, c.p_straight]
    want += [c.p_heading, c.p_turn]
    assert np.allclose(shares, want, atol=0.015), (shares, want)
    turn = cmd[mode == 4]
    assert np.all(turn[:, :2] == 0.0)
    wz = np.abs(turn[:, 2])
    assert wz.min() >= c.turn_wz[0] * 0.999 and wz.max() <= c.turn_wz[1] * 1.001
    median = np.sqrt(c.turn_wz[0] * c.turn_wz[1])  # of a log-uniform
    assert abs(np.median(wz) / median - 1) < 0.1, (np.median(wz), median)
    assert abs(np.mean(turn[:, 2] > 0) - 0.5) < 0.05
    print(
        f"command mode check ok: free/zero/straight/heading/turn {' '.join(f'{s:.2f}' for s in shares)}; "
        f"turn |wz| {wz.min():.3f}..{wz.max():.2f} rad/s, median {np.median(wz):.3f}"
    )


def check_stand_residuals():
    # per-foot residual authority: stand_res_frac of res_scale at zero command
    # (gait activation 0), the full res_scale while walking (activation 1)
    from scout_rl.loco.config import LocoConfig
    from scout_rl.loco.controller import ACTION_SIZE, Controller

    cfg = LocoConfig()
    ctrl = Controller(cfg, mujoco.MjModel.from_xml_path(C.SCENE_XML))
    st0 = ctrl.init_state(jp.zeros(3), jp.array([0.0, 0.0, -1.0]), 0.0)
    ones = jp.zeros(ACTION_SIZE).at[2:].set(1.0)
    for lvl, frac in ((0.0, cfg.gait.stand_res_frac), (1.0, 1.0)):
        st = dict(st0, act_level=jp.asarray(lvl))
        feet = []
        for a in (jp.zeros(ACTION_SIZE), ones):
            q, _, _ = ctrl.targets(dict(st, act_filt=a), a, jp.zeros(3), jp.asarray(lvl))
            feet.append(np.asarray(kin.legs_fk(q[-1], ctrl.geo)))
        moved = feet[1] - feet[0]  # gait offsets cancel; IK/FK are exact
        assert np.allclose(moved, frac * np.asarray(cfg.gait.res_scale), atol=1e-5), (lvl, moved)
    s_ = np.asarray(cfg.gait.res_scale) * cfg.gait.stand_res_frac * 1000
    print(
        f"stand residual check ok: authority {s_[0]:.0f} / {s_[1]:.0f} / {s_[2]:.0f} mm at zero command, "
        f"full {np.asarray(cfg.gait.res_scale) * 1000} mm walking"
    )


def check_step_height():
    # step-height authority: action -1 / 0 / +1 -> apex (1 - dh_frac) / 1 / (1 + dh_up) x h0;
    # the legacy gait (older policies) keeps +-dh_frac
    from dataclasses import replace

    from scout_rl.loco.config import LEGACY_GAIT, LocoConfig
    from scout_rl.loco.controller import ACTION_SIZE, Controller

    m = mujoco.MjModel.from_xml_path(C.SCENE_XML)
    out = {}
    for name, cfg in (
        ("new", LocoConfig()),
        ("legacy", replace(LocoConfig(), gait=replace(LocoConfig().gait, **LEGACY_GAIT))),
    ):
        g = cfg.gait
        ctrl = Controller(cfg, m)
        st0 = dict(
            ctrl.init_state(jp.zeros(3), jp.array([0.0, 0.0, -1.0]), 0.0), act_level=jp.asarray(1.0)
        )
        z0 = float(np.asarray(ctrl.feet0)[:, 2].max())

        @jax.jit
        def fn(st, a, ctrl=ctrl):
            return ctrl.targets(st, a, jp.zeros(3), jp.asarray(1.0))[0]

        for a_h, want in ((-1.0, 1 - g.dh_frac), (0.0, 1.0), (1.0, 1 + g.dh_up)):
            a = jp.zeros(ACTION_SIZE).at[1].set(a_h)
            apex = (
                max(
                    float(
                        np.asarray(
                            kin.legs_fk(
                                fn(dict(st0, act_filt=a, phi=jp.asarray(p)), a)[-1], ctrl.geo
                            )
                        )[:, 2].max()
                    )
                    for p in np.linspace(0.0, 1.0, 201)
                )
                - z0
            )
            assert abs(apex - want * g.h0) < 1e-3, (name, a_h, apex, want * g.h0)
            out[(name, a_h)] = apex
    print(
        "step height check ok: apex "
        + " / ".join(f"{out[('new', a)] * 100:.2f}" for a in (-1.0, 0.0, 1.0))
        + " cm at action -1 / 0 / +1 (legacy gait: up to "
        + f"{out[('legacy', 1.0)] * 100:.2f} cm)"
    )


def check_resolve_ckpt():
    # checkpoint paths: default policy, relative to scout_rl/ from any working
    # directory, absolute as given, a clear error when missing
    import tempfile
    from pathlib import Path

    default = C.resolve_ckpt()
    assert (
        default == str((C.PKG_ROOT / C.DEFAULT_POLICY).resolve()) and C.resolve_ckpt("") == default
    )
    cwd = os.getcwd()
    try:
        with tempfile.TemporaryDirectory() as d:
            os.chdir(d)
            assert C.resolve_ckpt(C.DEFAULT_POLICY) == default
            assert C.resolve_ckpt(default) == default
            Path("mine.npz").touch()
            assert C.resolve_ckpt("mine.npz") == str(
                Path(d, "mine.npz").resolve()
            )  # the current directory first
            try:
                C.resolve_ckpt("checkpoints/nope/ckpt_1.npz")
                raise AssertionError("missing checkpoint accepted")
            except FileNotFoundError as e:
                assert "nope" in str(e)
    finally:
        os.chdir(cwd)
    print(
        f"checkpoint path check ok: default {C.DEFAULT_POLICY}, relative to scout_rl/ from anywhere"
    )


def check_gait_from_ckpt():
    # a policy runs on the gait it was trained with: config.json next to the
    # checkpoint; keys older runs lack fall back to their legacy values
    import json
    import tempfile
    import warnings
    from dataclasses import asdict, replace

    from scout_rl.loco.config import LEGACY_GAIT, LocoConfig, gait_from_ckpt
    from scout_rl.loco.steering import SteerConfig

    base = LocoConfig()
    with tempfile.TemporaryDirectory() as d:
        ckpt = os.path.join(d, "ckpt_1.npz")
        new = replace(base, gait=replace(base.gait, stand_res_frac=0.3, h0=0.04))
        old = {k: v for k, v in asdict(base.gait).items() if k not in LEGACY_GAIT}
        for saved, want in ((asdict(new.gait), new.gait), (old, replace(base.gait, **LEGACY_GAIT))):
            with open(os.path.join(d, "config.json"), "w") as f:
                json.dump({"loco": {"gait": saved}}, f)
            assert gait_from_ckpt(base, ckpt).gait == want, gait_from_ckpt(base, ckpt).gait
            assert not gait_from_ckpt(base, ckpt).steer.enabled
        steer = SteerConfig(enabled=True, kp=2.0)
        with open(os.path.join(d, "config.json"), "w") as f:
            json.dump({"loco": {"gait": asdict(new.gait), "steer": asdict(steer)}}, f)
        assert gait_from_ckpt(base, ckpt).steer == steer
        os.remove(os.path.join(d, "config.json"))
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            assert gait_from_ckpt(base, ckpt).gait == replace(base.gait, **LEGACY_GAIT) and w
    print(
        f"gait-from-checkpoint check ok: saved gait restored, missing keys -> legacy {LEGACY_GAIT}"
    )


def check_runtime_parity():
    from dataclasses import replace

    from scout_rl.loco.config import LocoConfig
    from scout_rl.loco.steering import SteerConfig

    cfg = LocoConfig()
    cfg = replace(cfg, sim=replace(cfg.sim, pushes=False))
    runtime_parity(cfg, "heading hold")
    runtime_parity(replace(cfg, steer=SteerConfig(enabled=True)), "steering")


def runtime_parity(cfg, label):
    # the deployment runtime, fed only what the robot has (IMU gyro/gravity,
    # compass yaw, stick command), must reproduce the training env's policy
    # actions and joint targets step for step
    from scout_rl.loco import networks as nets
    from scout_rl.loco.config import PPOConfig
    from scout_rl.loco.env import LocoEnv
    from scout_rl.loco.runtime import Runtime

    env = LocoEnv(cfg, 1)
    params = nets.init_params(
        jax.random.PRNGKey(0),
        env.obs_size,
        env.critic_size,
        env.action_size,
        env.est_size,
        PPOConfig(),
    )
    params["actor"][-1]["w"] = (
        params["actor"][-1]["w"] * 30.0
    )  # init head is ~0: make actions matter
    norm = {"actor": nets.norm_init(env.obs_size), "critic": nets.norm_init(env.critic_size)}
    policy = jax.jit(lambda o: nets.actor_forward(params, norm, o)[0])
    reset, step = jax.jit(env.reset), jax.jit(env.step)

    def stick(t):  # forward, turn while walking, sideways, stop
        return np.array(
            [0.4, 0.0, 0.0]
            if t < 60
            else [0.3, 0.0, 0.5]
            if t < 100
            else [0.0, 0.25, 0.0]
            if t < 140
            else [0.0, 0.0, 0.0],
            np.float32,
        )

    st = reset(jax.random.PRNGKey(7))
    rt = Runtime(cfg=cfg, params=params, norm=norm)
    now0 = np.asarray(st.obs["actor"]).reshape(cfg.history, -1)[-1]
    rt.reset(now0[0:3], now0[3:6], st.info["yaw_meas"], phi=st.info["phi"])
    err_a = err_q = 0.0
    steps = 180
    for t in range(steps):
        info = dict(st.info)
        info["cmd"] = jp.asarray(stick(t))
        info["mode"] = jp.array(3, info["mode"].dtype)  # heading hold on
        info["timer"] = jp.array(10**6, info["timer"].dtype)
        if t == 0:
            info["heading"] = info["yaw_meas"]  # latch on the compass, as the robot does
        st = st._replace(info=info)
        a_env = policy(st.obs["actor"])
        nxt = step(st, a_env)
        assert not bool(nxt.done), f"fell at step {t}; parity needs a standing robot"
        now = np.asarray(st.obs["actor"]).reshape(cfg.history, -1)[-1]  # IMU at the period start
        tg = rt.step(now[0:3], now[3:6], nxt.info["yaw_meas"], stick(t), hold=True)
        err_a = max(err_a, float(np.abs(rt.action - np.asarray(a_env)).max()))
        err_q = max(err_q, float(np.abs(tg[-1] - np.asarray(nxt.info["q_target"])).max()))
        st = nxt
    assert err_a < 1e-4 and err_q < 1e-4, (err_a, err_q)
    print(
        f"runtime parity check ok: {steps} steps (walk, turn, sideways, stop, {label}), "
        f"max |action diff| {err_a:.1e}, max |target diff| {err_q:.1e} rad"
    )


def main():
    check_kinematics_exact()
    check_ik_gradient()
    check_gait_continuity()
    check_gait_continuity(gentle=True)
    check_gait_continuity(gentle=True, soft_landing=True, still_landing=True)
    check_stance_velocity()
    check_heading_hold()
    check_steering()
    check_joystick()
    check_stress_scenarios()
    check_stand_residuals()
    check_resolve_ckpt()
    check_step_height()
    check_gait_from_ckpt()
    if not gpu_available():
        print("\nno GPU visible to JAX — skipping env check")
        return
    check_env()
    check_stance_settings()
    check_terrain_env()
    check_curriculum()
    check_stand_rewards()
    check_command_modes()
    check_runtime_parity()
    print("\nall loco checks passed")


if __name__ == "__main__":
    main()
