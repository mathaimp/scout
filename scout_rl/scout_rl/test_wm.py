"""Checks for the learned world model (scout_rl/wm).

python -m scout_rl.test_wm
"""

import warp as wp

wp.config.log_level = wp.LOG_WARNING  # no init banner or per-module "load ... took X ms" lines
wp.init()
import jax
import jax.numpy as jp
import mujoco
import numpy as np

from scout_rl import constants as C
from scout_rl.loco import kinematics as kin
from scout_rl.wm import model as wm
from scout_rl.wm import state as ws


def check_state_matches_mujoco():
    # tilted, moving, random joints: the state and foot heights against MuJoCo's own
    m = mujoco.MjModel.from_xml_path(C.SCENE_XML)
    d = mujoco.MjData(m)
    geo = kin.geometry_from_model(m)
    rng = np.random.default_rng(0)
    imu = m.site("imu").id
    err = 0.0
    for _ in range(50):
        d.qpos[:] = m.key_qpos[0]
        d.qpos[2] = rng.uniform(0.1, 0.3)
        quat = np.array([1.0, *rng.uniform(-0.5, 0.5, 3)])
        d.qpos[3:7] = quat / np.linalg.norm(quat)
        d.qpos[7:] += rng.uniform(-0.3, 0.3, 12)
        d.qvel[:] = rng.uniform(-1.0, 1.0, m.nv)
        mujoco.mj_forward(m, d)
        s = np.asarray(ws.robot_state(jp.array(d.qpos), jp.array(d.qvel)))
        rot = d.site_xmat[imu].reshape(3, 3)
        gyro = d.sensordata[m.sensor_adr[m.sensor(C.GYRO_SENSOR).id] :][:3]
        linvel = d.sensordata[m.sensor_adr[m.sensor(C.LINVEL_SENSOR).id] :][:3]
        feet_z = np.array([d.site_xpos[m.site(n).id][2] for n in C.FOOT_SITES])
        err = max(
            err,
            np.abs(s[ws.GRAVITY] + rot[2]).max(),
            np.abs(s[ws.LINVEL] - rot.T @ linvel).max(),
            np.abs(s[ws.ANGVEL] - gyro).max(),
            np.abs(np.asarray(ws.foot_clearance(jp.array(s), geo)) - feet_z).max(),
        )
    assert err < 1e-5, err
    print(f"state check ok: gravity, velocities and foot heights match MuJoCo, max err {err:.1e}")


def check_applied_targets():
    # against the simulator's own buffer arithmetic (push, then read `delay` back)
    from scout_rl.sim import servo

    n_sub, size = 10, 44
    issued = jp.arange(200.0)[:, None] * jp.ones(12)
    for delay in (n_sub, 33, 43):
        buf = servo.init_target_buffer(issued[0], size - 1)
        for t in issued[1:100]:
            buf = servo.push_target(buf, t)
        ours = ws.applied_targets(buf, jp.array(delay), n_sub)
        seen = []
        for t in issued[100 : 100 + n_sub]:
            buf = servo.push_target(buf, t)
            seen.append(servo.delayed_target(buf, jp.array(delay)))
        assert np.array_equal(ours, jp.stack(seen)), delay
    print("applied-target check ok: same targets as the simulator's delay line (20-86 ms)")


def _random_steps(rng, time, batch):
    """Made-up but valid periods: near the stand pose, no episode ends."""
    m = mujoco.MjModel.from_xml_path(C.SCENE_XML)
    stand = np.zeros(ws.STATE_SIZE)
    stand[ws.GRAVITY] = [0.0, 0.0, -1.0]
    stand[ws.HEIGHT] = m.key_qpos[0, 2]
    stand[ws.JOINT_POS] = m.key_qpos[0, C.QPOS_JOINT_START :]
    lead = (time, batch)
    q = stand[ws.JOINT_POS]
    steps = wm.Steps(
        state=stand + rng.normal(0.0, 0.05, (*lead, ws.STATE_SIZE)),
        kick=rng.normal(0.0, 0.1, (*lead, 3)),
        applied=q + rng.normal(0.0, 0.1, (*lead, 3, 12)),
        issued=q + rng.normal(0.0, 0.1, (*lead, 5, 12)),
        delay=rng.integers(33, 44, lead),
        domain=rng.normal(1.0, 0.1, (*lead, ws.DOMAIN_SIZE)),
        contact=rng.integers(0, 2, (*lead, 4)),
        end=np.zeros(lead, bool),
    )
    steps = jax.tree_util.tree_map(lambda x: jp.asarray(x, jp.float32), steps)
    return steps._replace(end=steps.end.astype(bool)), kin.geometry_from_model(m)


def check_model_window():
    # the model sees a window's first state only, and nothing past an episode's end counts
    steps, geo = _random_steps(np.random.default_rng(0), 9, 16)
    for mode in wm.TARGET_MODES:
        cfg = wm.ModelConfig(hidden=(32, 32), targets=mode)
        params = wm.init(jax.random.PRNGKey(0), cfg, steps, geo)
        inputs = jax.tree_util.tree_map(lambda x: x[:-1], steps)
        states, _ = wm.imagine_batch(params, cfg, steps.state[0], inputs, geo)
        blind = inputs._replace(state=jp.full_like(inputs.state, jp.nan))
        assert np.array_equal(
            states, wm.imagine_batch(params, cfg, steps.state[0], blind, geo)[0]
        ), "imagination read the recorded states"

        ended = steps._replace(end=steps.end.at[3].set(True))
        broken = ended._replace(state=ended.state.at[4:].add(100.0))
        a, b = (wm.loss(params, cfg, w, geo)[0] for w in (ended, broken))
        assert np.isfinite(a) and a == b, "states of the next episode entered the loss"
    print("model window check ok: imagines from the first state, stops at episode ends")


def check_windows_are_consecutive():
    # tag every period with its time and env: a window must stay in one env, step by step
    from scout_rl.wm import fit

    steps, _ = _random_steps(np.random.default_rng(0), 60, 7)
    tag = jp.arange(60)[:, None] * 100 + jp.arange(7)
    steps = steps._replace(delay=tag)
    windows = {
        "random": fit.sample_windows(jax.random.PRNGKey(0), steps, 9, 5000).delay,
        "held-out": fit.held_out_windows(steps).delay,
    }
    for name, w in windows.items():
        assert (jp.diff(w, axis=0) == 100).all(), name
    assert set(np.unique(windows["random"])) == set(np.unique(tag)), "some periods never drawn"
    print("window sampling check ok: consecutive periods of one env, all of them reachable")


def gpu_available() -> bool:
    return jax.default_backend() == "gpu"


def check_recorded_targets_make_the_torque():
    # recorded targets + servo law must give the simulator's torque: a wrong delay,
    # offset or substep would not
    from scout_rl.loco.config import LocoConfig
    from scout_rl.sim import domain as dom_fn
    from scout_rl.sim import servo
    from scout_rl.wm import collect

    n, cfg = 16, LocoConfig()
    env = collect.make_env(cfg, n)

    def torque(rec, state):
        kp, stall, _ = dom_fn.servo_params(state.sim.domain, cfg.sim)
        # MuJoCo moves the joints with the new velocity, so this undoes the last substep
        nxt = ws.robot_state(state.sim.data.qpos, state.sim.data.qvel)
        q = nxt[ws.JOINT_POS] - cfg.sim.physics_dt * nxt[ws.JOINT_VEL]
        lo, hi = env.sim.joint_lower, env.sim.joint_upper
        deadband = state.sim.domain["deadband"]
        return servo.servo_torque(rec["applied"][-1], q, kp, stall, deadband, 0.0, lo, hi)

    @jax.jit
    def period(state, key):
        rec = jax.vmap(lambda s: collect.observe(env, s))(state)
        action = jax.random.uniform(key, (n, env.action_size), minval=-1.0, maxval=1.0)
        state = jax.vmap(env.step)(state, action)
        return state, jax.vmap(torque)(rec, state), state.done | state.truncation

    state = jax.jit(jax.vmap(env.reset))(jax.random.split(jax.random.PRNGKey(0), n))
    err = largest = 0.0
    for key in jax.random.split(jax.random.PRNGKey(1), 60):
        state, tau, end = period(state, key)
        going = ~np.asarray(end)
        real = np.asarray(state.sim.torque)[going]
        err = max(err, np.abs(np.asarray(tau)[going] - real).max())
        largest = max(largest, np.abs(real).max())
    assert largest > 1.0 and err < 0.02, (largest, err)
    print(f"recorded-target check ok: torque error {err:.4f} of up to {largest:.2f} N*m")


def main():
    check_state_matches_mujoco()
    check_applied_targets()
    check_model_window()
    check_windows_are_consecutive()
    if not gpu_available():
        print("\nno GPU visible to JAX: skipping the simulator check")
        return
    check_recorded_targets_make_the_torque()
    print("\nall world-model checks passed")


if __name__ == "__main__":
    main()
