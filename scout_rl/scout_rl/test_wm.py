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


def main():
    check_state_matches_mujoco()
    check_applied_targets()
    check_model_window()
    print("\nall world-model checks passed")


if __name__ == "__main__":
    main()
