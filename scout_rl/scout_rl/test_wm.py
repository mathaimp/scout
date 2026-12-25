"""Checks for the learned world model (scout_rl/wm).

python -m scout_rl.test_wm
"""

import warp as wp

wp.config.log_level = wp.LOG_WARNING  # no init banner or per-module "load ... took X ms" lines
wp.init()
import jax.numpy as jp
import mujoco
import numpy as np

from scout_rl import constants as C
from scout_rl.loco import kinematics as kin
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


def main():
    check_state_matches_mujoco()
    check_applied_targets()
    print("\nall world-model checks passed")


if __name__ == "__main__":
    main()
