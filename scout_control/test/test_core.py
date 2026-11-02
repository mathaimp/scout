"""Unit tests for scout_control.core (no ROS graph needed).

python -m pytest scout_control/test -q
"""

import mujoco
import numpy as np
from scout_control.core import (
    ESTOP,
    STANDBY,
    STOPPING,
    WALK,
    ChunkPlayer,
    ModeMachine,
    imu_to_robot,
    tilt,
)

from scout_rl import constants as C


def test_imu_matches_sim_conventions():
    # random base orientations in MuJoCo: imu_to_robot(ROS quaternion) must
    # give the sim's gravity (R^T down at the IMU site) and yaw (Sim.measure_yaw)
    m = mujoco.MjModel.from_xml_path(C.SCENE_XML)
    d = mujoco.MjData(m)
    site = m.site("imu").id
    rng = np.random.default_rng(0)
    for _ in range(200):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)  # MuJoCo (w, x, y, z)
        d.qpos[3:7] = q
        mujoco.mj_kinematics(m, d)
        rot = d.site_xmat[site].reshape(3, 3)
        w, x, y, z = q
        gyro, grav, yaw = imu_to_robot((x, y, z, w), (0.1, -0.2, 0.3))
        assert np.allclose(grav, rot.T @ [0, 0, -1], atol=1e-9)
        assert np.isclose(yaw, np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
        assert np.allclose(gyro, [0.1, -0.2, 0.3])
    _, grav, yaw = imu_to_robot((0, 0, 0, 1), (0, 0, 0))
    assert np.allclose(grav, [0, 0, -1]) and yaw == 0.0 and tilt(grav) == 0.0


def test_modes():
    level = np.array([0.0, 0.0, -1.0])
    mm = ModeMachine()
    assert mm.mode == STANDBY
    mm.request(WALK, imu_ok=False)
    assert mm.mode == STANDBY and "no IMU" in mm.detail
    mm.request(WALK, imu_ok=True)
    assert mm.mode == WALK and mm.just_started
    mm.request(STANDBY, imu_ok=True)  # stop the gait first
    assert mm.mode == STOPPING
    mm.update(True, level, settled=False)
    assert mm.mode == STOPPING
    mm.update(True, level, settled=True)
    assert mm.mode == STANDBY
    mm.request(WALK, imu_ok=True)
    mm.update(False, level, settled=False)  # IMU lost while walking
    assert mm.mode == ESTOP and mm.detail == "imu timeout"
    mm.request(WALK, imu_ok=True)  # ESTOP is left only via STANDBY
    assert mm.mode == ESTOP
    mm.request(STANDBY, imu_ok=True)
    assert mm.mode == STANDBY
    tipped = np.array([np.sin(np.radians(50)), 0.0, -np.cos(np.radians(50))])
    mm.update(True, tipped, settled=True)
    assert mm.mode == ESTOP and mm.detail == "fallen"
    mm.request(STANDBY, imu_ok=True)
    mm.request(ESTOP, imu_ok=True)
    assert mm.mode == ESTOP


def test_chunk_player():
    p = ChunkPlayer()
    assert p.sample(0.0) is None
    rows = np.arange(1, 11, dtype=float)[:, None] * np.ones((1, 3))  # r_i = i + 1 at t0 + (i+1) dt
    p.push(1.0, 0.002, rows)
    assert np.allclose(p.sample(1.0), 1.0)  # first chunk starts at its first row
    assert np.allclose(p.sample(1.004), 2.0)
    assert np.allclose(p.sample(1.005), 2.5)  # interpolated
    assert np.allclose(p.sample(1.5), 10.0)  # late next chunk: hold the last row
    p.push(1.010, 0.002, rows + 100.0)  # next chunk starts from what was playing
    assert np.allclose(p.sample(1.010), 5.0)
    assert np.allclose(p.sample(1.012), 101.0)
