"""ROS-free logic of the control nodes (unit-tested in test/test_core.py).

imu_to_robot   sensor_msgs/Imu quaternion + gyro -> what the policy uses
ModeMachine    STANDBY / WALK / STOPPING / ESTOP transitions and guards
ChunkPlayer    plays JointTargets chunks out at any rate (interpolated)
"""

from dataclasses import dataclass

import numpy as np

STANDBY, WALK, ESTOP, STOPPING, KEEP = 0, 1, 2, 3, 255
MODE_NAMES = {STANDBY: "STANDBY", WALK: "WALK", ESTOP: "ESTOP", STOPPING: "STOPPING"}
DEFAULT_FALL_TILT = np.radians(45.0)  # rad


# ------------------------------------------------------------------ IMU
def quat_to_rot(x, y, z, w) -> np.ndarray:
    """Rotation matrix (body -> world) of a unit quaternion (ROS x, y, z, w order)."""
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def imu_to_robot(quat_xyzw, gyro_xyz):
    """-> (gyro (3,), gravity (3,), yaw) in the conventions of scout_rl's IMU model.

    gravity: unit "down" in the IMU frame, [0, 0, -1] when level
    (sim/imu.true_gravity); yaw: heading of the IMU x axis in the world
    frame (Sim.measure_yaw); gyro: body-frame rate, passed through.
    """
    x, y, z, w = quat_xyzw
    n = np.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    rot = quat_to_rot(x, y, z, w)
    grav = rot.T @ np.array([0.0, 0.0, -1.0])
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return np.asarray(gyro_xyz, dtype=np.float64), grav, float(yaw)


def tilt(grav) -> float:
    """Angle between the body's down axis and gravity (rad)."""
    return float(np.arccos(np.clip(-grav[2], -1.0, 1.0)))


# ------------------------------------------------------------------ modes
@dataclass
class Status:
    mode: int
    detail: str = ""


class ModeMachine:
    """Mode logic. The node calls request() on /loco/mode_request and
    update() every control tick; `mode` says what to output:
      STANDBY  stand pose, policy off
      WALK     policy (cmd as given)
      STOPPING policy with a zero command until the gait has settled
      ESTOP    nothing new (targets stay frozen downstream)
    """

    def __init__(self, fall_tilt=DEFAULT_FALL_TILT):
        self.mode = STANDBY
        self.detail = "startup"
        self.fall_tilt = fall_tilt
        self.just_started = False  # WALK entered this tick -> reset the runtime

    def request(self, mode: int, imu_ok: bool) -> None:
        if mode == ESTOP:
            self._set(ESTOP, "requested")
        elif mode == STANDBY:
            if self.mode == WALK:
                self._set(STOPPING, "requested")
            elif self.mode == ESTOP:
                self._set(STANDBY, "re-armed")
        elif mode == WALK:
            if self.mode == STANDBY:
                if imu_ok:
                    self._set(WALK, "requested")
                    self.just_started = True
                else:
                    self.detail = "walk refused: no IMU"
            elif self.mode == STOPPING:
                self._set(WALK, "requested")

    def update(self, imu_ok: bool, grav, settled: bool) -> None:
        """Per tick: fall / IMU guards, and STOPPING -> STANDBY once settled."""
        if self.mode == ESTOP:
            return
        if grav is not None and tilt(grav) > self.fall_tilt:
            self._set(ESTOP, "fallen")
        elif self.mode in (WALK, STOPPING) and not imu_ok:
            self._set(ESTOP, "imu timeout")
        elif self.mode == STOPPING and settled:
            self._set(STANDBY, "stopped")

    def _set(self, mode, detail):
        self.mode, self.detail = mode, detail


# ------------------------------------------------------------------ playback
class ChunkPlayer:
    """Plays JointTargets chunks out at an arbitrary rate.

    A chunk stamped t0 with rows r_0..r_{n-1} at spacing dt means target
    r_i at t0 + (i+1) dt; the value at t0 is whatever was being played
    then (continuity across chunks). Between points: linear interpolation;
    past the end (next chunk late): hold the last row.
    """

    def __init__(self):
        self.t0 = None
        self.dt = None
        self.points = None  # (n + 1, J): [value at t0, r_0, ..., r_{n-1}]

    def push(self, t0: float, dt: float, rows: np.ndarray) -> None:
        rows = np.asarray(rows, dtype=np.float64)
        start = self.sample(t0) if self.points is not None else rows[0]
        self.t0, self.dt = t0, dt
        self.points = np.vstack([start[None], rows])

    def sample(self, t: float):
        if self.points is None:
            return None
        s = np.clip((t - self.t0) / self.dt, 0.0, len(self.points) - 1)
        i = min(int(np.floor(s)), len(self.points) - 2)
        a = s - i
        return (1.0 - a) * self.points[i] + a * self.points[i + 1]
