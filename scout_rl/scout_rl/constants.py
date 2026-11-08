from pathlib import Path

import jax.numpy as jp

ROOT = Path(__file__).resolve().parent
SCENE_XML = str(ROOT / "assets" / "worlds" / "plane.xml")

# scout_rl/ in the source tree (checkpoints/, logs/); colcon --symlink-install
# links the package there, so ROS nodes find it too
PKG_ROOT = ROOT.parent
# the policy used when none is given (Runtime, play, loco_node, sim.launch.py)
DEFAULT_POLICY = "checkpoints/loco_v13_ft_s0/ckpt_199950336.npz"


def resolve_ckpt(ckpt: str | None = None) -> str:
    """Checkpoint path to load: None / "" -> DEFAULT_POLICY; a relative path is
    tried from the current directory, then from PKG_ROOT (so "checkpoints/..."
    works from anywhere, e.g. ros2 launch); absolute paths as given."""
    p = Path(ckpt or DEFAULT_POLICY).expanduser()
    tried = [p] if p.is_absolute() else [Path.cwd() / p, PKG_ROOT / p]
    for t in tried:
        if t.is_file():
            return str(t.resolve())
    raise FileNotFoundError(
        f"checkpoint {ckpt or DEFAULT_POLICY!r} not found (tried {', '.join(map(str, tried))})"
    )


# Robot structure
NUM_JOINTS = 12

QPOS_JOINT_START = 7  # index where joint angles begin in qpos
QVEL_JOINT_START = 6  # index where joint vels begin in qvel

# Sensor names
GYRO_SENSOR = "gyro"
LINVEL_SENSOR = "local_linvel"
FOOT_FORCE_SENSORS = [
    "fl_foot_force",
    "fr_foot_force",
    "bl_foot_force",
    "br_foot_force",
]

FOOT_LINVEL_SENSORS = [
    "fl_foot_linvel",
    "fr_foot_linvel",
    "bl_foot_linvel",
    "br_foot_linvel",
]

# Foot sites (FL, FR, BL, BR order everywhere)
FOOT_SITES = ["fl_foot_site", "fr_foot_site", "bl_foot_site", "br_foot_site"]

# Hip body names (FL, FR, BL, BR) — IK reference origins
HIP_BODIES = [
    "front_left_hip",
    "front_right_hip",
    "back_left_hip",
    "back_right_hip",
]

# Leg index groupings into qpos[7:] / qvel[6:]
UPPER_JOINTS = jp.array([1, 4, 7, 10])
LOWER_JOINTS = jp.array([2, 5, 8, 11])
