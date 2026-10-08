from pathlib import Path
import jax.numpy as jp

ROOT = Path(__file__).resolve().parent
SCENE_XML = str(ROOT / "assets" / "worlds" / "plane.xml")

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

# Joint limits from MJCF
JOINT_LIMITS = jp.array(
    [
        [-1.04, 1.04],  # fl_hip
        [-1.5708, 2.59],  # fl_upper
        [-2.9, 1.5708],  # fl_lower
        [-1.04, 1.04],  # fr_hip
        [-1.5708, 2.59],  # fr_upper
        [-2.9, 1.5708],  # fr_lower
        [-1.04, 1.04],  # bl_hip
        [-1.5708, 2.59],  # bl_upper
        [-2.9, 1.5708],  # bl_lower
        [-1.04, 1.04],  # br_hip
        [-1.5708, 2.59],  # br_upper
        [-2.9, 1.5708],  # br_lower
    ]
)

# Command norm below this counts as "stand still" (used by reward terms)
ZERO_CMD_THRESHOLD = 0.05
