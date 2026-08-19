from pathlib import Path
import jax.numpy as jp

ROOT = Path(__file__).resolve().parent
SCENE_XML = str(ROOT / "assets" / "worlds" / "plane.xml")

# Robot structure
ROOT_BODY = "base"
NUM_LEGS = 4
DOF_PER_LEG = 3
NUM_JOINTS = 12
NUM_ACTUATORS = 12
NUM_FEET = 4

QPOS_JOINT_START = 7  # index where joint angles begin in qpos
QVEL_JOINT_START = 6  # index where joint vels begin in qvel

SENSOR_DIM_GYRO = 3
SENSOR_DIM_ACCEL = 3
SENSOR_DIM_ORI = 4
SENSOR_DIM_LINVEL = 3
SENSOR_DIM_FOOT_FORCE = 3
SENSOR_DIM_FOOT_LINVEL = 3

# Sensor names
GYRO_SENSOR = "gyro"
ACCELEROMETER_SENSOR = "accelerometer"
ORIENTATION_SENSOR = "orientation"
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

# Foot geoms and sites
FOOT_GEOMS = ["fl_foot", "fr_foot", "bl_foot", "br_foot"]
FOOT_SITES = ["fl_foot_site", "fr_foot_site", "bl_foot_site", "br_foot_site"]

# Joint and actuator names
JOINT_NAMES = [
    "front_left_hip",
    "front_left_upper_leg",
    "front_left_lower_leg",
    "front_right_hip",
    "front_right_upper_leg",
    "front_right_lower_leg",
    "back_left_hip",
    "back_left_upper_leg",
    "back_left_lower_leg",
    "back_right_hip",
    "back_right_upper_leg",
    "back_right_lower_leg",
]
ACTUATOR_NAMES = [
    "fl_hip",
    "fl_upper",
    "fl_lower",
    "fr_hip",
    "fr_upper",
    "fr_lower",
    "bl_hip",
    "bl_upper",
    "bl_lower",
    "br_hip",
    "br_upper",
    "br_lower",
]

# Leg index groupings into qpos[7:] / qvel[6:]
FL_JOINTS = jp.array([0, 1, 2])
FR_JOINTS = jp.array([3, 4, 5])
BL_JOINTS = jp.array([6, 7, 8])
BR_JOINTS = jp.array([9, 10, 11])
HIP_JOINTS = jp.array([0, 3, 6, 9])
UPPER_JOINTS = jp.array([1, 4, 7, 10])
LOWER_JOINTS = jp.array([2, 5, 8, 11])

# Leg indices as integers for readable indexing
FL = 0
FR = 1
BL = 2
BR = 3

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

# Physical constants
MAX_TORQUE = 3.5  # N·m, from MJCF forcerange
FOOT_RADIUS = 0.019  # m, sphere geom size

# Command norm below this counts as "stand still" (used by reward terms)
ZERO_CMD_THRESHOLD = 0.05
