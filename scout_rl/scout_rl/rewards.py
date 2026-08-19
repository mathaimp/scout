import jax
import jax.numpy as jp
from mujoco import mjx
from scout_rl import constants as C


# Tracking rewards
def tracking_lin_vel(
    command: jax.Array,
    local_linvel: jax.Array,
    sigma: float = 0.25,
) -> jax.Array:
    """Reward for tracking commanded linear velocity (vx, vy).

    Exponential kernel — max reward when velocity matches command exactly.
    sigma controls how sharply reward drops off with error.
    """
    error = jp.sum(jp.square(command[:2] - local_linvel[:2]))
    return jp.exp(-error / sigma)


def tracking_ang_vel(
    command: jax.Array,
    gyro: jax.Array,
    sigma: float = 0.25,
) -> jax.Array:
    """Reward for tracking commanded yaw rate (wz)."""
    error = jp.square(command[2] - gyro[2])
    return jp.exp(-error / sigma)


# Base stability penalties
def orientation(gravity_vec: jax.Array) -> jax.Array:
    """Penalty for non-upright orientation.

    gravity_vec should be [0, 0, -1] when upright.
    Penalizes xy components — zero when perfectly upright.
    """
    return jp.sum(jp.square(gravity_vec[:2]))


def base_height(qpos: jax.Array, target_height: float) -> jax.Array:
    """Penalty for deviating from target base height."""
    return jp.square(qpos[2] - target_height)


def ang_vel_xy(gyro: jax.Array) -> jax.Array:
    """Penalty for rolling and pitching — discourages unstable rotation."""
    return jp.sum(jp.square(gyro[:2]))


# Energy penalties
def torques(data: mjx.Data) -> jax.Array:
    """Penalty for large torques — encourages energy efficiency."""
    return jp.sum(jp.square(data.actuator_force))


def action_rate(
    action: jax.Array,
    last_action: jax.Array,
) -> jax.Array:
    """Penalty for large action changes — encourages smooth motion."""
    return jp.sum(jp.square(action - last_action))


def joint_vel(data: mjx.Data) -> jax.Array:
    """Penalty for large joint velocities."""
    return jp.sum(jp.square(data.qvel[C.QVEL_JOINT_START :]))


# Feet rewards
def feet_air_time(
    air_time: jax.Array,
    first_contact: jax.Array,
    command: jax.Array,
    min_air_time: float = 0.1,
    max_air_time: float = 0.5,
) -> jax.Array:
    """Reward for feet spending time in the air.

    Encourages lifting feet — without this the policy learns to shuffle.
    Only rewards when there is a nonzero command.
    Clipped to [min, max] to discourage very long or very short swings.
    """
    air_time_clipped = jp.clip(
        air_time - min_air_time, 0.0, max_air_time - min_air_time
    )
    reward = jp.sum(air_time_clipped * first_contact)
    # zero reward when standing still
    moving = jp.linalg.norm(command) > C.ZERO_CMD_THRESHOLD
    return reward * moving


def feet_slip(
    data: mjx.Data,
    foot_contacts: jax.Array,
    foot_linvel_idx: jax.Array,
) -> jax.Array:
    """Penalty for feet sliding on the ground.

    Foot xy velocity in world frame while in contact should be zero.
    """
    foot_vels = data.sensordata[foot_linvel_idx]  # (4, 3)
    foot_vel_norms = jp.linalg.norm(foot_vels[:, :2], axis=-1)  # (4,)
    return jp.sum(foot_vel_norms * foot_contacts)


def joint_limits(
    data: mjx.Data,
    soft_lowers: jax.Array,
    soft_uppers: jax.Array,
) -> jax.Array:
    """Penalty for joints approaching limits.

    Uses soft limits (95% of hard limit) to discourage limit-seeking behavior.
    """
    qpos = data.qpos[C.QPOS_JOINT_START :]
    violation = jp.sum(jp.clip(soft_lowers - qpos, 0.0, None))
    violation += jp.sum(jp.clip(qpos - soft_uppers, 0.0, None))
    return violation


def stand_still(
    command: jax.Array,
    data: mjx.Data,
    stand_pose: jax.Array,
) -> jax.Array:
    """Penalty for moving joints when command is zero.

    Teaches the policy to stand still when not commanded to move.
    """
    moving = jp.linalg.norm(command) > C.ZERO_CMD_THRESHOLD
    deviation = jp.sum(jp.abs(data.qpos[C.QPOS_JOINT_START :] - stand_pose))
    return deviation * ~moving


def termination(done: jax.Array) -> jax.Array:
    """Large penalty on episode termination — discourages falling."""
    return done.astype(jp.float32)


# Default weights
DEFAULT_WEIGHTS = {
    "tracking_lin_vel": 1.0,
    "tracking_ang_vel": 0.5,
    "orientation": -2.0,
    "base_height": 0.0,
    "ang_vel_xy": -0.15,
    "torques": -0.01,
    "action_rate": -0.01,
    "joint_vel": 0.0,
    "feet_air_time": 1.0,
    "feet_slip": -0.25,
    "joint_limits": -1.0,
    "stand_still": -1.0,
    "termination": -100.0,
}
