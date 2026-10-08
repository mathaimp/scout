import jax
import jax.numpy as jp
from mujoco import mjx
from scout_rl import constants as C


# Tracking rewards
def tracking_lin_vel(
    command: jax.Array,
    local_linvel: jax.Array,
    sigma_fwd: float = 0.10,
    sigma_lat: float = 0.05,
) -> jax.Array:
    """Reward for tracking commanded linear velocity (vx, vy).

    Per-axis exponential kernel: forward and lateral errors are priced
    separately — the lateral sigma is tight so sideways creep (crab)
    is expensive even when forward tracking is good.
    """
    err_x = jp.square(command[0] - local_linvel[0])
    err_y = jp.square(command[1] - local_linvel[1])
    return jp.exp(-(err_x / sigma_fwd + err_y / sigma_lat))


def tracking_ang_vel(
    command: jax.Array,
    gyro: jax.Array,
    sigma: float = 0.05,
) -> jax.Array:
    """Reward for tracking commanded yaw rate (wz).

    Tight kernel: small curving rates (heading drift) are expensive —
    a 0.15 rad/s uncommanded curve pays 0.64, 0.3 rad/s pays 0.17.
    """
    error = jp.square(command[2] - gyro[2])
    return jp.exp(-error / sigma)


# Base stability penalties
def orientation(
    gravity_vec: jax.Array,
    gravity_ref: jax.Array = None,
) -> jax.Array:
    """Penalty for deviating from the commanded attitude.

    gravity_ref is the projected gravity of an ideally-attained body
    (default [0, 0, -1] = level). Commanded leans are not punished.
    """
    if gravity_ref is None:
        gravity_ref = jp.array([0.0, 0.0, -1.0])
    return jp.sum(jp.square(gravity_vec - gravity_ref))


def base_height(qpos: jax.Array, target_height: jax.Array, sigma: float = 0.01) -> jax.Array:
    """Reward for tracking the commanded body height (exp kernel)."""
    return jp.exp(-jp.square(qpos[2] - target_height) / sigma)


def pose(qpos: jax.Array, stand_pose: jax.Array) -> jax.Array:
    """Reward for staying near the nominal stand pose.

    Exp kernel over weighted joint deviations, loose on the lower-leg
    joints so foot placement isn't dragged to the nominal pose
    (playground-style per-joint weight [1, 1, 0.1] per leg). This is
    the always-on positive flow that makes staying alive pay.
    """
    weight = jp.array([1.0, 1.0, 0.1] * 4)
    return jp.exp(-jp.sum(jp.square(qpos - stand_pose) * weight))


def lin_vel_z(data: mjx.Data) -> jax.Array:
    """Penalize vertical base velocity — keeps the gait grounded."""
    return jp.square(data.qvel[2])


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


# Feet rewards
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


# Default weights — SOTA-aligned (mujoco_playground go1 / legged_gym lineage
# / Mini Pupper 2). Positive-only total (clipped in env) + pose flow make
# staying alive pay; termination is near-free because death's cost is the
# forfeited reward flow, not a fine.
DEFAULT_WEIGHTS = {
    "tracking_lin_vel": 1.0,
    "tracking_ang_vel": 0.5,
    "orientation": -5.0,
    "base_height": 0.5,
    "pose": 0.5,
    "lin_vel_z": -0.5,
    "ang_vel_xy": -0.05,
    "torques": -2e-4,
    "action_rate": -0.01,
    "feet_slip": -0.25,
    "joint_limits": -1.0,
    "stand_still": -1.0,
    "termination": -1.0,
}
