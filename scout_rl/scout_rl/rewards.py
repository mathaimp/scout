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


def joint_vel(data: mjx.Data) -> jax.Array:
    """Penalty for large joint velocities."""
    return jp.sum(jp.square(data.qvel[C.QVEL_JOINT_START :]))


# Gait rewards
def gait_contact(
    foot_contacts: jax.Array,
    phase: jax.Array,
    command: jax.Array,
) -> jax.Array:
    """Penalty for deviating from the trot contact schedule.

    Diagonal leg pairs (FL+BR / FR+BL) alternate stance in antiphase.
    Target contact per foot: 0.5 * (1 + cos(2*pi*phase + offset)).
    Dense, clock-locked signal the policy can learn immediately.
    Gated by `moving` (like feet_air_time/stand_still) so standing at
    zero command is never punished for not trotting.
    """
    offsets = jp.array([0.0, jp.pi, jp.pi, 0.0])  # FL FR BL BR
    targets = 0.5 * (1.0 + jp.cos(2.0 * jp.pi * phase + offsets))
    err = jp.sum(jp.square(foot_contacts - targets))
    moving = jp.linalg.norm(command) > C.ZERO_CMD_THRESHOLD
    return err * moving


# Feet rewards
def feet_air_time(
    air_time: jax.Array,
    first_contact: jax.Array,
    command: jax.Array,
    min_air_time: float = 0.05,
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


def feet_clearance(
    foot_z: jax.Array,
    foot_vels: jax.Array,
    foot_contacts: jax.Array,
    max_foot_height: float,
) -> jax.Array:
    """Swing-apex shaper: penalize airborne feet below the target height.

    |foot_z - target_apex| weighted by foot speed, masked to swing feet
    only. Stance feet are exempt unconditionally — our light robot
    slides during stance (~0.3 m/s), and v3 showed that charging
    clearance there makes the policy shed contact and stagger. Stance
    sliding stays the job of feet_slip. Self-gating: zero command ->
    no foot motion -> no penalty.
    """
    vel_norm = jp.sqrt(jp.linalg.norm(foot_vels[:, :2], axis=-1))
    delta = jp.abs(foot_z - max_foot_height)
    swing = 1.0 - foot_contacts
    return jp.sum(delta * vel_norm * swing)


def feet_height(
    swing_peak: jax.Array,
    first_contact: jax.Array,
    max_foot_height: float,
    command: jax.Array,
) -> jax.Array:
    """Penalize swing apex deviating from the target step height.

    Evaluated at touchdown on the swing that just ended; gated by
    `moving` like the other gait terms.
    """
    moving = jp.linalg.norm(command) > C.ZERO_CMD_THRESHOLD
    error = swing_peak / max_foot_height - 1.0
    return jp.sum(jp.square(error) * first_contact) * moving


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
    "joint_vel": 0.0,
    # gait-shaping terms off: the Bezier prior *is* the gait pattern now
    "feet_air_time": 0.0,
    "gait_contact": 0.0,
    "feet_clearance": 0.0,
    "feet_height": 0.0,
    "feet_slip": -0.25,
    "joint_limits": -1.0,
    "stand_still": -1.0,
    "termination": -1.0,
}
