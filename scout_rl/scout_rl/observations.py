import jax
import jax.numpy as jp
from mujoco import mjx
import scout_rl.constants as C


def get_gravity_vector(data: mjx.Data, imu_site_id: int) -> jax.Array:
    """Gravity vector in base frame from IMU site orientation.

    When upright: [0, 0, -1]
    When tilted:  shows which way robot is falling
    """
    # rotation matrix of imu site in world frame
    rot = data.site_xmat[imu_site_id].reshape(3, 3)
    # rotate world gravity [0, 0, -1] into base frame
    return rot.T @ jp.array([0.0, 0.0, -1.0])


def get_gyro(data: mjx.Data, gyro_idx: jax.Array) -> jax.Array:
    """Angular velocity from gyro sensor. Shape (3,)."""
    return data.sensordata[gyro_idx]


def get_local_linvel(
    data: mjx.Data, imu_site_id: int, linvel_idx: jax.Array
) -> jax.Array:
    """Base-frame linear velocity from the IMU site. Shape (3,).

    The framelinvel sensor measures the site velocity in world axes;
    rotating it by the site orientation gives body-frame (forward,
    lateral, vertical) velocity for command tracking.
    """
    rot = data.site_xmat[imu_site_id].reshape(3, 3)
    world_vel = data.sensordata[linvel_idx]
    return rot.T @ world_vel


def get_joint_pos(data: mjx.Data, stand_pose: jax.Array) -> jax.Array:
    """Joint positions relative to stand pose. Shape (12,).

    Zero when at stand pose, positive/negative shows deviation.
    """
    return data.qpos[C.QPOS_JOINT_START :] - stand_pose


def get_joint_vel(data: mjx.Data) -> jax.Array:
    """Joint velocities. Shape (12,)."""
    return data.qvel[C.QVEL_JOINT_START :]


def get_foot_contacts(
    data: mjx.Data,
    foot_force_idx: jax.Array,
    contact_threshold: float,
) -> jax.Array:
    """Binary foot contact states. Shape (4,).

    1.0 if foot is on ground, 0.0 if in air.
    """
    forces = data.sensordata[foot_force_idx]
    return (forces[:, 2] < -contact_threshold).astype(jp.float32)


def get_obs(
    data: mjx.Data,
    command: jax.Array,
    last_action: jax.Array,
    stand_pose: jax.Array,
    imu_site_id: int,
    gyro_idx: jax.Array,
    foot_force_idx: jax.Array,
    contact_threshold: float,
) -> jax.Array:
    """Build full observation vector. Shape (49,).

    gyro           (3)
    gravity_vector (3)
    joint_pos      (12)
    joint_vel      (12)
    foot_contacts  (4)
    last_action    (12)
    command        (3)
    """
    gyro = get_gyro(data, gyro_idx)
    gravity = get_gravity_vector(data, imu_site_id)
    joint_pos = get_joint_pos(data, stand_pose)
    joint_vel = get_joint_vel(data)
    foot_contacts = get_foot_contacts(data, foot_force_idx, contact_threshold)

    return jp.concatenate(
        [
            gyro,  # 3
            gravity,  # 3
            joint_pos,  # 12
            joint_vel,  # 12
            foot_contacts,  # 4
            last_action,  # 12
            command,  # 3
        ]
    )  # total: 49
