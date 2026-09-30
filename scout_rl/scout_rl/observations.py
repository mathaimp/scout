import jax
import jax.numpy as jp
from mujoco import mjx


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
    imu_site_id: int,
    gyro_idx: jax.Array,
    phase: jax.Array,
    rng: jax.Array,
    gyro_noise: float = 0.0,
    gravity_noise: float = 0.0,
) -> jax.Array:
    """Build the deployable observation vector. Shape (25,).

    Every dim is measurable on the real robot (IMU + own commands):
      gyro           (3)  body angular rate from IMU
      gravity_vector (3)  body orientation from IMU
      last_action    (13) most recent gait modulations
      command        (6)  vx, vy, wz, height offset, roll, pitch
      gait_clock     (2)  sin/cos of the Bezier gait phase
    """
    rng_gyro, rng_grav = jax.random.split(rng)

    gyro = get_gyro(data, gyro_idx)
    gyro = gyro + gyro_noise * jax.random.normal(rng_gyro, gyro.shape)

    gravity = get_gravity_vector(data, imu_site_id)
    gravity = gravity + gravity_noise * jax.random.normal(rng_grav, gravity.shape)
    gravity = gravity / jp.linalg.norm(gravity)

    clock = jp.array(
        [jp.sin(2.0 * jp.pi * phase), jp.cos(2.0 * jp.pi * phase)]
    )

    return jp.concatenate(
        [
            gyro,  # 3
            gravity,  # 3
            last_action,  # 12
            command,  # 3
            clock,  # 2
        ]
    )  # total: 23
