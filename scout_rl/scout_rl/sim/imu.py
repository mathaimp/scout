"""BNO055 IMU model (pure functions, jax-traceable).

Per physics step the true body rate and gravity direction are pushed
through the fusion low-pass (gravity only — the gyro channel is raw) and
into a short history ring; a policy-rate read then picks the sample
`delay` physics steps old and applies mounting tilt, bias and noise:

    gyro_meas    = R_tilt @ gyro(t - delay) + bias + noise
    gravity_meas = normalize(R_tilt @ lpf(gravity)(t - delay) + noise)
"""

import jax
import jax.numpy as jp
from mujoco import mjx

_WORLD_DOWN = jp.array([0.0, 0.0, -1.0])


def true_gyro(data: mjx.Data, gyro_idx: jax.Array) -> jax.Array:
    """Body-frame angular rate from the gyro sensor at the IMU site."""
    return data.sensordata[gyro_idx]


def true_gravity(data: mjx.Data, imu_site_id: int) -> jax.Array:
    """Unit gravity direction in the IMU frame ([0, 0, -1] when level)."""
    rot = data.site_xmat[imu_site_id].reshape(3, 3)
    return rot.T @ _WORLD_DOWN


def lag_alpha(tau: jax.Array, dt: float) -> jax.Array:
    """First-order low-pass coefficient; tau=0 passes through exactly."""
    return dt / (tau + dt)


def init_buffer(gyro: jax.Array, gravity: jax.Array, max_delay_steps: int):
    """(max_delay_steps + 1, 6) ring of [gyro, filtered gravity] samples."""
    sample = jp.concatenate([gyro, gravity])
    return jp.broadcast_to(sample, (max_delay_steps + 1, 6))


def update(buffer, grav_filt, gyro, gravity, alpha):
    """One physics step: low-pass gravity, push newest sample at index 0."""
    grav_filt = grav_filt + alpha * (gravity - grav_filt)
    sample = jp.concatenate([gyro, grav_filt])
    buffer = jp.concatenate([sample[None], buffer[:-1]], axis=0)
    return buffer, grav_filt


def tilt_matrix(roll: jax.Array, pitch: jax.Array) -> jax.Array:
    """Mounting misalignment: sensor frame = R @ body frame."""
    cr, sr = jp.cos(roll), jp.sin(roll)
    cp, sp = jp.cos(pitch), jp.sin(pitch)
    rx = jp.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    ry = jp.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    return rx @ ry


def read(
    buffer: jax.Array,
    delay_steps: jax.Array,
    tilt: jax.Array,
    gyro_bias: jax.Array,
    rng: jax.Array,
    gyro_noise: float,
    gravity_noise: float,
):
    """Measured (gyro, gravity) as the robot would see them."""
    sample = jax.lax.dynamic_index_in_dim(buffer, delay_steps, axis=0, keepdims=False)
    gyro, gravity = sample[:3], sample[3:]
    rng_g, rng_a = jax.random.split(rng)

    gyro = tilt @ gyro + gyro_bias
    gyro = gyro + gyro_noise * jax.random.normal(rng_g, (3,))

    gravity = tilt @ gravity
    gravity = gravity + gravity_noise * jax.random.normal(rng_a, (3,))
    gravity = gravity / jp.maximum(jp.linalg.norm(gravity), 1e-6)
    return gyro, gravity
