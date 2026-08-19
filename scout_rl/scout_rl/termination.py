import jax
import jax.numpy as jp
from mujoco import mjx


def fallen(gravity_vec: jax.Array, max_tilt: float) -> jax.Array:
    """True if robot has fallen over.

    gravity_vec z-component is -cos(tilt) — -1.0 when upright.
    Fallen when tilted past max_tilt radians.
    """
    return gravity_vec[2] > -jp.cos(max_tilt)


def too_low(data: mjx.Data, min_height: float) -> jax.Array:
    """True if base is too close to the ground — robot is collapsing."""
    return data.qpos[2] < min_height


def has_nan(data: mjx.Data) -> jax.Array:
    """True if simulation has gone unstable."""
    return jp.any(jp.isnan(data.qpos)) | jp.any(jp.isnan(data.qvel))


def is_done(
    data: mjx.Data,
    gravity_vec: jax.Array,
    min_height: float,
    max_tilt: float,
) -> jax.Array:
    """Combine all termination conditions into single done flag."""
    return (
        fallen(gravity_vec, max_tilt) | too_low(data, min_height) | has_nan(data)
    )
