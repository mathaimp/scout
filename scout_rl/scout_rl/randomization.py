import jax
from mujoco import mjx


def randomize_mass(
    rng: jax.Array,
    mjx_model: mjx.Model,
    scale: float = 0.1,
) -> mjx.Model:
    """Randomize base mass by ±scale fraction.

    scale=0.1 is ±10% of mass.
    """
    _, key = jax.random.split(rng)
    noise = jax.random.uniform(key, shape=(1,), minval=1.0 - scale, maxval=1.0 + scale)
    new_mass = mjx_model.body_mass.at[1].multiply(noise[0])  # body 1 = base
    return mjx_model.replace(body_mass=new_mass)


def randomize_friction(
    rng: jax.Array,
    mjx_model: mjx.Model,
    range: tuple = (0.5, 1.5),
) -> mjx.Model:
    """Randomize floor friction.

    Low friction = slippery floor, high = grippy.
    Forces policy to be robust to different surfaces.
    """
    _, key = jax.random.split(rng)
    scale = jax.random.uniform(key, minval=range[0], maxval=range[1])
    new_friction = mjx_model.geom_friction.at[0].multiply(scale)  # geom 0 = floor
    return mjx_model.replace(geom_friction=new_friction)


def randomize_all(
    rng: jax.Array,
    mjx_model: mjx.Model,
) -> tuple[mjx.Model, jax.Array]:
    """Apply all randomizations. Returns modified model and updated rng.

    Initially light randomization — expand ranges once policy is stable.
    """
    rng, rng_mass, rng_friction = jax.random.split(rng, 3)
    mjx_model = randomize_mass(rng_mass, mjx_model)
    mjx_model = randomize_friction(rng_friction, mjx_model)
    return mjx_model, rng
