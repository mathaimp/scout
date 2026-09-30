import jax
import jax.numpy as jp
from scout_rl.configs.base import LocomotionConfig


def sample_command(rng: jax.Array, cfg: LocomotionConfig) -> jax.Array:
    """Sample a random command [vx, vy, wz, dh, roll, pitch].

    dh is the commanded body-height offset, roll/pitch the commanded
    attitude. With probability cfg.zero_cmd_prob the whole command is
    zeroed — stand level at the default height.
    """
    rngs = jax.random.split(rng, 7)

    def u(k, lo, hi):
        return jax.random.uniform(k, minval=lo, maxval=hi)

    vx = u(rngs[0], *cfg.vx_range)
    vy = u(rngs[1], *cfg.vy_range)
    wz = u(rngs[2], *cfg.wz_range)
    dh = u(rngs[3], *cfg.height_range)
    roll = u(rngs[4], *cfg.attitude_range)
    pitch = u(rngs[5], *cfg.attitude_range)

    command = jp.array([vx, vy, wz, dh, roll, pitch])
    keep = jax.random.bernoulli(rngs[6], 1.0 - cfg.zero_cmd_prob)
    return jp.where(keep, command, jp.zeros(6))


def maybe_resample_command(
    rng: jax.Array,
    command: jax.Array,
    step: int,
    cfg: LocomotionConfig,
    resample_every: int,
) -> jax.Array:
    """Resample command every N steps — keeps episodes varied."""
    _, cmd_rng = jax.random.split(rng)
    new_command = sample_command(cmd_rng, cfg)
    return jp.where(
        step % resample_every == 0,
        new_command,
        command,
    )


def is_zero_command(command: jax.Array, threshold: float = 0.05) -> jax.Array:
    """True if command is essentially zero — used to penalize unnecessary movement."""
    return jp.linalg.norm(command) < threshold
