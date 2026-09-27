import jax
import jax.numpy as jp
from scout_rl.configs.base import LocomotionConfig


def sample_command(rng: jax.Array, cfg: LocomotionConfig) -> jax.Array:
    """Sample a random velocity command [vx, vy, wz].

    With probability cfg.zero_cmd_prob the whole command is zeroed so
    the policy practices standing still (playground-style zeroing) —
    the beachhead behavior for blind balance.
    """
    rng1, rng2, rng3, rng_zero = jax.random.split(rng, 4)

    vx = jax.random.uniform(rng1, minval=cfg.vx_range[0], maxval=cfg.vx_range[1])
    vy = jax.random.uniform(rng2, minval=cfg.vy_range[0], maxval=cfg.vy_range[1])
    wz = jax.random.uniform(rng3, minval=cfg.wz_range[0], maxval=cfg.wz_range[1])

    command = jp.array([vx, vy, wz])
    keep = jax.random.bernoulli(rng_zero, 1.0 - cfg.zero_cmd_prob)
    return jp.where(keep, command, jp.zeros(3))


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
