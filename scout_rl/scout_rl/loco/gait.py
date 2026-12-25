"""Foot-space trot generator (pure jax; the same code runs on the robot).

Per leg, phase phi_i = frac(phi + offset_i). Stance (phi_i < duty) sweeps
the foot backward in a straight line at exactly the body velocity of
that foot point (v + w x r_i), so stance feet never skid by
construction. Swing returns it with:
  xy: quintic Hermite whose end velocities equal the stance velocity
      (C1 at lift-off and touch-down — no velocity jumps),
  z:  h * 64 s^3 (1-s)^3 (zero velocity and acceleration at both ends).
The gentle swing has the same positions and velocities at both ends but lower accelerations
in between: xy cubic, z h * 16 s^2 (1-s)^2. A soft landing adds one power to the descent of
either: the apex comes earlier and the foot is slower when it meets the ground. A still landing
replaces xy: over the ground the foot goes from rest to rest with a speed of s (1-s)^2, which
leaves it almost at rest for the last tenth of the swing.
"""

import jax
import jax.numpy as jp


def stride_vectors(cmd: jax.Array, r_xy: jax.Array, t_stance: jax.Array) -> jax.Array:
    """(4, 2) forward stride per foot: body-point velocity x stance time.

    cmd = [vx, vy, wz]; r_xy = (4, 2) nominal foot positions.
    """
    vx, vy, wz = cmd[0], cmd[1], cmd[2]
    vel = jp.stack([vx - wz * r_xy[:, 1], vy + wz * r_xy[:, 0]], axis=-1)
    return vel * t_stance


def _hermite5(s, p0, v0, p1, v1):
    s3, s4, s5 = s**3, s**4, s**5
    h00 = 1 - 10 * s3 + 15 * s4 - 6 * s5
    h10 = s - 6 * s3 + 8 * s4 - 3 * s5
    h01 = 10 * s3 - 15 * s4 + 6 * s5
    h11 = -4 * s3 + 7 * s4 - 3 * s5
    return h00 * p0 + h10 * v0 + h01 * p1 + h11 * v1


def _hermite3(s, p0, v0, p1, v1):
    s2, s3 = s**2, s**3
    h01 = 3 * s2 - 2 * s3
    return (1 - h01) * p0 + (s - 2 * s2 + s3) * v0 + h01 * p1 + (s3 - s2) * v1


def _still_landing(s, p0, p1, v):
    """v: the speed of the ground, at both ends."""
    share = 6 * s**2 - 8 * s**3 + 3 * s**4
    return p0 + v * s + (p1 - p0 - v) * share


def _bump(s, up, down):
    """s^up (1-s)^down, scaled to a height of 1."""
    if up == down:
        return (4.0 * s * (1.0 - s)) ** up
    top = up / (up + down)
    return s**up * (1.0 - s) ** down / (top**up * (1.0 - top) ** down)


def foot_offsets(
    phase_i: jax.Array,
    d: jax.Array,
    h: jax.Array,
    duty: float,
    gentle: bool = False,
    soft_landing: bool = False,
    still_landing: bool = False,
) -> jax.Array:
    """(4,) leg phases, (4, 2) strides, swing apex h -> (4, 3) offsets."""
    in_stance = phase_i < duty
    p = phase_i / duty  # stance progress
    s = (phase_i - duty) / (1.0 - duty)  # swing progress
    s = jp.clip(s, 0.0, 1.0)

    stance_xy = d * (0.5 - p)[:, None]
    # stance velocity in units of swing progress: -d * T_sw / T_st
    v = -d * ((1.0 - duty) / duty)
    if still_landing:
        swing_xy = _still_landing(s[:, None], -0.5 * d, 0.5 * d, v)
    else:
        swing_xy = (_hermite3 if gentle else _hermite5)(s[:, None], -0.5 * d, v, 0.5 * d, v)
    up = 2 if gentle else 3
    swing_z = h * _bump(s, up, up + soft_landing)

    xy = jp.where(in_stance[:, None], stance_xy, swing_xy)
    z = jp.where(in_stance, 0.0, swing_z)
    return jp.concatenate([xy, z[:, None]], axis=-1)


def leg_phases(phi: jax.Array, offsets: jax.Array) -> jax.Array:
    return jp.mod(phi + offsets, 1.0)
