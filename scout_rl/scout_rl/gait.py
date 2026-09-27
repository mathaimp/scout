"""JAX port of the spot_mini_mini Bezier gait generator.

Port of scout_control/Gait/Bezier.py restructured as pure functions: the
timekeeping state (gait clock `t_td` = time since reference-leg
touchdown, and per-leg previous step coordinates for the yaw circle)
lives in the env info dict, everything else is computed per step.

The reference leg (FL) phase cycles with period Tstride = Tstance +
Tswing, where Tstance = 2L/vel (by construction the stance foot sweeps
at exactly the commanded speed) and Tswing is constant. Legs FL/BR
lead, FR/BL lag by half a stride — a trot, matching upstream
dSref = [0, 0.5, 0.5, 0]. Swing trajectories are the 12-point Bezier
from the MIT Cheetah paper (with upstream's step-velocity-continuity
modifications); stance is sinusoidal with an optional yaw circle.
"""

import jax
import jax.numpy as jp
from math import comb

_NUM_PTS = 11  # 12 control points

# leg phase lag (FL, FR, BL, BR) — trot: FL/BR in phase, FR/BL anti
_DSREF = jp.array([0.0, 0.5, 0.5, 0.0])

# FR and BL trace the yaw circle in the opposite direction
_DIAGONAL = jp.array([False, True, True, False])

_COMB = jp.array([comb(11, k) for k in range(12)])
_KS = jp.arange(12)


def _bernstein_sum(phase: jax.Array, points: jax.Array) -> jax.Array:
    """Sum over the 12 Bezier control points."""
    basis = _COMB * phase**_KS * (1.0 - phase) ** (_NUM_PTS - _KS)
    return jp.sum(points * basis)


def bezier_swing(phase, L, direction_angle, clearance):
    """Swing foot coordinates: 12-point Bezier curve.

    L is HALF the stride; overlapped control points give zero lift/touch
    velocity and smooth direction changes (see upstream comments).
    """
    x_polar, y_polar = jp.cos(direction_angle), jp.sin(direction_angle)
    step = jp.array(
        [
            -L, -1.4 * L, -1.5 * L, -1.5 * L, -1.5 * L,
            0.0, 0.0, 0.0,
            1.5 * L, 1.5 * L, 1.4 * L, L,
        ]
    )
    z_pts = jp.array(
        [
            0.0, 0.0,
            0.9 * clearance, 0.9 * clearance, 0.9 * clearance,
            0.9 * clearance, 0.9 * clearance,
            1.1 * clearance, 1.1 * clearance, 1.1 * clearance,
            0.0, 0.0,
        ]
    )
    step_xy = _bernstein_sum(phase, step)
    return step_xy * x_polar, step_xy * y_polar, _bernstein_sum(phase, z_pts)


def sine_stance(phase, L, direction_angle, penetration):
    """Stance foot coordinates: sinusoidal sweep from +L to -L."""
    x_polar, y_polar = jp.cos(direction_angle), jp.sin(direction_angle)
    step = L * (1.0 - 2.0 * phase)
    sx, sy = step * x_polar, step * y_polar
    sz = jp.where(
        jp.abs(L) > 1e-9,
        -penetration * jp.cos(jp.pi * (sx + sy) / (2.0 * L)),
        0.0,
    )
    return sx, sy, sz


def yaw_circle(default_foot, prev_step, diagonal):
    """Plane rotation angle for tangent-to-circle yaw motion."""
    mag = jp.sqrt(default_foot[0] ** 2 + default_foot[1] ** 2)
    dirn = jp.arctan2(default_foot[1], default_foot[0])
    g = prev_step - default_foot
    g_mag = jp.sqrt(g[0] ** 2 + g[1] ** 2)
    th_mod = jp.arctan2(g_mag, mag)
    return jp.where(
        diagonal, jp.pi / 2.0 + dirn + th_mod, jp.pi / 2.0 - dirn + th_mod
    )


def leg_phase(t_td, dsref, tstance, tswing):
    """Phase in [0,1] and stance flag for one leg from the gait clock."""
    tstride = tstance + tswing
    ti = t_td - dsref * tstride
    # avoid phase discontinuity when Tstance > Tswing (upstream fix)
    ti = jp.where(ti < -tswing, ti + tstride, ti)
    in_stance = (ti >= 0.0) & (ti <= tstance)
    stn = jp.where(tstance > 0.0, ti / tstance, 0.0)
    sw = jp.where(ti > tstance, (ti - tstance) / tswing, (ti + tswing) / tswing)
    sw = jp.clip(sw, 0.0, 1.0)
    return jp.where(in_stance, stn, sw), in_stance


def gait_step(
    command: jax.Array,
    default_feet: jax.Array,
    t_td: jax.Array,
    prev_steps: jax.Array,
    dt: float,
    tswing: float,
    stride_gain: float,
    max_stride: float,
    clearance: jax.Array,
    penetration: float,
):
    """One control step of the gait machine.

    command: [vx, vy, wz], body frame
    default_feet: (4,3) body-frame foot targets at stand
    t_td: gait clock — time since reference-leg touchdown
    prev_steps: (4,3) previous per-leg step coords (yaw circle state)

    Returns (step_coords (4,3), t_td_next, prev_steps_next, ref_phase).
    Near-zero commands degenerate to standing (coords = 0).
    """
    vel = jp.sqrt(command[0] ** 2 + command[1] ** 2)
    dir_angle = jp.arctan2(command[1], command[0])
    L = jp.clip(stride_gain * vel, -max_stride, max_stride)

    # Tstance = 2L/vel by construction -> stance foot speed == vel
    tstance = jp.where(vel > 1e-6, 2.0 * jp.abs(L) / vel, 0.0)
    tstance = jp.clip(tstance, 0.0, 1.3 * tswing)
    moving = (vel > 0.05) & (tstance >= dt)
    tstride = tstance + tswing

    t_td_next = (t_td + dt) % tstride
    yaw_dt = command[2] * dt

    def one_leg(i):
        phase, in_stance = leg_phase(t_td, _DSREF[i], tstance, tswing)
        phi = yaw_circle(default_feet[i], prev_steps[i], _DIAGONAL[i])
        # linear + rotational decomposition (upstream SwingStep/StanceStep)
        sx, sy, sz = sine_stance(phase, L, dir_angle, penetration)
        srx, sry, srz = sine_stance(phase, yaw_dt, phi, penetration)
        bx, by, bz = bezier_swing(phase, L, dir_angle, clearance)
        brx, bry, brz = bezier_swing(phase, yaw_dt, phi, clearance)
        coord = jp.where(
            in_stance,
            jp.stack([sx + srx, sy + sry, sz + srz]),
            jp.stack([bx + brx, by + bry, bz + brz]),
        )
        return jp.where(moving, coord, jp.zeros(3))

    coords = jax.vmap(one_leg)(jp.arange(4))
    ref_phase = t_td_next / tstride
    return coords, t_td_next, coords, ref_phase
