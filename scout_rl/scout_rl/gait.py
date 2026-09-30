"""JAX port of the spot_mini_mini Bezier gait generator.

Port of scout_control/Gait/Bezier.py restructured as pure functions: the
gait clock `t_td` (time since reference-leg touchdown) lives in the env
info dict, everything else is computed per step.

The reference leg (FL) phase cycles with period Tstride = Tstance +
Tswing, where Tstance = 2L/vel (by construction the stance foot sweeps
at exactly the commanded speed) and Tswing is constant. Legs FL/BR
lead, FR/BL lag by half a stride — a trot, matching upstream
dSref = [0, 0.5, 0.5, 0]. Swing trajectories are the 12-point Bezier
from the MIT Cheetah paper (with upstream's step-velocity-continuity
modifications); stance is sinusoidal; lateral motion is the polar step
angle atan2(vy, vx).

Yaw is handled by the caller (env) rotating the whole gait frame by the
integrated yaw command — upstream achieves the same through their
pose-tracked WorldToFoot defaults, which don't port cleanly. Below the
moving threshold the gait steps in place at a fixed cadence (PIVOT)
so pure turns pivot without any linear sweep.
"""

import jax
import jax.numpy as jp
from math import comb

_NUM_PTS = 11  # 12 control points

# leg phase lag (FL, FR, BL, BR) — trot: FL/BR in phase, FR/BL anti
_DSREF = jp.array([0.0, 0.5, 0.5, 0.0])

_COMB = jp.array([comb(11, k) for k in range(12)])
_KS = jp.arange(12)


def _bernstein_sum(phase: jax.Array, points: jax.Array) -> jax.Array:
    """Sum over the 12 Bezier control points."""
    basis = _COMB * phase**_KS * (1.0 - phase) ** (_NUM_PTS - _KS)
    return jp.sum(points * basis)


def wrap_to_pi(angle: jax.Array) -> jax.Array:
    """Wrap angle(s) to the equivalent angle in [-pi, pi).
    Deployment twin: copy verbatim.
    """
    return (angle + jp.pi) % (2.0 * jp.pi) - jp.pi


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


# below the moving threshold the gait steps in place at this stance
# period (pure turns pivot with zero linear sweep; standing is static)
PIVOT_TSTANCE = 0.2


def gait_step(
    command: jax.Array,
    default_feet: jax.Array,
    t_td: jax.Array,
    dt: float,
    tswing: float,
    tswing_min: float,
    stride_gain: float,
    max_stride: float,
    clearance: jax.Array,
    penetration: float,
):
    """One control step of the gait machine.

    command: [vx, vy, wz, dh], body frame (wz/dh unused here — yaw is
    frame rotation applied by the caller, dh is a z offset on targets)
    default_feet: (4,3) body-frame foot targets at stand
    t_td: gait clock — time since reference-leg touchdown

    Returns (step_coords (4,3), t_td_next, ref_phase).
    """
    vel = jp.sqrt(command[0] ** 2 + command[1] ** 2)
    dir_angle = jp.arctan2(command[1], command[0])

    # stride from the ACTUAL speed so that stance-foot speed == commanded
    # speed at every speed (a v3 bug scaled L with the cadence floor,
    # making slow commands skid and adding a spurious sweep to turns);
    # below the moving threshold the gait steps in place at fixed cadence
    L = jp.clip(stride_gain * vel, -max_stride, max_stride)
    tstance = jp.where(vel > 0.05, 2.0 * jp.abs(L) / vel, PIVOT_TSTANCE)
    tstance = jp.clip(tstance, 0.0, 1.3 * tswing)
    # swing period tracks the stance period above the stride cap so the
    # duty factor stays ~50% at every speed (cadence rises instead of
    # duty falling); below the cap both are tswing, unchanged
    tswing = jp.clip(tstance, tswing_min, tswing)
    moving = (vel > 0.05) | (jp.abs(command[2]) > 0.05)
    tstride = tstance + tswing

    t_td_next = (t_td + dt) % tstride

    def one_leg(i):
        phase, in_stance = leg_phase(t_td, _DSREF[i], tstance, tswing)
        sx, sy, sz = sine_stance(phase, L, dir_angle, penetration)
        bx, by, bz = bezier_swing(phase, L, dir_angle, clearance)
        coord = jp.where(
            in_stance,
            jp.stack([sx, sy, sz]),
            jp.stack([bx, by, bz]),
        )
        return jp.where(moving, coord, jp.zeros(3))

    coords = jax.vmap(one_leg)(jp.arange(4))
    ref_phase = t_td_next / tstride
    return coords, t_td_next, ref_phase
