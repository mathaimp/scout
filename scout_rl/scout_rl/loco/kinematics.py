"""Exact closed-form leg kinematics for Scout (jax; runs on the Pi too).

Each leg: hip abduction about x, then two parallel y-axis joints (upper,
lower). Geometry is read from the MJCF so it cannot drift from the sim:

    p1: upper-leg joint in the hip frame        (body_pos of *_upper_leg)
    a:  lower-leg joint in the upper-leg frame  (body_pos of *_lower_leg)
    b:  foot site in the lower-leg frame        (site_pos of *_foot_site)

Below the hip the leg is a planar 2-link in the upper-leg x-z plane at a
fixed lateral offset ly = p1_y + a_y + b_y, so IK is exact:
    1. hip angle from the y-z projection (foot assumed below the hip),
    2. knee from the law of cosines with the links' built-in angle offsets,
    3. upper-leg angle from the remaining planar rotation.

Angle convention for a planar vector (x, z): psi = atan2(x, z); a y-axis
rotation by q adds q to psi.
"""

from typing import NamedTuple

import jax
import jax.numpy as jp
import mujoco
import numpy as np

from scout_rl import constants as C

LEG_PREFIXES = ["front_left", "front_right", "back_left", "back_right"]


class LegGeometry(NamedTuple):
    hip: jax.Array  # (4, 3) hip joint origin in the base frame
    p1: jax.Array  # (4, 3)
    a: jax.Array  # (4, 3)
    b: jax.Array  # (4, 3)


def geometry_from_model(m: mujoco.MjModel) -> LegGeometry:
    hip, p1, a, b = [], [], [], []
    for leg, site in zip(LEG_PREFIXES, C.FOOT_SITES, strict=True):
        hip_id = m.body(f"{leg}_hip").id
        up_id = m.body(f"{leg}_upper_leg").id
        lo_id = m.body(f"{leg}_lower_leg").id
        for bid in (hip_id, up_id, lo_id):
            assert np.allclose(m.body_quat[bid], [1, 0, 0, 0]), "IK assumes unrotated leg bodies"
        hip.append(m.body_pos[hip_id])
        p1.append(m.body_pos[up_id])
        a.append(m.body_pos[lo_id])
        b.append(m.site_pos[m.site(site).id])
    return LegGeometry(*(jp.array(np.array(v)) for v in (hip, p1, a, b)))


def _rx(q):
    c, s = jp.cos(q), jp.sin(q)
    return jp.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _ry(q):
    c, s = jp.cos(q), jp.sin(q)
    return jp.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def leg_fk(q, p1, a, b):
    """[hip, upper, lower] -> foot position in the hip-joint frame."""
    return _rx(q[0]) @ (p1 + _ry(q[1]) @ (a + _ry(q[2]) @ b))


def leg_ik(foot, p1, a, b):
    """Foot position in the hip-joint frame -> [hip, upper, lower].

    Knee-backward branch (matches the stand keyframe). Unreachable
    targets are projected onto the workspace boundary (clipped cosines).
    """
    ly = p1[1] + a[1] + b[1]
    # 1. hip: rotating (ly, zc) by q0 must give (fy, fz)
    r2 = foot[1] ** 2 + foot[2] ** 2
    zc = -jp.sqrt(jp.maximum(r2 - ly**2, 1e-8))
    q0 = jp.arctan2(foot[2], foot[1]) - jp.arctan2(zc, ly)
    q0 = jp.arctan2(jp.sin(q0), jp.cos(q0))

    # planar target in the upper-leg joint frame
    px = foot[0] - p1[0]
    pz = zc - p1[2]

    # 2. knee: |P|^2 = la^2 + lb^2 + 2 la lb cos(q2 + psi_b - psi_a)
    la, psa = jp.hypot(a[0], a[2]), jp.arctan2(a[0], a[2])
    lb, psb = jp.hypot(b[0], b[2]), jp.arctan2(b[0], b[2])
    d = (px**2 + pz**2 - la**2 - lb**2) / (2.0 * la * lb)
    # knee-backward branch. Out of reach (|d| >= 1) the knee is straight or fully folded;
    # arccos never sees those values because its slope there is infinite, which would
    # turn the gradient into NaN
    reachable = jp.abs(d) < 1.0
    gamma = -jp.where(
        reachable,
        jp.arccos(jp.where(reachable, d, 0.0)),
        jp.where(d > 0.0, 0.0, jp.pi),
    )
    q2 = gamma - (psb - psa)

    # 3. upper: P = Ry(q1) [a + Ry(q2) b]
    cx = la * jp.sin(psa) + lb * jp.sin(psb + q2)
    cz = la * jp.cos(psa) + lb * jp.cos(psb + q2)
    q1 = jp.arctan2(px, pz) - jp.arctan2(cx, cz)
    q1 = jp.arctan2(jp.sin(q1), jp.cos(q1))
    return jp.stack([q0, q1, q2])


def legs_ik(feet_base: jax.Array, geo: LegGeometry) -> jax.Array:
    """(4, 3) foot targets in the base frame -> (12,) joint angles."""
    q = jax.vmap(leg_ik)(feet_base - geo.hip, geo.p1, geo.a, geo.b)
    return q.reshape(12)


def legs_fk(q: jax.Array, geo: LegGeometry) -> jax.Array:
    """(12,) joint angles -> (4, 3) foot positions in the base frame."""
    return jax.vmap(leg_fk)(q.reshape(4, 3), geo.p1, geo.a, geo.b) + geo.hip
