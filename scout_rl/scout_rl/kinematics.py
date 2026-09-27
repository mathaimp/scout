"""Analytic 3-DOF leg inverse kinematics (JAX port of upstream LegIK).

Port of scout_control/Kinematics/LegKinematics.py with link lengths
taken from scout.xml geometry instead of upstream defaults:

    shoulder: hip joint -> upper-leg joint      0.045
    elbow:    upper-leg joint -> lower-leg joint 0.1106
    wrist:    lower-leg joint -> foot site       0.1302

Input is the foot position relative to the hip joint origin, in the
body-aligned frame (x forward, y left, z up — feet below the hip have
negative z). Output is [hip, upper, lower] joint angles matching
scout.xml's joint order and sign conventions (verified by the IK
round-trip unit test against the stand keyframe).
"""

import jax
import jax.numpy as jp

# from scout.xml geometry: total lateral offset from hip joint to the
# lower-leg plane (0.045 + 0.018), and the in-plane link lengths
SHOULDER_LENGTH = 0.063
ELBOW_LENGTH = 0.1091
WRIST_LENGTH = 0.1302


def leg_ik(xyz: jax.Array, left: bool) -> jax.Array:
    """Foot position (hip-relative, body frame) -> [hip, upper, lower].

    Mirrors upstream RightIK/LeftIK: the abduction (hip) angle uses the
    ±shoulder sign split, the elbow/wrist pair solves the planar 2-link.
    """
    x, y, z = xyz[0], xyz[1], xyz[2]
    l1, l2, l3 = SHOULDER_LENGTH, ELBOW_LENGTH, WRIST_LENGTH

    d = (y**2 + z**2 - l1**2 + x**2 - l2**2 - l3**2) / (2 * l3 * l2)
    d = jp.clip(d, -1.0, 1.0)

    wrist = jp.arctan2(-jp.sqrt(jp.maximum(1.0 - d**2, 0.0)), d)
    sq = jp.sqrt(jp.maximum(y**2 + z**2 - l1**2, 0.0))
    sgn = 1.0 if left else -1.0
    shoulder = -jp.arctan2(z, y) - jp.arctan2(sq, sgn * l1)
    elbow = jp.arctan2(-x, sq) - jp.arctan2(
        l3 * jp.sin(wrist), l2 + l3 * jp.cos(wrist)
    )
    # upstream returns [-shoulder, elbow, wrist]; our joint convention
    # needs +shoulder for the abduction angle (verified vs stand keyframe)
    return jp.stack([-shoulder, elbow, wrist])


def legs_ik(foot_rel: jax.Array, lefts: jax.Array) -> jax.Array:
    """Foot targets for all legs -> 12 joint angles.

    foot_rel: (4, 3) hip-relative foot positions, legs in FL FR BL BR
    lefts: (4,) bool — left-side legs
    returns: (12,) [hip, upper, lower] x (FL FR BL BR)
    """

    def one(xyz, left):
        return jax.lax.cond(left, lambda: leg_ik(xyz, True), lambda: leg_ik(xyz, False))

    return jax.vmap(one)(foot_rel, lefts).reshape(12)
