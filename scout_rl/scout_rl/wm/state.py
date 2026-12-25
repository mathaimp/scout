"""What the world model predicts, and the servo goals that drive it (pure jax, single robot).

The state is Markov for a robot on flat ground: world x, y and yaw are left out because
the dynamics do not depend on them. It holds quantities the real robot cannot measure
(joint angles, base velocity); only the model and the rewards see them, never the actor.

The servos act on targets issued one transport delay ago. That delay is longer than a
control period, so everything they will chase during the coming period is already in
flight: `applied_targets` reads it from the simulator's buffer instead of leaving the
model to learn the delay.
"""

import jax
import jax.numpy as jp

from scout_rl import constants as C
from scout_rl.loco import kinematics as kin

GRAVITY = slice(0, 3)  # unit vector, base frame
HEIGHT = slice(3, 4)  # m, base origin above the ground
LINVEL = slice(4, 7)  # m/s, base frame
ANGVEL = slice(7, 10)  # rad/s, base frame
JOINT_POS = slice(10, 22)  # rad
JOINT_VEL = slice(22, 34)  # rad/s
STATE_SIZE = 34

DOMAIN_SIZE = 21


def to_base(quat: jax.Array, v: jax.Array) -> jax.Array:
    """World vector (3,) -> base frame, for a unit (w, x, y, z) base quaternion."""
    w, xyz = quat[0], quat[1:]
    t = 2.0 * jp.cross(v, xyz)
    return v + w * t + jp.cross(t, xyz)


def robot_state(qpos: jax.Array, qvel: jax.Array) -> jax.Array:
    """(STATE_SIZE,) from MuJoCo coordinates, flat ground at z = 0.

    MuJoCo's free joint has its linear velocity in the world frame and its angular
    velocity in the base frame.
    """
    quat = qpos[3:7]
    return jp.concatenate(
        [
            to_base(quat, jp.array([0.0, 0.0, -1.0])),
            qpos[2:3],
            to_base(quat, qvel[:3]),
            qvel[3:6],
            qpos[C.QPOS_JOINT_START :],
            qvel[C.QVEL_JOINT_START :],
        ]
    )


def applied_targets(target_buf: jax.Array, delay: jax.Array, n_sub: int) -> jax.Array:
    """(n_sub, 12) joint targets the servos see on each physics step of the coming period.

    target_buf: Sim's buffer before the period (index 0 = newest); delay: physics steps,
    constant over the period and at least n_sub (shorter ones would need targets that
    have not been issued yet).
    """
    return target_buf[delay - 1 - jp.arange(n_sub)]


def servo_goals(
    target_buf: jax.Array,
    delay: jax.Array,
    n_sub: int,
    offset: jax.Array,
    lower: jax.Array,
    upper: jax.Array,
) -> jax.Array:
    """(3, 12) shaft angles the servos drive to on the first, middle and last physics step
    of the coming period: applied targets + calibration offset, within the joint range."""
    applied = applied_targets(target_buf, delay, n_sub)[jp.array([0, n_sub // 2, n_sub - 1])]
    return jp.clip(applied + offset, lower, upper)


def foot_clearance(state: jax.Array, geo: kin.LegGeometry) -> jax.Array:
    """(4,) height of each foot site above flat ground (m)."""
    feet = kin.legs_fk(state[JOINT_POS], geo)
    return state[HEIGHT] - feet @ state[GRAVITY]


def yaw_rate(state: jax.Array) -> jax.Array:
    """Rate of change of the yaw angle (rad/s); differs from angvel z when tilted."""
    up = -state[GRAVITY]
    return jp.dot(state[ANGVEL][1:], up[1:]) / jp.sum(jp.square(up[1:]))


def foot_velocity(state: jax.Array, geo: kin.LegGeometry) -> jax.Array:
    """(4, 3) foot velocities (m/s): two horizontal components (along the heading, to its
    left) and the vertical one."""
    feet, relative = jax.jvp(
        lambda q: kin.legs_fk(q, geo), (state[JOINT_POS],), (state[JOINT_VEL],)
    )
    v = state[LINVEL] + jp.cross(state[ANGVEL], feet) + relative
    up = -state[GRAVITY]
    ahead = jp.array([1.0, 0.0, 0.0]) - up[0] * up
    ahead = ahead / jp.linalg.norm(ahead)
    return v @ jp.stack([ahead, jp.cross(up, ahead), up], axis=1)


def domain_vector(domain: dict) -> jax.Array:
    """(DOMAIN_SIZE,) randomized parameters that change the robot's motion.

    Left out: the sensors (they do not move the robot), and the delay and joint offsets
    (the servo goals already contain them).
    """
    return jp.concatenate(
        [
            jp.stack(
                [
                    domain["floor_friction"],
                    domain["mass_scale"],
                    domain["base_mass_delta"],
                    domain["frictionloss_scale"],
                    domain["voltage"],
                    domain["kp_factor"],
                ]
            ),
            domain["deadband"],
            domain["com_shift"],
        ]
    )
