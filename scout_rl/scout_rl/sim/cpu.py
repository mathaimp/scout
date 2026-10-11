"""CPU MuJoCo twin of the simulator (sim-to-sim check, roadmap V-3).

Contact parameters. MJX/Warp and CPU MuJoCo combine the two geoms of a
contact differently once geom priority is involved (mujoco_warp
collision_core.contact_params vs CPU mj_contactParam):

  Warp, floor priority=1 (training):
    friction, condim  floor's (priority honoured)
    solimp            floor's (priority honoured through the mix weight)
    solref            element-wise min of the two unless both are
                      positive (priority ignored) -> the feet's direct
                      (-800, -100) on every foot contact
  CPU MuJoCo, floor priority=1:
    everything from the floor -> solref (0.02, 1): 0.57 vs 1.26 mm
    stand penetration, the old check_mjx_cpu_parity gap

warp_contact_equivalent() edits a CPU MjModel so CPU MuJoCo computes
exactly Warp's parameters for every robot-floor pair, without touching
the training model: with no priority, CPU MuJoCo takes the element-wise
min of solref (same rule as Warp), averages solimp and takes the max of
friction / condim — so robot geoms get zero friction and the floor's
solimp, and the floor drops its priority. Per-env floor friction and
foot solref scaling (domain.apply_domain) then carry over unchanged.
"""

import mujoco
import numpy as np


def warp_contact_equivalent(m: mujoco.MjModel, floor_geom_id: int) -> mujoco.MjModel:
    """Make CPU MuJoCo's robot-floor contact parameters equal Warp's (in place)."""
    f = floor_geom_id
    collides = ((m.geom_contype & m.geom_conaffinity[f]) | (m.geom_conaffinity & m.geom_contype[f])) != 0
    robot = np.flatnonzero(collides & (np.arange(m.ngeom) != f))
    # the equivalence relies on these holding; fail loudly if the model changes
    assert (m.geom_condim[robot] == m.geom_condim[f]).all(), "condim differs from the floor's"
    both_positive = robot[(m.geom_solref[robot, 0] > 0) & (m.geom_solref[f, 0] > 0)]
    assert np.allclose(m.geom_solref[both_positive], m.geom_solref[f]), \
        "positive solref differing from the floor's mixes differently in Warp and CPU"
    assert (m.geom_margin == 0).all() and (m.geom_gap == 0).all(), "margin/gap not handled"
    m.geom_priority[f] = 0
    m.geom_friction[robot] = 0.0  # CPU takes the max -> the floor's friction
    m.geom_solimp[robot] = m.geom_solimp[f]  # CPU averages -> the floor's solimp
    return m
