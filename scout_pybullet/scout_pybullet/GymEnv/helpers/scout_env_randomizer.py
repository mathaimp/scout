"""
CODE BASED ON EXAMPLE FROM:
@misc{coumans2017pybullet,
  title={Pybullet, a python module for physics simulation in robotics, games and machine learning},
  author={Coumans, Erwin and Bai, Yunfei},
  url={www.pybullet.org},
  year={2017},
}

Example: minitaur_env_randomizer.py
https://github.com/bulletphysics/bullet3/blob/master/examples/pybullet/gym/pybullet_envs/minitaur/envs/env_randomizers/minitaur_env_randomizer.py
"""

import numpy as np
from scout_pybullet.GymEnv.helpers import env_randomizer_base
from typing import Tuple

# Relative range.
scout_BASE_MASS_ERROR_RANGE = (-0.2, 0.2)  # 0.2 means 20%
scout_LEG_MASS_ERROR_RANGE = (-0.2, 0.2)  # 0.2 means 20%
# Absolute range.
scout_LEG_FRICTION = (0.8, 1.5)  # Unit: dimensionless


class ScoutEnvRandomizer(env_randomizer_base.EnvRandomizerBase):
    """A randomizer that change the scout_gym_env during every reset."""

    def __init__(
        self,
        scout_base_mass_err_range: Tuple[float, float] = scout_BASE_MASS_ERROR_RANGE,
        scout_leg_mass_err_range: Tuple[float, float] = scout_LEG_MASS_ERROR_RANGE,
    ) -> None:
        self._scout_base_mass_err_range = scout_base_mass_err_range
        self._scout_leg_mass_err_range = scout_leg_mass_err_range

        np.random.seed(0)

    def randomize_env(self, env) -> None:
        self._randomize_scout(env.scout)

    def _randomize_scout(self, scout) -> None:
        """Randomize various physical properties of scout.

        It randomizes the mass/inertia of the base, mass/inertia of the legs,
        and friction coefficient of the feet at each reset() of the environment.

        Args:
          scout: the scout instance in scout_gym_env environment.
        """
        base_mass = scout.GetBaseMassFromURDF()
        # print("BM: ", base_mass)
        randomized_base_mass = np.random.uniform(
            np.array([base_mass]) * (1.0 + self._scout_base_mass_err_range[0]),
            np.array([base_mass]) * (1.0 + self._scout_base_mass_err_range[1]),
        )
        scout.SetBaseMass(randomized_base_mass[0])

        leg_masses = scout.GetLegMassesFromURDF()
        leg_masses_lower_bound = np.array(leg_masses) * (
            1.0 + self._scout_leg_mass_err_range[0]
        )
        leg_masses_upper_bound = np.array(leg_masses) * (
            1.0 + self._scout_leg_mass_err_range[1]
        )
        randomized_leg_masses = [
            np.random.uniform(leg_masses_lower_bound[i], leg_masses_upper_bound[i])
            for i in range(len(leg_masses))
        ]
        scout.SetLegMasses(randomized_leg_masses)

        randomized_foot_friction = np.random.uniform(
            scout_LEG_FRICTION[0], scout_LEG_FRICTION[1]
        )
        scout.SetFootFriction(randomized_foot_friction)
