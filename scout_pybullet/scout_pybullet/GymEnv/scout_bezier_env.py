"""This file implements the gym environment of Scout with Bezier Curve."""

import time
from typing import Optional
import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray
from scout_pybullet import scout
from gymnasium.envs.registration import register
from scout_pybullet.GymEnv.scout_gym_env import scoutGymEnv
from scout_pybullet.GymEnv.helpers.scout_env_randomizer import ScoutEnvRandomizer
from ament_index_python.packages import get_package_share_directory

SENSOR_NOISE_STDDEV = scout.SENSOR_NOISE_STDDEV
NUM_SIMULATION_ITERATION_STEPS = 5000

# Register as OpenAI Gym Environment
register(
    id="ScoutEnv-v1",
    entry_point="scout_pybullet.GymEnv.scout_bezier_env:scoutBezierEnv",
    max_episode_steps=NUM_SIMULATION_ITERATION_STEPS,
)


class scoutBezierEnv(scoutGymEnv):
    """The gym environment for scout.

    It simulates the locomotion of scout, a quadruped robot. The state space
    include the angles, velocities and torques for all the motors and the action
    space is the desired motor angle for each motor. The reward function is based
    on how far scout walks in 5000 steps and penalizes the energy
    expenditure.

    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    def __init__(
        self,
        distance_weight: float = 1.0,
        rotation_weight: float = 0.0,
        energy_weight: float = 0.000,
        shake_weight: float = 0.00,
        drift_weight: float = 0.0,
        rp_weight: float = 10.0,
        rate_weight: float = 0.03,
        urdf_root: str = get_package_share_directory("scout_description"),
        urdf_version: Optional[str] = None,
        distance_limit: float = float("inf"),
        observation_noise_stdev: NDArray[np.float64] = SENSOR_NOISE_STDDEV,
        self_collision_enabled: bool = True,
        control_latency: float = 0.0,
        hard_reset: bool = False,
        on_rack: bool = False,
        render: bool = True,
        num_steps_to_log: int = NUM_SIMULATION_ITERATION_STEPS,
        action_repeat: int = 1,
        control_time_step: Optional[float] = None,
        env_randomizer: Optional[ScoutEnvRandomizer] = ScoutEnvRandomizer(),
        max_episode_steps: int = NUM_SIMULATION_ITERATION_STEPS,
        forward_reward_cap: float = float("inf"),
        reflection: bool = True,
        log_path: Optional[str] = None,
        desired_velocity: float = 0.5,
        desired_rate: float = 0.0,
        lateral: bool = False,
        draw_foot_path: bool = False,
        height_field: bool = False,
        AutoStepper: bool = True,
        action_dim: int = 14,
        contacts: bool = True,
    ) -> None:
        super(scoutBezierEnv, self).__init__(
            distance_weight=distance_weight,
            rotation_weight=rotation_weight,
            energy_weight=energy_weight,
            shake_weight=shake_weight,
            drift_weight=drift_weight,
            rp_weight=rp_weight,
            rate_weight=rate_weight,
            urdf_root=urdf_root,
            urdf_version=urdf_version,
            distance_limit=distance_limit,
            observation_noise_stdev=observation_noise_stdev,
            self_collision_enabled=self_collision_enabled,
            control_latency=control_latency,
            hard_reset=hard_reset,
            on_rack=on_rack,
            render=render,
            num_steps_to_log=num_steps_to_log,
            action_repeat=action_repeat,
            control_time_step=control_time_step,
            env_randomizer=env_randomizer,
            max_episode_steps=max_episode_steps,
            forward_reward_cap=forward_reward_cap,
            reflection=reflection,
            log_path=log_path,
            desired_velocity=desired_velocity,
            desired_rate=desired_rate,
            lateral=lateral,
            draw_foot_path=draw_foot_path,
            height_field=height_field,
            AutoStepper=AutoStepper,
            contacts=contacts,
        )

        # Residuals + Clearance Height + Penetration Depth
        action_high = np.array([self._action_bound] * action_dim)
        self.action_space = spaces.Box(
            np.float32(-action_high), np.float32(action_high)
        )
        print("Action SPACE: {}".format(self.action_space))

        self.prev_pos = np.array([0.0, 0.0, 0.0])

        self.yaw = 0.0

    def pass_joint_angles(self, ja: NDArray[np.float64]) -> None:
        """For executing joint angles"""
        self.ja = ja

    def step(self, action):
        """Step forward the simulation, given the action.

        Args:
          action: A list of desired motor angles for eight motors.
          smach: the bezier state machine containing simulated
                 random controll inputs

        Returns:
          observations: The angles, velocities and torques of all motors.
          reward: The reward for the current state-action pair.
          termiation: Whether the robot has fallen or gone too far.
          truncation: When the episode is cut short due to surpassing max_episode_steps,
            Always set to FALSE here. The outer TimeLimit wrapper will set this
            to TRUE when max_steps is reached.
          info: A dictionary that stores diagnostic information.

        Raises:
          ValueError: The action dimension is not the same as the number of motors.
          ValueError: The magnitude of actions is out of bounds.
        """
        # Discard all but joint angles
        action = self.ja

        self._last_base_position = self.scout.GetBasePosition()
        self._last_base_orientation = self.scout.GetBaseOrientation()
        if self._is_render:
            # Sleep, otherwise the computation takes less time than real time,
            # which will make the visualization like a fast-forward video.
            time_spent = time.time() - self._last_frame_time
            self._last_frame_time = time.time()
            time_to_sleep = self.control_time_step - time_spent
            if time_to_sleep > 0:
                time.sleep(time_to_sleep)
            base_pos = self.scout.GetBasePosition()
            # Keep the previous orientation of the camera set by the user.
            [yaw, pitch, dist] = self._pybullet_client.getDebugVisualizerCamera()[8:11]
            self._pybullet_client.resetDebugVisualizerCamera(dist, yaw, pitch, base_pos)

        self.scout.Step(action)
        # NOTE: SMACH is passed to the reward method
        reward = self._reward()
        terminated = self._termination()
        self._env_step_counter += 1
        truncated = self._env_step_counter > self._max_episode_steps

        # DRAW FOOT PATH
        if self.draw_foot_path:
            self.DrawFootPath()

        return np.array(self._get_observation()), reward, terminated, truncated, {}

    def return_state(self) -> NDArray[np.float64]:
        return np.array(self._get_observation())

    def return_yaw(self) -> float:
        return self.yaw

    def _reward(self) -> float:
        # get observation
        obs = self._get_observation()

        orn = self.scout.GetBaseOrientation()

        # ONLY WORKS FOR MOVING PURELY FORWARD
        pos = self.scout.GetBasePosition()

        forward_reward = pos[0] - self.prev_pos[0]

        rot_reward = 0.0

        _, _, yaw = self._pybullet_client.getEulerFromQuaternion(
            [orn[0], orn[1], orn[2], orn[3]]
        )

        # For auto correct
        self.yaw = yaw

        # penalty for nonzero PITCH and YAW(hidden) ONLY
        # NOTE: Added Yaw mult
        rp_reward = -(abs(obs[0]) + abs(obs[1]))

        # penalty for nonzero acc(z) - UNRELIABLE ON IMU
        shake_reward = 0

        # penalty for nonzero rate (x,y,z)
        rate_reward = -(abs(obs[2]) + abs(obs[3]))

        drift_reward = -abs(pos[1])
        energy_reward = (
            -np.abs(
                np.dot(self.scout.GetMotorTorques(), self.scout.GetMotorVelocities())
            )
            * self._time_step
        )
        reward = (
            self._distance_weight * forward_reward
            + self._rotation_weight * rot_reward
            + self._energy_weight * energy_reward
            + self._drift_weight * drift_reward
            + self._shake_weight * shake_reward
            + self._rp_weight * rp_reward
            + self._rate_weight * rate_reward
        )
        self._objectives.append(
            [forward_reward, energy_reward, drift_reward, shake_reward]
        )
        # NOTE: return yaw for automatic correction (not part of RL)
        return reward
