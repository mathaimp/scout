"""
CODE BASED ON EXAMPLE FROM:
@misc{coumans2017pybullet,
  title={Pybullet, a python module for physics simulation in robotics, games and machine learning},
  author={Coumans, Erwin and Bai, Yunfei},
  url={www.pybullet.org},
  year={2017},
}

Example: minitaur.py
https://github.com/bulletphysics/bullet3/blob/master/examples/pybullet/gym/pybullet_envs/bullet/minitaur.py
"""

import collections
import copy
import math
import re
import numpy as np
from pybullet_utils.bullet_client import BulletClient
from scout_pybullet.Kinematics.ScoutKinematics import ScoutModel
from ament_index_python.packages import get_package_share_directory
import os
from numpy.typing import NDArray
from typing import List, Optional, Tuple


# INIT VALS
INIT_POSITION = [0, 0, 0.25]
INIT_RACK_POSITION = [0, 0, 1]
# URDF IS FACING THE WRONG WAY
INIT_ORIENTATION = [0, 0, 0, 1]
INIT_LEG_POS = -0.658319  # -math.pi / 5
INIT_FOOT_POS = 1.0472  # math.pi / 3

LEG_POSITION = ["front_left", "front_right", "back_left", "back_right"]
MOTOR_NAMES = [
    "motor_front_left_hip",
    "motor_front_left_upper_leg",
    "motor_front_left_lower_leg",
    "motor_front_right_hip",
    "motor_front_right_upper_leg",
    "motor_front_right_lower_leg",
    "motor_back_left_hip",
    "motor_back_left_upper_leg",
    "motor_back_left_lower_leg",
    "motor_back_right_hip",
    "motor_back_right_upper_leg",
    "motor_back_right_lower_leg",
]

# TODO: Improve this?
MOTOR_LIMITS_BY_NAME = {}
for name in MOTOR_NAMES:
    if "hip" in name:
        MOTOR_LIMITS_BY_NAME[name] = [-1.04, 1.04]
    elif "upper_leg" in name:
        MOTOR_LIMITS_BY_NAME[name] = [-1.571, 2.59]
    elif "lower_leg" in name:
        MOTOR_LIMITS_BY_NAME[name] = [-2.9, 1.671]

FOOT_NAMES = [
    "front_left_leg_foot",
    "front_right_leg_foot",
    "back_left_leg_foot",
    "back_right_leg_foot",
]

_CHASSIS_NAME_PATTERN = re.compile(r"chassis\D*")
_MOTOR_NAME_PATTERN = re.compile(r"motor\D*")
_FOOT_NAME_PATTERN = re.compile(r"foot\D*")
SENSOR_NOISE_STDDEV = np.array([0.0, 0.0, 0.0, 0.0, 0.0])
TWO_PI = 2 * math.pi


def MapToMinusPiToPi(angles: NDArray[np.float64]) -> NDArray[np.float64]:
    """Maps a list of angles to [-pi, pi].

    Args:
      angles: A list of angles in rad.
    Returns:
      A list of angle mapped to [-pi, pi].
    """
    mapped_angles = copy.deepcopy(angles)
    for i in range(len(angles)):
        mapped_angles[i] = math.fmod(angles[i], TWO_PI)
        if mapped_angles[i] >= math.pi:
            mapped_angles[i] -= TWO_PI
        elif mapped_angles[i] < -math.pi:
            mapped_angles[i] += TWO_PI
    return mapped_angles


class Scout(object):
    """The Scout class that simulates a quadruped robot."""

    INIT_POSES = {
        "stand": np.array(
            [
                0.15192765,
                0.7552236,
                -1.5104472,
                -0.15192765,
                0.7552236,
                -1.5104472,
                0.15192765,
                0.7552236,
                -1.5104472,
                -0.15192765,
                0.7552236,
                -1.5104472,
            ]
        ),
        "liedown": np.array([-0.4, -1.5, 6, 0.4, -1.5, 6, -0.4, -1.5, 6, 0.4, -1.5, 6]),
        "zero": np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    }

    def __init__(
        self,
        pybullet_client: BulletClient,
        urdf_root: str = get_package_share_directory("scout_description"),
        time_step: float = 0.01,
        action_repeat: int = 1,
        self_collision_enabled: bool = False,
        control_latency: float = 0.0,
        observation_noise_stdev: NDArray[np.float64] = SENSOR_NOISE_STDDEV,
        on_rack: bool = False,
        pose_id: str = "stand",
        np_random: np.random.Generator = np.random.default_rng(),  # Gymnasium uses a Generator
        contacts: bool = True,
    ) -> None:
        """Constructs a Scout robot model and reset it to the initial states.

        Args:
          pybullet_client: The instance of BulletClient to manage different
            simulations.
          urdf_root: The path to the urdf folder.
          time_step: The time step of the simulation.
          action_repeat: The number of ApplyAction() for each control step.
          self_collision_enabled: Whether to enable self collision.
          control_latency: The latency of the observations (in second) used to
            calculate action. On the real hardware, it is the latency from the motor
            controller, the microcontroller to the host (Nvidia TX2).
          observation_noise_stdev: The standard deviation of a Gaussian noise model
            for the sensor. It should be an array for separate sensors in the
            following order [motor_angle, motor_velocity, motor_torque,
            base_roll_pitch_yaw, base_angular_velocity]
          on_rack: Whether to place the robot on a rack. This is only used to debug
            the walking gait. In this mode, the robot's base is hanged midair so
            that its walking gait is clearer to visualize.
        """

        # SCOUT MODEL
        self.scout = ScoutModel()
        # Whether to include contact sensing
        self.contacts = contacts
        # Control Inputs
        self.StepLength = 0.0
        self.StepVelocity = 0.0
        self.LateralFraction = 0.0
        self.YawRate = 0.0
        # Leg Phases
        self.LegPhases = [0.0, 0.0, 0.0, 0.0]
        # used to calculate acceleration
        self.init_leg = INIT_LEG_POS
        self.init_foot = INIT_FOOT_POS
        self.prev_ang_twist = np.array([0, 0, 0])
        self.prev_lin_twist = np.array([0, 0, 0])
        self.prev_lin_acc = np.array([0, 0, 0])
        self.num_motors = 12
        self.num_legs = int(self.num_motors / 3)
        self._pybullet_client = pybullet_client
        self._action_repeat = action_repeat
        self._urdf_root = urdf_root
        self._self_collision_enabled = self_collision_enabled
        self._motor_direction = np.ones(self.num_motors)
        self._control_latency = control_latency
        self._observation_noise_stdev = observation_noise_stdev
        self._observation_history = collections.deque(maxlen=100)
        self._control_observation = []
        self._chassis_link_ids = [-1]
        self._leg_link_ids = []
        self._motor_link_ids = []
        self._foot_link_ids = []
        self._on_rack = on_rack
        self._pose_id = pose_id
        self.np_random = np_random
        self.time_step = time_step
        self._step_counter = 0
        # reset_time=-1.0 means skipping the reset motion.
        self.Reset(reset_time=-1)
        self.init_on_rack_position = INIT_RACK_POSITION
        self.init_position = INIT_POSITION
        self.initial_pose = self.INIT_POSES[pose_id]

    def _RecordMassInfoFromURDF(self) -> None:
        self._base_mass_urdf = []
        for chassis_id in self._chassis_link_ids:
            self._base_mass_urdf.append(
                self._pybullet_client.getDynamicsInfo(self.quadruped, chassis_id)[0]
            )
        self._leg_masses_urdf = []
        for leg_id in self._leg_link_ids:
            self._leg_masses_urdf.append(
                self._pybullet_client.getDynamicsInfo(self.quadruped, leg_id)[0]
            )
        for motor_id in self._motor_link_ids:
            self._leg_masses_urdf.append(
                self._pybullet_client.getDynamicsInfo(self.quadruped, motor_id)[0]
            )

    def GetBaseMassFromURDF(self) -> List[float]:
        """Get the mass of the base from the URDF file."""
        return self._base_mass_urdf

    def SetBaseMass(self, base_mass: List[float]):
        for i in range(len(self._chassis_link_ids)):
            self._pybullet_client.changeDynamics(
                self.quadruped, self._chassis_link_ids[i], mass=base_mass[i]
            )

    def _RecordInertiaInfoFromURDF(self) -> None:
        """Record the inertia of each body from URDF file."""
        self._link_urdf = []
        num_bodies = self._pybullet_client.getNumJoints(self.quadruped)
        for body_id in range(-1, num_bodies):  # -1 is for the base link.
            inertia = self._pybullet_client.getDynamicsInfo(self.quadruped, body_id)[2]
            self._link_urdf.append(inertia)
        # We need to use id+1 to index self._link_urdf because it has the base
        # (index = -1) at the first element.
        self._base_inertia_urdf = [
            self._link_urdf[chassis_id + 1] for chassis_id in self._chassis_link_ids
        ]
        self._leg_inertia_urdf = [
            self._link_urdf[leg_id + 1] for leg_id in self._leg_link_ids
        ]
        self._leg_inertia_urdf.extend(
            [self._link_urdf[motor_id + 1] for motor_id in self._motor_link_ids]
        )

    def _BuildJointNameToIdDict(self) -> None:
        num_joints = self._pybullet_client.getNumJoints(self.quadruped)
        self._joint_name_to_id = {}
        for i in range(num_joints):
            joint_info = self._pybullet_client.getJointInfo(self.quadruped, i)
            self._joint_name_to_id[joint_info[1].decode("UTF-8")] = joint_info[0]

    def _BuildMotorIdList(self) -> None:
        self._motor_id_list = [
            self._joint_name_to_id[motor_name] for motor_name in MOTOR_NAMES
        ]

    def _BuildFootIdList(self) -> None:
        self._foot_id_list = [
            self._joint_name_to_id[foot_name] for foot_name in FOOT_NAMES
        ]

    def _BuildUrdfIds(self) -> None:
        """Build the link Ids from its name in the URDF file."""
        c = []
        m = []
        f = []
        lg = []
        num_joints = self._pybullet_client.getNumJoints(self.quadruped)
        self._chassis_link_ids = [-1]
        # the self._leg_link_ids include both the upper and lower links of the leg.
        self._leg_link_ids = []
        self._motor_link_ids = []
        self._foot_link_ids = []
        for i in range(num_joints):
            joint_info = self._pybullet_client.getJointInfo(self.quadruped, i)
            joint_name = joint_info[1].decode("UTF-8")
            joint_id = self._joint_name_to_id[joint_name]
            if _CHASSIS_NAME_PATTERN.match(joint_name):
                c.append(joint_name)
                self._chassis_link_ids.append(joint_id)
            elif _MOTOR_NAME_PATTERN.match(joint_name):
                m.append(joint_name)
                self._motor_link_ids.append(joint_id)
            elif _FOOT_NAME_PATTERN.match(joint_name):
                f.append(joint_name)
                self._foot_link_ids.append(joint_id)
            else:
                lg.append(joint_name)
                self._leg_link_ids.append(joint_id)
        self._leg_link_ids.extend(self._foot_link_ids)
        self._chassis_link_ids.sort()
        self._motor_link_ids.sort()
        self._foot_link_ids.sort()
        self._leg_link_ids.sort()

    def Reset(
        self,
        reload_urdf: bool = True,
        default_motor_angles: Optional[NDArray[np.float64]] = None,
        reset_time: float = 3.0,
    ) -> None:
        """Reset the scout to its initial states.

        Args:
        reload_urdf: Whether to reload the urdf file. If not, Reset() just place
        the scout back to its starting position.
        default_motor_angles: The default motor angles. If it is None, scout
        will hold a default pose for 100 steps.
        reset_time: The duration (in seconds) to hold the default motor angles. If
        reset_time <= 0, the phase of holding the default pose is skipped.
        """
        if self._on_rack:
            init_position = INIT_RACK_POSITION
        else:
            init_position = INIT_POSITION

        if reload_urdf:
            scout_urdf_path = os.path.join(
                self._urdf_root, "urdf", "scout_pybullet.urdf"
            )
            if self._self_collision_enabled:
                self.quadruped = self._pybullet_client.loadURDF(
                    scout_urdf_path,
                    init_position,
                    useFixedBase=self._on_rack,
                    flags=self._pybullet_client.URDF_USE_SELF_COLLISION_EXCLUDE_PARENT,
                )
            else:
                self.quadruped = self._pybullet_client.loadURDF(
                    scout_urdf_path,
                    init_position,
                    INIT_ORIENTATION,
                    useFixedBase=self._on_rack,
                )
            self._BuildJointNameToIdDict()
            self._BuildUrdfIds()
            self._BuildMotorIdList()
            self._BuildFootIdList()
            self._RecordMassInfoFromURDF()
            self._RecordInertiaInfoFromURDF()
            self.ResetPose()
        else:
            self._pybullet_client.resetBasePositionAndOrientation(
                self.quadruped, init_position, INIT_ORIENTATION
            )
            self._pybullet_client.resetBaseVelocity(
                self.quadruped, [0, 0, 0], [0, 0, 0]
            )
            self.ResetPose()
        self._step_counter = 0

        # Perform reset motion within reset_duration if in position control mode.
        if reset_time > 0.0 and default_motor_angles is not None:
            self.RealisticObservation()
            for _ in range(100):
                self.ApplyAction(self.initial_pose)
                self._pybullet_client.stepSimulation()
                self.RealisticObservation()
            num_steps_to_reset = int(reset_time / self.time_step)
            for _ in range(num_steps_to_reset):
                self.ApplyAction(default_motor_angles)
                self._pybullet_client.stepSimulation()
                self.RealisticObservation()
            self.RealisticObservation()

        # Set Foot Friction
        self.SetFootFriction()

    def _SetDesiredMotorAngleById(self, motor_id: int, desired_angle: float) -> None:
        self._pybullet_client.setJointMotorControl2(
            bodyIndex=self.quadruped,
            jointIndex=motor_id,
            controlMode=self._pybullet_client.POSITION_CONTROL,
            targetPosition=desired_angle,
        )

    def ResetPose(self) -> None:
        """Reset the pose of the scout."""
        for i in range(self.num_legs):
            self._ResetPoseForLeg(i)

    def _ResetPoseForLeg(self, leg_id: int) -> None:
        """Reset the initial pose for the leg.

        Args:
          leg_id: It should be 0, 1, 2, or 3, which represents the leg at
            front_left, back_left, front_right and back_right.
        """
        leg_position = LEG_POSITION[leg_id]
        self._pybullet_client.resetJointState(
            self.quadruped,
            self._joint_name_to_id["motor_" + leg_position + "_hip"],
            self.INIT_POSES[self._pose_id][3 * leg_id],
            targetVelocity=0,
        )

        self._pybullet_client.resetJointState(
            self.quadruped,
            self._joint_name_to_id["motor_" + leg_position + "_upper_leg"],
            self.INIT_POSES[self._pose_id][3 * leg_id + 1],
            targetVelocity=0,
        )
        self._pybullet_client.resetJointState(
            self.quadruped,
            self._joint_name_to_id["motor_" + leg_position + "_lower_leg"],
            self.INIT_POSES[self._pose_id][3 * leg_id + 2],
            targetVelocity=0,
        )

    def GetBasePosition(self) -> Tuple[float, float, float]:
        """Get the position of scout's base.

        Returns:
          The position of scout's base.
        """
        position, _ = self._pybullet_client.getBasePositionAndOrientation(
            self.quadruped
        )
        return position

    def GetBaseOrientation(self) -> Tuple[float, float, float, float]:
        """Get the orientation of scout's base, represented as quaternion.

        Returns:
          The orientation of scout's base.
        """
        _, orientation = self._pybullet_client.getBasePositionAndOrientation(
            self.quadruped
        )
        return orientation

    def GetBaseTwist(
        self,
    ) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
        """Get the Twist of minitaur's base.
        Returns:
          The Twist of the minitaur's base.
        """
        return self._pybullet_client.getBaseVelocity(self.quadruped)

    def GetObservationUpperBound(self) -> NDArray[np.float64]:
        """Get the upper bound of the observation.
        Returns:
          The upper bound of an observation. See GetObservation() for the details
            of each element of an observation.
          NOTE: Changed just like GetObservation()
        """
        upper_bound = np.array([0.0] * self.GetObservationDimension())
        # roll, pitch
        upper_bound[0:2] = 2.0 * np.pi
        # acc, rate in x,y,z
        upper_bound[2:8] = np.inf
        # Leg Phases
        upper_bound[8:12] = 2.0
        # Contacts
        if self.contacts:
            upper_bound[12:] = 1.0
        return upper_bound

    def GetObservationLowerBound(self) -> NDArray[np.float64]:
        """Get the lower bound of the observation."""
        return -self.GetObservationUpperBound()

    def GetObservationDimension(self) -> int:
        """Get the length of the observation list.
        Returns:
          The length of the observation list.
        """
        return len(self.GetObservation())

    def GetObservation(self) -> List[float]:
        """
        Get the observations of robot for RL
        Observation space contains only information available from onboard sensors

        Returns:
            observation: numpy array containing:
                [0-1]:   roll, pitch (rad) - body orientation (IMU)
                [2-4]:   angular velocity x,y,z (rad/s) - gyroscope (IMU)
                [5-7]:   linear acceleration x,y,z (m/s²) - accelerometer (IMU)
                [8-11]:  leg phases [FL, FR, BL, BR] (0-1) - gait phase
                [12-15]: foot contacts [FL, FR, BL, BR] (0/1) - optional (Contact Sensors)

            Total dimensions: 12 (without contacts) or 16 (with contacts)
        """

        observation = []
        # GETTING TWIST IN BODY FRAME
        orn = self.GetBaseOrientation()
        roll, pitch, _ = self._pybullet_client.getEulerFromQuaternion(
            [orn[0], orn[1], orn[2], orn[3]]
        )

        # Get Linear and Angular Twist in WORLD FRAME
        lin_twist, ang_twist = self.GetBaseTwist()

        lin_twist = np.array([lin_twist[0], lin_twist[1], lin_twist[2]])
        ang_twist = np.array([ang_twist[0], ang_twist[1], ang_twist[2]])

        lin_acc = lin_twist - self.prev_lin_twist
        if lin_acc.all() == 0.0:
            lin_acc = self.prev_lin_acc
        self.prev_lin_acc = lin_acc
        self.prev_lin_twist = lin_twist
        self.prev_ang_twist = ang_twist

        # Get Contacts
        CONTACT = list(self._pybullet_client.getContactPoints(self.quadruped))

        FLC = 0
        FRC = 0
        BLC = 0
        BRC = 0

        if len(CONTACT) > 0:
            for i in range(len(CONTACT)):
                Contact_Link_Index = CONTACT[i][3]
                if Contact_Link_Index == self._foot_id_list[0]:
                    FLC = 1
                if Contact_Link_Index == self._foot_id_list[1]:
                    FRC = 1
                if Contact_Link_Index == self._foot_id_list[2]:
                    BLC = 1
                if Contact_Link_Index == self._foot_id_list[3]:
                    BRC = 1
        # order: roll, pitch, gyro(x,y,z), acc(x, y, z)
        observation.append(roll)
        observation.append(pitch)
        observation.extend(list(ang_twist))
        observation.extend(list(lin_acc))
        observation.extend(self.LegPhases)
        if self.contacts:
            observation.append(FLC)
            observation.append(FRC)
            observation.append(BLC)
            observation.append(BRC)
        return observation

    def GetControlInput(self, controller) -> None:
        """Store Control Input as Observation"""
        _, _, StepLength, LateralFraction, YawRate, StepVelocity, _, _ = (
            controller.return_bezier_params()
        )

        self.StepLength = StepLength
        self.StepVelocity = StepVelocity
        self.LateralFraction = LateralFraction
        self.YawRate = YawRate

    def GetLegPhases(self, TrajectoryGenerator) -> None:
        """Leg phases according to TG from 0->2
        0->1: Stance
        1->2 Swing
        """
        self.LegPhases = TrajectoryGenerator.Phases

    def GetExternalObservations(self, TrajectoryGenerator, controller) -> None:
        """Augment State Space"""
        self.GetControlInput(controller)
        self.GetLegPhases(TrajectoryGenerator)

    def ConvertFromLegModel(self, action: NDArray[np.float64]) -> NDArray[np.float64]:
        # TODO: just use action directly???
        joint_angles = action

        return joint_angles

    def ApplyMotorLimits(
        self, joint_angles: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        eps = 0.001
        limits = np.array([MOTOR_LIMITS_BY_NAME[name] for name in MOTOR_NAMES])
        lower = limits[:, 0] + eps
        upper = limits[:, 1] - eps
        joint_angles = np.clip(joint_angles, lower, upper)

        return joint_angles

    def ApplyAction(self, motor_commands: NDArray[np.float64]) -> None:
        """Set the desired motor angles to the motors of the robot.
        Args:
          motor_commands: The eight desired motor angles.
        # NOTE motor vel is set to np.inf anyway, no point using velocity limits,
            as we have position controlled motors
        """
        # FIRST, APPLY MOTOR LIMITS:
        motor_commands = self.ApplyMotorLimits(motor_commands)
        motor_commands_with_direction = np.multiply(
            motor_commands, self._motor_direction
        )
        for motor_id, motor_command_with_direction in zip(
            self._motor_id_list, motor_commands_with_direction
        ):
            self._SetDesiredMotorAngleById(motor_id, motor_command_with_direction)

    def Step(self, action: NDArray[np.float64]) -> None:
        for _ in range(self._action_repeat):
            self.ApplyAction(action)
            self._pybullet_client.stepSimulation()
            self.RealisticObservation()
            self._step_counter += 1

    def GetMotorAngles(self) -> NDArray[np.float64]:
        """Gets the eight motor angles at the current moment, mapped to [-pi, pi].

        Returns:
          Motor angles, mapped to [-pi, pi].
        """
        motor_angles = [
            self._pybullet_client.getJointState(self.quadruped, motor_id)[0]
            for motor_id in self._motor_id_list
        ]
        motor_angles = np.multiply(motor_angles, self._motor_direction)
        return MapToMinusPiToPi(motor_angles)

    def GetMotorVelocities(self) -> NDArray[np.float64]:
        """Get the velocity of all eight motors.

        Returns:
          Velocities of all eight motors.
        """
        motor_velocities = [
            self._pybullet_client.getJointState(self.quadruped, motor_id)[1]
            for motor_id in self._motor_id_list
        ]
        motor_velocities = np.multiply(motor_velocities, self._motor_direction)
        return motor_velocities

    def GetMotorTorques(self) -> NDArray[np.float64]:
        """Get the amount of torque the motors are exerting.

        Returns:
          Motor torques of all eight motors.
        """
        motor_torques = [
            self._pybullet_client.getJointState(self.quadruped, motor_id)[3]
            for motor_id in self._motor_id_list
        ]
        motor_torques = np.multiply(motor_torques, self._motor_direction)
        return motor_torques

    def GetLegMassesFromURDF(self) -> List[float]:
        """Get the mass of the legs from the URDF file."""
        return self._leg_masses_urdf

    def SetLegMasses(self, leg_masses: List[float]) -> None:
        """Set the mass of the legs.
        Args:
          leg_masses: The leg and motor masses for all the leg links and motors.

        Raises:
          ValueError: It is raised when the length of masses is not equal to number
            of links + motors.
        """
        if len(leg_masses) != len(self._leg_link_ids) + len(self._motor_link_ids):
            raise ValueError(
                "The number of values passed to SetLegMasses are "
                "different than number of leg links and motors."
            )
        for leg_id, leg_mass in zip(self._leg_link_ids, leg_masses):
            self._pybullet_client.changeDynamics(self.quadruped, leg_id, mass=leg_mass)
        motor_masses = leg_masses[len(self._leg_link_ids) :]
        for link_id, motor_mass in zip(self._motor_link_ids, motor_masses):
            self._pybullet_client.changeDynamics(
                self.quadruped, link_id, mass=motor_mass
            )

    def SetFootFriction(self, foot_friction: float = 100.0) -> None:
        """Set the lateral friction of the feet.

        Args:
          foot_friction: The lateral friction coefficient of the foot. This value is
            shared by all four feet.
        """
        for link_id in self._foot_link_ids:
            self._pybullet_client.changeDynamics(
                self.quadruped, link_id, lateralFriction=foot_friction
            )

    def RealisticObservation(self) -> NDArray[np.float64]:
        """Receive the observation from sensors.

        This function is called once per step. The observations are only updated
        when this function is called.
        """
        self._observation_history.appendleft(self.GetObservation())
        self._control_observation = self._GetDelayedObservation(self._control_latency)
        self._control_observation = self._AddSensorNoise(
            self._control_observation, self._observation_noise_stdev
        )
        return self._control_observation

    def _GetDelayedObservation(self, latency: float) -> NDArray[np.float64]:
        """Get observation that is delayed by the amount specified in latency.

        Args:
          latency: The latency (in seconds) of the delayed observation.
        Returns:
          observation: The observation which was actually latency seconds ago.
        """
        if latency <= 0 or len(self._observation_history) == 1:
            observation = self._observation_history[0]
        else:
            n_steps_ago = int(latency / self.time_step)
            if n_steps_ago + 1 >= len(self._observation_history):
                return self._observation_history[-1]
            remaining_latency = latency - n_steps_ago * self.time_step
            blend_alpha = remaining_latency / self.time_step
            observation = (1.0 - blend_alpha) * np.array(
                self._observation_history[n_steps_ago]
            ) + blend_alpha * np.array(self._observation_history[n_steps_ago + 1])
        return observation

    def _AddSensorNoise(
        self, observation: NDArray[np.float64], noise_stdev: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        if any(sigma > 0 for sigma in self._observation_noise_stdev):
            observation += (
                self.np_random.normal(scale=noise_stdev, size=observation.shape)
                * self.GetObservationUpperBound()
            )
        return observation

    def SetTimeSteps(self, action_repeat: int, simulation_step: float) -> None:
        """Set the time steps of the control and simulation.

        Args:
          action_repeat: The number of simulation steps that the same action is
            repeated.
          simulation_step: The simulation time step.
        """
        self.time_step = simulation_step
        self._action_repeat = action_repeat

    @property
    def chassis_link_ids(self) -> List[int]:
        return self._chassis_link_ids
