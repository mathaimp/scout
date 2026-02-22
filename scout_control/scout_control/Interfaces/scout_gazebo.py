#!/usr/bin/env python3

import copy
import os
from ament_index_python.packages import get_package_prefix
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Imu
from std_msgs.msg import Int32MultiArray, Float64MultiArray

from scout_control.switch_calls import STOP, STEPPING
from scout_msgs.msg import ScoutCmd, InputButtons
from scout_pybullet.GymEnv.scout_bezier_env import scoutBezierEnv
from scout_control.Kinematics.ScoutKinematics import ScoutModel
from scout_control.Gait.Bezier import BezierGait
from scout_pybullet.Agents.ars import ARSAgent, Normalizer, Policy

# Controller Params
STEPLENGTH_SCALE = 0.06
Z_SCALE_CTRL = 0.12
RPY_SCALE = 0.6
SV_SCALE = 0.1
CHPD_SCALE = 0.0005
YAW_SCALE = 1.5

# AGENT PARAMS
CD_SCALE = 0.05
SLV_SCALE = 0.05
RESIDUALS_SCALE = 0.03
Z_SCALE = 0.05
# Filter actions
alpha = 0.7
# Added this to avoid filtering residuals
actions_to_filter = 14


class ScoutCommander(Node):
    def __init__(self, Agent=True, contacts=False):
        super().__init__("scout_commander")

        # Agent
        self.Agent = Agent

        # State
        self.cmd = ScoutCmd()
        self.ib = InputButtons()

        # initialize fields to defaults
        self.cmd.x_velocity = 0.0
        self.cmd.y_velocity = 0.0
        self.cmd.rate = 0.0
        self.cmd.roll = 0.0
        self.cmd.pitch = 0.0
        self.cmd.yaw = 0.0
        self.cmd.z = 0.0
        self.cmd.motion = STOP
        self.cmd.movement = STEPPING

        # FIXED
        self.BaseStepVelocity = 0.1
        self.StepVelocity = self.BaseStepVelocity
        # Stock, use Bumpers to change
        self.BaseSwingPeriod = 0.2
        self.SwingPeriod = self.BaseSwingPeriod
        self.SwingPeriodLimits = [0.1, 0.3]
        # Stock, use arrow pads to change
        self.BaseClearanceHeight = 0.04
        self.BasePenetrationDepth = 0.005
        self.ClearanceHeight = self.BaseClearanceHeight
        self.PenetrationDepth = self.BasePenetrationDepth
        self.ClearanceHeightLimits = [0.0, 0.04]
        self.PenetrationDepthLimits = [0.0, 0.02]

        self.enable_contact = contacts

        # Contacts: FL, FR, BL, BR
        self.contacts = [0, 0, 0, 0]

        # IMU: R, P, Ax, Ay, Az, Gx, Gy, Gz
        self.imu = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

        self.scout = ScoutModel()

        self.T_bf0 = self.scout.WorldToFoot
        self.T_bf = copy.deepcopy(self.T_bf0)

        self.bzg = BezierGait()

        if self.Agent:
            self.load_scout(contacts)
        # cmd_cb from mini_cmd topic
        self.sub_cmd = self.create_subscription(ScoutCmd, "cmd", self.cmd_cb, 10)
        self.sub_ib = self.create_subscription(InputButtons, "buttons", self.ib_cb, 10)

        self.sub_imu = self.create_subscription(Imu, "imu", self.imu_cb, 10)
        self.sub_cnt = self.create_subscription(
            Int32MultiArray, "contact", self.cnt_cb, 10
        )
        self.ja_pub = self.create_publisher(
            Float64MultiArray, "/gazebo_joint_controller/commands", 1
        )

        # time initialization
        self.time = self.get_clock().now()
        self.control_hz = 600.0
        self.create_timer(1.0 / self.control_hz, self.move)

        self.get_logger().info("READY TO GO!")

    def load_scout(self, contacts, state_dim=12, action_dim=14):
        self.policy = Policy(state_dim=state_dim, action_dim=action_dim)
        self.normalizer = Normalizer(state_dim=state_dim)
        env = scoutBezierEnv(
            render=False, on_rack=False, height_field=False, draw_foot_path=False
        )
        agent = ARSAgent(self.normalizer, self.policy, env)

        # Get path
        install_path = get_package_prefix("scout_pybullet")
        workspace_path = os.path.dirname(os.path.dirname(install_path))
        source_path = os.path.join(workspace_path, "src", "scout", "scout_pybullet")
        if contacts:
            models_path = os.path.join(source_path, "models/contact")
        else:
            models_path = os.path.join(source_path, "models/no_contact")

        self.get_logger().info(f"MODEL PATH: {models_path}")

        file_name = "scout_ars"
        if os.path.exists(models_path + "/" + file_name + "_policy"):
            self.get_logger().info("Loading Agent")
            agent.load(models_path + "/" + file_name)
            self.policy = agent.policy

        self.action = np.zeros(action_dim)
        self.old_act = self.action[:actions_to_filter]

    def cmd_cb(self, cmd: ScoutCmd):
        """Reads the desired Cmd and stores it for execution."""
        try:
            self.cmd = cmd
            self.get_logger().debug(f"Received cmd: {cmd}")
        except Exception as e:
            self.get_logger().error(f"cmd_cb exception: {e}")

    def ib_cb(self, ib: InputButtons):
        """Reads the desired additional joystick buttons"""
        try:
            # Update ib
            self.ib = ib
            self.get_logger().debug(f"Received joybuttons: {ib}")
        except Exception as e:
            self.get_logger().error(f"ib_cb exception: {e}")

    def imu_cb(self, cmd: Imu):
        """Reads the IMU"""
        try:
            q = cmd.orientation

            # Quaternion → Euler
            roll = np.arctan2(
                2 * (q.w * q.x + q.y * q.z), 1 - 2 * (q.x * q.x + q.y * q.y)
            )
            pitch = np.arcsin(np.clip(2 * (q.w * q.y - q.z * q.x), -1.0, 1.0))

            # Angular velocity (already rad/s)
            gx = cmd.angular_velocity.x
            gy = cmd.angular_velocity.y
            gz = cmd.angular_velocity.z

            # Linear acceleration
            ax = cmd.linear_acceleration.x
            ay = cmd.linear_acceleration.y
            az = cmd.linear_acceleration.z

            # Match your old format
            self.imu = [
                roll,
                pitch,
                gx,
                gy,
                gz,
                ax,
                ay,
                az - 9.81,  # remove gravity
            ]
        except Exception as e:
            self.get_logger().error(f"imu_cb exception: {e}")

    def cnt_cb(self, cmd: Int32MultiArray):
        """Reads contact sensors"""
        try:
            self.contacts = cmd.data
        except Exception as e:
            self.get_logger().error(f"cnt_cb exception: {e}")

    def move(self):
        """Turn joystick inputs into commands"""

        if self.cmd.motion != STOP:
            self.StepVelocity = self.BaseStepVelocity
            self.SwingPeriod = np.clip(
                self.BaseSwingPeriod + (-self.cmd.faster + -self.cmd.slower) * SV_SCALE,
                self.SwingPeriodLimits[0],
                self.SwingPeriodLimits[1],
            )
            if self.cmd.movement == STEPPING:
                StepLength = self.cmd.x_velocity + abs(self.cmd.y_velocity * 0.66)
                StepLength = np.clip(StepLength, -1.0, 1.0)
                StepLength *= STEPLENGTH_SCALE
                LateralFraction = self.cmd.y_velocity * np.pi / 2
                YawRate = self.cmd.rate * YAW_SCALE
                pos = np.array([0.0, 0.0, self.cmd.z * Z_SCALE_CTRL])
                orn = np.array([0.0, 0.0, 0.0])
            else:
                StepLength = 0.0
                LateralFraction = 0.0
                YawRate = 0.0
                # Reset
                self.ClearanceHeight = self.BaseClearanceHeight
                self.PenetrationDepth = self.BasePenetrationDepth
                self.StepVelocity = self.BaseStepVelocity
                pos = np.array([0.0, 0.0, self.cmd.z * Z_SCALE_CTRL])
                orn = np.array(
                    [
                        self.cmd.roll * RPY_SCALE,
                        self.cmd.pitch * RPY_SCALE,
                        self.cmd.yaw * RPY_SCALE,
                    ]
                )
        else:
            StepLength = 0.0
            LateralFraction = 0.0
            YawRate = 0.0
            # Reset
            self.ClearanceHeight = self.BaseClearanceHeight
            self.PenetrationDepth = self.BasePenetrationDepth
            self.StepVelocity = self.BaseStepVelocity
            self.SwingPeriod = self.BaseSwingPeriod
            pos = np.array([0.0, 0.0, 0.0])
            orn = np.array([0.0, 0.0, 0.0])

        self.ClearanceHeight += self.ib.clearance_height * CHPD_SCALE
        self.PenetrationDepth += self.ib.penetration_depth * CHPD_SCALE

        if self.ib.reset_foot_params:
            self.ClearanceHeight = self.BaseClearanceHeight
            self.PenetrationDepth = self.BasePenetrationDepth
            self.StepVelocity = self.BaseStepVelocity
            self.SwingPeriod = self.BaseSwingPeriod

        # Agent
        if self.Agent and self.cmd.motion != STOP:
            state = np.zeros(12)
            state[0:8] = self.imu
            state[8:12] = self.bzg.Phases

            self.normalizer.observe(state)
            state = self.normalizer.normalize(state)

            if self.enable_contact:
                state = np.concatenate([state, self.contacts])

            self.action = self.policy.evaluate(state, 0.0, None)
            self.action = np.tanh(self.action)
            # Filter
            self.action[:actions_to_filter] = (
                alpha * self.old_act + (1 - alpha) * self.action[:actions_to_filter]
            )
            self.old_act = self.action[:actions_to_filter]

            self.ClearanceHeight += self.action[0] * CD_SCALE

        dt = (self.get_clock().now() - self.time).nanoseconds / 1e9
        self.time = self.get_clock().now()

        # Update Step Period
        self.bzg.Tswing = self.SwingPeriod

        # CLIP
        self.ClearanceHeight = np.clip(
            self.ClearanceHeight,
            self.ClearanceHeightLimits[0],
            self.ClearanceHeightLimits[1],
        )
        self.PenetrationDepth = np.clip(
            self.PenetrationDepth,
            self.PenetrationDepthLimits[0],
            self.PenetrationDepthLimits[1],
        )

        self.T_bf = self.bzg.GenerateTrajectory(
            StepLength,
            LateralFraction,
            YawRate,
            self.StepVelocity,
            self.T_bf0,
            self.ClearanceHeight,
            self.PenetrationDepth,
            self.contacts,
            dt,
        )

        T_bf_copy = copy.deepcopy(self.T_bf)
        if self.Agent and self.cmd.motion != STOP:
            self.action[2:] *= RESIDUALS_SCALE
            # Add DELTA to XYZ Foot Poses
            T_bf_copy["FL"][:3, 3] += self.action[2:5]
            T_bf_copy["FR"][:3, 3] += self.action[5:8]
            T_bf_copy["BL"][:3, 3] += self.action[8:11]
            T_bf_copy["BR"][:3, 3] += self.action[11:14]
            pos[2] += abs(self.action[1]) * Z_SCALE

        joint_angles = self.scout.IK(orn, pos, T_bf_copy)
        msg = Float64MultiArray()
        msg.data = joint_angles.reshape(-1).tolist()

        self.ja_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = ScoutCommander()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Shutting down Scout Commander...")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
