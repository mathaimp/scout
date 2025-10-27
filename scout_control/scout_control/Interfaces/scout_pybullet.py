#!/usr/bin/env python3

import copy
import numpy as np
import rclpy
from rclpy.node import Node

from scout_control.switch_calls import STOP, STEPPING
from scout_msgs.msg import ScoutCmd, InputButtons
from scout_pybullet.GymEnv.scout_bezier_env import scoutBezierEnv
from scout_control.Kinematics.ScoutKinematics import ScoutModel
from scout_control.Gait.Bezier import BezierGait

# Controller Params
STEPLENGTH_SCALE = 0.06
Z_SCALE_CTRL = 0.12
RPY_SCALE = 0.6
SV_SCALE = 0.1
CHPD_SCALE = 0.0005
YAW_SCALE = 1.5


class ScoutCommander(Node):
    def __init__(self):
        super().__init__("scout_commander")

        # Subscribers
        self.sub_cmd = self.create_subscription(ScoutCmd, "cmd", self.cmd_cb, 10)
        self.sub_ib = self.create_subscription(InputButtons, "buttons", self.ib_cb, 10)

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
        # Stock, use arrow pads to change
        self.BaseClearanceHeight = 0.04
        self.BasePenetrationDepth = 0.005
        self.ClearanceHeight = self.BaseClearanceHeight
        self.PenetrationDepth = self.BasePenetrationDepth

        # load scout environment and helpers
        self.load_scout()

        # ROS2 time initialization
        self.time = self.get_clock().now()
        self.control_hz = 600.0
        self.create_timer(1.0 / self.control_hz, self.move)

        self.get_logger().info("READY TO GO!")

    def load_scout(self):
        self.env = scoutBezierEnv(
            render=True, on_rack=False, height_field=False, draw_foot_path=False
        )
        self.env.reset(seed=0)

        state_dim = self.env.observation_space.shape[0]
        self.get_logger().info(f"STATE DIM: {state_dim}")
        action_dim = self.env.action_space.shape[0]
        self.get_logger().info(f"ACTION DIM: {action_dim}")
        max_action = float(self.env.action_space.high[0])
        self.get_logger().info(f"RECORDED MAX ACTION: {max_action}")

        self.state = self.env.reset()

        # Load Scout Model
        self.scout = ScoutModel()

        self.dt = self.env._time_step

        self.T_bf0 = self.scout.WorldToFoot
        self.T_bf = copy.deepcopy(self.T_bf0)

        self.bzg = BezierGait(dt=self.env._time_step)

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

    def move(self):
        """Turn joystick inputs into commands"""

        if self.cmd.motion != STOP:
            self.StepVelocity = self.BaseStepVelocity
            self.SwingPeriod = np.clip(
                self.BaseSwingPeriod + (-self.cmd.faster + -self.cmd.slower) * SV_SCALE,
                0.1,
                0.3,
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
            self.env.reset()

        contacts = self.state[-4:]
        dt = (self.get_clock().now() - self.time).nanoseconds / 1e9
        self.time = self.get_clock().now()

        # Update Step Period
        self.bzg.Tswing = self.SwingPeriod

        self.T_bf = self.bzg.GenerateTrajectory(
            StepLength,
            LateralFraction,
            YawRate,
            self.StepVelocity,
            self.T_bf0,
            self.ClearanceHeight,
            self.PenetrationDepth,
            contacts,
            dt,
        )

        joint_angles = self.scout.IK(orn, pos, self.T_bf)
        self.env.pass_joint_angles(joint_angles.reshape(-1))

        # Step
        action = self.env.action_space.sample()
        action[:] = 0.0
        self.state, _, _, _, _ = self.env.step(action)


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
