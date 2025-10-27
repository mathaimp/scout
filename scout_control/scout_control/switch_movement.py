#!/usr/bin/env python3

import rclpy
from rclpy.node import Node

from geometry_msgs.msg import Twist
from std_msgs.msg import Bool
from std_srvs.srv import Empty
from scout_msgs.msg import ScoutCmd

from scout_control.switch_calls import ScoutCommand, STOP, VIEWING


class ScoutStateMachine(Node):
    def __init__(self):
        super().__init__("scout_sm_node")
        self.get_logger().info("STARTING NODE: Scout State Machine")

        # Parameters
        self.declare_parameter("frequency", 5.0)
        self.declare_parameter("timeout", 1.0)
        self.frequency = self.get_parameter("frequency").value
        self.timeout = self.get_parameter("timeout").value

        # State variables
        self.scout_cmd = ScoutCommand()
        self.teleop_flag = False
        self.motion_flag = False
        self.ESTOP = False
        self.last_time = self.get_clock().now()

        # Publishers
        self.cmd_pub = self.create_publisher(ScoutCmd, "cmd", 10)

        # Subscribers
        self.teleop_sub = self.create_subscription(
            Twist, "teleop", self.teleop_callback, 10
        )
        self.estop_sub = self.create_subscription(
            Bool, "estop", self.estop_callback, 10
        )

        # Service: switch_movement
        self.srv = self.create_service(
            Empty, "switch_movement", self.switch_movement_callback
        )

        self.timer = self.create_timer(1.0 / self.frequency, self.loop)

        self.get_logger().info("Scout State Machine node initialized.")

    def teleop_callback(self, msg: Twist):
        self.scout_cmd.update_command(
            vx=msg.linear.x,
            vy=msg.linear.y,
            z=msg.linear.z,
            w=msg.angular.z,
            wx=msg.angular.x,
            wy=msg.angular.y,
        )

    def estop_callback(self, estop: Bool):
        if estop.data:
            self.scout_cmd.update_command(vx=0.0, vy=0.0, z=0.0, w=0.0, wx=0.0, wy=0.0)
            self.motion_flag = True

            if not self.ESTOP:
                self.get_logger().error("ENGAGING MANUAL E-STOP!")
                self.ESTOP = True
            else:
                self.get_logger().warn("DIS-ENGAGING MANUAL E-STOP!")
                self.ESTOP = False

        self.last_time = self.get_clock().now()

    def switch_movement_callback(self, request, response):
        """Handle service call to switch movement mode."""
        self.scout_cmd.switch_movement()
        self.motion_flag = True
        return response  # Empty

    def loop(self):
        now = self.get_clock().now()
        elapsed = (now - self.last_time).nanoseconds / 1e9

        cmd = self.scout_cmd.return_command()
        current_cmd = ScoutCmd()

        if not self.motion_flag and elapsed < self.timeout and not self.ESTOP:
            current_cmd.x_velocity = cmd.x_velocity
            current_cmd.y_velocity = cmd.y_velocity
            current_cmd.rate = cmd.rate
            current_cmd.pitch = cmd.pitch
            current_cmd.yaw = cmd.yaw
            current_cmd.z = cmd.z
            current_cmd.faster = cmd.faster
            current_cmd.slower = cmd.slower
            current_cmd.motion = cmd.motion
            current_cmd.movement = cmd.movement

        else:
            current_cmd.x_velocity = 0.0
            current_cmd.y_velocity = 0.0
            current_cmd.rate = 0.0
            current_cmd.pitch = 0.0
            current_cmd.yaw = 0.0
            current_cmd.z = 0.0
            current_cmd.faster = 0.0
            current_cmd.slower = 0.0
            current_cmd.motion = STOP
            current_cmd.movement = VIEWING

        if elapsed > self.timeout:
            self.get_logger().error("TIMEOUT ... ENGAGING E-STOP!")

        self.cmd_pub.publish(current_cmd)
        self.motion_flag = False


def main(args=None):
    rclpy.init(args=args)
    node = ScoutStateMachine()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Shutting down Scout State Machine...")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
