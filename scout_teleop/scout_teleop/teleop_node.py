#!/usr/bin/env python3
"""
ROS 2 Teleoperation Node
Converts joystick input to robot commands and manages E-Stop and mode switching.
"""

import rclpy
from rclpy.node import Node

from geometry_msgs.msg import Twist
from std_msgs.msg import Bool
from std_srvs.srv import Empty
from sensor_msgs.msg import Joy
from scout_msgs.msg import InputButtons
from scout_teleop.joy_calls import TeleopMapper


class TeleopNode(Node):
    def __init__(self):
        super().__init__("teleop_node")

        self.declare_parameter("frequency", 60.0)
        self.declare_parameter("axis_linear_x", 1)
        self.declare_parameter("axis_linear_y", 0)
        self.declare_parameter("axis_linear_z", 4)
        self.declare_parameter("axis_angular", 3)
        self.declare_parameter("scale_linear", 1.0)
        self.declare_parameter("scale_angular", 1.0)
        self.declare_parameter("scale_bumper", 1.0)
        self.declare_parameter("button_switch", 0)
        self.declare_parameter("button_estop", 1)
        self.declare_parameter("rb", 5)
        self.declare_parameter("lb", 2)
        self.declare_parameter("rt", 5)
        self.declare_parameter("lt", 4)
        self.declare_parameter("clearance_height", 7)
        self.declare_parameter("penetration_depth", 6)
        self.declare_parameter("debounce_thresh", 0.15)

        # Load parameters
        self.frequency = self.get_parameter("frequency").value
        self.debounce_thresh = self.get_parameter("debounce_thresh").value

        # Publishers
        self.estop_pub = self.create_publisher(Bool, "estop", 1)
        self.vel_pub = self.create_publisher(Twist, "teleop", 1)
        self.ib_pub = self.create_publisher(InputButtons, "buttons", 1)

        self.teleop = TeleopMapper(
            linear_x=self.get_parameter("axis_linear_x").value,
            linear_y=self.get_parameter("axis_linear_y").value,
            linear_z=self.get_parameter("axis_linear_z").value,
            angular=self.get_parameter("axis_angular").value,
            l_scale=self.get_parameter("scale_linear").value,
            a_scale=self.get_parameter("scale_angular").value,
            RB=self.get_parameter("rb").value,
            LB=self.get_parameter("lb").value,
            B_scale=self.get_parameter("scale_bumper").value,
            LT=self.get_parameter("lt").value,
            RT=self.get_parameter("rt").value,
            UD=self.get_parameter("clearance_height").value,
            LR=self.get_parameter("penetration_depth").value,
            sw=self.get_parameter("button_switch").value,
            es=self.get_parameter("button_estop").value,
        )

        # Subscriber
        self.joy_sub = self.create_subscription(Joy, "joy", self.teleop.joy_callback, 1)

        # Service client
        self.switch_client = self.create_client(Empty, "switch_movement")
        while not self.switch_client.wait_for_service(timeout_sec=1.0):
            self.get_logger().info("Waiting for switch_movement service...")

        # State vars
        self.last_switch_time = self.get_clock().now()

        # Timer
        self.timer = self.create_timer(1.0 / self.frequency, self.loop)

        self.get_logger().info("Teleoperation node started.")

    def loop(self):
        now = self.get_clock().now()
        time_since_last = (now - self.last_switch_time).nanoseconds / 1e9
        estop_msg = Bool()
        estop_msg.data = self.teleop.return_estop()

        if estop_msg.data and time_since_last >= self.debounce_thresh:
            self.get_logger().info("SENDING E-STOP")

        elif not self.teleop.return_trigger():
            self.vel_pub.publish(self.teleop.return_twist())
            estop_msg.data = False

        elif time_since_last >= self.debounce_thresh:
            req = Empty.Request()
            self.switch_client.call_async(req)
            self.last_switch_time = now
            estop_msg.data = False

        self.ib_pub.publish(self.teleop.return_buttons())
        self.estop_pub.publish(estop_msg)


def main(args=None):
    rclpy.init(args=args)
    node = TeleopNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
