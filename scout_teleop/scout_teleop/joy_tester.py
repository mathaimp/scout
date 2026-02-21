#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Joy
from geometry_msgs.msg import Twist
from scout_msgs.msg import InputButtons
from scout_teleop.joy_calls import TeleopMapper


class TeleopTester(Node):
    def __init__(self):
        super().__init__("teleop_tester")

        # --- Initialize the teleop mapper ---
        self.mapper = TeleopMapper(
            linear_x=1,  # axes index for linear_x
            linear_y=0,  # axes index for linear_y
            linear_z=4,  # axes index for height (LT)
            angular=3,  # axes index for yaw
            l_scale=1.0,
            a_scale=1.0,
            RB=5,  # right bumper axis (check your joystick)
            LB=2,  # left bumper axis
            B_scale=1.0,
            LT=4,  # left trigger button index
            RT=5,  # right trigger button index
            UD=7,  # up/down dpad (axis index)
            LR=6,  # left/right dpad (axis index)
            sw=0,  # button index for switch
            es=1,  # button index for estop
        )

        # --- Subscribe to the /joy topic ---
        self.subscription = self.create_subscription(Joy, "/joy", self.joy_callback, 10)

        self.get_logger().info("Teleop tester node initialized. Listening to /joy...")

    def joy_callback(self, joy_msg: Joy):
        # Process joystick data
        self.mapper.joy_callback(joy_msg)

        # Retrieve mapped outputs
        twist: Twist = self.mapper.return_twist()
        switch_trigger: bool = self.mapper.return_trigger()
        estop: bool = self.mapper.return_estop()
        buttons: InputButtons = self.mapper.return_buttons()

        # --- Print results clearly ---
        self.get_logger().info(
            f"""
            === TELEOP MAPPER OUTPUT ===
            Twist:
                linear.x = {twist.linear.x:.3f}
                linear.y = {twist.linear.y:.3f}
                linear.z = {twist.linear.z:.3f}
                angular.x = {twist.angular.x:.3f}
                angular.y = {twist.angular.y:.3f}
                angular.z = {twist.angular.z:.3f}
            Buttons:
                clearance_height = {buttons.clearance_height:.3f}
                penetration_depth = {buttons.penetration_depth:.3f}
                reset_foot_params = {buttons.reset_foot_params}
            Switch Trigger: {switch_trigger}
            E-STOP: {estop}
            ==============================
            """
        )


def main(args=None):
    rclpy.init(args=args)
    node = TeleopTester()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
