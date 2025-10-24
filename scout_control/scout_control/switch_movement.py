import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

from geometry_msgs.msg import Twist
from std_msgs.msg import Bool
from std_srvs.srv import Empty
from std_srvs.srv import Empty as EmptyService

from scout_msgs.msg import ScoutCmd

from scout_control.scout_cmd import ScoutCommandManager


class StateNode(Node):
    """
    State Machine Node for the Scout robot.
    """

    def __init__(self):
        super().__init__("sm_node")
        self.get_logger().info("STARTING NODE: sm_node State Machine")

        self.declare_parameter("frequency", 5.0)
        self.frequency = (
            self.get_parameter("frequency").get_parameter_value().double_value
        )

        self.timeout = 1.0

        self.estop = False
        self.motion_flag = False

        self.last_cmd_time = self.get_clock().now()

        self.cmd_msg = ScoutCmd()
        self.scout_manager = ScoutCommandManager()

        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        self.teleop_sub = self.create_subscription(
            Twist, "teleop", self.teleop_callback, qos_profile
        )
        self.estop_sub = self.create_subscription(
            Bool, "estop", self.estop_callback, qos_profile
        )

        self.cmd_pub = self.create_publisher(ScoutCmd, "cmd", 1)

        self.switch_movement_server = self.create_service(
            Empty, "switch_movement", self.swm_callback
        )

        self.timer = self.create_timer(1.0 / self.frequency, self.main_loop)

        self.get_logger().info(
            f"Node initialized and running at {self.frequency:.2f} Hz."
        )

    def teleop_callback(self, msg: Twist):
        """cmd_vel subscriber callback. Records commanded twist."""
        # Update the command using the helper class logic
        self.scout_manager.update_command(
            msg.linear.x,
            msg.linear.y,
            msg.linear.z,
            msg.angular.z,
            msg.angular.x,
            msg.angular.y,
        )
        self.last_cmd_time = self.get_clock().now()

    def estop_callback(self, msg: Bool):
        """Handles E-STOP message (mimics the C++ toggle logic)."""

        if msg.data:
            # Force commands to zero immediately (update_command with all zeros)
            self.scout_manager.update_command(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            self.motion_flag = True  # Indicate a change/command sent

            if not self.estop:
                self.get_logger().error("ENGAGING MANUAL E-STOP!")
                self.estop = True
            else:
                self.get_logger().warn("DIS-ENGAGING MANUAL E-STOP!")
                self.estop = False

        self.last_cmd_time = self.get_clock().now()

    def swm_callback(
        self, request: EmptyService.Request, response: EmptyService.Response
    ):
        """Service callback to switch the Movement mode."""
        self.scout_manager.switch_movement()
        self.motion_flag = True
        return response

    def main_loop(self):
        """Main loop that runs at the specified frequency to publish commands."""

        current_time = self.get_clock().now()

        time_diff = current_time - self.last_cmd_time
        time_diff_sec = time_diff.nanoseconds / 1e9

        # If Timeout or ESTOP or motion_flag is active, send a zero command
        if self.motion_flag or time_diff_sec > self.timeout or self.estop:
            self.cmd_msg.x_velocity = 0.0
            self.cmd_msg.y_velocity = 0.0
            self.cmd_msg.rate = 0.0
            self.cmd_msg.roll = 0.0
            self.cmd_msg.pitch = 0.0
            self.cmd_msg.yaw = 0.0
            self.cmd_msg.z = 0.0
            self.cmd_msg.faster = 0.0
            self.cmd_msg.slower = 0.0
            self.cmd_msg.motion = ScoutCommandManager.MOTION_STOP

        if time_diff_sec > self.timeout:
            self.get_logger().error("TIMEOUT...ENGAGING E-STOP!")

        self.cmd_pub.publish(self.cmd_msg)

        self.motion_flag = False


def main(args=None):
    rclpy.init(args=args)
    sm_node = StateNode()
    rclpy.spin(sm_node)

    # Destroy the node explicitly
    sm_node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
