import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

from scout_teleop.joy_handler import TeleopHandler

from geometry_msgs.msg import Twist
from sensor_msgs.msg import Joy
from std_msgs.msg import Bool
from std_srvs.srv import Empty
from scout_msgs.msg import InputButtons


class TeleopNode(Node):
    """
    Teleop for Joystick
    """

    def __init__(self):
        super().__init__("teleop_node")
        self.get_logger().info("STARTING NODE: Teleoperation")

        # Vars
        self.declare_parameter("frequency", 60.0)
        self.declare_parameter("debounce_thresh", 0.15)
        self.declare_parameter("axis_linear_x", 4)
        self.declare_parameter("axis_linear_y", 3)
        self.declare_parameter("axis_linear_z", 1)
        self.declare_parameter("axis_angular", 0)
        self.declare_parameter("scale_linear", 1.0)
        self.declare_parameter("scale_angular", 1.0)
        self.declare_parameter("scale_bumper", 1.0)
        self.declare_parameter("button_switch", 0)
        self.declare_parameter("button_estop", 1)
        self.declare_parameter("rb", 5)
        self.declare_parameter("lb", 2)
        self.declare_parameter("rt", 5)
        self.declare_parameter("lt", 4)
        self.declare_parameter("updown", 7)
        self.declare_parameter("leftright", 6)

        self.frequency = self.get_parameter("frequency").value
        self.debounce_thresh = self.get_parameter("debounce_thresh").value
        p_linear_x = self.get_parameter("axis_linear_x").value
        p_linear_y = self.get_parameter("axis_linear_y").value
        p_linear_z = self.get_parameter("axis_linear_z").value
        p_angular = self.get_parameter("axis_angular").value
        p_l_scale = self.get_parameter("scale_linear").value
        p_a_scale = self.get_parameter("scale_angular").value
        p_B_scale = self.get_parameter("scale_bumper").value
        p_sw = self.get_parameter("button_switch").value
        p_es = self.get_parameter("button_estop").value
        p_rb = self.get_parameter("rb").value
        p_lb = self.get_parameter("lb").value
        p_rt = self.get_parameter("rt").value
        p_lt = self.get_parameter("lt").value
        p_ud = self.get_parameter("updown").value
        p_lr = self.get_parameter("leftright").value

        self.teleop_handler = TeleopHandler(
            linear_x=p_linear_x,
            linear_y=p_linear_y,
            linear_z=p_linear_z,
            angular=p_angular,
            l_scale=p_l_scale,
            a_scale=p_a_scale,
            B_scale=p_B_scale,
            sw=p_sw,
            es=p_es,
            RB=p_rb,
            LB=p_lb,
            LT=p_lt,
            RT=p_rt,
            UD=p_ud,
            LR=p_lr,
        )

        self.is_estop_active = False  # The latched E-STOP state
        self.last_button_time = self.get_clock().now()

        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        # Publishers
        self.estop_pub = self.create_publisher(Bool, "estop", qos_profile)
        self.vel_pub = self.create_publisher(Twist, "teleop", qos_profile)
        self.ib_pub = self.create_publisher(InputButtons, "inputbuttons", qos_profile)

        # Service Client
        self.switch_movement_client = self.create_client(Empty, "switch_movement")
        while not self.switch_movement_client.wait_for_service(timeout_sec=1.0):
            self.get_logger().info("Switch movement service not available, waiting...")

        # Note: This node ONLY subscribes to the raw joystick topic "joy"
        self.create_subscription(Joy, "joy", self.teleop_handler.joy_callback, 10)

        self.timer = self.create_timer(1.0 / self.frequency, self.main_loop)

    def debounce_check(self) -> bool:
        """Checks if enough time has passed since the last button press."""
        current_time = self.get_clock().now()
        duration = current_time - self.last_button_time
        return duration.nanoseconds * 1e-9 >= self.debounce_thresh

    def main_loop(self):
        current_time = self.get_clock().now()

        # Retrieve the raw button states from the handler
        switch_trigger = self.teleop_handler.get_switch_trigger()

        estop_msg = Bool(data=self.is_estop_active)
        estop_msg.data = self.teleop_handler.get_estop()

        if estop_msg.data and self.debounce_check():
            self.last_button_time = current_time
            self.get_logger().warn("E-STOP ACTIVATED!")

        elif not switch_trigger:
            self.vel_pub.publish(self.teleop_handler.get_twist())
            estop_msg.data = False

        elif self.debounce_check():
            req = Empty.Request()
            self.switch_movement_client.call_async(req)
            estop_msg.data = False
            self.last_button_time = current_time

        # pub buttons
        self.ib_pub.publish(self.teleop_handler.get_buttons())

        # estop_pub.publish(estop);
        self.estop_pub.publish(estop_msg)


def main(args=None):
    rclpy.init(args=args)
    node = TeleopNode()

    try:
        rclpy.spin(node)
    except Exception as e:
        node.get_logger().error(f"Node failed: {e}")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
