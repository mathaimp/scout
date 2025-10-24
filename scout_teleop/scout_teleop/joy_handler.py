from geometry_msgs.msg import Twist
from sensor_msgs.msg import Joy
from scout_msgs.msg import InputButtons


class TeleopHandler:
    """
    Handles the mapping of sensor_msgs/Joy input to Twist,
    auxiliary commands and control flags (E-STOP, Switch).
    This class is a library component, NOT a ROS node.
    """

    def __init__(
        self,
        linear_x,
        linear_y,
        linear_z,
        angular,
        l_scale,
        a_scale,
        RB,
        LB,
        B_scale,
        LT,
        RT,
        UD,
        LR,
        sw,
        es,
    ):
        """Initializes the Teleop Handler with axis and button mappings."""

        # Store all axis/button mappings
        self.linear_x_ = linear_x
        self.linear_y_ = linear_y
        self.linear_z_ = linear_z
        self.angular_ = angular
        self.l_scale_ = l_scale
        self.a_scale_ = a_scale
        self.RB_ = RB
        self.LB_ = LB
        self.B_scale_ = B_scale
        self.RT_ = RT
        self.LT_ = LT
        self.UD_ = UD
        self.LR_ = LR
        self.sw_ = sw
        self.es_ = es

        # State Variables (Twist, Flags, Buttons)
        self.twist = Twist()
        self.switch_trigger = False
        self.ESTOP_button_pressed = False  # Only reports the button state
        self.updown = 0.0
        self.leftright = 0.0
        self.left_bump = False
        self.right_bump = False

    def joy_callback(self, joy_msg: Joy):
        """
        Processes a sensor_msgs/Joy message to update the internal state.
        """
        # --- Twist Commands ---
        self.twist.linear.x = self.l_scale_ * joy_msg.axes[self.linear_x_]
        self.twist.linear.y = self.l_scale_ * joy_msg.axes[self.linear_y_]
        self.twist.linear.z = (
            -self.l_scale_ * joy_msg.axes[self.linear_z_]
        )  # Height control (inverted)
        self.twist.angular.z = self.a_scale_ * joy_msg.axes[self.angular_]
        self.twist.angular.x = (
            self.B_scale_ * joy_msg.axes[self.RB_]
        )  # Bumper for velocity/step control
        self.twist.angular.y = (
            self.B_scale_ * joy_msg.axes[self.LB_]
        )  # Bumper for velocity/step control

        # --- Control Flags & Buttons ---
        self.switch_trigger = bool(joy_msg.buttons[self.sw_])
        self.ESTOP_button_pressed = bool(joy_msg.buttons[self.es_])  # Raw button state

        # Arrow Pad (D-Pad)
        self.updown = joy_msg.axes[self.UD_]
        self.leftright = -joy_msg.axes[self.LR_]  # Inverted LR

        # Top Bumpers (LT/RT)
        self.left_bump = bool(joy_msg.buttons[self.LT_])
        self.right_bump = bool(joy_msg.buttons[self.RT_])

    def get_twist(self) -> Twist:
        """Returns the last computed geometry_msgs/Twist."""
        return self.twist

    def get_switch_trigger(self) -> bool:
        """Returns the state of the mode switch button."""
        return self.switch_trigger

    def get_estop(self) -> bool:
        """Returns the raw state of the E-STOP button (not the latched state)."""
        return self.ESTOP_button_pressed

    def get_buttons(self) -> InputButtons:
        """Returns the auxiliary buttons/D-pad states."""
        ib = InputButtons()
        ib.clearance_height = self.updown
        ib.penetration_depth = self.leftright
        ib.reset_foot_params = self.left_bump or self.right_bump
        return ib
