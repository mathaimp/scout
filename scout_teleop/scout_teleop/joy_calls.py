from geometry_msgs.msg import Twist
from sensor_msgs.msg import Joy
from scout_msgs.msg import InputButtons


class TeleopMapper:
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
        self.linear_x_ = linear_x  # step length or pitch
        self.linear_y_ = linear_y  # lateral fraction or roll
        self.linear_z_ = linear_z  # height
        self.angular_ = angular  # yaw rate or yaw
        self.RB_ = RB  # Bottom Bumper Axis (for changing step velocity)
        self.LB_ = LB  # Bottom Bumper Axis (for changing step velocity)
        self.UD_ = UD  # Arrow Pad Up/Down Axis
        self.LR_ = LR  # Arrow Pad Left/Right Axis

        self.sw_ = sw  # Switch between Stepping and Viewing (Button)
        self.es_ = es  # E-STOP (Button)
        self.LT_ = LT  # Top Bumper Left (Button)
        self.RT_ = RT  # Top Bumper Right (Button)

        self.l_scale_ = l_scale  # scale linear axis
        self.a_scale_ = a_scale  # scale angular axis
        self.B_scale_ = B_scale  # scale Bottom Trigger axis

        self.twist = Twist()
        self.switch_trigger = False
        self.ESTOP = False
        self.updown = 0.0
        self.clearance_height = 0.0
        self.penertration_depth = 0.0
        self.reset_foot_params = False

    def joy_callback(self, joy_msg: Joy):
        """
        Processes the incoming raw Joy message and maps its values
        to the internal state variables (Twist and Buttons).
        """

        # Linear X (Step Length or Pitch)
        self.twist.linear.x = self.l_scale_ * joy_msg.axes[self.linear_x_]

        # Linear Y (Lateral Fraction or Roll)
        self.twist.linear.y = self.l_scale_ * joy_msg.axes[self.linear_y_]

        # Linear Z (Robot Height) - NOTE: Inverted for height control
        self.twist.linear.z = -self.l_scale_ * joy_msg.axes[self.linear_z_]

        # Angular Z (Yaw Rate or Yaw)
        self.twist.angular.z = self.a_scale_ * joy_msg.axes[self.angular_]

        # Angular X (Step Velocity/Gait Adjustment) - Mapped to Bottom Bumpers/Triggers
        self.twist.angular.x = self.B_scale_ * joy_msg.axes[self.RB_]

        # Angular Y (Step Velocity/Gait Adjustment) - Mapped to Bottom Bumpers/Triggers
        self.twist.angular.y = self.B_scale_ * joy_msg.axes[self.LB_]

        # Switch Trigger (Button A) - Used for the service call
        self.switch_trigger = bool(joy_msg.buttons[self.sw_])

        # E-STOP (Button B)
        self.ESTOP = bool(joy_msg.buttons[self.es_])

        # Arrow Pad (D-Pad)
        self.clearance_height = joy_msg.axes[self.UD_]
        self.penertration_depth = -joy_msg.axes[self.LR_]  # Note the inversion

        # Top Bumpers
        self.reset_foot_params = bool(
            joy_msg.buttons[self.LT_] + joy_msg.buttons[self.RT_]
        )

    def return_twist(self) -> Twist:
        """Returns the mapped geometry_msgs/Twist command."""
        return self.twist

    def return_trigger(self) -> bool:
        """Returns the state of the mode switch button."""
        return self.switch_trigger

    def return_estop(self) -> bool:
        """Returns the state of the E-STOP button."""
        return self.ESTOP

    def return_buttons(self) -> InputButtons:
        """Returns the custom button data structure."""
        ib = InputButtons()
        ib.clearance_height = self.clearance_height
        ib.penetration_depth = self.penertration_depth
        ib.reset_foot_params = self.reset_foot_params
        return ib
