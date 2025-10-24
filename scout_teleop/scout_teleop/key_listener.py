#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Joy

import sys
import select
import termios
import tty

SETTINGS = termios.tcgetattr(sys.stdin)


def get_key(settings):
    """Reads a single key press from the terminal (non-blocking)."""
    # Use a try/finally block to ensure terminal settings are restored on error
    try:
        tty.setraw(sys.stdin.fileno())
        select.select([sys.stdin], [], [], 0)
        key = sys.stdin.read(1)
    finally:
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, settings)
    return key


# A standard Xbox controller has 8 axes and 11 buttons.
# We'll map common keys to match a standard ROS `joy_node` output.

# AXES (Left Stick X/Y, Right Stick X/Y, Triggers, D-Pad X/Y)
# Index: 0   1   2   3   4   5   6   7
# Func: LSX LSY LT  RSX RSY RT  DPX DPY

AXIS_MAPPINGS = {
    # Left Stick X/Y (Forward/Backward and Strafing)
    "w": (1, 1.0),  # Left Stick Y (LSY) Forward
    "s": (1, -1.0),  # LSY Backward
    "a": (0, 1.0),  # Left Stick X (LSX) Left (for holonomic/strafe)
    "d": (0, -1.0),  # LSX Right (for holonomic/strafe)
    # Right Stick X (Yaw/Turning)
    "j": (3, 1.0),  # Right Stick X (RSX) Left (Yaw)
    "l": (3, -1.0),  # RSX Right (Yaw)
    # D-Pad Axes (Used for auxiliary/fine control, maps to indices 6 and 7)
    # Note: Arrow keys are usually multi-character sequences.
    "\x1b[A": (7, 1.0),  # Up Arrow -> D-Pad Y Up
    "\x1b[B": (7, -1.0),  # Down Arrow -> D-Pad Y Down
    "\x1b[D": (6, 1.0),  # Left Arrow -> D-Pad X Left
    "\x1b[C": (6, -1.0),  # Right Arrow -> D-Pad X Right
}

# BUTTONS (A, B, X, Y, LB, RB, Back, Start, LS, RS, Home)
# Index: 0 1 2 3 4 5 6     7     8  9  10
# Func:  A B X Y LB RB Back Start LS RS Home

BUTTON_MAPPINGS = {
    # Main Buttons for Aux Functions (matching common teleop configs)
    "1": (4, 1),  # '1' key -> Left Bumper (LB)
    "2": (5, 1),  # '2' key -> Right Bumper (RB)
    # Control Buttons
    " ": (6, 1),  # Spacebar -> Back Button (Often used as 'Select' or 'Switch')
    "\r": (7, 1),  # Enter -> Start Button (Often used for E-STOP/Start)
    # Face Buttons (A, B, X, Y)
    "x": (2, 1),  # 'x' key -> X Button
    "y": (3, 1),  # 'y' key -> Y Button
}


class KeyboardToJoyNode(Node):
    """
    ROS 2 node that reads raw keyboard input and publishes it as a
    sensor_msgs/Joy message, simulating a joystick.
    """

    def __init__(self):
        super().__init__("keyboard_to_joy_adapter")

        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        # Publisher for the sensor_msgs/Joy message
        # Publishing on "/joy" allows it to be used directly by the joy_node subscriber
        self.joy_pub = self.create_publisher(Joy, "joy", qos_profile)

        # Initialize the state of the virtual joystick
        # Standard controller has 8 Axes, 11 Buttons
        self.joy_msg = Joy()
        self.joy_msg.axes = [0.0] * 8
        self.joy_msg.buttons = [0] * 11

        self.last_key = ""

        # Timer runs the keyboard check loop at 50 Hz
        self.timer = self.create_timer(0.02, self.loop_callback)

        self.get_logger().info("Keyboard to Joy Adapter Active. Publishing to '/joy'.")
        self.get_logger().info(
            "Use w/s/a/d/j/l for sticks. Use 1/2/Space/Enter for buttons."
        )
        self.get_logger().info("Press CTRL-C to quit.")

    def loop_callback(self):
        """Reads keyboard input, updates the Joy message state, and publishes."""

        key = get_key(SETTINGS)

        # The keypress represents a momentary command, so reset state before processing.
        # This simulates a "stopped" joystick state unless a key is held/pressed.
        self.joy_msg.axes = [0.0] * 8
        self.joy_msg.buttons = [0] * 11

        # This is a basic implementation; more robust versions handle key-up events
        # or use a key-state dictionary to track held keys.

        if key:
            self.last_key = key

            # AXIS MAPPINGS (Motion)
            if key in AXIS_MAPPINGS:
                axis_idx, value = AXIS_MAPPINGS[key]
                self.joy_msg.axes[axis_idx] = value

            # BUTTON MAPPINGS (Switches/E-STOP)
            elif key in BUTTON_MAPPINGS:
                button_idx, value = BUTTON_MAPPINGS[key]
                self.joy_msg.buttons[button_idx] = value

            # Exit check
            elif key == "\x03":  # CTRL-C
                raise SystemExit

            # D-Pad sequences are often multi-character, so we check for the start sequence
            # and append the next characters in the next loop cycles (simple, prone to error)
            elif self.last_key.startswith("\x1b"):
                if self.last_key in AXIS_MAPPINGS:
                    axis_idx, value = AXIS_MAPPINGS[self.last_key]
                    self.joy_msg.axes[axis_idx] = value

        # The header timestamp is crucial for the TeleopNode's debouncing/rate logic
        self.joy_msg.header.stamp = self.get_clock().now().to_msg()
        self.joy_pub.publish(self.joy_msg)


def main(args=None):
    rclpy.init(args=args)
    node = KeyboardToJoyNode()

    try:
        rclpy.spin(node)
    except SystemExit:
        node.get_logger().info("Keyboard to Joy Node Shutting Down.")
    except Exception as e:
        node.get_logger().error(f"Node failed: {e}")
    finally:
        # Restore terminal settings on exit
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, SETTINGS)

        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
