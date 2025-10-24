import math
from typing import Any
import rclpy.logging

from scout_msgs.msg import ScoutCmd

# Define a small tolerance for floating point comparisons
FLOAT_TOLERANCE = 1e-1


def almost_equal(a: float, b: float = 0.0, tolerance: float = FLOAT_TOLERANCE) -> bool:
    """Checks if two floats are approximately equal within a tolerance."""
    return math.fabs(a - b) < tolerance


class ScoutCommandManager:
    """
    A helper class to manage the internal state and logic for Scout robot commands,
    handling state transitions and command mode switching (Stepping vs. Viewing).
    """

    MOTION_STOP = "Stop"
    MOTION_GO = "Go"

    MOVEMENT_STEPPING = "Stepping"
    MOVEMENT_VIEWING = "Viewing"

    def __init__(self):
        """Scout Command Manager Constructor."""
        self.logger = rclpy.logging.get_logger("ScoutCommandManager")

        self.cmd = ScoutCmd()

        self._reset_cmd_to_zero(initialize_movement_mode=True)

    def _reset_cmd_to_zero(self, initialize_movement_mode: bool = False):
        """Helper function to set all transient command fields to zero/Stop."""
        self.cmd.motion = self.MOTION_STOP
        self.cmd.x_velocity = 0.0
        self.cmd.y_velocity = 0.0
        self.cmd.rate = 0.0
        self.cmd.roll = 0.0
        self.cmd.pitch = 0.0
        self.cmd.yaw = 0.0
        self.cmd.z = 0.0
        self.cmd.faster = 0.0
        self.cmd.slower = 0.0

        if initialize_movement_mode:
            self.cmd.movement = self.MOVEMENT_VIEWING

    def update_command(
        self, vx: float, vy: float, z: float, w: float, wx: float, wy: float
    ):
        """
        Updates the internal command state based on raw joystick/teleop inputs.
        The mapping depends on the current self.cmd.movement mode.
        """
        # If Command is nearly zero, just give zero
        if (
            almost_equal(vx)
            and almost_equal(vy)
            and almost_equal(z)
            and almost_equal(w)
        ):
            self._reset_cmd_to_zero()

        else:
            self.cmd.motion = self.MOTION_GO

            if self.cmd.movement == self.MOVEMENT_STEPPING:
                # Stepping Mode: Inputs map to Linear Velocities (vx, vy, w) and Height (z)
                self.cmd.x_velocity = vx
                self.cmd.y_velocity = vy
                self.cmd.rate = w
                self.cmd.z = z

                # Roll/Pitch/Yaw are zeroed in this mode
                self.cmd.roll = 0.0
                self.cmd.pitch = 0.0
                self.cmd.yaw = 0.0

                # Clearance Height Adjustments (based on wx and wy from input)
                self.cmd.faster = 1.0 - wx
                self.cmd.slower = -(1.0 - wy)

            else:  # self.cmd.movement == self.MOVEMENT_VIEWING
                # Viewing Mode: Inputs map to Roll/Pitch/Yaw and Height (z)
                self.cmd.x_velocity = 0.0
                self.cmd.y_velocity = 0.0
                self.cmd.rate = 0.0

                # Viewing Commands: Roll (vy), Pitch (vx), Yaw (w), Height (z)
                self.cmd.roll = vy
                self.cmd.pitch = vx
                self.cmd.yaw = w
                self.cmd.z = z

                # Clearance Height Adjustments are zeroed in this mode
                self.cmd.faster = 0.0
                self.cmd.slower = 0.0

    def switch_movement(self):
        """
        Toggles the control mode between Stepping (movement) and Viewing (pose).
        Requires all current movement commands (vx, vy, w) to be zero before switching.
        """
        # Check if motion commands are active
        if (
            not almost_equal(self.cmd.x_velocity)
            or not almost_equal(self.cmd.y_velocity)
            or not almost_equal(self.cmd.rate)
        ):
            self.logger.warning(
                f"MAKE SURE BOTH LINEAR [{self.cmd.x_velocity:.2f}, {self.cmd.y_velocity:.2f}] "
                f"AND ANGULAR VELOCITY [{self.cmd.rate:.2f}] ARE AT 0.0 BEFORE SWITCHING!"
            )
            self.logger.warning("STOPPING ROBOT...")

            # If motion is detected, forcefully stop the robot
            self._reset_cmd_to_zero()

        else:
            # Reset commands to zero before switching
            self._reset_cmd_to_zero()

            if self.cmd.movement == self.MOVEMENT_VIEWING:
                self.logger.info(
                    "SWITCHING TO STEPPING MOTION, COMMANDS NOW MAPPED TO VX|VY|W|Z."
                )
                self.cmd.movement = self.MOVEMENT_STEPPING
            else:  # self.cmd.movement == self.MOVEMENT_STEPPING
                self.logger.info(
                    "SWITCHING TO VIEWING MOTION, COMMANDS NOW MAPPED TO R|P|Y|Z."
                )
                self.cmd.movement = self.MOVEMENT_VIEWING

            # Ensure motion is stopped after the switch
            self.cmd.motion = self.MOTION_STOP

    def return_command(self) -> Any:
        """Returns the current ScoutCmd message object."""
        return self.cmd
