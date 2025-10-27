from rclpy.logging import get_logger
from scout_msgs.msg import ScoutCmd

STOP = False
GO = True
VIEWING = False
STEPPING = True


class ScoutCommand:
    def __init__(self):
        self.cmd = ScoutCmd()
        self.logger = get_logger("scout_helper")

    @staticmethod
    def almost_equal(a: float, b: float, eps: float = 1e-5) -> bool:
        return abs(a - b) < eps

    def update_command(
        self, vx: float, vy: float, z: float, w: float, wx: float, wy: float
    ):
        """Update the motion command depending on movement mode."""
        if (
            self.almost_equal(vx, 0.0)
            and self.almost_equal(vy, 0.0)
            and self.almost_equal(z, 0.0)
            and self.almost_equal(w, 0.0)
        ):
            # All near zero: stop
            self.cmd.motion = STOP
            self.cmd.x_velocity = 0.0
            self.cmd.y_velocity = 0.0
            self.cmd.rate = 0.0
            self.cmd.roll = 0.0
            self.cmd.pitch = 0.0
            self.cmd.yaw = 0.0
            self.cmd.z = 0.0
            self.cmd.faster = 0.0
            self.cmd.slower = 0.0
        else:
            self.cmd.motion = GO
            if self.cmd.movement == STEPPING:
                # Stepping Mode: map vx, vy, w, z to walking commands
                self.cmd.x_velocity = vx
                self.cmd.y_velocity = vy
                self.cmd.rate = w
                self.cmd.z = z
                self.cmd.roll = 0.0
                self.cmd.pitch = 0.0
                self.cmd.yaw = 0.0
                self.cmd.faster = 1.0 - wx
                self.cmd.slower = -(1.0 - wy)
            else:
                # Viewing Mode: map to RPY, Z
                self.cmd.x_velocity = 0.0
                self.cmd.y_velocity = 0.0
                self.cmd.rate = 0.0
                self.cmd.roll = vy
                self.cmd.pitch = vx
                self.cmd.yaw = w
                self.cmd.z = z
                self.cmd.faster = 0.0
                self.cmd.slower = 0.0

    def switch_movement(self):
        """Switch between Viewing and Stepping modes, safely."""
        if (
            not self.almost_equal(self.cmd.x_velocity, 0.0)
            or not self.almost_equal(self.cmd.y_velocity, 0.0)
            or not self.almost_equal(self.cmd.rate, 0.0)
        ):
            self.logger.warn(
                f"MAKE SURE BOTH LINEAR [{self.cmd.x_velocity:.2f}, {self.cmd.y_velocity:.2f}] "
                f"AND ANGULAR VELOCITY [{self.cmd.rate:.2f}] ARE AT 0.0 BEFORE SWITCHING!"
            )
            self.logger.warn("STOPPING ROBOT...")

            self.cmd.motion = STOP
            self.cmd.x_velocity = 0.0
            self.cmd.y_velocity = 0.0
            self.cmd.rate = 0.0
            self.cmd.roll = 0.0
            self.cmd.pitch = 0.0
            self.cmd.yaw = 0.0
            self.cmd.z = 0.0
            self.cmd.faster = 0.0
            self.cmd.slower = 0.0
        else:
            # Safe to switch modes
            self.cmd.x_velocity = 0.0
            self.cmd.y_velocity = 0.0
            self.cmd.rate = 0.0
            self.cmd.roll = 0.0
            self.cmd.pitch = 0.0
            self.cmd.yaw = 0.0
            self.cmd.z = 0.0
            self.cmd.faster = 0.0
            self.cmd.slower = 0.0

            if self.cmd.movement == VIEWING:
                self.logger.info(
                    "SWITCHING TO STEPPING MOTION, COMMANDS NOW MAPPED TO VX|VY|W|Z."
                )
                self.cmd.movement = STEPPING
                self.cmd.motion = STOP
            else:
                self.logger.info(
                    "SWITCHING TO VIEWING MOTION, COMMANDS NOW MAPPED TO R|P|Y|Z."
                )
                self.cmd.movement = VIEWING
                self.cmd.motion = STOP

    def return_command(self) -> ScoutCmd:
        return self.cmd
