#!/usr/bin/env python3
"""Gamepad teleop for the locomotion stack: /joy -> /cmd_vel + mode requests.

    A          walk (STANDBY -> WALK)
    B (hold)   stand still (zero command, policy keeps running)
    X          e-stop
    Start      back to STANDBY (stops the gait first; also re-arms after e-stop)
    Y          heading hold on/off
    LB / RB    speed scale down / up (25% .. 100%)
    left stick move (up = forward, left = step left); right stick X: turn

The stick -> velocity mapping is scout_rl's (loco/joystick.stick_command:
trained command limits, 12% radial deadzone, exactly 0 inside it so
heading hold sees "not steering") — the same as the MuJoCo viewer. Axis
and button indices default to the Xbox layout of the Linux joy driver.

/cmd_vel is only published while the gamepad is in use (a stick outside its
deadzone, or B held), then zeros for release_time after letting go, then
nothing: a muxer (twist_mux) can hand control back to Nav2, and without one
loco_node zeroes the command after its own timeout.
"""

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from scout_rl.loco.config import CommandConfig
from scout_rl.loco.joystick import SCALES, stick_command
from sensor_msgs.msg import Joy

from scout_msgs.msg import LocoMode


class TeleopNode(Node):
    def __init__(self):
        super().__init__("teleop_node")
        p = {
            "rate": 50.0,
            "joy_timeout": 0.5,
            "release_time": 0.2,  # s of zero commands after the gamepad goes idle
            "heading_hold": True,
            "axis_lx": 0,
            "axis_ly": 1,
            "axis_rx": 3,
            "btn_a": 0,
            "btn_b": 1,
            "btn_x": 2,
            "btn_y": 3,
            "btn_lb": 4,
            "btn_rb": 5,
            "btn_start": 7,
        }
        for k, v in p.items():
            self.declare_parameter(k, v)
        self.p = {k: self.get_parameter(k).value for k in p}
        c = CommandConfig()
        self.lim = (c.vx_range, c.vy_range, c.wz_range)
        self.scale_i = len(SCALES) - 1
        self.heading_hold = bool(self.p["heading_hold"])
        self.joy = None
        self.t_joy = None
        self.prev_buttons = None
        self.t_active = None  # last tick with a stick or B in use

        self.pub_cmd = self.create_publisher(Twist, "cmd_vel", 1)
        self.pub_mode = self.create_publisher(LocoMode, "loco/mode_request", 10)
        self.create_subscription(Joy, "joy", self.on_joy, 1)
        self.create_timer(1.0 / float(self.p["rate"]), self.tick)
        self.get_logger().info(
            "teleop: A walk, B stand, X e-stop, Start standby, Y heading hold, LB/RB speed"
        )

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def button(self, msg, name):
        i = self.p[name]
        return i < len(msg.buttons) and msg.buttons[i] == 1

    def request(self, mode):
        self.pub_mode.publish(LocoMode(mode=mode, heading_hold=self.heading_hold))

    def on_joy(self, msg: Joy):
        self.joy, self.t_joy = msg, self.now()
        pressed = {
            n: self.button(msg, n)
            for n in ("btn_a", "btn_x", "btn_y", "btn_lb", "btn_rb", "btn_start")
        }
        prev = self.prev_buttons or {n: False for n in pressed}
        edge = {n: pressed[n] and not prev[n] for n in pressed}
        self.prev_buttons = pressed
        if edge["btn_x"]:
            self.request(LocoMode.ESTOP)
            self.get_logger().warn("E-STOP")
        elif edge["btn_start"]:
            self.request(LocoMode.STANDBY)
        elif edge["btn_a"]:
            self.request(LocoMode.WALK)
        if edge["btn_y"]:
            self.heading_hold = not self.heading_hold
            self.request(LocoMode.KEEP)
            self.get_logger().info(f"heading hold {'on' if self.heading_hold else 'off'}")
        if edge["btn_lb"] or edge["btn_rb"]:
            self.scale_i = int(
                np.clip(self.scale_i + (1 if edge["btn_rb"] else -1), 0, len(SCALES) - 1)
            )
            self.get_logger().info(f"speed scale {SCALES[self.scale_i]:.0%}")

    def tick(self):
        # stale or missing joystick: send nothing (loco_node zeroes the command)
        if self.joy is None or self.now() - self.t_joy > self.p["joy_timeout"]:
            return
        ax = self.joy.axes

        def get(i):
            return float(ax[i]) if i < len(ax) else 0.0

        hold_b = self.button(self.joy, "btn_b")
        if hold_b:
            cmd = np.zeros(3)
        else:  # joy: up/left = +1; stick_command expects GLFW signs (up/left = -1)
            cmd = stick_command(
                -get(self.p["axis_lx"]),
                -get(self.p["axis_ly"]),
                -get(self.p["axis_rx"]),
                SCALES[self.scale_i],
                *self.lim,
            )
        t = self.now()
        if hold_b or np.any(cmd != 0.0):
            self.t_active = t
        elif self.t_active is None or t - self.t_active > self.p["release_time"]:
            return  # idle: leave /cmd_vel to others
        msg = Twist()
        msg.linear.x, msg.linear.y, msg.angular.z = (float(v) for v in cmd)
        self.pub_cmd.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = TeleopNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
