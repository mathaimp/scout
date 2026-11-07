#!/usr/bin/env python3
"""Locomotion node: the scout_rl locomotion policy (Runtime) on ROS.

    ros2 run scout_control loco_node [--ros-args -p ckpt:=checkpoints/<run>/ckpt_<steps>.npz]

ckpt: absolute, or relative to scout_rl/ (or the current directory); unset
= scout_rl's default policy (constants.DEFAULT_POLICY). act_wz_weight (default
1.0): gait activation per rad/s of turn, overriding the checkpoint's value.

Subscribes  /cmd_vel (geometry_msgs/Twist: linear.x, linear.y, angular.z)
            /imu (sensor_msgs/Imu: orientation + angular_velocity)
            /loco/mode_request (scout_msgs/LocoMode)
Publishes   /joint_targets (scout_msgs/JointTargets, one 20 ms chunk per tick)
            /loco/status (scout_msgs/LocoMode)

Runs at the policy's 50 Hz on the node clock (sim time in Gazebo). The
same node drives Gazebo (via gazebo_streamer) and, later, the robot.
"""

import mujoco
import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from scout_rl.loco.runtime import Runtime
from sensor_msgs.msg import Imu

from scout_control.core import KEEP, MODE_NAMES, STANDBY, STOPPING, WALK, ModeMachine, imu_to_robot
from scout_msgs.msg import JointTargets, LocoMode
from scout_rl import constants as C


class LocoNode(Node):
    def __init__(self):
        super().__init__("loco_node")
        self.declare_parameter("ckpt", "")
        self.declare_parameter("heading_hold", True)
        self.declare_parameter("cmd_timeout", 0.5)  # s without /cmd_vel -> zero command
        self.declare_parameter("imu_timeout", 0.1)  # s without /imu while walking -> ESTOP
        self.declare_parameter("fall_tilt_deg", 45.0)
        # overrides the checkpoint's gait: policies trained at 0.15 barely step for
        # slow turns in place (config.gait_from_ckpt)
        self.declare_parameter("act_wz_weight", 1.0)
        try:
            ckpt = C.resolve_ckpt(self.get_parameter("ckpt").value)
        except FileNotFoundError as e:
            raise SystemExit(f"loco_node: {e}") from e
        self.heading_hold = bool(self.get_parameter("heading_hold").value)
        self.cmd_timeout = float(self.get_parameter("cmd_timeout").value)
        self.imu_timeout = float(self.get_parameter("imu_timeout").value)

        self.get_logger().info(f"loading policy {ckpt}")
        self.rt = Runtime(ckpt, act_wz_weight=float(self.get_parameter("act_wz_weight").value))
        cmd_cfg = self.rt.cfg.cmd
        self.cmd_lo = np.array([cmd_cfg.vx_range[0], cmd_cfg.vy_range[0], cmd_cfg.wz_range[0]])
        self.cmd_hi = np.array([cmd_cfg.vx_range[1], cmd_cfg.vy_range[1], cmd_cfg.wz_range[1]])
        # column order = the policy's joint order (MJCF), named as in the URDF
        m = mujoco.MjModel.from_xml_path(C.SCENE_XML)
        self.joint_names = ["motor_" + m.joint(i).name for i in range(1, m.njnt)]
        self.q_stand = np.asarray(self.rt.ctrl.q_stand, dtype=np.float64)
        self.sub_dt = self.rt.cfg.sim.physics_dt
        self.modes = ModeMachine(np.radians(self.get_parameter("fall_tilt_deg").value))

        self.cmd = np.zeros(3)
        self.t_cmd = None
        self.imu = None  # (gyro, grav, yaw)
        self.t_imu = None

        sensor_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(Twist, "cmd_vel", self.on_cmd, 1)
        self.create_subscription(Imu, "imu", self.on_imu, sensor_qos)
        self.create_subscription(LocoMode, "loco/mode_request", self.on_mode, 10)
        self.pub_targets = self.create_publisher(JointTargets, "joint_targets", 1)
        self.pub_status = self.create_publisher(LocoMode, "loco/status", 10)
        self._last_status = None
        self._t_status = -1e9

        # warm up (jit compile) before the first real tick
        self.rt.reset(np.zeros(3), np.array([0.0, 0.0, -1.0]), 0.0)
        self.rt.step(np.zeros(3), np.array([0.0, 0.0, -1.0]), 0.0, np.zeros(3))
        self.create_timer(self.rt.dt, self.tick)
        self.get_logger().info(
            f"ready: {1 / self.rt.dt:.0f} Hz, mode STANDBY (request WALK on /loco/mode_request)"
        )

    def now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def on_cmd(self, msg: Twist):
        self.cmd = np.clip([msg.linear.x, msg.linear.y, msg.angular.z], self.cmd_lo, self.cmd_hi)
        self.t_cmd = self.now()

    def on_imu(self, msg: Imu):
        q, w = msg.orientation, msg.angular_velocity
        self.imu = imu_to_robot((q.x, q.y, q.z, q.w), (w.x, w.y, w.z))
        self.t_imu = self.now()

    def on_mode(self, msg: LocoMode):
        self.heading_hold = bool(msg.heading_hold)
        if msg.mode != KEEP:
            self.modes.request(int(msg.mode), self.imu_ok())
        self.publish_status(force=True)

    def imu_ok(self) -> bool:
        return self.t_imu is not None and self.now() - self.t_imu < self.imu_timeout

    def tick(self):
        t = self.now()
        st = self.rt.state
        settled = (
            st is not None
            and float(st["act_level"]) < 1e-3
            and float(np.abs(np.asarray(st["cmd_s"])).max()) < 1e-3
        )
        self.modes.update(self.imu_ok(), self.imu[1] if self.imu else None, settled)
        mode = self.modes.mode

        if mode == STANDBY:
            rows = np.tile(self.q_stand, (self.rt.n_sub, 1))
        elif mode in (WALK, STOPPING):
            gyro, grav, yaw = self.imu
            if self.modes.just_started:
                self.rt.reset(gyro, grav, yaw)
                self.modes.just_started = False
            fresh_cmd = self.t_cmd is not None and t - self.t_cmd < self.cmd_timeout
            cmd = self.cmd if (mode == WALK and fresh_cmd) else np.zeros(3)
            rows = self.rt.step(gyro, grav, yaw, cmd, hold=self.heading_hold)
        else:  # ESTOP: publish nothing; downstream holds the last targets
            rows = None

        if rows is not None:
            msg = JointTargets()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.dt = self.sub_dt
            msg.joint_names = self.joint_names
            msg.rows = int(rows.shape[0])
            msg.targets = np.asarray(rows, dtype=np.float64).reshape(-1).tolist()
            self.pub_targets.publish(msg)
        self.publish_status()

    def publish_status(self, force=False):
        # on every change, and once a second so late subscribers see the mode
        key = (self.modes.mode, self.heading_hold, self.modes.detail)
        t = self.now()
        if force or key != self._last_status or t - self._t_status >= 1.0:
            self._t_status = t
            if key[0] != (self._last_status or (None,))[0]:
                self.get_logger().info(f"mode {MODE_NAMES[key[0]]} ({key[2]})")
            self._last_status = key
            msg = LocoMode(mode=key[0], heading_hold=key[1], detail=key[2])
            self.pub_status.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = LocoNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
