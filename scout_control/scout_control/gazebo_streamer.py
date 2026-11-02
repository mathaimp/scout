#!/usr/bin/env python3
"""Gazebo adapter: plays /joint_targets chunks out to the position controller.

loco_node publishes one 20 ms chunk of 500 Hz targets per tick; Gazebo's
JointGroupPositionController takes one 12-vector per command. This node
samples the chunk stream at the controller rate (interpolated), so Gazebo
sees the smooth stream the policy trained with, not a 50 Hz staircase.
On ESTOP no chunks arrive and the last target is held.

On the robot, the ESP32 link takes the chunks instead of this node.
"""

import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray

from scout_control.core import ChunkPlayer
from scout_msgs.msg import JointTargets


class GazeboStreamer(Node):
    def __init__(self):
        super().__init__("gazebo_streamer")
        self.declare_parameter("rate", 200.0)  # Hz, = controller_manager update_rate
        self.declare_parameter("controller_topic", "/gazebo_joint_controller/commands")
        # column order the controller expects (scout_gazebo/config/control.yaml)
        self.declare_parameter(
            "joints",
            [
                "motor_front_left_hip",
                "motor_front_left_upper_leg",
                "motor_front_left_lower_leg",
                "motor_front_right_hip",
                "motor_front_right_upper_leg",
                "motor_front_right_lower_leg",
                "motor_back_left_hip",
                "motor_back_left_upper_leg",
                "motor_back_left_lower_leg",
                "motor_back_right_hip",
                "motor_back_right_upper_leg",
                "motor_back_right_lower_leg",
            ],
        )
        self.joints = list(self.get_parameter("joints").value)
        self.player = ChunkPlayer()
        self.cols = None
        self.create_subscription(JointTargets, "joint_targets", self.on_chunk, 1)
        self.pub = self.create_publisher(
            Float64MultiArray, self.get_parameter("controller_topic").value, 1
        )
        self.create_timer(1.0 / float(self.get_parameter("rate").value), self.tick)

    def on_chunk(self, msg: JointTargets):
        if self.cols is None:  # map the message's column order onto the controller's
            missing = set(self.joints) - set(msg.joint_names)
            if missing:
                self.get_logger().error(f"joint_targets lacks {sorted(missing)}")
                return
            self.cols = [list(msg.joint_names).index(j) for j in self.joints]
        rows = np.asarray(msg.targets).reshape(msg.rows, -1)[:, self.cols]
        t0 = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        self.player.push(t0, msg.dt, rows)

    def tick(self):
        q = self.player.sample(self.get_clock().now().nanoseconds * 1e-9)
        if q is not None:
            self.pub.publish(Float64MultiArray(data=q.tolist()))


def main(args=None):
    rclpy.init(args=args)
    node = GazeboStreamer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
