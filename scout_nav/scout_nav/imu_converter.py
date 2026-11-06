"""Republish an IMU with its linear acceleration scaled, e.g. the Livox IMU from g to m/s^2.

The Livox driver (and livox_gz_sim) report acceleration in g; RKO-LIO expects m/s^2
(REP 145). Everything else in the message passes through unchanged.

    ros2 run scout_nav imu_converter --ros-args -p input:=livox/imu -p output:=livox/imu_si
"""

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Imu

STANDARD_GRAVITY = 9.80665  # m/s^2 per g


class ImuConverter(Node):
    def __init__(self):
        super().__init__("imu_converter")
        input_topic = self.declare_parameter("input", "livox/imu").value
        output_topic = self.declare_parameter("output", "livox/imu_si").value
        self.scale = self.declare_parameter("accel_scale", STANDARD_GRAVITY).value
        # as the Livox publisher: reliable, deep enough for 200 Hz bursts
        qos = QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE)
        self.pub = self.create_publisher(Imu, output_topic, qos)
        self.create_subscription(Imu, input_topic, self.on_imu, qos)

    def on_imu(self, msg: Imu):
        a = msg.linear_acceleration
        a.x *= self.scale
        a.y *= self.scale
        a.z *= self.scale
        c = msg.linear_acceleration_covariance
        if c[0] >= 0.0:  # -1 marks "no estimate"
            msg.linear_acceleration_covariance = [v * self.scale**2 for v in c]
        self.pub.publish(msg)


def main():
    rclpy.init()
    node = ImuConverter()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
