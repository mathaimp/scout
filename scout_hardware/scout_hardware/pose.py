#!/usr/bin/env python3
"""Move the robot to a named pose through the ESP32 firmware (scout/joint_goal).

    ros2 run scout_hardware pose stand [--duration 1.0]
    ros2 run scout_hardware pose lie

The firmware moves every joint linearly to the pose over the duration (firmware/scout_esp32).
Start on a stand with the legs free until the poses are checked on the real robot.
"""

import argparse

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray


def leg_pose(hip: float, upper: float, lower: float) -> list[float]:
    """The same leg pose on all four legs, M01-M12 order (FL, FR, BL, BR); hips mirrored."""
    return [hip, upper, lower, -hip, upper, lower, hip, upper, lower, -hip, upper, lower]


POSES = {
    "stand": leg_pose(0.15192765, 0.7552236, -1.5104472),  # scout.xml keyframe "stand"
    "lie": leg_pose(0.0, 1.5, -2.8),  # the firmware's boot and safe pose
}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("pose", choices=list(POSES))
    p.add_argument(
        "--duration",
        type=float,
        default=1.0,
        help="seconds to reach the pose (slower moves look jerky: below the servo deadband per frame)",
    )
    p.add_argument("--wait", type=float, default=10.0, help="seconds to wait for the ESP32")
    args, ros_args = p.parse_known_args()
    if args.duration <= 0:
        p.error("--duration must be positive")

    rclpy.init(args=ros_args)
    node = Node("pose")
    pub = node.create_publisher(Float32MultiArray, "scout/joint_goal", 1)
    try:
        waited = 0.0
        while pub.get_subscription_count() == 0:
            if waited >= args.wait:
                node.get_logger().error(
                    "no subscriber on scout/joint_goal: is the micro-ROS agent up?"
                )
                return
            rclpy.spin_once(node, timeout_sec=0.1)
            waited += 0.1
        pub.publish(Float32MultiArray(data=[args.duration, *POSES[args.pose]]))
        node.get_logger().info(f"{args.pose} over {args.duration:.1f} s")
        rclpy.spin_once(node, timeout_sec=0.5)  # let the message go out before shutting down
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
