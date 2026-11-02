from ament_index_python.packages import get_package_share_path
import os

from launch import LaunchDescription
from launch.actions import AppendEnvironmentVariable, DeclareLaunchArgument
from launch.substitutions import Command, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import ComposableNodeContainer, Node
from launch_ros.descriptions import ComposableNode
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare
from launch.actions import (
    IncludeLaunchDescription,
    RegisterEventHandler,
    ExecuteProcess,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from ros_gz_bridge.actions import RosGzBridge
from ros_gz_sim.actions import GzServer
from launch.event_handlers import OnProcessExit
from launch.conditions import IfCondition


def generate_launch_description():
    package_path = get_package_share_path("scout_description")
    default_model_path = package_path / "urdf/scout.urdf.xacro"
    config_path = os.path.join(get_package_share_path("scout_gazebo"), "config")
    bridge_config_path = os.path.join(config_path, "bridge.yaml")

    gui_arg = DeclareLaunchArgument(
        name="gui",
        default_value="true",
    )
    camera_arg = DeclareLaunchArgument(
        name="camera",
        default_value="false",
        description="add the RealSense D455 (scout.urdf.xacro camera:=true)",
    )
    lidar_arg = DeclareLaunchArgument(
        name="lidar",
        default_value="false",
        description="add the Livox Mid-360 (scout.urdf.xacro lidar:=true)",
    )
    model_arg = DeclareLaunchArgument(
        name="model",
        default_value=str(default_model_path),
        description="Absolute path to robot urdf file",
    )
    default_world = os.path.join(get_package_share_path("scout_gazebo"), "worlds", "empty.world")

    world = LaunchConfiguration("world")

    world_arg = DeclareLaunchArgument(
        "world", default_value=default_world, description="World to load"
    )

    robot_description = ParameterValue(
        Command(
            [
                "xacro ",
                LaunchConfiguration("model"),
                " camera:=",
                LaunchConfiguration("camera"),
                " lidar:=",
                LaunchConfiguration("lidar"),
            ]
        ),
        value_type=str,
    )

    robot_state_publisher_node = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        parameters=[{"robot_description": robot_description, "use_sim_time": True}],
    )
    # not composed into a ros_gz container: the container's __node:=ros_gz_container
    # remap renames every node in its process, including gz_ros2_control's
    # controller_manager, so `ros2 control load_controller` could not find it
    gzserver_cmd = GzServer(
        world_sdf_file=world,
        container_name="ros_gz_container",
        create_own_container="True",
        use_composition="False",
    )

    gzclient_cmd = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([FindPackageShare("ros_gz_sim"), "launch", "gz_sim.launch.py"])
        ),
        launch_arguments={"gz_args": "-g -v4 "}.items(),
        condition=IfCondition(LaunchConfiguration("gui")),
    )
    spawn_entity = Node(
        package="ros_gz_sim",
        executable="create",
        arguments=[
            "-name",
            "scout",
            "-topic",
            "/robot_description",
            "-x",
            "0",
            "-y",
            "0",
            "-z",
            "0.20",  # RL stand height (scout.xml keyframe); joints start in the stand pose
        ],
        output="screen",
    )
    bridge = RosGzBridge(
        bridge_name="ros_gz_bridge",
        config_file=bridge_config_path,
        container_name="ros_gz_container",
        create_own_container="False",
        use_composition="False",
    )
    camera_bridge = RosGzBridge(
        bridge_name="camera_bridge",
        config_file=os.path.join(config_path, "bridge_d455.yaml"),
        container_name="ros_gz_container",
        create_own_container="False",
        use_composition="False",
        condition=IfCondition(LaunchConfiguration("camera")),
    )
    # the D455 point cloud from the color + aligned depth images, as the real
    # driver's depth/color/points (Gazebo's own cloud has the wrong frame)
    cam = "camera/camera/"
    camera_points = ComposableNodeContainer(
        name="camera_points_container",
        namespace="",
        package="rclcpp_components",
        executable="component_container",
        composable_node_descriptions=[
            ComposableNode(
                package="depth_image_proc",
                plugin="depth_image_proc::PointCloudXyzrgbNode",
                name="camera_points",
                parameters=[{"use_sim_time": True}],
                remappings=[
                    ("rgb/image_rect_color", cam + "color/image_raw"),
                    ("rgb/camera_info", cam + "color/camera_info"),
                    ("depth_registered/image_rect", cam + "aligned_depth_to_color/image_raw"),
                    ("points", cam + "depth/color/points"),
                ],
            )
        ],
        parameters=[{"use_sim_time": True}],
        condition=IfCondition(LaunchConfiguration("camera")),
    )

    load_joint_state_controller = ExecuteProcess(
        cmd=[
            "ros2",
            "control",
            "load_controller",
            "--set-state",
            "active",
            "joint_state_broadcaster",
        ],
        output="screen",
    )

    load_forward_command_controller = ExecuteProcess(
        cmd=[
            "ros2",
            "control",
            "load_controller",
            "--set-state",
            "active",
            "gazebo_joint_controller",
        ],
        output="screen",
    )

    # the server resolves model://scout_description/... (the URDF's
    # package:// meshes) through GZ_SIM_RESOURCE_PATH; without it the foot
    # collision meshes fail to load and the robot stands on its shin boxes
    # (the GUI sets its own path via gz_sim.launch.py, so visuals looked fine)
    resource_path = AppendEnvironmentVariable("GZ_SIM_RESOURCE_PATH", str(package_path.parent))
    # the D455 mesh (package://realsense2_description), from the pixi env
    realsense_path = AppendEnvironmentVariable(
        "GZ_SIM_RESOURCE_PATH",
        str(get_package_share_path("realsense2_description").parent),
    )
    # the Mid-360 mesh (package://livox_gz_sim), from the workspace
    livox_path = AppendEnvironmentVariable(
        "GZ_SIM_RESOURCE_PATH",
        str(get_package_share_path("livox_gz_sim").parent),
    )

    return LaunchDescription(
        [
            resource_path,
            realsense_path,
            livox_path,
            gui_arg,
            camera_arg,
            lidar_arg,
            model_arg,
            world_arg,
            robot_state_publisher_node,
            gzserver_cmd,
            bridge,
            camera_bridge,
            camera_points,
            gzclient_cmd,
            spawn_entity,
            RegisterEventHandler(
                event_handler=OnProcessExit(
                    target_action=spawn_entity,
                    on_exit=[load_joint_state_controller],
                )
            ),
            RegisterEventHandler(
                event_handler=OnProcessExit(
                    target_action=load_joint_state_controller,
                    on_exit=[load_forward_command_controller],
                )
            ),
        ]
    )
