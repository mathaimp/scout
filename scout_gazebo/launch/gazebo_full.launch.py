from ament_index_python.packages import get_package_share_path
import os

from launch import LaunchDescription
from launch.actions import AppendEnvironmentVariable, DeclareLaunchArgument
from launch.substitutions import Command, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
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
    default_model_path = package_path / "urdf/scout_full.urdf.xacro"
    bridge_config_path = os.path.join(
        get_package_share_path("scout_gazebo"), "config", "bridge.yaml"
    )

    gui_arg = DeclareLaunchArgument(
        name="gui",
        default_value="true",
    )
    model_arg = DeclareLaunchArgument(
        name="model",
        default_value=str(default_model_path),
        description="Absolute path to robot urdf file",
    )
    default_world = os.path.join(
        get_package_share_path("scout_gazebo"), "worlds", "empty.world"
    )

    world = LaunchConfiguration("world")

    world_arg = DeclareLaunchArgument(
        "world", default_value=default_world, description="World to load"
    )

    robot_description = ParameterValue(
        Command(["xacro ", LaunchConfiguration("model")]), value_type=str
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
            PathJoinSubstitution(
                [FindPackageShare("ros_gz_sim"), "launch", "gz_sim.launch.py"]
            )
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

    image_bridge = Node(
        package="ros_gz_image",
        executable="image_bridge",
        arguments=["rgbd_camera/image", "rgbd_camera/depth_image"],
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

    laod_forward_command_controller = ExecuteProcess(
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
    resource_path = AppendEnvironmentVariable(
        "GZ_SIM_RESOURCE_PATH", str(package_path.parent)
    )

    return LaunchDescription(
        [
            resource_path,
            gui_arg,
            model_arg,
            world_arg,
            robot_state_publisher_node,
            gzserver_cmd,
            bridge,
            gzclient_cmd,
            spawn_entity,
            image_bridge,
            RegisterEventHandler(
                event_handler=OnProcessExit(
                    target_action=spawn_entity,
                    on_exit=[load_joint_state_controller],
                )
            ),
            RegisterEventHandler(
                event_handler=OnProcessExit(
                    target_action=load_joint_state_controller,
                    on_exit=[laod_forward_command_controller],
                )
            ),
        ]
    )
