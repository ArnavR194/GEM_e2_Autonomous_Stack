"""
Camera lane following: lane detection -> /lane/path -> lane pure pursuit -> PACMod.

    ros2 launch gem_lane_control lane_following.launch.py                    # on the car
    ros2 launch gem_lane_control lane_following.launch.py dry_run:=true \\
        use_sim_time:=true                                                   # with `ros2 bag play --clock`

Needs the drivers running first (sensor_init + dbw_joystick launch files from basic_launch).
"""
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import UnlessCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    vehicle_env = os.environ.get('VEHICLE_NAME', 'e2')
    config_path = os.path.join(
        get_package_share_directory('gem_lane_control'), 'config', vehicle_env + '_lane_pp.yaml')

    dry_run = LaunchConfiguration('dry_run')
    use_sim_time = LaunchConfiguration('use_sim_time')
    detector = LaunchConfiguration('detector')

    lane_detection = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('gem_lane_detection'), 'launch', 'lane_detection.launch.py')),
        launch_arguments={'detector': detector, 'use_sim_time': use_sim_time}.items(),
    )

    return LaunchDescription([
        DeclareLaunchArgument('dry_run', default_value='false',
                              description='compute commands only, never command PACMod'),
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        DeclareLaunchArgument('detector', default_value='classical', description='classical | enet'),
        lane_detection,
        Node(
            package='gem_lane_control',
            executable='lane_pure_pursuit',
            name='lane_pure_pursuit',
            output='screen',
            parameters=[config_path, {'dry_run': dry_run, 'use_sim_time': use_sim_time}],
        ),
        # joystick brake passthrough, same as gem_gnss_control's pure_pursuit.launch.py
        Node(package='joy', executable='joy_node', name='joy_node', output='screen',
             condition=UnlessCondition(dry_run)),
        Node(package='gem_gnss_control', executable='joystick_command', name='joystick_command',
             output='screen', condition=UnlessCondition(dry_run)),
    ])
