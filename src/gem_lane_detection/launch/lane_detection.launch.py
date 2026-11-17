import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory

# per-vehicle node config: e2 = ZED2 (lane_detection.yaml), e4 = OAK-D (e4_lane_detection.yaml)
CONFIGS = {'e2': 'lane_detection.yaml', 'e4': 'e4_lane_detection.yaml'}


def generate_launch_description():
    vehicle_env = os.environ.get('VEHICLE_NAME', 'e2')
    if vehicle_env not in CONFIGS:
        raise RuntimeError(f"VEHICLE_NAME='{vehicle_env}', expected one of {sorted(CONFIGS)}")
    config_path = os.path.join(
        get_package_share_directory('gem_lane_detection'),
        'config',
        CONFIGS[vehicle_env]
    )

    detector = DeclareLaunchArgument(
        'detector', default_value='classical', description='classical | enet')
    use_sim_time = DeclareLaunchArgument(
        'use_sim_time', default_value='false', description='true when replaying a bag with --clock')

    return LaunchDescription([
        detector,
        use_sim_time,
        Node(
            package='gem_lane_detection',
            executable='lane_detection',
            name='lane_detection',
            output='screen',
            parameters=[config_path, {'detector': LaunchConfiguration('detector'),
                                      'use_sim_time': LaunchConfiguration('use_sim_time')}],
        ),
    ])
