"""
Camera lane following: lane detection -> /lane/path -> lane pure pursuit -> PACMod.

    ros2 launch gem_lane_control lane_following.launch.py                    # on the car, stops at stop signs
    ros2 launch gem_lane_control lane_following.launch.py speed:=1.8         # cruise at 1.8 m/s
    ros2 launch gem_lane_control lane_following.launch.py look_ahead:=5.0    # turn in earlier
    ros2 launch gem_lane_control lane_following.launch.py stop_signs:=false  # lane following only
    ros2 launch gem_lane_control lane_following.launch.py dry_run:=true \\
        use_sim_time:=true                                                   # with `ros2 bag play --clock`

stop_signs:=true also starts the YOLO detector (gem_pedestrian_sign_detection, stop signs only)
and gem_stop_logic, and feeds /behavior/target_speed to the controller as a speed limit. The car
then only moves while the stop logic is out of FAILSAFE (detector, lane path and speed report
all fresh); a limit of 0 brakes to a stop and holds.

Needs the drivers running first (sensor_init + dbw_only launch files from basic_launch).
"""
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.conditions import IfCondition, UnlessCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory

STOP_LOGIC_SPEED_TOPIC = '/behavior/target_speed'


def _launch_file(package, name):
    return PythonLaunchDescriptionSource(
        os.path.join(get_package_share_directory(package), 'launch', name))


def _controller(context, config_path):
    # resolved here (not with a substitution) so stop_signs:=false really passes '' and the
    # controller ignores the stop logic, exactly as before
    stop_signs = LaunchConfiguration('stop_signs').perform(context).lower() in ('true', '1')
    overrides = {
        'dry_run': LaunchConfiguration('dry_run'),
        'use_sim_time': LaunchConfiguration('use_sim_time'),
    }
    if stop_signs:
        overrides['speed_limit_topic'] = STOP_LOGIC_SPEED_TOPIC
    # speed:=X (m/s) overrides desired_speed from the yaml without editing or rebuilding
    speed = LaunchConfiguration('speed').perform(context).strip()
    if speed:
        overrides['desired_speed'] = float(speed)
    # look_ahead:=X (m) overrides the pure pursuit lookahead from the yaml
    look_ahead = LaunchConfiguration('look_ahead').perform(context).strip()
    if look_ahead:
        overrides['look_ahead'] = float(look_ahead)
    return [Node(
        package='gem_lane_control',
        executable='lane_pure_pursuit',
        name='lane_pure_pursuit',
        output='screen',
        parameters=[config_path, overrides],
    )]


def generate_launch_description():
    vehicle_env = os.environ.get('VEHICLE_NAME', 'e2')
    config_path = os.path.join(
        get_package_share_directory('gem_lane_control'), 'config', vehicle_env + '_lane_pp.yaml')

    dry_run = LaunchConfiguration('dry_run')
    use_sim_time = LaunchConfiguration('use_sim_time')
    detector = LaunchConfiguration('detector')
    stop_signs = LaunchConfiguration('stop_signs')

    lane_detection = IncludeLaunchDescription(
        _launch_file('gem_lane_detection', 'lane_detection.launch.py'),
        launch_arguments={'detector': detector, 'use_sim_time': use_sim_time}.items(),
    )
    sign_detection = IncludeLaunchDescription(
        _launch_file('gem_pedestrian_sign_detection', 'pedestrian_sign_detection.launch.py'),
        launch_arguments={'use_sim_time': use_sim_time}.items(),
        condition=IfCondition(stop_signs),
    )
    stop_logic = IncludeLaunchDescription(
        _launch_file('gem_stop_logic', 'stop_logic.launch.py'),
        # the stop logic caps the speed at its cruise speed: speed:=X sets both
        launch_arguments={'use_sim_time': use_sim_time,
                          'cruise_speed': LaunchConfiguration('speed')}.items(),
        condition=IfCondition(stop_signs),
    )

    return LaunchDescription([
        DeclareLaunchArgument('dry_run', default_value='false',
                              description='compute commands only, never command PACMod'),
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        DeclareLaunchArgument('detector', default_value='classical', description='classical | enet'),
        DeclareLaunchArgument('stop_signs', default_value='true',
                              description='true: stop at stop signs (YOLO detector + gem_stop_logic); '
                                          'false: lane following only'),
        DeclareLaunchArgument('look_ahead', default_value='',
                              description="pure pursuit lookahead (m); '' = look_ahead from the yaml"),
        DeclareLaunchArgument('speed', default_value='',
                              description="cruise speed (m/s) for the controller and the stop logic; "
                                          "'' = desired_speed / cruise_speed_mps from the yamls"),
        lane_detection,
        sign_detection,
        stop_logic,
        OpaqueFunction(function=_controller, args=[config_path]),
        # joystick brake passthrough, same as gem_gnss_control's pure_pursuit.launch.py
        Node(package='joy', executable='joy_node', name='joy_node', output='screen',
             condition=UnlessCondition(dry_run)),
        Node(package='gem_gnss_control', executable='joystick_command', name='joystick_command',
             output='screen', condition=UnlessCondition(dry_run)),
    ])
