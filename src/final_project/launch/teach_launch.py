"""Teach phase: SLAM + leader filter + follower + gesture waypoints.

  ros2 launch final_project teach_launch.py               # leader filtered out of the scan
  ros2 launch final_project teach_launch.py filter:=0.0   # no filter, for the before/after map
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    slam = IncludeLaunchDescription(
        PathJoinSubstitution([FindPackageShare('slam_toolbox'), 'launch', 'online_async_launch.py']),
        launch_arguments={
            'slam_params_file': PathJoinSubstitution(
                [FindPackageShare('final_project'), 'config', 'slam.yaml']),
        }.items(),
    )

    def node(name, params=()):
        return Node(package='final_project', executable=name, name=name, output='screen',
                    emulate_tty=True, parameters=list(params))

    return LaunchDescription([
        DeclareLaunchArgument('filter', default_value='0.4',
                              description='Leader filter radius in m, 0 to disable'),
        DeclareLaunchArgument('out_dir', default_value='~/teach',
                              description='Where the waypoints and map are saved'),
        slam,
        node('leader_filter', [{'radius': LaunchConfiguration('filter')}]),
        node('follower'),
        node('gestures', [{'out_dir': LaunchConfiguration('out_dir')}]),
    ])
