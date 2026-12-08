"""Repeat phase: pick a taught waypoint from a menu and let Nav2 drive there.

Run after the TurtleBot 4 localization (AMCL, with the saved map) and Nav2
launches are up. The robot has not moved since the closed fist, so the end
pose saved in the waypoint file is used as AMCL's initial pose.

Usage:  ros2 run final_project repeat [path/to/waypoints.yaml]   (default ~/teach/waypoints.yaml)
"""
import math
import os
import sys

import rclpy
import yaml
from geometry_msgs.msg import PoseStamped
from nav2_simple_commander.robot_navigator import BasicNavigator, TaskResult


def to_pose(nav, wp):
    p = PoseStamped()
    p.header.frame_id = 'map'
    p.header.stamp = nav.get_clock().now().to_msg()
    p.pose.position.x, p.pose.position.y = wp['x'], wp['y']
    p.pose.orientation.z = math.sin(wp['yaw'] / 2)
    p.pose.orientation.w = math.cos(wp['yaw'] / 2)
    return p


def main():
    path = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else '~/teach/waypoints.yaml')
    with open(path) as f:
        data = yaml.safe_load(f)
    waypoints = data['waypoints']
    if not waypoints:
        sys.exit(f'No waypoints in {path}')

    rclpy.init()
    nav = BasicNavigator()
    if data.get('end_pose'):
        nav.setInitialPose(to_pose(nav, data['end_pose']))
    else:
        print('No end pose saved: set the initial pose in RViz (2D Pose Estimate).')
    nav.waitUntilNav2Active()

    while True:
        print()
        for i, wp in enumerate(waypoints, 1):
            print(f'  {i}. {wp["label"]}')
        choice = input('Waypoint number (q to quit): ').strip()
        if choice == 'q':
            break
        if not choice.isdigit() or not 1 <= int(choice) <= len(waypoints):
            print('Not on the list.')
            continue
        wp = waypoints[int(choice) - 1]
        print(f'Going to {wp["label"]} ...')
        nav.goToPose(to_pose(nav, wp))
        while not nav.isTaskComplete():  # spins for 100 ms per call
            pass
        result = nav.getResult()
        print({TaskResult.SUCCEEDED: 'Arrived.', TaskResult.CANCELED: 'Canceled.'}.get(result, 'Failed.'))

    rclpy.shutdown()
