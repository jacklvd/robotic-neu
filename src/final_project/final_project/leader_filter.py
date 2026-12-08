"""Cut the leader out of the scan before SLAM sees it (stretch goal).

Republishes /scan as /scan_filtered with every return within radius of the
leader (from the follower's /leader, in the lidar frame) set to inf. With
radius 0, or no recent leader, the scan passes through unchanged, so SLAM can
always read /scan_filtered.
"""
import math
import time

import rclpy
from geometry_msgs.msg import PointStamped
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan


def filter_ranges(ranges, angle_min, angle_inc, lx, ly, radius):
    out = list(ranges)
    for k, d in enumerate(out):
        if math.isfinite(d):
            theta = angle_min + k * angle_inc
            if math.hypot(d * math.cos(theta) - lx, d * math.sin(theta) - ly) < radius:
                out[k] = math.inf
    return out


class LeaderFilter(Node):
    def __init__(self):
        super().__init__('leader_filter')
        self.radius = self.declare_parameter('radius', 0.4).value
        self.max_age = self.declare_parameter('max_age', 0.5).value
        self.leader = None
        self.leader_at = 0.0
        self.pub = self.create_publisher(LaserScan, '/scan_filtered', qos_profile_sensor_data)
        self.create_subscription(LaserScan, '/scan', self.on_scan, qos_profile_sensor_data)
        self.create_subscription(PointStamped, '/leader', self.on_leader, 10)
        self.get_logger().info(f'Leader filter radius {self.radius} m')

    def on_leader(self, msg):
        self.leader, self.leader_at = msg, time.monotonic()

    def on_scan(self, msg):
        fresh = self.leader is not None and time.monotonic() - self.leader_at < self.max_age
        if self.radius > 0 and fresh and self.leader.header.frame_id == msg.header.frame_id:
            msg.ranges = filter_ranges(msg.ranges, msg.angle_min, msg.angle_increment,
                                       self.leader.point.x, self.leader.point.y, self.radius)
        self.pub.publish(msg)


def main():
    rclpy.init()
    node = LeaderFilter()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()
