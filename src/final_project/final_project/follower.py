"""Follow the leader at about 1 m.

MediaPipe Pose finds the leader in the camera image and gives their bearing
(left/right of centre). The lidar ray in that direction gives the distance.
A proportional controller turns those into /cmd_vel. If the leader has not
been seen for lost_sec, the robot rotates slowly towards where they were last
seen. Once /teach_done is True the robot stops for good.

The leader's position (in the lidar frame) is published on /leader so the
leader_filter node can cut them out of the scan before SLAM sees it.
"""
import math
import os
import time

import mediapipe as mp
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import PointStamped, Twist
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import Image, LaserScan
from std_msgs.msg import Bool

# Pose landmarks used for the bearing: both shoulders and both hips.
TORSO = (11, 12, 23, 24)


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def image_bearing(x_norm, hfov):
    """Normalised image x (0 = left edge, 1 = right edge) -> bearing in rad, left positive."""
    return (0.5 - x_norm) * hfov


def range_at(ranges, angle_min, angle_inc, range_min, range_max, bearing, lidar_yaw, window):
    """Closest valid lidar return within +-window of a base-frame bearing.

    Returns (range, lidar-frame angle) or None. lidar_yaw is the lidar's yaw
    in base_link (pi/2 on our TurtleBot 4, see project6).
    """
    target = bearing - lidar_yaw
    best = None
    for k, d in enumerate(ranges):
        theta = angle_min + k * angle_inc
        if abs(wrap(theta - target)) <= window and range_min <= d <= range_max:
            if best is None or d < best[0]:
                best = (d, theta)
    return best


def follow_cmd(dist, bearing, target, k_lin, k_ang, max_lin, max_ang):
    """P-controller: (linear, angular). Never backs up."""
    return (clamp(k_lin * (dist - target), 0.0, max_lin),
            clamp(k_ang * bearing, -max_ang, max_ang))


class Follower(Node):
    def __init__(self):
        super().__init__('follower')
        p = self.declare_parameter
        self.image_topic = p('image_topic', '/oakd/rgb/preview/image_raw').value
        # dev-note: calibration knobs, tune on the real robot
        self.hfov = math.radians(p('camera_hfov_deg', 69.0).value)
        self.lidar_yaw = p('lidar_yaw', math.pi / 2).value
        self.window = math.radians(p('window_deg', 5.0).value)
        self.target = p('target_dist', 1.0).value
        self.k_lin = p('k_lin', 0.6).value
        self.k_ang = p('k_ang', 1.2).value
        self.max_lin = p('max_lin', 0.3).value
        self.max_ang = p('max_ang', 1.0).value
        self.search_ang = p('search_ang', 0.4).value
        self.lost_sec = p('lost_sec', 1.0).value
        model = os.path.expanduser(p('pose_model', '~/models/pose_landmarker_lite.task').value)
        if not os.path.isfile(model):
            raise SystemExit(f'Pose model not found at {model}. Download it: see README, '
                             'Final Project > Setup.')

        vision = mp.tasks.vision
        self.pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=model),
            running_mode=vision.RunningMode.VIDEO,
        ))
        self.bridge = CvBridge()
        self.last_ts = 0

        self.bearing = None  # last bearing from the camera
        self.seen_at = 0.0  # time.monotonic() of the last detection
        self.last_bearing = 0.0
        self.scan = None
        self.done = False

        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.leader_pub = self.create_publisher(PointStamped, '/leader', 10)
        self.create_subscription(Image, self.image_topic, self.on_image, qos_profile_sensor_data)
        self.create_subscription(LaserScan, '/scan', self.on_scan, qos_profile_sensor_data)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(Bool, '/teach_done', self.on_done, latched)
        self.create_timer(0.1, self.step)
        self.get_logger().info(f'Following, camera {self.image_topic}')

    def on_image(self, msg):
        rgb = np.ascontiguousarray(self.bridge.imgmsg_to_cv2(msg, 'rgb8'))
        ts = max(int(time.monotonic() * 1000), self.last_ts + 1)  # must increase
        self.last_ts = ts
        result = self.pose.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
        if result.pose_landmarks:
            lm = result.pose_landmarks[0]
            x = sum(lm[i].x for i in TORSO) / len(TORSO)
            self.bearing = image_bearing(x, self.hfov)
            self.seen_at = time.monotonic()

    def on_scan(self, msg):
        self.scan = msg

    def on_done(self, msg):
        if msg.data and not self.done:
            self.done = True
            self.cmd_pub.publish(Twist())
            self.get_logger().info('Teach done, stopped.')

    def step(self):
        if self.done or self.scan is None:
            return
        cmd = Twist()
        age = time.monotonic() - self.seen_at
        hit = None
        if age < 0.3:
            s = self.scan
            hit = range_at(s.ranges, s.angle_min, s.angle_increment, s.range_min, s.range_max,
                           self.bearing, self.lidar_yaw, self.window)
        if hit:
            d, theta = hit
            self.last_bearing = self.bearing
            cmd.linear.x, cmd.angular.z = follow_cmd(d, self.bearing, self.target, self.k_lin,
                                                     self.k_ang, self.max_lin, self.max_ang)
            pt = PointStamped()
            pt.header = self.scan.header
            pt.point.x, pt.point.y = d * math.cos(theta), d * math.sin(theta)
            self.leader_pub.publish(pt)
        elif age > self.lost_sec:
            # search: turn slowly towards the side the leader was last seen on
            cmd.angular.z = math.copysign(self.search_ang, self.last_bearing)
        # else: briefly lost, stand still
        self.cmd_pub.publish(cmd)


def main():
    rclpy.init()
    node = Follower()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.cmd_pub.publish(Twist())
    node.destroy_node()
    rclpy.try_shutdown()
