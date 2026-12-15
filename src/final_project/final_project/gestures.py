"""Gesture waypoints for the teach phase.

MediaPipe Hands gives 21 landmarks per hand. A finger is extended when its
tip is farther from the wrist than its middle (PIP) joint. All four fingers
extended = open palm, none = closed fist (the thumb is ignored). A gesture
has to be held for hold_sec before it counts, and the hand has to change
before the same gesture can fire again.

Open palm: look up the robot's pose in the map frame, give it the next label,
           write the waypoint file, beep once.
Closed fist: save the end pose (used as the initial pose in the repeat phase),
             publish /teach_done, save the map, beep twice.
"""
import math
import os
import subprocess
import time

import mediapipe as mp
import numpy as np
import rclpy
import yaml
from builtin_interfaces.msg import Duration
from cv_bridge import CvBridge
from irobot_create_msgs.msg import AudioNote, AudioNoteVector
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CompressedImage, Image
from std_msgs.msg import Bool
from tf2_ros import Buffer, TransformListener

WRIST = 0
TIPS = (8, 12, 16, 20)  # index, middle, ring, little
PIPS = (6, 10, 14, 18)


def classify(lm):
    """lm: 21 (x, y) points -> 'palm', 'fist' or None."""
    def far(i):
        return math.dist(lm[i], lm[WRIST])
    extended = [far(t) > far(p) for t, p in zip(TIPS, PIPS)]
    if all(extended):
        return 'palm'
    if not any(extended):
        return 'fist'
    return None


class Hold:
    """Fires a gesture once after it has been seen continuously for sec seconds."""

    def __init__(self, sec):
        self.sec = sec
        self.current = None
        self.since = 0.0
        self.fired = False

    def update(self, gesture, t):
        if gesture != self.current:
            self.current, self.since, self.fired = gesture, t, False
            return None
        if gesture and not self.fired and t - self.since >= self.sec:
            self.fired = True
            return gesture
        return None


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class Gestures(Node):
    def __init__(self):
        super().__init__('gestures')
        p = self.declare_parameter
        image_topic = p('image_topic', '/oakd/rgb/preview/image_raw').value
        self.labels = list(p('labels', ['elevator', 'lab_door', 'vending_machine', 'stairs']).value)
        self.hold = Hold(p('hold_sec', 1.0).value)
        out_dir = os.path.expanduser(p('out_dir', '~/teach').value)
        model = os.path.expanduser(p('hand_model', '~/models/hand_landmarker.task').value)
        if not os.path.isfile(model):
            raise SystemExit(f'Hand model not found at {model}. Download it: see README, '
                             'Final Project > Setup.')
        os.makedirs(out_dir, exist_ok=True)
        self.wp_file = os.path.join(out_dir, 'waypoints.yaml')
        self.map_prefix = os.path.join(out_dir, 'floor1')

        vision = mp.tasks.vision
        self.hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=model),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
        ))
        self.bridge = CvBridge()
        self.last_ts = 0
        self.data = {'waypoints': [], 'end_pose': None}
        self.done = False

        self.tf = Buffer()
        self.tf_listener = TransformListener(self.tf, self)
        self.audio = self.create_publisher(AudioNoteVector, '/cmd_audio', 10)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.done_pub = self.create_publisher(Bool, '/teach_done', latched)
        # a .../compressed topic (JPEG) is much lighter over WiFi than raw frames
        self.compressed = image_topic.endswith('/compressed')
        self.create_subscription(CompressedImage if self.compressed else Image, image_topic,
                                 self.on_image, qos_profile_sensor_data)
        self.get_logger().info(f'Palm = waypoint, fist = done. Saving to {out_dir}')

    def on_image(self, msg):
        if self.done:
            return
        if self.compressed:
            rgb = self.bridge.compressed_imgmsg_to_cv2(msg, 'rgb8')
        else:
            rgb = self.bridge.imgmsg_to_cv2(msg, 'rgb8')
        rgb = np.ascontiguousarray(rgb)
        ts = max(int(time.monotonic() * 1000), self.last_ts + 1)
        self.last_ts = ts
        result = self.hands.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
        gesture = None
        for hand in result.hand_landmarks:
            gesture = classify([(l.x, l.y) for l in hand]) or gesture
        fired = self.hold.update(gesture, time.monotonic())
        if fired == 'palm':
            self.mark()
        elif fired == 'fist':
            self.finish()

    def robot_pose(self):
        try:
            t = self.tf.lookup_transform('map', 'base_link', Time()).transform
        except Exception as e:  # tf2 raises several types; any of them means "no pose yet"
            self.get_logger().warn(f'No map -> base_link transform: {e}')
            return None
        return {'x': t.translation.x, 'y': t.translation.y, 'yaw': yaw_of(t.rotation)}

    def mark(self):
        pose = self.robot_pose()
        if pose is None:
            return
        n = len(self.data['waypoints'])
        label = self.labels[n] if n < len(self.labels) else f'waypoint_{n + 1}'
        self.data['waypoints'].append({'label': label, **pose})
        self.write()
        self.beep(1)
        self.get_logger().info(f'Waypoint {label}: x={pose["x"]:.2f} y={pose["y"]:.2f}')

    def finish(self):
        self.data['end_pose'] = self.robot_pose()
        self.write()
        self.done = True
        self.done_pub.publish(Bool(data=True))
        self.beep(2)
        # Popen, not run: keep spinning while the map saver waits for /map.
        subprocess.Popen(['ros2', 'run', 'nav2_map_server', 'map_saver_cli', '-f', self.map_prefix,
                          '--ros-args', '-p', 'map_subscribe_transient_local:=true'])
        self.get_logger().info(f'Teach done. Map -> {self.map_prefix}.yaml, waypoints -> {self.wp_file}')

    def write(self):
        with open(self.wp_file, 'w') as f:
            yaml.safe_dump(self.data, f, sort_keys=False)

    def beep(self, count):
        # one high note = waypoint, high-low = done
        notes = [AudioNote(frequency=f, max_runtime=Duration(nanosec=200_000_000))
                 for f in (880, 440)[:count]]
        self.audio.publish(AudioNoteVector(notes=notes, append=False))


def main():
    rclpy.init()
    node = Gestures()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()
