"""Project 9: find three coloured traffic cones, then drive to the one asked for.

Our cones are shorter than the lidar (19 cm up), so the lidar sees over them.
Distances come from the camera instead: the camera is level and CAMERA_HEIGHT
above the floor, so the image row where a cone's base meets the floor gives how
far away that point is (the floor-plane, or "ground plane", method).

Task 1: the robot turns 360 degrees in STEP_DEG steps. After each step it
grabs a camera frame and looks for each colour in COLORS. For every colour it
keeps the sighting closest to the image centre and works out from it where the
cone is. Each cone's position is stored in the odometry frame.

Task 2: in a loop, you type a colour. The robot turns towards that cone (or
searches for it), centres it in the camera and measures it from its base,
then drives to APPROACH_MARGIN short of it. Closer than about 50 cm the camera
cannot see the cone's base, so the last part uses the cone's tip, which stays
in view: from the far measurement the program works out how far the tip is
below the camera and how wide the cone is at the bottom, and with those the
tip's image row gives the distance. The robot stops when the cone's nearest
edge is STOP_GAP (about an inch) from the front of the bumper.

Usage:
  python3 cones.py                 Task 1 then Task 2
  python3 cones.py look            save a camera frame and colour masks (for tuning COLORS),
                                   and print how far away each cone looks
  --image-topic TOPIC              camera topic (default /oakd/rgb/preview/image_raw);
                                   a topic ending in /compressed uses much less Wi-Fi
"""
import json
import math
import os
import sys
import time

import cv2
import numpy as np

# The cone colours we might use, as HSV ranges (OpenCV: H 0-179, S and V 0-255).
# Only three cones are out at a time; colours with no cone are reported NOT FOUND.
# Change these to match your cones; tune them with `python3 cones.py look`.
# A colour can have several ranges, which red needs because its hue wraps round 0.
# The hue ranges do not overlap, so one pixel counts for at most one colour.
COLORS = {
    'red': [((0, 120, 70), (4, 255, 255)), ((165, 120, 70), (179, 255, 255))],
    'orange': [((5, 120, 120), (18, 255, 255))],
    'yellow': [((19, 100, 100), (35, 255, 255))],
    'green': [((40, 80, 60), (85, 255, 255))],
    'blue': [((95, 120, 60), (125, 255, 255))],
    'purple': [((126, 60, 40), (164, 255, 255))],
}
# dev-note: neighbouring colours (red/orange, orange/yellow, blue/purple) can both
# match parts of one cone under uneven light. Two colours whose cones lie within
# this angle of each other are taken to be one cone, named by the bigger blob.
SAME_CONE_DEG = 10.0
MIN_AREA = 150  # pixels; smaller blobs are ignored as noise
MAX_CONE_DIST = 2.5  # m; a blob whose base would be further away (or above the floor) is not a cone
IMAGE_TOPIC = '/oakd/rgb/preview/image_raw'
# dev-note: /oakd/rgb/preview/camera_info describes the whole 16:9 picture squeezed into
# 250x250, but the preview is really a square cut from the middle of it. So the true
# focal length is 16/9 times the reported one (checked on our robot: turning 10.7 degrees
# moved a cone 62 pixels, which needs fx of about 360, not 201), and the image centre's
# offset grows by the same factor. The field of view is about 39 degrees, not 64.
PREVIEW_CROP = 16 / 9
# Camera intrinsics (pixels) of the 250x250 preview, corrected as above. They are read
# from camera_info at start-up; these are used if it does not arrive.
CAMERA_K = (357.6, 357.4, 120.4, 128.1)  # fx, fy, cx, cy
# base_link -> oakd_rgb_camera_frame on our Turtlebot 4 (from /tf_static): the camera
# is level, on the centre line, 6 cm behind the robot's centre and 24.4 cm up.
CAMERA_X = -0.060
CAMERA_HEIGHT = 0.244
# dev-note: if the bottom of your cones is not the colour (e.g. a black base), set this
# to the height of the coloured part's lower edge above the floor.
BASE_HEIGHT = 0.0
STEP_DEG = 30.0  # Task 1 turn per step; less than the 39 degree field of view, so no cone is missed
TURN_SPEED = 1.0  # rad/s
DRIVE_SPEED = 0.25  # m/s on the way to a cone (the Create 3 tops out at 0.306)
CREEP_SPEED = 0.08  # m/s for the last stretch
SETTLE_SEC = 0.3  # let the robot and the camera image settle after a move
ALIGN_TOL_DEG = 2.0  # a cone this close to the image centre counts as centred
ROBOT_RADIUS = 0.17  # m, robot centre to the front of the bumper
STOP_GAP = 0.025  # m, about an inch between the bumper and the cone's base
# Stop this far short first, then re-centre and measure again. The camera loses
# sight of the floor closer than about 0.67 m from the robot's centre (a 50 cm gap);
# with the base still in view here, the cone's shape is measured again from closer,
# which makes the last part more accurate. Keep it at 0.5 m or more.
APPROACH_MARGIN = 0.55
# dev-note: the Create 3 will not drive backwards far (it has no cliff sensors at the
# back), so the robot "backs up" by turning round, driving forward and turning back.
BACK_UP = 0.2  # m to back away if a cone is too close to measure and its shape is not known yet
MAX_STEP_FRACTION = 0.5  # on one far-away measurement, drive at most this share of the gap
FINAL_CHECKS = (0.20, 0.06)  # m; on the tip, stop this far short, re-measure, and so on, then finish
# The tip must be at least this many rows from the image centre row to give a distance;
# a cone about as tall as the camera (24 cm) cannot be measured from its tip.
MIN_TIP_ROWS = 8
MEASURE_FRAMES = 5  # the distance is the median over this many frames, to steady it
BUMP_BACK_OFF = 0.03  # m to back away if the bumper touches the cone anyway
HERE = os.path.dirname(os.path.abspath(__file__))
SHAPES_FILE = os.path.join(HERE, 'shapes.json')  # cone shapes from the last Task 1, for `look`


def wrap(a):
    """Wrap an angle in radians to [-pi, pi)."""
    return (a + math.pi) % (2 * math.pi) - math.pi


def find_cone(bgr, color, k=CAMERA_K):
    """Find the largest cone-like blob of a colour.

    Returns (u, v, area, clipped, top, width) or None: u is the blob's centre column,
    v its lowest row (where the base meets the floor), top its highest row (the tip)
    and width its widest extent (the base), all in pixels; clipped is True when the
    blob reaches the bottom edge, so its base is out of view.
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = color_mask(hsv, color)
    h = bgr.shape[0]
    # connected blobs of that colour; label 0 is the background
    n, _, stats, centroids = cv2.connectedComponentsWithStats(mask)
    best = None
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        bw, bh = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
        v = int(stats[i, cv2.CC_STAT_TOP] + bh - 1)
        clipped = v >= h - 2
        if area < MIN_AREA or bh < 0.5 * bw:
            continue  # noise, or a flat strip such as floor tape
        if not clipped and ground_point(centroids[i][0], v, k) is None:
            continue  # base above the floor or too far away: furniture or the wall behind
        if best is None or area > best[2]:
            best = (float(centroids[i][0]), v, area, clipped,
                    int(stats[i, cv2.CC_STAT_TOP]), int(bw))
    return best


def ground_point(u, v, k=CAMERA_K):
    """The floor point seen at pixel (u, v), as (x, y) metres in base_link, or None.

    The camera is level, so a floor point Z metres ahead appears fy * h / Z rows below
    the image centre row cy, where h is the camera's height above that point.
    """
    fx, fy, cx, cy = k
    if v <= cy:
        return None  # at or above the horizon: not on the floor
    z = fy * (CAMERA_HEIGHT - BASE_HEIGHT) / (v - cy)  # metres ahead of the camera
    if z > MAX_CONE_DIST:
        return None
    # right of centre in the image is to the robot's right, i.e. negative y
    return CAMERA_X + z, -(u - cx) * z / fx


def color_mask(hsv, color):
    """Binary mask of the pixels inside any of a colour's HSV ranges, with specks removed."""
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in COLORS[color]:
        mask |= cv2.inRange(hsv, np.array(lo), np.array(hi))
    # an opening (erode then dilate) removes single-pixel noise
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def merge_same_cone(best, sep=math.radians(SAME_CONE_DEG)):
    """Drop colours seen at the same bearing as a bigger blob of another colour.

    best maps colour -> (|offset|, bearing, area); returns the colours kept, biggest first.
    """
    kept = []
    for color in sorted(best, key=lambda c: -best[c][2]):
        if all(abs(wrap(best[color][1] - best[k][1])) > sep for k in kept):
            kept.append(color)
    return kept


def pixel_bearing(u, k=CAMERA_K):
    """Angle (radians, positive = left) from the camera axis to image column u (pixels)."""
    fx, _, cx, _ = k
    # right of centre is a turn to the right, i.e. a negative angle
    return math.atan2(cx - u, fx)


def cone_shape(base_xy, top, width, k=CAMERA_K):
    """From a sighting with the base in view, the cone's (tip drop, bottom radius) in metres.

    tip drop is how far the tip is below the camera (negative if the cone is taller than
    the camera); bottom radius is half the cone's widest width, at the floor.
    """
    fx, fy, _, cy = k
    z_base = base_xy[0] - CAMERA_X  # camera to the near edge of the base
    radius = width * z_base / fx / 2
    # the tip is above the cone's centre, one radius beyond the near edge
    return (z_base + radius) * (top - cy) / fy, radius


def tip_gap(top, drop, radius, k=CAMERA_K):
    """Gap (m) between the bumper and the cone's nearest edge, from the tip's image row, or None.

    None when the tip is too close to the image centre row to give a distance.
    """
    _, fy, _, cy = k
    if abs(top - cy) < MIN_TIP_ROWS or (top - cy) * drop <= 0:
        return None
    z_tip = fy * drop / (top - cy)  # camera to the cone's centre line
    return z_tip + CAMERA_X - radius - ROBOT_RADIUS


def approach_distance(base_xy):
    """How far to drive straight ahead so the bumper stops STOP_GAP from the cone base point base_xy (base_link)."""
    # centre-to-base distance, less the robot's size and the gap
    return math.hypot(*base_xy) - ROBOT_RADIUS - STOP_GAP


def to_odom(pose, xy):
    """Move a point from base_link into the odom frame, given the robot's odom pose (x, y, yaw)."""
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    return x + c * xy[0] - s * xy[1], y + s * xy[0] + c * xy[1]


def image_to_bgr(msg):
    """Convert a sensor_msgs/Image (bgr8, rgb8 or bgra8) to an OpenCV BGR array, without needing cv_bridge."""
    ch = 4 if msg.encoding in ('bgra8', 'rgba8') else 3
    img = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, :msg.width * ch]
    img = img.reshape(msg.height, msg.width, ch)[:, :, :3]
    return img[:, :, ::-1].copy() if msg.encoding.startswith('rgb') else img.copy()


def run(mode, image_topic):
    """Connect to the robot and run Task 1 and Task 2, or the `look` tuning mode."""
    import rclpy
    from rclpy.action import ActionClient
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from action_msgs.msg import GoalStatus
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import CameraInfo, CompressedImage, Image
    from irobot_create_msgs.action import DriveDistance, RotateAngle
    from irobot_create_msgs.msg import HazardDetection, HazardDetectionVector

    class ConeNode(Node):
        """Keeps the latest odometry and camera frame, and wraps the Create 3 actions."""

        def __init__(self):
            super().__init__('cones')
            self.odom = self.image = self.info = None
            self.image_age = 0.0
            self.k = CAMERA_K
            info_topic = image_topic.rsplit('/', 2 if image_topic.endswith('/compressed') else 1)[0]
            self.create_subscription(CameraInfo, info_topic + '/camera_info',
                                     lambda m: setattr(self, 'info', m), qos_profile_sensor_data)
            self.create_subscription(Odometry, '/odom', lambda m: setattr(self, 'odom', m),
                                     qos_profile_sensor_data)
            self.compressed = image_topic.endswith('/compressed')
            self.create_subscription(CompressedImage if self.compressed else Image, image_topic,
                                     lambda m: setattr(self, 'image', m), qos_profile_sensor_data)
            self.bumped = False  # set when the bumper is pressed; cleared before each final drive
            self.create_subscription(HazardDetectionVector, '/hazard_detection', self.on_hazard,
                                     qos_profile_sensor_data)
            self.drive_client = ActionClient(self, DriveDistance, 'drive_distance')
            self.rotate_client = ActionClient(self, RotateAngle, 'rotate_angle')

        def wait_for(self, attr, timeout=60.0):
            """Throw away the stored message and wait for a new one on that topic."""
            # dev-note: over a weak Wi-Fi link, messages can stop for several seconds, so wait a while
            setattr(self, attr, None)
            start = time.time()
            warned = False
            while getattr(self, attr) is None:
                if not warned and time.time() > start + 5.0:
                    print(f'  waiting for {attr} (weak Wi-Fi?) ...')
                    warned = True
                if time.time() > start + timeout:
                    sys.exit(f'No {attr} message in {timeout:.0f} s. Check the topic (ros2 topic list); '
                             'if the robot was docked: ros2 service call /oakd/start_camera std_srvs/srv/Trigger')
                rclpy.spin_once(self, timeout_sec=0.05)
            return getattr(self, attr)

        def frame(self, skip=True):
            """A camera frame taken after the robot stopped, as a BGR array."""
            # dev-note: skips one frame in case it was captured while the robot was still moving
            if skip:
                self.wait_for('image')
            msg = self.wait_for('image')
            # how old the frame is when we get it (the robot's and laptop's clocks agree to ~0.05 s)
            self.image_age = time.time() - (msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9)
            if self.compressed:
                return cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
            return image_to_bgr(msg)

        def read_intrinsics(self):
            """Use the camera's own calibration if its camera_info arrives within a few seconds."""
            end = time.time() + 5.0
            while self.info is None and time.time() < end:
                rclpy.spin_once(self, timeout_sec=0.05)
            if self.info is None:
                print(f'  no camera_info; using the built-in intrinsics {CAMERA_K}')
                return
            kk = self.info.k
            w, h = self.info.width, self.info.height
            self.k = (kk[0] * PREVIEW_CROP, kk[4] * PREVIEW_CROP,
                      w / 2 + (kk[2] - w / 2) * PREVIEW_CROP, h / 2 + (kk[5] - h / 2) * PREVIEW_CROP)
            print(f'  camera intrinsics fx, fy, cx, cy = {tuple(round(v, 1) for v in self.k)}')

        def on_hazard(self, msg):
            """Note a bumper press."""
            if any(d.type == HazardDetection.BUMP for d in msg.detections):
                self.bumped = True

        def measure(self, color):
            """Medians over MEASURE_FRAMES frames: (base (x, y) in base_link or None, tip row, width).

            Frames where the cone is missed are skipped; base is None when it is out of
            view in most frames. None if fewer than half the frames see the cone.
            """
            seen = []
            for i in range(MEASURE_FRAMES):
                s = self.see(color, skip=(i == 0))  # the robot is still, so only the first frame can be stale
                if s is not None:
                    seen.append(s)
            if len(seen) * 2 < MEASURE_FRAMES:
                return None
            pts = [ground_point(s[0], s[1], self.k) for s in seen if not s[3]]
            base = None
            if len(pts) * 2 > len(seen):
                base = float(np.median([p[0] for p in pts])), float(np.median([p[1] for p in pts]))
            return (base, float(np.median([s[4] for s in seen])),
                    float(np.median([s[5] for s in seen if not s[3]] or [s[5] for s in seen])))

        def see(self, color, skip=True):
            """find_cone on a fresh frame with this camera's intrinsics."""
            return find_cone(self.frame(skip), color, self.k)

        def pose(self):
            """The robot's current odom pose (x, y, yaw)."""
            o = self.wait_for('odom').pose.pose
            q = o.orientation
            return (o.position.x, o.position.y,
                    math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))

        def act(self, client, goal, what, timeout):
            """Send an action goal, wait for it to finish (or cancel it after timeout s), then settle."""
            if not client.wait_for_server(timeout_sec=5.0):
                sys.exit(f'No /{what} action server.')
            send = client.send_goal_async(goal)
            rclpy.spin_until_future_complete(self, send)
            if not send.result().accepted:
                sys.exit(f'{what} goal was rejected.')
            result = send.result().get_result_async()
            rclpy.spin_until_future_complete(self, result, timeout_sec=timeout)
            if not result.done():
                print(f'  WARNING: {what} did not finish in {timeout:.0f} s; cancelling it')
                rclpy.spin_until_future_complete(self, send.result().cancel_goal_async(), timeout_sec=5.0)
            elif result.result().status != GoalStatus.STATUS_SUCCEEDED:
                print(f'  WARNING: {what} did not succeed (status {result.result().status}); '
                      'was a bumper or cliff sensor triggered?')
            time.sleep(SETTLE_SEC)

        def turn(self, angle):
            """Turn in place by angle radians (positive = left)."""
            goal = RotateAngle.Goal()
            goal.angle = float(angle)
            goal.max_rotation_speed = TURN_SPEED
            self.act(self.rotate_client, goal, 'rotate_angle', 10.0 + 3 * abs(angle) / TURN_SPEED)

        def forward(self, d, speed):
            """Drive d metres straight ahead."""
            goal = DriveDistance.Goal()
            goal.distance = float(d)
            goal.max_translation_speed = speed
            self.act(self.drive_client, goal, 'drive_distance', 10.0 + 3 * abs(d) / speed)

        def centre_on(self, color, tries=5):
            """Turn until the cone of a colour is in the middle of the image.

            Returns the last sighting (see find_cone), or None if the cone is not in view.
            """
            seen = None
            for _ in range(tries):
                seen = self.see(color)
                if seen is None:
                    return None
                offset = pixel_bearing(seen[0], self.k)
                if abs(offset) < math.radians(ALIGN_TOL_DEG):
                    return seen
                self.turn(offset)
            return self.see(color)

        def back_away(self, d):
            """Move d metres straight back without reversing: turn round, drive, turn back."""
            self.turn(math.pi)
            self.forward(d, CREEP_SPEED)
            self.turn(-math.pi)

        def search(self, color):
            """Turn round in STEP_DEG steps until the cone of a colour is in view; False if it never is."""
            for _ in range(round(360 / STEP_DEG)):
                if self.see(color) is not None:
                    return True
                self.turn(math.radians(STEP_DEG))
            return False

    def look():
        """Save one camera frame and a mask per colour so the HSV ranges can be tuned."""
        bgr = node.frame()
        cv2.imwrite(os.path.join(HERE, 'look.png'), bgr)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        h, w = hsv.shape[:2]
        print(f'image {w}x{h}, HSV at the centre = {tuple(int(v) for v in hsv[h // 2, w // 2])}')
        for color in COLORS:
            cv2.imwrite(os.path.join(HERE, f'look_{color}.png'), color_mask(hsv, color))
            seen = find_cone(bgr, color, node.k)
            if seen is None:
                print(f'  {color:8} not seen')
            elif seen[3]:
                saved = json.load(open(SHAPES_FILE)) if os.path.exists(SHAPES_FILE) else {}
                gap = tip_gap(seen[4], *saved[color], node.k) if color in saved else None
                if gap is None:
                    print(f'  {color:8} seen, but its base is below the image: too close to measure')
                else:
                    print(f'  {color:8} base below the image; from its tip (row {seen[4]}) and the shape '
                          f'from the last Task 1: {gap * 100:.1f} cm from the bumper')
            else:
                gx, gy = ground_point(seen[0], seen[1], node.k)
                drop, radius = cone_shape((gx, gy), seen[4], seen[5], node.k)
                print(f'  {color:8} column {seen[0]:5.1f}, base row {seen[1]}, area {seen[2]}: '
                      f'base {math.hypot(gx, gy):.3f} m from the robot centre, '
                      f'{math.hypot(gx, gy) - ROBOT_RADIUS:.3f} m from the bumper; '
                      f'cone {radius * 200:.1f} cm wide, tip {drop * 100:.1f} cm below the camera')
        print(f'saved look.png and look_<color>.png in {HERE}')

    def task1():
        """Turn 360 degrees in steps, find each colour's cone and store its odom position."""
        # colour -> (|offset|, odom yaw of the cone's bearing, blob area, odom (x, y) of its base)
        best = {}
        shape_offset = {}  # colour -> |offset| of the sighting its shape came from
        for step in range(round(360 / STEP_DEG)):
            bgr = node.frame()
            pose = node.pose()
            seen_now = []
            for color in COLORS:
                seen = find_cone(bgr, color, node.k)
                if seen is None:
                    continue
                seen_now.append(color)
                offset = pixel_bearing(seen[0], node.k)
                # keep the sighting nearest the image centre, where the bearing is most accurate
                if color not in best or abs(offset) < best[color][0]:
                    if seen[3]:  # base out of view: very close, call it the nearest the camera can see
                        z = 0.6
                        xy = (z * math.cos(offset), z * math.sin(offset))
                    else:
                        xy = ground_point(seen[0], seen[1], node.k)
                    best[color] = (abs(offset), wrap(pose[2] + offset), seen[2], to_odom(pose, xy))
                if not seen[3] and (color not in shape_offset or abs(offset) < shape_offset[color]):
                    # base in view: learn the cone's shape for the close-up part of Task 2
                    shapes[color] = cone_shape(ground_point(seen[0], seen[1], node.k),
                                               seen[4], seen[5], node.k)
                    shape_offset[color] = abs(offset)
            yaw = pose[2]
            print(f'  step {step + 1}: heading {math.degrees(yaw):+.0f} deg, '
                  f'seen {", ".join(seen_now) or "nothing"}')
            node.turn(math.radians(STEP_DEG))

        cones = {}
        x, y, _ = node.pose()
        kept = merge_same_cone(best)
        print('\nCones found:')
        for color in COLORS:
            if color not in best:
                print(f'  {color:8} NOT FOUND')
                continue
            if color not in kept:
                print(f'  {color:8} ignored: same place as a bigger blob of another colour')
                continue
            cones[color] = best[color][3]
            ox, oy = cones[color]
            shape = (f'{shapes[color][1] * 200:.1f} cm wide, tip {shapes[color][0] * 100:.1f} cm below the camera'
                     if color in shapes else 'too close to measure its shape')
            print(f'  {color:8} heading {math.degrees(best[color][1]):+6.1f} deg (odom), '
                  f'{math.hypot(ox - x, oy - y):.2f} m from the robot centre; {shape}')
        with open(SHAPES_FILE, 'w') as f:
            json.dump(shapes, f)
        return cones

    def go_to(color, cones):
        """Turn towards a stored cone, centre it in the camera and drive up to STOP_GAP from it."""
        x, y, yaw = node.pose()
        cx, cy = cones[color]
        node.turn(wrap(math.atan2(cy - y, cx - x) - yaw))
        if node.see(color) is None:
            print(f'  The {color} cone is not where it was; searching')
            if not node.search(color):
                print(f'  Could not find the {color} cone; is it still there?')
                return
        # 1. from the base (in view when far): learn the cone's shape and stop APPROACH_MARGIN short
        seen = node.centre_on(color)
        if seen is not None and seen[3] and color not in shapes:
            print(f'  Too close to measure; backing away {BACK_UP * 100:.0f} cm')
            node.back_away(BACK_UP)
            seen = node.centre_on(color)
        if seen is None:
            print(f'  The {color} cone is not in view; is it still there?')
            return
        if not seen[3]:
            while True:
                m = node.measure(color)
                if m is not None and m[0] is None and color in shapes:
                    break  # closer than it looked: the base is out of view, so carry on from the tip
                if m is None or m[0] is None:
                    print(f'  Could not measure the {color} cone from its base; stopping here.')
                    return
                base, top, width = m
                cones[color] = to_odom(node.pose(), base)  # refresh the stored position
                shapes[color] = cone_shape(base, top, width, node.k)
                gap = approach_distance(base) + STOP_GAP
                d = gap - STOP_GAP - APPROACH_MARGIN
                # far away the base gives only a rough distance, so cover at most
                # MAX_STEP_FRACTION of the gap before measuring again
                last = d <= MAX_STEP_FRACTION * gap
                if not last:
                    d = MAX_STEP_FRACTION * gap
                print(f'  cone base {math.hypot(*base):.3f} m from the robot centre; '
                      f'cone {shapes[color][1] * 200:.1f} cm wide, tip {shapes[color][0] * 100:.1f} cm '
                      f'below the camera; driving {max(d, 0):.3f} m')
                if d > 0.005 and not drive(d, DRIVE_SPEED):
                    return
                if last:
                    break
                if node.centre_on(color) is None:
                    print(f'  The {color} cone is not in view; is it still there?')
                    return
        else:
            print('  Already close (base out of view); using the cone shape from earlier')
        drop, radius = shapes[color]

        # 2. from the tip (always in view): stop FINAL_CHECKS short in turn, then the rest
        for margin in FINAL_CHECKS + (0.0,):
            if node.centre_on(color) is None:
                print(f'  The {color} cone is not in view; is it still there?')
                return
            m = node.measure(color)
            if m is None:
                print(f'  Could not measure the {color} cone; stopping here.')
                return
            if m[0] is not None:
                # base still in view: this closer look gives a better shape
                drop, radius = shapes[color] = cone_shape(m[0], m[1], m[2], node.k)
            gap = tip_gap(m[1], drop, radius, node.k)
            if gap is None:
                print('  The cone\'s tip is level with the camera, so it gives no distance; stopping here.')
                return
            d = gap - STOP_GAP - margin
            print(f'  bumper {gap * 100:.1f} cm from the cone (tip row {m[1]:.0f}, image {node.image_age:.2f} s old), '
                  f'driving {max(d, 0) * 100:.1f} cm')
            if d > 0.005 and not drive(d, CREEP_SPEED):
                return
        print(f'  Stopped at the {color} cone, aiming for {STOP_GAP * 100:.1f} cm from the bumper.')

    def drive(d, speed):
        """Drive d metres; if the bumper touches anything, back off and return False."""
        node.bumped = False
        x0, y0, _ = node.pose()
        node.forward(d, speed)
        x1, y1, _ = node.pose()
        print(f'    asked for {d * 100:.1f} cm, odometry says it drove {math.hypot(x1 - x0, y1 - y0) * 100:.1f} cm')
        if node.bumped:
            # dev-note: if this happens, the distance was measured short; check BASE_HEIGHT and STOP_GAP
            print(f'  The bumper touched the cone; backing away {BUMP_BACK_OFF * 100:.0f} cm.')
            node.back_away(BUMP_BACK_OFF)
            return False
        return True

    shapes = {}  # colour -> (tip drop, bottom radius), from cone_shape
    rclpy.init()
    node = ConeNode()
    try:
        node.read_intrinsics()
        if mode == 'look':
            look()
            return
        print('Task 1: turning 360 degrees to find the cones')
        cones = task1()
        if not cones:
            sys.exit('No cones found. Tune COLORS with: python3 cones.py look')
        print('\nTask 2')
        while True:
            try:
                color = input(f'Cone colour ({", ".join(cones)}) or q to quit> ').strip().lower()
            except (EOFError, KeyboardInterrupt):
                break
            if color == 'q':
                break
            if color not in cones:
                print(f'  Unknown or unfound colour {color!r}.')
                continue
            print(f'  -> going to the {color} cone')
            go_to(color, cones)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


class Tee:
    """Write to the terminal and to a log file at once."""

    def __init__(self, path):
        self.term, self.log = sys.stdout, open(path, 'a', buffering=1)

    def write(self, text):
        self.term.write(text)
        self.log.write(text)

    def flush(self):
        self.term.flush()
        self.log.flush()


def main():
    """Parse the command line and run."""
    args = sys.argv[1:]
    # everything printed also goes to run.log, so a run can be looked at afterwards
    sys.stdout = Tee(os.path.join(HERE, 'run.log'))
    print(f'\n=== {time.strftime("%Y-%m-%d %H:%M:%S")} cones.py {" ".join(args)}')
    topic = IMAGE_TOPIC
    if '--image-topic' in args:
        i = args.index('--image-topic')
        if i + 1 >= len(args):
            sys.exit('--image-topic needs a topic name.')
        topic = args[i + 1]
        del args[i:i + 2]
    mode = args[0] if args else 'run'
    if mode not in ('run', 'look'):
        sys.exit(__doc__)
    run(mode, topic)


if __name__ == '__main__':
    main()
