# robotic-neu

ROS 2 (Jazzy) workspace.

## Build

```
cd ~/robotic-neu
colcon build
source install/setup.bash
```

`day3pkg` depends on the generated action in `day3_interfaces`, so build
`day3_interfaces` first if you build packages one at a time:

```
colcon build --packages-select day3_interfaces day3pkg
source install/setup.bash
```

## Projects

<details>
<summary><b>day2pkg — driving over /cmd_vel</b></summary>

```
ros2 run day2pkg node1 --ros-args -p test:=D
```

Tests: `D`, `straight`, `spin`, `halfcircle`, `circle`.
`-p distance:=0.5` sets the distance for the `straight` test.

</details>

<details>
<summary><b>day3pkg — driving a given distance through an Action</b></summary>

The `Drive` action (`day3_interfaces/action/Drive`) carries a distance in
metres and an angle in degrees. One of the two must be 0; a request with both
non-zero, or with either one negative, is rejected. The feedback and the
response are both empty for now.

Two nodes talk over it:

- **Executive Node** (`executive`) — the action client and the user interface.
- **Driving Node** (`driving`) — the action server, which publishes the
  `cmd_vel` messages. A move uses only `linear.x`, a turn only `angular.z`,
  and either one ends with a stop message.

#### Run both with the launch file (Task 4)

```
ros2 launch day3pkg drive_launch.py
```

`ros2 launch` does not hand its nodes a terminal to read from, so the
Executive Node gets its own window. The launch file picks whatever terminal is
installed (xterm, terminator, gnome-terminal or konsole); to choose one
yourself, or to skip the window and start the Executive Node by hand:

```
ros2 launch day3pkg drive_launch.py terminal:=xterm
ros2 launch day3pkg drive_launch.py terminal:=none   # then: ros2 run day3pkg executive
```

#### Executive Node commands

```
m <meters>          move forward, e.g.  m 0.5
t <degrees>         turn,         e.g.  t 90
b <meters> <deg>    send BOTH values (should be rejected, for testing)
8                   drive a figure-8        (extra credit A)
p                   drive a letter P        (extra credit A)
q                   quit
```

#### Cancelling a command (extra credit B)

With both nodes running, start a long move (`m 2`) and then, in another
terminal:

```
./src/day3pkg/cancel_goal.sh
```

The robot stops, the Driving Node reports the goal as canceled, and the
Executive Node prints `Canceled.` and returns to its prompt.

</details>

<details>
<summary><b>Project 5 — odometry accuracy</b></summary>

The scripts in `src/project5` are plain Python, not a colcon package. Source
the workspace first so `day3_interfaces` can be imported, and start the
Driving Node for Tasks 2 and 3 (Task 4 uses the robot's own
`drive_distance` action and does not need it):

```
source install/setup.bash
ros2 run day3pkg driving          # in its own terminal, for Tasks 2 and 3
cd src/project5
```

Each run of `record_run.py` reads `/odom`, drives, waits for the robot to
settle, reads `/odom` again and prints both poses, the odometry distance and
the heading change. Nothing is written to disk; copy the numbers, together
with the ruler measurement, into the task's CSV file.

```
python3 record_run.py           # Task 2: 1 m forward with our Drive action
python3 record_run.py circle    # Task 3: left circle, 0.5 m radius
python3 record_run.py dd        # Task 4: 1 m with the built-in DriveDistance
```

Error table, mean and standard deviation (actual vs. odometry) for the 1 m
runs:

```
python3 stats.py task2.csv
python3 stats.py task4.csv
```

</details>

<details>
<summary><b>Project 6 — lidar occupancy grid</b></summary>

`src/project6/occupancy_grid.py` builds a 200 x 200 grid of 5 cm cells
(10 m x 10 m) from `/scan`, using log-odds and Bresenham ray casting. It needs
`numpy`, `opencv-python` (`cv2`) and, for a saved scan, `pyyaml`. Grid images
are saved as PNG files next to the script; add `--show` to also open each one
in a window (press any key to close it).

```
source install/setup.bash
cd src/project6
```

#### Task 1 — one scan

```
python3 occupancy_grid.py file scan_sample.txt   # offline, from a saved scan -> grid_from_file.png
python3 occupancy_grid.py scan                   # one live scan             -> grid_scan.png
```

To save a new scan (without `--full-length`, `ros2` cuts the ranges list off
after 128 values):

```
ros2 topic echo --once --full-length /scan > scan_sample.txt
```

#### Task 2 — update while driving

```
python3 occupancy_grid.py drive
```

The robot drives 1 m at 0.1 m/s with `DriveDistance` and the grid is updated
every 0.1 m, saving `grid_0.0m.png`, `grid_0.5m.png` and `grid_1.0m.png`.

If no `/scan` message arrives, start the lidar motor:

```
ros2 service call /start_motor std_srvs/srv/Empty
```

</details>

<details>
<summary><b>Final Project — teach and repeat</b></summary>

`src/final_project` is a colcon package with four nodes:

- **follower** — MediaPipe Pose gives the leader's bearing, the lidar gives
  the distance; a P-controller holds 1 m at up to 0.3 m/s. Lost for more than
  1 s → rotates slowly toward where the leader was last seen.
- **gestures** — MediaPipe Hands. Open palm held 1 s → saves the robot's
  `map` pose as the next label, one beep. Closed fist held 1 s → stops the
  follower, saves the map, two beeps.
- **leader_filter** — republishes `/scan` as `/scan_filtered` with points
  within 0.4 m of the leader removed. SLAM reads `/scan_filtered`.
- **repeat** — menu of waypoints; sends the chosen one to Nav2.

#### Setup (once, on the machine that runs the nodes)

Install MediaPipe. Pin it to a version that works with numpy 1.x: a plain
`pip install mediapipe` upgrades numpy to 2.x, and that breaks ROS's
`cv_bridge`.

```
pip install --user --break-system-packages "mediapipe==0.10.21" "numpy<2" "opencv-contrib-python<4.11"
```

Download the two models (the nodes look in `~/models/` by default):

```
mkdir -p ~/models && cd ~/models
wget https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task
wget https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
```

Build the package (use your workspace folder if it isn't `~/robotic-neu`):

```
cd ~/robotic-neu
source /opt/ros/jazzy/setup.bash
colcon build --packages-select final_project
```

Run `source ~/robotic-neu/install/setup.bash` in **every new terminal**.
Without it you get `Package 'final_project' not found`.

#### Check it works

1. Unit tests (no robot needed, but ROS must be sourced):
   ```
   cd ~/robotic-neu/src/final_project && python3 -m pytest test
   ```
2. Pick the robot (`b`, `c` or `f`; this sets the discovery server) and check
   its topics reach this machine:
   ```
   source ~/robotic-neu/select_robot.bash f
   ros2 topic list --no-daemon --spin-time 5
   ros2 topic hz /scan
   ros2 topic hz /oakd/rgb/preview/image_raw
   ```
3. Undock the robot (`ros2 action send_goal /undock irobot_create_msgs/action/Undock {}`) and give it room to drive.

#### Teach

```
ros2 launch final_project teach_launch.py               # leader filtered out
ros2 launch final_project teach_launch.py filter:=0.0   # no filter (before/after comparison)
ros2 launch turtlebot4_viz view_robot.launch.py         # RViz, to watch the map grow
```

If the robot's camera runs in `Stereo` mode (no `/oakd/rgb/preview/image_raw`
publisher; check with `ros2 topic info /oakd/rgb/preview/image_raw`), use the
left grayscale camera instead. Robot F is set up this way. Use its
`/compressed` (JPEG) stream: raw 1280×720 frames don't get through WiFi, and
the follower then sees nothing (it stands still and warns `No images`).

```
source ~/robotic-neu/select_robot.bash f
ros2 launch final_project teach_launch.py image_topic:=/oakd/left/image_raw/compressed hfov:=78
```

Any `image_topic` ending in `/compressed` is read as a JPEG `CompressedImage`.

After launching, all four processes (`async_slam_toolbox_node`,
`leader_filter`, `follower`, `gestures`) should stay up. If `follower` or
`gestures` prints a traceback and "process has died", read the last line: it
is either a missing Python module (see Setup) or a missing model file.

Stand 1–2 m in front of the camera, facing it, with your upper body in view,
and walk. The robot holds 1 m behind you.

Gestures (hold each for 1 s, facing the camera):

- **Open palm** → saves the robot's current pose as the next waypoint, one beep.
- **Closed fist** → stops the follower, saves the map, two beeps. This ends the teach.

Waypoint labels, in order: `elevator`, `lab_door`, `vending_machine`,
`stairs` (change the `labels` parameter of `gestures`). Everything is saved to
`~/teach/`: `waypoints.yaml`, `floor1.yaml`, `floor1.pgm`.

#### Repeat

Don't move the robot after the fist: its end pose is used as the initial pose.
Stop the teach launch (Ctrl+C), then in three terminals:

```
ros2 launch turtlebot4_navigation localization.launch.py map:=$HOME/teach/floor1.yaml
ros2 launch turtlebot4_navigation nav2.launch.py
ros2 run final_project repeat                           # pick a waypoint number
```

#### Troubleshooting: the robot doesn't follow

Check each step in a second (sourced) terminal:

| Command | If nothing comes out |
|---|---|
| `ros2 topic hz /oakd/rgb/preview/image_raw` | Camera topic has another name (set `image_topic`) or doesn't reach this machine |
| `ros2 topic echo /leader` | The camera works but you aren't detected: face the camera, step back so your upper body is in view |
| `ros2 topic echo /cmd_vel` | The follower isn't running: look for its traceback in the launch output |

If `/cmd_vel` has messages but the robot still doesn't move, the problem is on
the robot side (still docked, or `/cmd_vel` not reaching the base).

#### Tuning

Follower parameters: `camera_hfov_deg` (69), `lidar_yaw` (π/2),
`window_deg` (5), `target_dist` (1.0), `k_lin`, `k_ang`, `max_lin` (0.3),
`search_ang`, `lost_sec` (1.0), `image_topic` (`/oakd/rgb/preview/image_raw`),
`pose_model` (`~/models/pose_landmarker_lite.task`), `stamped` (true: publish
`TwistStamped` on `/cmd_vel`, as Jazzy TurtleBot4s expect; false: plain `Twist`). Gestures: `hand_model`
(`~/models/hand_landmarker.task`), `labels`, `out_dir` (`~/teach`).

</details>
