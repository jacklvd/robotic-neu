# Project 9: find coloured cones and drive to them

`cones.py` turns the Turtlebot 4 a full circle to find the coloured traffic cones
(Task 1). It then asks which colour to go to and drives until the bumper is
about an inch (2.5 cm) from that cone without touching it (Task 2).

## Setup

- Place the cones in a triangle about 1.5 m apart, with nothing else inside it.
  Put the robot near the middle.
- The robot must be **off the dock**. When the robot is docked, its power saver
  turns off the camera and the lidar, and they stay off.
- Run everything from the laptop. You don't need to SSH into the robot.

## Shared robot: switch the camera to RGB first, and back when you finish

Other groups use this robot, and some of them run the camera in `Stereo` mode.
In that mode it sends only black-and-white left and right images, and
`/oakd/rgb/preview/image_raw` has no publisher, so `cones.py` gets no images.
The mode is set in `oakd_pro.yaml` on the robot.

First check the camera's mode from the laptop:

```bash
ros2 param get /oakd camera.i_pipeline_type     # RGB means you're set; Stereo means switch it
```

**Before you start: switch it to RGB.** On the robot:

```bash
ssh ubuntu@10.245.131.97
F=/opt/ros/jazzy/share/turtlebot4_bringup/config/oakd_pro.yaml
grep -n pipeline_type $F                        # note what it says now
sudo cp $F $F.before-project9                   # save the other group's version
sudo sed -i 's/i_pipeline_type: Stereo/i_pipeline_type: RGB/' $F
turtlebot4-service-restart
```

Wait about a minute, then check from the laptop. The mode should say `RGB`,
and images should arrive at about 27 per second:

```bash
ros2 param get /oakd camera.i_pipeline_type
ros2 topic hz /oakd/rgb/preview/image_raw
```

**When you finish: put it back.** On the robot:

```bash
F=/opt/ros/jazzy/share/turtlebot4_bringup/config/oakd_pro.yaml
sudo mv $F.before-project9 $F                   # restore the other group's version
grep -n pipeline_type $F                        # should say what it said before
turtlebot4-service-restart
```

## Run

```bash
source /opt/ros/jazzy/setup.bash
cd ~/robotic-neu/src/project9

# check that the camera is sending images (about 27 per second)
ros2 topic hz /oakd/rgb/preview/image_raw

# Task 1, then Task 2
python3 cones.py --image-topic /oakd/rgb/preview/image_raw/compressed
```

The `/compressed` topic sends much less data over Wi-Fi. Without it the camera
stream can stall, and then the robot waits for images.

1. **Task 1:** the robot turns 360° in 30° steps. It then prints each colour it
   found, with the cone's heading, its distance and its size. Colours with no
   cone print `NOT FOUND`.
2. **Task 2:** at the prompt `Cone colour (...) or q to quit>`, type a colour,
   such as `red`, and the robot drives to that cone. Type another colour to go
   to the next cone, or `q` to quit.

Everything the program prints is also added to `run.log`.

## Check the colours and distances

This saves a camera frame without moving the robot:

```bash
python3 cones.py look --image-topic /oakd/rgb/preview/image_raw/compressed
```

It saves `look.png` and a mask per colour in `look_<colour>.png`. A mask is
white where the image matches that colour. For each cone it sees, it prints
how far the cone is from the bumper. To check the distance, put a cone 50 cm
in front of the bumper; `look` should say about `0.500 m from the bumper`.

If a mask misses a cone or picks up something else, change that colour's HSV
range in `COLORS` at the top of `cones.py`.

## Offline tests

These run without the robot:

```bash
python3 -m pytest -q test_project9.py
```

## How it works

- **Colours:** red, orange, yellow, green, blue and purple, each defined as HSV
  ranges. The program looks for the largest patch of each colour that sits on
  the floor and is taller than it is wide, so tables and floor tape are ignored.
- **Distance comes from the camera, not the lidar.** The cones are about 18 cm
  tall, and the lidar is 19 cm off the floor, so the laser passes over them.
  The camera is level and 24.4 cm up, so:
  - **Far away:** the image row where the cone's base meets the floor gives
    the distance. Task 1 also records each cone's width and how far its tip
    is below the camera.
  - **Close up:** within about 50 cm of the bumper, the camera can no longer
    see the base. From there the cone's tip, which stays in view, gives the
    distance.
- **Camera calibration:** `/oakd/rgb/preview/camera_info` reports the wrong
  focal length for the 250×250 preview. It describes the whole 16:9 picture
  squeezed into a square, but the preview is a square cut from its middle. The
  program multiplies the reported focal length by 16/9 (`PREVIEW_CROP`), which
  gives about 358 pixels. We checked that value by turning the robot a known
  angle and measuring how far a cone moved in the image.
- **Approach:**
  1. Measure from the base and drive to 55 cm short of the target, in pieces
     of at most half the gap at a time.
  2. Measure from the tip, then stop 20 cm short of the target.
  3. Measure again, then stop 6 cm short.
  4. Measure again, then drive the rest, so the bumper ends `STOP_GAP` (2.5 cm)
     from the cone.

  Before each measurement the robot turns so the cone is centred in the camera.
- **Safety:** every move has a time limit. If the bumper is pressed, the robot
  backs away. It does this by turning round and driving forward, because the
  Create 3 won't drive backwards far.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `ros2 topic hz /oakd/rgb/preview/image_raw` shows nothing, and `camera.i_pipeline_type` is `Stereo` | Another group switched the camera's mode. See "Shared robot" above. |
| `No image message` or `waiting for image` | Check that the robot is undocked, then run `ros2 service call /oakd/start_camera std_srvs/srv/Trigger`. If that doesn't help, SSH in and run `turtlebot4-service-restart`. |
| The camera topic is listed but has 0 publishers | The camera driver is stuck: run `turtlebot4-service-restart` on the robot. |
| The robot stops too close or too far | Adjust `STOP_GAP` in `cones.py`. |
| The wrong colour is reported, or a cone is reported that isn't there | Run `look` and tune `COLORS`. |
