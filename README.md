# Mobile manipulation in MuJoCo

[![CI](https://github.com/Nima-Zamanpour/mobile-manipulation-mujoco/actions/workflows/ci.yml/badge.svg)](https://github.com/Nima-Zamanpour/mobile-manipulation-mujoco/actions/workflows/ci.yml)

Two projects in which robots drive to their work and then use their arms. Both are only simulated, with the usual robots and
grippers and with real contact forces.

| | [Lamp changing](lamp_changing/README.md) | [Wall assembly](wall_assembly/README.md) |
|---|---|---|
| Task | Find the lamps in an unknown dark garden and change their bulbs while they swing in the wind | Insert threaded rods into holes in a wall and screw nuts onto them |
| Robots | One Husky A200 with two UR5e | Two mobile UR5e that work one after the other |
| How it finds the place | SLAM with a 3D lidar, Nav2, chooses its own parking places | Drives to known places with a random error |
| How the arms move | Path planning, a Kalman filter for the swinging lamp, force control | Networks with gripper cameras, trained on demonstrations by a person |
| Result | 12 of 12 bulbs in three whole nights | 59 of 60 rods and 54 of these 59 nuts in ten whole jobs |

## Lamp changing

The robot explores the garden, marks each lamp on its map and parks below it. One arm catches the lamp, the other one
unscrews the old bulb and screws in a new one. The thread only holds by contact. If the arms find no way, the robot parks
somewhere else. The cameras are still a stand-in with noise and delay.

![The robot changes a bulb, 12 times as fast as in reality](docs/lamp_changing.gif)

## Wall assembly

The first robot pushes rods into holes with 1 mm of space, the second one screws a nut onto each rod. The robots never park
exactly. Small networks correct that with two cameras at each gripper.

![The first robot inserts rods, the second one screws nuts onto them](docs/wall_assembly.gif)

## Run it

You need Docker, but no GPU. On Windows, use a terminal inside WSL.

```bash
git clone --recursive https://github.com/Nima-Zamanpour/mobile-manipulation-mujoco.git
cd mobile-manipulation-mujoco
./run.sh build              # once
./run.sh lamp               # a whole night in RViz; seed:=2 for another garden
./run.sh wall wall.mp4      # films both robots at the wall
```

The loader for the arms and some ROS tools come from [isaacimi](https://github.com/Nima-Zamanpour/isaacimi), a submodule. My
other project with mobile robots and arms is a [warehouse](https://github.com/Nima-Zamanpour/warehouse-automation-ros2).

## Tests

```bash
./run.sh python3 -m pytest wall_assembly      # grippers, thread and both networks
./run.sh python3 -m pytest lamp_changing/test_lamp_changing.py
```

The lamp tests take an old bulb out and screw a new one in, both in the wind. GitHub runs them and the wall tests after
every change. A third lamp test lets the robot explore a garden. It is not reliable yet, because the robot sometimes backs
into something, so it only runs by hand. Whole nights take too long for a test: [results](lamp_changing/README.md).

## Use of AI

I built these projects with the help of an AI coding assistant.

## License

MIT. The models in [lamp_changing/models](lamp_changing/models/README.md) are made by others and have their own BSD licenses. The
UR5e comes with the ROS package `ur_description`.
