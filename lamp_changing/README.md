# Changing a light bulb at night, in the wind

A mobile robot with two arms explores a dark garden that it does not know. It finds the hanging lamps, parks below each one and
changes the bulb while the lamp swings in the wind.

[![The robot explores a garden and changes the bulbs, 6 to 12 times as fast as in reality](../docs/lamp_changing.gif)](../docs/lamp_changing.mp4)

*Parts of one whole night. The [video](../docs/lamp_changing.mp4) shows how the robot changes all four bulbs (86 s).*

Everything is simulated in MuJoCo, with ROS 2. The bulb sits in a real E27 thread that only holds by contact.

**The robot only uses what it measures itself.** The lidar finds the lamp and follows it, the camera of the right hand finds the
socket and sees whether the bulb is lit. Nothing about the lamp comes from the simulation.

## How it works

```mermaid
flowchart LR
    A[Explore<br/>SLAM, Nav2] --> B[Mark lamps<br/>3D lidar]
    B --> C[Park below<br/>a lamp]
    C --> D[Left hand<br/>catches it]
    D --> E[Right hand<br/>changes the bulb]
    E -->|next lamp| C
    D -.->|no free way| C
    E -.->|no free way| C
```

| Step | How | Code |
|---|---|---|
| Explore | Drives to where it would see the most new ground. `slam_toolbox` makes the map, Nav2 drives | [search.py](search.py) |
| Find lamps | Something small in the air that hangs from a beam, seen from two places | [lamp_map.py](lamp_map.py) |
| Park | Tries 36 directions around the lamp on the map. The docking server of Nav2 drives the last 75 cm | [park.py](park.py) |
| Follow the lamp | The lidar measures 20 times per second how the lamp hangs, without knowing its shape beforehand | [lamp_watch.py](lamp_watch.py) |
| Catch it | The arm plans a free way to the lamp. Then a small network moves the hand and closes the fingers. It learned from a teacher network that practised in a fast simulation (reinforcement learning) | [learn_grab](learn_grab) |
| Find the socket | The right hand looks up into the lamp, turns by half a turn and looks again. The sizes of the socket and the bulb are known, so the edges in the pictures tell the place | [socket_camera.py](socket_camera.py) |
| Change the bulb | Pushes gently and turns until the torque says that the bulb is tight, then pulls to check it. If the arms are in each other's way, the left hand turns around the lamp while it holds it | [skills.py](skills.py), [change.py](change.py) |

The robot is a Clearpath Husky A200 with two UR5e arms, two Robotiq 2F-85 grippers and an Ouster OS1 lidar.

## Results

All in gardens that were not used before:

| | |
|---|---|
| Lamps found | 48 of 48 in 12 gardens, none wrong, 7 cm off on average |
| Parked below the lamp | 12 of 12 |
| Lamp caught, normal wind | 63 of 63, at the first try 53 |
| Lamp caught, 1.5 times the wind | 63 of 64, at the first try 45 |
| Whole change from a single parking place | 57 of 60 |
| Five whole nights | 18 of 20 bulbs, 17 to 21 minutes each, nothing touched while driving. Three of these gardens were used before |

## What does not work well yet

- **Few whole nights:** the goal is 90 of 100 jobs with driving, and far fewer are tested.
- **Hard hits:** the swinging lamp hit the left arm with more than 50 N in 8 of 180 changes, mostly during the catch. The
  hardest hit had 231 N, and 302 N in one of the whole nights.
- **Bulbs that miss the thread:** in one of the five nights, two new bulbs did not go into the same lamp, and one of them fell. The
  robot noticed it, but it only carries four new bulbs, so two lamps stayed dark.
- **Driving:** while exploring, the robot sometimes touches something.
- **One shape of lamp:** the network that catches the lamp has only practised with this one.

## Next

- **Other lamps.** A network that also uses the left camera is ready. With this lamp it catches about as many, but more gently.

## Try it

```bash
./run.sh lamp                 # a whole night in RViz; seed:=2 for another garden
./run.sh drive                # drive the robot and move its arms yourself, on a page in the browser
./run.sh python3 -m pytest lamp_changing/test_learned_grab.py lamp_changing/test_lamp_watch.py lamp_changing/test_drive.py
```

When you drive by hand, you also see the pictures of both gripper cameras. The bulbs cannot be unscrewed in this mode.

All tests, numbers and decisions are in the [details](DETAILS.md). What went wrong on the way, and what solved it, is in the
[journey](JOURNEY.md).
