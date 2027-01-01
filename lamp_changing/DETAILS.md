# Lamp changing: details and tests

How each part was built and tested, in the order in which it happened. The short version is in the [README](README.md), and the problems on the way are in the [journey](JOURNEY.md).

**The numbers come from different versions.** Until the part "With the lidar instead of the true place of the lamp", the arms
got the place of the lamp from the simulation, with noise. Since then, they only get what the lidar measures. Until the part
"The right camera finds the socket", the place of the socket and the state of the bulb came from the simulation, too.

- [The robot](#the-robot)
- [First tests](#what-the-first-tests-show): can this gripper screw in a bulb at all?
- [Step 1](#step-1-hold-and-screw): hold the lamp and screw
- [Step 2](#step-2-first-part-the-map): the map, and [parking](#step-2-second-part-parking)
- [Step 3](#step-3-first-part-the-whole-night): the whole night
- [The network that grips the lamp](#a-network-grips-the-lamp)
- [The network that sees the lamp](#the-left-camera-finds-the-lamp-too), and the [teacher](#a-teacher-for-the-grab)
- [The left hand makes room](#the-left-hand-makes-room) for the right arm
- [The right camera finds the socket](#the-right-camera-finds-the-socket)
- [Drive it by hand](#drive-it-by-hand)
- [What is simple here](#what-is-simple-here)
- [Goals](#goals) and [plan](#plan)

## The robot

| Part | Product |
|---|---|
| Platform | Clearpath Husky A200 |
| Arms | 2 x Universal Robots UR5e |
| Grippers | 2 x Robotiq 2F-85 |
| Lidar | Ouster OS1, 45 degrees field of view |
| Gripper cameras | Intel RealSense D435, drawn as a box of the real size. The left one is tilted by 30 degrees to see the shade while it grips, the right one by 15 degrees to see the whole shade from below |

![The robot below a lamp, drawn before the arms could move](concept.png)

The models of the platform, arms, grippers and lidar are the official or widely used ones, see [models](models/README.md).
The mount that lifts the arms by 40 cm, the mast and the lights are my own design.

## What the first tests show

| Question | Result |
|---|---|
| Can the 2F-85 alone screw a bulb in and out? | 30 of 30 tries, up to 3 mm beside |
| Can the bulb be pushed in without turning? | No, with 100 N it stops at half the depth |
| Can both arms work without touching anything? | Yes, parked 45 to 75 cm in front of the lamp and up to 15 cm to the side, lamp neck at 1.5 or 1.6 m |
| Does the lidar find the lamp? | 117 of 120 new random places, 7 cm off on average. In the other 3 it was hidden, and the robot reported nothing |

The thread is a real E27 thread (3.6 mm per turn) made of small shapes. Only contact moves the bulb.

What the tests taught:

- Flat fingers touch a round bulb at two points, so the bulb tips over in a model with hard fingers. Real rubber flattens
  and resists that. The model has this friction now, and it works even with a cautious value.
- First turn backwards until it clicks, then forwards. Otherwise the thread may catch too late, and the bulb falls.
- Before each new grip the palm touches the bulb gently. Otherwise the bulb creeps out of the fingers.
- A piece of a wall between two things in front can look like a lamp. The search checks for what hides the space beside.

Not shown yet:

- In the test of the gripper alone, a simple wrist with limited force stands in for the arm, and the socket does not move.
- In the picture the arms are only posed.
- All lidar tests are in the same garden.
- In the camera of the right gripper, the bulb in the hand hides the lower part of the shade, but not the socket.

    ./run.sh python3 lamp_changing/first_tests/test_gripper.py
    ./run.sh python3 lamp_changing/first_tests/test_reach.py 1.5
    ./run.sh python3 lamp_changing/first_tests/test_lidar.py 1000 1120
    ./run.sh python3 lamp_changing/first_tests/draw.py

## Step 1: hold and screw

The left arm watches the lamp swing in the wind, predicts where it will be, follows it and closes the gripper around its
neck. It brings the lamp to rest and holds it. The right arm screws the bulb in or out, as far as its wrist can turn, lets
go, turns back and grips again. Then the right arm goes away, and the left one lets the lamp go where the wind holds it.

48 jobs with numbers that were not used before, robot 0.5 to 0.7 m in front of the lamp, wind up to 5 m/s plus gusts:

| | screw in | screw out |
|---|---|---|
| Job done | 23 of 24 | 24 of 24 |
| Said "done" but was not | 0 | 0 |
| Dropped bulbs | 0 | 0 |
| Touched something it should not | 0 | 0 |
| Hardest squeeze of the glass | 59 N | 64 N |
| Time | 84 s | 79 s |

- **The one that failed:** no free way below the lamp from there. In the whole job, the robot then parks somewhere else.
- **An earlier version** did 91 of 96 other jobs, with two hard hits (up to 450 N). What changed: the left gripper reaches 8 mm
  further around the round neck and lets go again if only its tips hold it, which its width tells. And while it follows the
  lamp, the arm checks every 20 ms that it stays away from the other arm.

How it works:

- **Seeing the lamp:** only with the lidar ([lamp_watch.py](lamp_watch.py)). In the first 4 seconds, the robot learns the
  outline of the lamp and where it hangs from. After that, every turn of the lidar tells how the lamp hangs. It does not know
  the lamp beforehand, only that it is round and has a narrow part above the shade.
- **Predicting the swing:** a pendulum curve through the last few turns. The lidar turns 20 times per second and a turn arrives
  40 ms late, so the arm aims at where the lamp is going to be.
- **Giving way:** a gust can push the lamp farther than before. On its way to the lamp, the left arm looks ahead all the time and
  goes back until the lamp is gone.
- **Free ways:** two search trees grow towards each other (RRT-Connect). The way has to be free wherever the lamp swings to,
  and with open and with closed fingers.
- **Screwing:** the arm pushes with 5 N and gives in sideways, as the force mode of a UR5e. First backwards as far as
  the wrist can turn, then forwards until the torque reaches 1 Nm. Waiting for the click of the thread was not reliable.
- **Noticing mistakes:** after each turn it pulls with 10 N and checks how far the bulb has risen. If the thread did not
  catch, it starts again. If there is no free way, it takes the lamp from another side, and if that does not help, it stops.

The table is from an earlier version, in which the place of the lamp and the socket came from the simulation. The hanging lamp
sometimes touches the arm that holds it lightly.

    ./run.sh python3 lamp_changing/first_tests/test_screw.py in 0 12
    ./run.sh python3 lamp_changing/first_tests/test_screw.py out 0 12
    ./run.sh python3 lamp_changing/first_tests/film.py in 200 film.mp4

## Step 2, first part: the map

The robot starts at the gate of a dark garden that it does not know: 20 x 16 m, with trees, hedges, benches, a bird house
and four lamps, in other places for every seed. It drives on its own until it has seen everything from nearby.

12 gardens that were not used before:

| | |
|---|---|
| Lamps found | 48 of 48, none wrong |
| Lamps on the map | 7 cm off on average, at most 14 cm |
| Position of the robot | 3 cm off on average, at most 16 cm and 2.4 degrees |
| Time and way | 156 s and 61 m per garden |
| Touched | nothing, closest 13 cm |

9 times in 12 gardens, Nav2 gave up on a place because something was in the way. The robot then chose another one.

    lidar (3D) -> flat scan below the lamps  -> slam_toolbox -> map ----> where to look next -> Nav2 -> platform
               -> flat scan of all heights   -> Nav2 (what is in the way)
               -> all points, put on the map -> search for lamps -> numbered markers

- **Where to look next** ([search.py](search.py)): it tries 200 places that it can reach and counts how much new ground it
  would see from each. A long way counts against a place. Ground only counts as seen from less than 5 m, as the lidar may
  miss a lamp from farther away. So it keeps exploring after the map itself is complete.
- **Which one is a lamp** ([lamp_map.py](lamp_map.py)): something small in the air with nothing under it. It gets a number
  once the lidar has seen it from two places, and the beam that it hangs from. A bird house stands on a pole, so it does not
  count. The rule with the beam is newer than the 12 gardens above: when the robot stood still for minutes, the edge of a tree
  looked like a lamp. In the five nights of step 3, it found 20 of 20 lamps and none wrong.
- **3D map** ([map_3d_node.py](nodes/map_3d_node.py)): all lidar points in cubes of 8 cm, at the positions from the 2D SLAM.
  It is only for looking at so far. `ply:=FILE` saves it when the robot has seen everything.
- **The robot sees itself:** the arms block the lidar like everything else. The robot finds out which points are its own from its
  model and the measured joint angles ([lidar.py](lidar.py)). It misses 1 of 9500 of them.
- **A gyro is needed:** `slam_toolbox` only corrects the position after the robot has moved, not while it turns on the spot.
  With the heading from the wheels alone, it was up to 14 degrees off after a turn.
- **Two flat scans:** the SLAM only gets what stands still. Lamps that swing would blur the map, but Nav2 has to know them.

What is simple here: the platform follows its speed commands without wheel physics, but its odometry drifts: the wheels slip, and the
heading comes from a gyro with noise, a bias and a wrong scale. The ground is flat. The map starts at the true place of the robot, so that it is easy to compare. That does not help the robot.

    ./run.sh ros2 launch lamp_changing/launch/map.launch.py seed:=1 rviz:=true
    ./run.sh python3 lamp_changing/first_tests/test_map.py 1 600 1.0 map.png

## Step 2, second part: parking

When the garden is explored, the robot visits all lamps. For each one it chooses where to stand from the map
([park.py](park.py)): it tries 36 directions around the lamp, 60 cm in front of it. The robot must fit there and on the last
75 cm of the way, and the pole must not be on its own side. Nav2 drives to the start of these 75 cm. Then the docking server
of Nav2 brings the robot slowly below the lamp.

| 3 new gardens, 12 lamps | |
|---|---|
| Parked | 12 of 12, all at the first place |
| Distance to the lamp (60 cm wanted) | 56 to 68 cm |
| To the side | at most 7 cm |
| Touched | nothing, closest 30 cm |
| Time for exploring and all four lamps | 289 s |
| From these places, the arms screwed a bulb in / out | 9 of 12 / 11 of 12 |

- **The arms were a separate test here**, in the scene of step 1 with the lamp, pole and wind of the parked place. The four
  failures were all in one garden. The next part joins driving and arms.
- **Where the lamp is attached:** the wind pushes the lamps about 10 cm to the side. So the robot parks relative to the free
  end of the beam above the lamp, which the lidar sees from farther away.
- **From which side?** With the pole behind or beside the lamp, 26 of 30 jobs worked, with the pole on the side of the robot
  none of 6 (`test_side.py`).
- **No collision check while docking:** the lamp hangs above the front of the robot, which Nav2 would call a collision. Only
  the map says that the ground is free, so something new in the way would not be noticed.

    ./run.sh ros2 launch lamp_changing/launch/map.launch.py seed:=1 rviz:=true change:=false
    ./run.sh python3 lamp_changing/first_tests/test_park.py 1 500 park.json
    ./run.sh python3 lamp_changing/first_tests/test_parked.py park.json

## Step 3, first part: the whole night

Driving and arms now work in one simulation ([night.py](night.py), [change.py](change.py)). The robot explores the garden,
parks at a lamp, takes the old bulb out, drops it into a box, takes a new one from a rack on its platform, screws it in, folds
its arms and drives on to the next lamp.

| Whole nights with 4 lamps each | |
|---|---|
| Bulbs changed, final version | 12 of 12 (gardens 308, 309, 310) |
| Bulbs changed just before the last two fixes | 8 of 8 (306, 307) |
| Said "done" but was not | 0 |
| Old bulbs beside the box | 0 |
| Time for one night, simulated | 15 to 18 minutes |
| Parked again at the same lamp | 3 times, and it worked each time |
| Touched while driving | nothing, closest 25 cm |

Garden 308 is not a new one: there the arms got stuck on each other at first, and it was used to fix that. The others were not
used before. So far these are only five gardens, not the 100 jobs of the goal.

Three things are not good yet, the first two in garden 309:

- Three times the swinging lamp hit the forearm of the left arm (84 to 123 N).
- One new bulb was squeezed with 245 N instead of the usual 60 N. Real glass could break. The cause is not clear yet.
- While exploring garden 2 again and again, the robot touched something in 2 of 7 runs. In the one with a detailed log, it
  was stuck at the fence, and Nav2 then drove it backwards into the fence.

    park_node ("which lamp, where to stand") -> Nav2, docking -> service change_bulb -> arms in garden_node
              <- "done", or the reason why not -> park at another place, up to 4 for each lamp

- **Parks again:** if the arms find no free way or the bulb does not go in, the robot leaves and tries another side of the
  lamp. It remembers whether the old bulb is already out and which new ones are left.
- **Always ready to drive:** before it leaves, both arms must be folded and the hand must be empty. If that is not possible,
  it does not drive but reports that it needs help.
- **Checks its work:** at the end it looks whether the lamp is lit. The simulation only lights it when a new bulb touches the
  contact at the end of the socket. The marker in RViz turns green.
- **The arms have their own small model** of what the robot knows: itself, the lamp and its pole, as seen from the robot. The
  forces, the wind and the threads are in the garden.
- **Standing still:** while the arms work for minutes, the gyro alone would drift by some degrees, and the SLAM only corrects
  that after driving on. In one test the next lamp was then 0.7 m off on the map, and the arms could not reach it. Now the
  heading only changes when the wheels turn.
- **The rack matters:** a rack that only held the cap let the bulbs lean up to 13 degrees. Then the thread did not catch in 6 of 6
  jobs. A ring that carries the glass solved it.

**With the lidar instead of the true place of the lamp**, still gripped by fixed rules, on numbers that were not used before:

| | |
|---|---|
| Whole night with ROS (garden 311) | 4 of 4 bulbs in 951 s, each at the first parking place, nothing touched while driving |
| Whole change in a garden (30 to 41) | 10 of 12. In the other two, the right arm found no way to the box with the old bulb |
| Screw in, screw out (2000 to 2004) | 10 of 10 |
| Lamp caught | in all of them, in one only after 5 misses and from another side |
| Neck of the lamp, sideways | about 5 mm off, in 24 recorded swings and the test |

On gardens 6 to 21, the version with the true place did 11 of 16 and this one 12 of 16. So the way to the box is an older problem.
When it happens, the robot lets go of the lamp, puts the bulb away and parks somewhere else.

    ./run.sh ros2 launch lamp_changing/launch/map.launch.py seed:=1 rviz:=true
    ./run.sh python3 lamp_changing/first_tests/test_night.py 1 2700 night.json
    ./run.sh python3 lamp_changing/first_tests/test_change.py 20 26 6
    ./run.sh python3 lamp_changing/first_tests/film_change.py 22 change.mp4

## A network grips the lamp

This part is about the first network. The one on the robot now learned from a [teacher](#a-teacher-for-the-grab).

In the garden, a small network now follows the swinging lamp and closes the fingers ([learn_grab](learn_grab)). Before, fixed
rules did this, and `test_screw.py` still uses them. Everything else stays as it was: the lidar measures how the lamp hangs, and
the planner brings the hand near it. From there, the network decides 50 times per second how the hand moves and turns.

- **What it knows:** only what the robot measures, which is the lidar, the joints, the width of the fingers and the force at the
  wrist. The true place of the lamp only gave the points while it practised.
- **How it learned:** first it imitated the fixed rules, then it practised in a fast simulation with lidar errors like the
  recorded ones (PPO, two rounds of 10 million steps, about 45 minutes each on a laptop without a graphics card).
- **Way back:** if the arms come too close to each other, the left one goes back the way it came.

Both in the same new gardens, twice each, with the lamp swinging in the same way at the start:

| | Normal wind: rules | network | 1.5 x wind: rules | network |
|---|---|---|---|---|
| Caught at the first try | 60 of 88 | 55 of 88 | 18 of 56 | 25 of 56 |
| Caught in up to 5 tries | 76 of 88 | 81 of 88 | 40 of 56 | 53 of 56 |
| Time, with the failed ones | 14 s | 11 s | 28 s | 13 s |
| Lamp hit the arm with more than 20 N | 5 | 4 | 17 | 3 |
| The arms touched each other | 0 | 0 | 0 | 0 |

In strong wind the network is clearly better. In normal wind the differences may be chance.

A whole night with ROS and the network (garden 312): 4 of 4 bulbs in 991 s, nothing touched while driving. The lamp hit the
forearm once, with 14 N.

**Known problem, not solved yet:** after the catch, the right arm often finds no way to the box with the old bulb. In 13 gardens
(60 to 74 without 69 and 73, where no lamp was gripped), the whole change worked 5 times with the network and 9 times with the
rules. That may be chance, but it is not better. The network only knows this one shape of lamp.

    ./run.sh bash -c 'cd lamp_changing/learn_grab && python3 practise.py test grab.npz errors.npz starts_test.npz 420'
    ./run.sh bash -c 'cd lamp_changing/learn_grab && python3 compare.py 7200 7245 1.0 2 15 compare.json grab.npz'

## The left camera finds the lamp too

A second network looks at the pictures of the left gripper camera and says where the neck of the lamp is, how the lamp hangs and
how sure it is ([learn_see](learn_see)). It learned from 48,000 drawn pictures with about 2,700 different lamps, in 26 minutes on
the graphics card of a free Colab ([colab.ipynb](learn_see/colab.ipynb)). In gardens that it did not learn from:

| Hand to neck | Camera is off by | Lidar is off by |
|---|---|---|
| 0 to 5 cm | 2.6 mm | 12.5 mm |
| 5 to 10 cm | 7.2 mm | 12.0 mm |
| 10 to 20 cm | 9.0 mm | 12.7 mm |
| 20 to 60 cm | 11.8 mm | 15.0 mm |

With a kind of shade that it had never seen, it is almost as good (2.9 mm at 0 to 5 cm). It has only seen drawn pictures so far,
no real ones.

The network for the grab can get both, the camera and the lidar. Nothing mixes them before, it learns itself what to do with them.
Practice alone was not enough: in 106 new gardens with drawn pictures, it caught 66 lamps at the first try and 100 in the end.
With the lidar alone it was 67 and 97.

## A teacher for the grab

So a teacher practised first, a network that gets the true place of the lamp. It is only for training and never on the robot.
Then the networks for the robot learned to do the same with what the robot measures ([taught.py](learn_grab/taught.py)). They
move the arm themselves meanwhile, so they also learn what to do after their own mistakes.

In the fast simulation, 840 grabs each:

| | Lidar, only practice | Lidar, taught | Camera and lidar, taught | Teacher |
|---|---|---|---|---|
| Caught at the first try | 65% | 79% | 86% | 91% |
| Caught in the end | 80% | 91% | 94% | 95% |
| Time | 3.4 s | 2.3 s | 1.8 s | 1.6 s |

In 127 new gardens with the whole robot, each time the same lamp for all. The camera gets drawn pictures:

| | Fixed rules | Lidar, only practice | Lidar, taught | Camera and lidar, taught |
|---|---|---|---|---|
| First try, normal wind (63) | 40 | 40 | 53 | 55 |
| First try, 1.5 x wind (64) | 26 | 31 | 45 | 47 |
| Caught in up to 5 tries (127) | 102 | 121 | 126 | 126 |
| Time, with the failed ones | 21 s | 12 s | 8.6 s | 7.8 s |
| Lamp hit the arm with more than 20 N | 18 | 12 | 7 | 8 |
| More than 100 N at the wrist | 18 | 29 | 23 | 8 |

- **The teacher helps a lot.** Both taught networks are clearly better at the first try than the one before.
- **The camera does not catch more lamps here,** 102 against 98 can be chance. But it grips more gently.
- **On the robot now:** the taught network with the lidar only (`grab.npz`). It needs no pictures and no PyTorch. The other one is
  `grab_camera.npz`.
- **The one that all missed:** the lidar took a wrong part of the lamp for its neck, about 20 cm too high.

**The whole change** with this network, in 60 gardens (60 to 119), from a single parking place:

| | |
|---|---|
| Changed | 39 |
| No way to the box with the old bulb | 16 |
| No way to the lamp | 2 |
| Lamp not on the map, lamp lost, bulb not in the thread | 1 each |
| Said "done" but was not | 0 |

- **It caught the lamp in all 57 gardens** in which it found a way to it.
- **The way to the box:** in all 16, the arm did put the bulb into the box later, after the left arm had let go of the lamp.
- In the 13 gardens from above (60 to 74), it worked 6 times. Before it was 5 times, and 9 with the rules.

**A whole night with ROS** (garden 313): 3 of 4 bulbs in 1013 s, nothing touched while driving. At one lamp the new bulb did not
go into the thread. The robot threw it away and did it from another place, but then it had no bulb left for the last lamp.

    ./run.sh bash -c 'cd lamp_changing/learn_grab && python3 practise.py test grab.npz errors.npz starts_test.npz 840'
    ./run.sh python3 lamp_changing/first_tests/test_change.py 60 120 12
    ./run.sh python3 lamp_changing/first_tests/test_night.py 313 2700 night.json

With `grab_camera.npz`, the comparison needs PyTorch, which is not in the image:

    python3 compare.py 7470 7540 1.0 1 6 compare.json grab.npz grab_camera.npz

## The left hand makes room

In the 16 gardens without a way to the box, the box was never the problem: the left forearm lay above the folded right arm, which
could not lift then. These ideas were tried in exactly these situations:

| | A way to the box in |
|---|---|
| The left hand turns around the neck of the lamp and keeps holding it | 16 of 16 |
| The left hand moves the lamp by 5 to 10 cm | 14 of 16 |
| The right arm goes there directly from the lamp, without folding | 14 of 16 |

So the left hand turns now, mostly by 30 degrees, if there is no other way ([change.py](change.py)). The lamp is round and stays
where it is, so nothing pulls at the cable. The hand also gives in to forces and stops at 25 N. The arm stays aside until the
right one has fetched the new bulb, and then goes back exactly the way it came.

Whole changes from a single parking place:

| | Before (60 to 119) | Now, the same gardens | Now, new gardens (120 to 179) |
|---|---|---|---|
| Changed | 39 of 60 | 56 of 60 | 58 of 60 |
| No way to the box | 16 | 0 | 0 |
| Lamp not on the map or no way to it | 3 | 3 | 2 |
| Lamp lost | 1 | 1 | 0 |
| Bulb not in the thread | 1 | 0 | 0 |

- **It made room 22 times,** all 22 worked, with at most 5 N at the lamp.
- **A bug with hard hits is gone:** when the left hand lost the lamp, the right arm went away with its fingers still around the
  bulb in the thread. Now it opens them first and goes straight down.
- **The planner checks the safety distance everywhere now.** Before, it missed it in about 0.6% of the poses.
- **Bulbs are dark until they are in the lamp.** They go on when they touch the contact in the socket.

**Three whole nights with ROS** (gardens 313 to 315): 12 of 12 bulbs in 1044 to 1116 s, nothing touched while driving, no bulb lost.
Garden 313 is the one from above with 3 of 4. In garden 315, the robot had to park at another place twice.

    ./run.sh python3 lamp_changing/first_tests/test_change.py 120 180 12
    ./run.sh python3 -m pytest lamp_changing/test_lamp_changing.py -k makes_room

## The right camera finds the socket

Before, the simulation told the robot where the socket is and whether a bulb is in it and lit, with noise. Now the camera at the
right hand finds that out ([socket_camera.py](socket_camera.py)). It needs no training, because the sizes of the socket, of the
neck of the lamp and of a usual bulb are known.

1. The left hand holds the lamp, so the robot knows roughly where the socket is. That can be up to 4 cm wrong.
2. The right hand looks up into the lamp with its flashlights on. The outlines of the socket, the neck and the bulb are
   compared with the edges in the picture at about 7500 places. Then the edges pull the 8 best ones to the exact place.
3. The hand turns by half a turn and looks again. A camera that is not mounted exactly is wrong to the other side now, so the
   middle of both is right.
4. If the outlines do not fit well, it looks from two more sides. If that does not help either, it says so.
5. At the end, it looks with the flashlights off. A bright glass means that the bulb is lit.

How exact it is, in 40 pairs of pictures from whole changes in 15 gardens. The robot did not get the true places, they
are only for this table. Some of these gardens were used to choose the settings:

| | Sideways, median | Sideways, at most | Height, at most |
|---|---|---|---|
| Old bulb in the lamp, which hides a part of the socket | 1.1 mm | 3.1 mm | 4.7 mm |
| New bulb in the hand, empty socket | 0.2 mm | 0.9 mm | 4.7 mm |

The bulb goes into the thread if it is up to 3 mm beside, and the hand feels the height by pushing.

Whole changes from a single parking place:

| | Before (60 to 179) | With the camera, the same gardens | With the camera, new gardens (420 to 479) |
|---|---|---|---|
| Changed | 114 of 120 | 114 of 120 | 57 of 60 |
| Lamp not on the map or no way to it | 5 | 5 | 3 |
| No way below the lamp | 0 | 1 | 0 |
| Lamp lost | 1 | 0 | 0 |
| Socket not found | - | 0 | 0 |
| Said "done" but was not | 0 | 0 | 0 |

**What the camera showed, and what changed because of it:**

- **The left hand pushed the lamp up,** with up to 57 N. Then the neck crept through the fingers. Now the arm gives in after the
  catch until it only feels its own weight. That leaves at most 5 N.
- **Sometimes only the fingertips hold the lamp.** The camera sees where the lamp really hangs. Then the hand opens a little and
  moves forward, or catches the lamp again if it is too far out.
- **Arms that cannot give in:** if the right arm is nearly stretched or folded flat below the lamp, it cannot move in every
  direction. Such poses are not used any more.
- **Way back:** the right arm now plans it again if the left arm has moved. Once, the arms hit each other with 270 N.
- **Three old bugs:** after throwing a new bulb away, the robot did not really try the next one. While exploring, it stopped after
  a few meters if the SLAM was slow to add something to the map. At the rack, it only checked two heights for a free way.

**Whole nights with ROS** (gardens 313 to 317, 316 and 317 not used before): 18 of 20 bulbs in 1011 to 1247 s, nothing touched while
driving, never said "done" wrongly. Four nights were complete. In garden 315, two lamps stayed dark:

- At one lamp, the robot felt the thread at only 3.2 and 2.4 mm, usually it is 6 to 9 mm. The first bulb fell, which the robot
  only noticed 28 s later. The second one got stuck, and the robot took it out again. Why it happened at this lamp is not known.
- So no bulb was left for the last lamp. There, the swinging lamp also hit the left arm with up to 302 N, and the hand missed it
  many times.
- In two earlier runs with nearly the same program, this garden worked with 4 of 4. In garden 316, a bulb missed the thread once, too.

**A lost answer:** in an earlier run of these five nights, two nights stopped after the first lamp. The bulb was in, but the answer of
the arms never reached the node that drives. The cause is not known: in 12 more changes and in about 20 000 short calls without
the arms, no answer got lost. Now the arms also tell on the topic `arms` how their last job ended, and the robot uses
that if no answer comes. This was tested by losing answers and questions on purpose.

    ./run.sh python3 lamp_changing/first_tests/test_change.py 420 480 12
    ./run.sh python3 lamp_changing/first_tests/test_night.py 316 2400 night.json

## Drive it by hand

    ./run.sh drive        # or with another garden: ./run.sh drive 2

It prints the address of a page that shows the garden and the pictures of both gripper cameras. From there, you drive the
platform, move, turn and close each hand, and switch the flashlights, the garden lamps and daylight. No ROS and no skills are
involved. The bulbs cannot be unscrewed in this mode. The tests are in `test_drive.py`.

## What is simple here

- While the arms plan a way (up to about a minute of computing), the simulated time stands still.
- Only the bulb that the robot works with has real contacts. The others in the rack, in the box and in the lamps are only shown.
- The arms know bushes and trees only through the parking place, which must be free on the map. They do not see them themselves.
- The camera pictures are drawn by the simulator, with blur, noise and a camera that is not mounted exactly. Real pictures have
  more disturbances.
- The sizes of the socket and of a usual bulb are known to the robot.

## Goals

The project is finished when all of this is measured on new places that were never used for development:

| Goal | How it is checked |
|---|---|
| **Reliable** | At least 90 of 100 whole jobs, and every failure is explained |
| **Notices mistakes** | Bulb not in the thread, slipped, lamp lost: the robot notices and tries again. It never drops a bulb or reports success wrongly |
| **Safe** | Limits for force, torque and speed, as for the real UR5e and 2F-85. No collisions |
| **Realistic** | Sensors with noise and delay, wind from calm to strong, different lamp heights, friction and bulbs |
| **Usable** | One command starts it. A report shows time, forces and result of each job |

It is a simulation. A real robot would still need tuning and tests of its own.

## Plan

The aim is to show **SLAM and mobile manipulation working together**: the map tells the arms where to work, and the arms
tell the platform when it has to stand somewhere else.

1. **Hold and screw.** Both real arms with real limits. The left one catches the swinging lamp, the right one screws.
2. **Map, find, drive.** The robot does not know the garden. It explores it in the dark with its lidar (SLAM) and enters
   every lamp it finds into the map. For each one it chooses a place to park from which both arms can reach the lamp and
   nothing is in the way, and drives there with Nav2. If the arms find no free way, it parks somewhere else.
   A live view in RViz shows the map as it grows. Each lamp has its own numbered marker, which changes its color when the
   bulb is swapped.
3. **The whole job.** Several lamps in one night, some of them broken. The robot takes the old bulb out, puts it away, screws
   the new one in and drives on to the next one. A behavior tree decides what to do when something goes wrong. Each lamp
   lights up when it is done, also in the map.
4. **See and learn.** The gripper cameras and the flashlight replace the stand-in for vision. For the left hand, networks find
   the lamp in the pictures and catch it. The right hand finds the socket without a network.
5. **Prove it.** 100 new jobs in new gardens, with and without flashlight, a report and a video.
