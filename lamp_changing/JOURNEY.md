# Lamp changing: the problems on the way

What went wrong while this project was built, why, and what solved it. In the order in which it happened. What the robot can do
now is in the [README](README.md), all measurements are in the [details](DETAILS.md).

- [1. Can a gripper screw in a bulb?](#1-can-a-gripper-screw-in-a-bulb)
- [2. Finding the lamps in the dark](#2-finding-the-lamps-in-the-dark)
- [3. Parking and the first whole nights](#3-parking-and-the-first-whole-nights)
- [4. Nothing from the simulation](#4-nothing-from-the-simulation)
- [5. A network learns to catch the lamp](#5-a-network-learns-to-catch-the-lamp)
- [6. The left camera and the teacher](#6-the-left-camera-and-the-teacher)
- [7. No way to the box](#7-no-way-to-the-box)
- [8. The right camera finds the socket](#8-the-right-camera-finds-the-socket)
- [9. Two nights that stopped](#9-two-nights-that-stopped)
- [Still open](#still-open)
- [What these problems taught](#what-these-problems-taught)

## 1. Can a gripper screw in a bulb?

| Problem | Why | What solved it |
|---|---|---|
| The bulb tips over between the fingers | Flat, hard fingers touch a round bulb at only two points | Real rubber flattens and resists that. The model now has this friction, with a cautious value |
| The thread catches too late, and the bulb falls | The start of the thread is at a random angle | First turn backwards, then forwards. Waiting for the click of the thread was not reliable, so it turns back as far as the wrist can |
| The bulb creeps out of the fingers after some grips | Each grip sits a little lower | Before each new grip, the palm touches the bulb gently |
| Is the bulb really in? | Turning alone does not prove it | After each turn, the arm pulls with 10 N and checks how far the bulb has risen |
| Hard hits up to 450 N while catching the lamp | Only the fingertips held the neck, or the arms came too close to each other | The gripper reaches 8 mm further, lets go if only its tips hold, and the arm checks the distance to the other arm every 20 ms |

## 2. Finding the lamps in the dark

| Problem | Why | What solved it |
|---|---|---|
| The map was up to 14 degrees off after a turn | The wheels slip, and the SLAM does not correct while the robot turns on the spot | The heading comes from a gyro |
| Swinging lamps would blur the map | The SLAM expects that things stand still | Two flat scans: the SLAM only gets what is below the lamps, Nav2 gets everything |
| The edge of a tree looked like a lamp | The robot stood still for minutes and saw it from one side only | A lamp only counts if it was seen from two places and hangs from a beam |
| When has it seen everything? | The map is complete before the lidar has been near every lamp | Ground only counts as seen from less than 5 m, and the robot goes on until no place shows enough new ground |

## 3. Parking and the first whole nights

| Problem | Why | What solved it |
|---|---|---|
| With the pole on the side of the robot, 0 of 6 jobs worked | The pole is in the way of the arms | The robot parks so that the pole is behind or beside the lamp. Then 26 of 30 worked |
| The place of the lamp is not where it hangs without wind | The wind pushes the lamps about 10 cm to the side | It parks relative to the end of the beam and not to the lamp |
| Nav2 refused to drive below the lamp | The lamp hangs above the robot, which looks like a collision | The docking server drives the last 75 cm without this check |
| The next lamp was 0.7 m off on the map | The gyro drifted while the arms worked for minutes | The heading only changes when the wheels turn |
| The thread did not catch in 6 of 6 jobs | The bulbs leaned up to 13 degrees in the rack | A ring that carries the glass |
| The arms got stuck on each other in one garden | They work only a few cm apart | That was repaired, and the robot only drives if both arms are folded. If they find no way, it parks at another place |

## 4. Nothing from the simulation

Until here, the arms knew the true place of the lamp, with noise and a Kalman filter. That was a cheat. The new rule: **the robot
only gets what its sensors measure.** The simulation may only give the points while a network practises, and check the results.

| Problem | Why | What solved it |
|---|---|---|
| Where is the lamp, without being told? | The lidar only gives points | In the first 4 seconds, the robot learns the outline of the lamp and where it hangs from. Then every turn of the lidar tells how it hangs |
| The measurement is always late | A turn of the lidar arrives after 40 ms, and the lamp moves on | A pendulum curve through the last turns tells where the lamp is going to be |
| The robot sees its own arms | They block the lidar like everything else | It works out its own points from its model and the joint angles. It misses 1 of 9500 |
| The gripper got caught in the lamp, 1729 N | A gust moved the lamp while the arm followed its plan blindly | The arm looks ahead all the time and backs off |
| The arms hit each other on the way back, 610 N | The left arm took the straight way | It goes back the way it came |
| A white ball in every camera picture | It was a mark of the simulator | Such marks are hidden now |

**A dead end:** a large ready-made detector (OWLv2) should find the lamp in the pictures. It took 3 seconds per picture, and the
places were 7 to 9 cm off. That is useless for a swinging lamp.

## 5. A network learns to catch the lamp

The fixed rules caught the lamp well in normal wind, but not in strong wind. So a small network practised it (reinforcement learning).

| Problem | Why | What solved it |
|---|---|---|
| Practising in the real garden is far too slow | It has bulbs, threads, trees and lidar rays | A fast simulation with only the arm and the lamp, and with lidar errors like the recorded ones |
| Starting from nothing would take long | Random movements rarely catch a swinging lamp | The network first imitated 592 recorded catches. That alone gave 27% at the first try, 10 million steps of practice then 58% |
| After the first round, the arms hit each other with up to 507 N | The network reached 10 to 15 cm farther than the planner had checked | A second round with points taken away for leaving the checked area. In the test afterwards, the arms never touched each other |
| A wrong "it never touches anything" | My warning zone pushed the arm away with huge forces | The zone only measures now and does not push |
| A bulb change took too much computing | The search for free ways asked the same questions again and again | A table of forbidden contacts. 28% less computing, with exactly the same results |

Result in strong wind: caught 53 of 56 instead of 40 of 56.

## 6. The left camera and the teacher

| Problem | Why | What solved it |
|---|---|---|
| The network for the pictures was bad with new lamps | It had seen too few different ones | 48,000 pictures with about 2,700 different lamps, trained on a free graphics card in Colab |
| Drawn pictures were wrong in places | Necks floated in the air, fingers went through thick ones | Found by looking at the pictures, and corrected |
| With camera and lidar together, practice alone did not help | 66 of 106 at the first try, with the lidar alone 67 | A teacher that knows the true place practised first. The networks for the robot then learned to copy it with their own sensors |

With the teacher, the network with the lidar only got from 71 to 98 of 127 at the first try. The one with camera and lidar got 102.
That difference can be chance, so the simpler one is on the robot.

## 7. No way to the box

In 16 of 60 gardens, the right arm had unscrewed the old bulb and then found no way to the box.

| Problem | Why | What solved it |
|---|---|---|
| No way to the box | The box was free, but the left forearm lay above the right arm | The left hand turns around the neck of the lamp while it holds it, mostly by 30 degrees. The lamp is round, so nothing pulls at the cable. 16 of 16 |
| The arms touched when the left one came back, 282 N | It came back too early and not exactly the same way | It stays aside until the new bulb is fetched, and then goes back through exactly the same angles |
| The planner missed its safety distance in 0.6% of the poses | One of two values in the model was not set | Both are set now |
| The right arm pulled at the bulb in the thread | The left hand had lost the lamp, and the right one left with closed fingers | It opens them first and goes straight down |
| New bulbs shone in the rack | The color of the glass was always bright | Bulbs are dark and only go on when they touch the contact in the socket |

Whole changes in the same 60 gardens: 39 before, 56 after.

## 8. The right camera finds the socket

The last thing that came from the simulation was the place of the socket. Now the camera at the right hand finds it. As soon as the
robot had to look for itself, old mistakes became visible that the perfect numbers had hidden.

| Problem | Why | What solved it |
|---|---|---|
| The camera is never mounted exactly | Every picture is some mm wrong to one side | A second picture after half a turn of the hand. The middle of both is right |
| "Lamp lost" in 2 gardens, but the hand still held it | The left hand had pushed the lamp up with 12 to 67 N, and the neck crept behind the pads | After the catch, the arm gives in until it only feels its own weight, at most about 5 N. And the picture decides if the lamp is there |
| The first large test only had 109 of 120 | Five different causes, the next five rows | |
| The arm went wild below the lamp | It was nearly stretched or folded flat, and could not move in every direction | Such poses are not used any more |
| The lamp slipped out of the fingers | Only the fingertips held it | The camera sees where the lamp really hangs. The hand moves forward with loose fingers, or catches it again if it is too far out |
| "Trying another bulb" did nothing | The old error was not cleared | One line |
| The arms hit each other, 270 N | The way back was planned before the left arm had moved | It is planned again if the left arm has moved |
| The lamp hit the upper arm, 368 N | The rough place of the lamp was taken as exact | The planner checks places 2 cm to both sides until the camera has looked |
| "Socket not found" although it was there | The robot searched 27 mm around its guess, but the guess was 37 mm off. And the bulb hid most of the socket | It searches 42 mm around it, and looks from two more sides before it gives up |
| The arms touched at the rack, 181 N | Only two heights on the way down were checked | Five heights |

In the last 180 gardens, no change failed because of the socket. Single changes: 114 of 120 in the known gardens, as many as with the
numbers from the simulation, and 57 of 60 in new ones.

## 9. Two nights that stopped

| Problem | Why | What solved it |
|---|---|---|
| One night ended after 13 seconds with "seen everything" | The SLAM added nothing to the map at first, and the next place only showed 1 m² of new ground. That was below the limit | For the first three places, less new ground is enough. Waiting longer, my first idea, did not help |
| Two of five nights stopped after the first lamp | The bulb was in, but the answer of the arms never reached the node that drives. It waited forever | The cause is **not** found: about 20,000 test calls lost nothing. Now the arms also repeat their last result on a topic, and the robot goes on with that |

## Still open

- The swinging lamp hit the left arm with more than 50 N in 8 of 180 changes, mostly during the catch.
- Why the answer of the arms got lost.
- In 8 of the last 180 gardens, the lamp was not on the map or the left arm found no way to it. In a whole night, the robot can
  then park at another place, but only if it knows the lamp.
- Sometimes a new bulb misses the thread. In one of the last five nights, that happened twice at the same lamp, and one bulb fell.
  The robot carries four new bulbs for four lamps, so two lamps stayed dark. The other four nights were complete, 18 of 20 in all.
- The network on the robot only knows one shape of lamp.
- While the arms plan, the simulated time stands still.

## What these problems taught

- **Do not give the robot perfect numbers.** They hide mistakes. The left hand pushed the lamp up with up to 57 N, and nobody saw it until the camera looked.
- **Look at the failures one by one.** "109 of 120" had five causes, and none of them was the camera itself.
- **Test on new places.** What was repaired in one garden has to work in gardens that nobody has looked at.
- **Few tries prove little.** 5 of 13 against 9 of 13 looked like a clear result and could still be chance.
- **Run whole nights.** Two problems, the early end and the lost answer, never showed up in single changes.
