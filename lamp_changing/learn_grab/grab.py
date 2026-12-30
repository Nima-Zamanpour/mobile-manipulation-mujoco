"""The robot's job with the network for the last part of the grab. Everything else stays as it was."""

import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]
from change import Change  # noqa: E402
from net import Policy  # noqa: E402
from robot import STEP  # noqa: E402
from sense import CLOSING, EVERY, Sense, beyond, joint_speed  # noqa: E402
from skills import HELD, TOUCH, _both  # noqa: E402


class LearnedChange(Change):
    policy = Policy.load(Path(__file__).resolve().parent / "grab.npz")
    camera = None  # of the hand, see learn_see/hand_camera.py. Without it, the network only gets the lidar
    trail: tuple = (None, [])  # where the arm waited, and all its angles since then, every 20 ms

    def _way_back(self, arm, until):
        """goes back the way it came, because nothing was there. Leaves out where it only moved to and fro"""
        trail, k = self.trail[1], len(self.trail[1]) - 1
        while k > 0 and not until():
            near = np.flatnonzero(np.abs(np.array(trail[:k]) - trail[k]).max(1) < 0.04)
            k = int(near[0]) if len(near) else k - 1
            start = arm.angles.copy()
            for part in np.linspace(0, 1, max(EVERY, int(np.ceil(abs(trail[k] - start).max() / (0.8 * STEP)))) + 1)[1:]:
                self._look()
                arm.aim(start + part * (trail[k] - start))
                arm.feel()
                yield
        del trail[k + 1 :]

    def _outside(self, arm, turn):
        return beyond(arm.pose()[0], self.home, turn, self.wide) > 0

    def _follow_and_close(self, arm, turn, patience=12.0):
        w, lamp, start, finger = self.w, self.lamp, self.w.d.time, 0.0
        sense = Sense(lamp.hook, lamp.below, self._rest(), self.home, turn, self.away, self.wide, start)
        if self.trail[0] is not self.held_from:
            self.trail = self.held_from, [self.held_from.copy()]
        k, hits, closed, before, self.beside = 0, 0, 0.0, arm.angles.copy(), 0.0
        while w.d.time - start < patience:
            self._look()
            if self.camera:
                self.camera.look()
                for shot in self.camera.new():
                    sense.shot(*shot)
            place, frame, jac = arm.pose()
            if k % EVERY == 0:  # the network decides every 20 ms
                sense.known = -1  # the lists only grow, but they are also cut
                sense.lamp(lamp.times[-40:], lamp.slopes[-40:])
                q, v = w.d.qpos[arm.qpos], w.d.qvel[arm.dofs]
                see = sense.look(w.d.time, place, frame, arm.angles, q, v, arm.width, finger, arm.felt)
                action = np.clip(self.policy(see), -1, 1)
                speed = joint_speed(jac, frame, action)
                self.beside = abs(turn[:, 0] @ (sense.at(w.d.time)[0] - place))
                ahead_of_time, before = arm.angles + 3 * (arm.angles - before), arm.angles.copy()
                if not self.plan.apart("left_", ahead_of_time):
                    self.note("too close to the other arm, going back")
                    yield from _both(arm.grip(False, 0.3), self.watch(1))
                    yield from self._way_back(arm, lambda: False)
                    return False
                self.trail[1].append(arm.angles.copy())
            arm.aim(arm.angles + speed * STEP)
            finger = float(np.clip(finger + (1 if action[6] > 0 else -1) * CLOSING * STEP, 0, 255))
            w.d.ctrl[arm.fingers] = finger
            arm.feel()
            hits = hits + 1 if finger < 1 and np.linalg.norm(arm.felt[:3]) > TOUCH else 0
            if hits > 5:
                self.note("felt the lamp beside the fingers, going back")
                yield from self._give_in(arm)
                return False
            closed = closed + STEP if finger > 254 else 0.0
            if closed > 0.4 and HELD[0] < arm.width < HELD[1]:
                for part in np.linspace(1, 0, round(0.2 / STEP)):  # the arm has it: stop gently
                    self._look()
                    arm.aim(arm.angles + part * speed * STEP)
                    arm.feel()
                    yield
                if self._outside(arm, turn):  # from there, the way below the hook was never checked
                    yield from self._way_back(arm, lambda: not self._outside(arm, turn))
                return True
            if closed > 0.5:
                return True
            k += 1
            yield
        return False
