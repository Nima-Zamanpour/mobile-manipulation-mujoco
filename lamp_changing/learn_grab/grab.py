"""The robot's job with the network for the last part of the grab. Everything else stays as it was."""

import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]
from change import Change  # noqa: E402
from fast import CLOSING, EVERY, joint_speed  # noqa: E402
from net import Policy  # noqa: E402
from robot import STEP  # noqa: E402
from sense import Sense  # noqa: E402
from skills import HELD, TOUCH, _both  # noqa: E402


class LearnedChange(Change):
    policy: Policy

    def _follow_and_close(self, arm, turn, patience=12.0):
        w, lamp, start, finger = self.w, self.lamp, self.w.d.time, 0.0
        sense = Sense(lamp.hook, lamp.below, self._rest(), self.home, turn, self.away, self.wide, start)
        k, hits, closed, before, self.beside = 0, 0, 0.0, arm.angles.copy(), 0.0
        while w.d.time - start < patience:
            self._look()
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
                if finger < 1 and not self.plan.apart("left_", ahead_of_time):
                    self.note("too close to the other arm, going back")
                    yield from _both(arm.move_joints(self.held_from, 0.5), self.watch(30))
                    return False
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
                return True
            if closed > 0.5:
                return True
            k += 1
            yield
        return False
