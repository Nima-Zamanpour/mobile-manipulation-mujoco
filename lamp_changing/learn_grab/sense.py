"""What the network gets to know and what it decides, 50 times per second. The training, the recordings and the real grab all use this, so the numbers
always mean the same. All of it comes from the sensors of the robot: the lidar (LampWatch), the encoders, the width of the
gripper and the force sensor. Directions are those of the gripper: x is how the fingers close, z is ahead."""

import numpy as np

TURNS = 6  # of the lidar, that the network sees directly
AHEAD = 0.04, 0.12, 0.25  # s, for these times the network gets a prediction
MEMORY = 0.15  # s, as in LampWatch
FAR = 0.6  # s, no prediction goes further than this after the last turn
EVERY = 5  # STEPs for each decision of the network, 20 ms
FAST, TURNING = 0.6, 1.5  # m/s and rad/s, the fastest the network can move the hand
CLOSING = 255 * 1.6 / 0.35  # how fast the command of the fingers changes, per s


class Sense:
    def __init__(self, hook, below, rest, home, turn, away, wide, start):
        self.hook, self.below, self.rest, self.home, self.turn = hook, below, rest, home, turn
        self.away, self.wide, self.start = away, wide, start
        self.w = np.sqrt(9.81 / (below + 0.03))
        self.known = 0

    def lamp(self, times, slopes):
        """the lamp in all turns of the lidar until now. A pendulum curve through them gives the prediction"""
        if len(times) == self.known:
            return
        self.known = len(times)
        self.times, recent = np.array(times[-40:]), np.array(slopes[-40:])
        t = self.times - self.times[-1]
        c, s, w = np.cos(self.w * t), np.sin(self.w * t), self.w
        a, new = np.stack([np.ones(len(t)), c, s, t - s / w], 1), np.exp(t / MEMORY)[:, None]
        self.middle = recent.mean(0)
        self.x = np.linalg.solve(a.T @ (new * a) + 1e-3 * np.eye(4), a.T @ (new * (recent - self.middle)))
        self.seen = self._place(recent[-TURNS:])

    def _place(self, slopes):
        way = np.concatenate([slopes, -np.ones((len(slopes), 1))], 1)
        return self.hook + self.below * way / np.linalg.norm(way, axis=1)[:, None]

    def at(self, t):
        """place and velocity of the neck and the direction in which the lamp hangs, as LampWatch.at"""
        t, w = min(t - self.times[-1], FAR), self.w
        c, s = np.cos(w * t), np.sin(w * t)
        slope = np.array([1, c, s, t - s / w]) @ self.x + self.middle
        speed = np.array([0, -w * s, w * c, 1 - c]) @ self.x
        way = np.r_[slope, -1]
        far = np.sqrt(way @ way)
        change = np.r_[speed, 0] / far - way * (slope @ speed) / far**3
        return self.hook + self.below * way / far, self.below * change, way / far

    def look(self, now, place, frame, angles, q, v, width, finger, felt):
        """`place` and `frame` of the commanded gripper, commanded `angles`, measured `q` and `v`, how closed the fingers are and
        should be (0 to 255), and force and torque"""
        to = frame.T
        lamp = [self.at(now + a) for a in AHEAD]
        age = now - self.times[-TURNS:]
        turned = to @ self.turn  # how far the gripper is turned away from how it waited
        return np.concatenate(
            [
                *[np.clip(5 * (to @ (x[0] - place)), -4, 4) for x in lamp],
                2 * (to @ lamp[0][1]),
                to @ lamp[0][2],
                np.clip(5 * ((self.seen - place) @ frame), -4, 4).ravel(),
                np.clip(5 * age, 0, 5),
                5 * (to @ (self.home - place)),
                5 * (to @ (self.rest - place)),
                [turned[1, 2] - turned[2, 1], turned[2, 0] - turned[0, 2], turned[0, 1] - turned[1, 0]],
                to[:, 2],
                [5 * self.away, 5 * self.wide],
                angles / 2,
                v,
                20 * (angles - q),
                [2 * width, finger / 255],
                np.clip(felt * [0.05, 0.05, 0.05, 0.3, 0.3, 0.3], -4, 4),
                [(now - self.start) / 12],
            ]
        ).astype(np.float32)


def beyond(place, home, turn, wide):
    """how far the gripper is ahead of the area that the planner checked, or beside it"""
    side, _, ahead = turn.T @ (place - home)
    return np.hypot(side, max(0, ahead)) - wide


def joint_speed(jac, frame, action):
    """as Arm.drift: which joint speeds move the gripper as the network wants it"""
    way = np.r_[FAST * (frame @ action[:3]), TURNING * (frame @ action[3:6])]
    speed = jac.T @ np.linalg.solve(jac @ jac.T + 1e-5 * np.eye(6), way)
    return speed * min(1, np.pi / max(1e-9, abs(speed).max()))
