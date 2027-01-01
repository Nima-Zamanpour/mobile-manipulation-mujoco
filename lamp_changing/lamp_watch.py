"""Follows a swinging lamp with the lidar only. The robot does not know beforehand what the lamp looks like: while it watches,
it learns the outline of the lamp and where it hangs from. After that, every turn of the lidar tells how the lamp hangs.

The only assumptions: the lamp is round, hangs on something straight, and has a narrow part above the shade to hold it."""

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

LEVEL = 0.01  # m, height of one level of the outline
AWAY = 0.30  # m, points farther from the middle do not belong to the lamp
ROUGH = 0.02  # m, larger errors count less, for example of points on the bulb inside the shade
NECK = 0.016, 0.042  # m, radius of a part that the gripper can hold. The cable is thinner
MEMORY = 0.15  # s, older turns count less for the prediction
GRIP_BELOW = 0.035  # m below the upper end of this part the pads hold it


class LampWatch:
    """All places are as seen from the parked robot. `place` (middle of the lamp) and `hook` are what the map says, so
    they may be some centimeters off"""

    def __init__(self, place, hook):
        self.place, self.hook, self.turns = np.array(place, float), np.array(hook, float), []
        self.outline, self.times, self.slopes = None, [], []  # `slopes`: how far it hangs to the side per m

    # Learning the lamp

    def see(self, t, points):
        """one turn of the lidar, without the points on the robot itself"""
        if self.outline is None:
            self.turns.append((t, points))
            return
        slope = self._hangs(t, points)
        if slope is not None:
            self.times.append(t), self.slopes.append(slope)

    def learn(self):
        """finds the outline, the hook and how the lamp hung in all turns until now. False if it did not see enough"""
        times, points, slopes = [], [], []
        for t, p in self.turns[:: max(1, len(self.turns) // 40)]:
            middle = self._middle(p)
            if middle is not None:
                way = middle - self.hook
                times.append(t), slopes.append(-way[:2] / way[2])
                points.append(p[np.linalg.norm(p - middle, axis=1) < 0.40])
        if len(times) < 15:
            return False
        turn = np.repeat(np.arange(len(points)), [len(p) for p in points])
        points, slopes = np.concatenate(points), np.array(slopes)
        u, r = _along(points - self.hook, slopes[turn])
        self.low, count = u.min() - 2 * LEVEL, int(np.ptp(u) / LEVEL) + 5
        outline = np.zeros(count)
        level = np.clip(((u - self.low) / LEVEL).round().astype(int), 0, count - 1)
        for i in np.unique(level):
            outline[i] = np.median(r[level == i])
        x = np.concatenate([self.hook, outline, slopes.ravel()])
        for _ in range(3):
            u, r = _along(points - x[:3], x[3 + count :].reshape(-1, 2)[turn])
            keep = np.flatnonzero(r < AWAY)
            part = np.clip(((u - self.low) / LEVEL).astype(int), 0, count - 2)
            sparse = lil_matrix((len(keep) + 3 + count - 2, len(x)), dtype=int)
            rows = np.arange(len(keep))
            sparse[rows[:, None], np.arange(3)] = 1
            for more in (-1, 0, 1, 2):
                sparse[rows, 3 + np.clip(part[keep] + more, 0, count - 1)] = 1
            for more in (0, 1):
                sparse[rows, 3 + count + 2 * turn[keep] + more] = 1
            for i in range(3):
                sparse[len(keep) + i, i] = 1
            for i in range(count - 2):
                sparse[len(keep) + 3 + i, 3 + i : 6 + i] = 1
            start = self.hook.copy()

            def wrong(x, keep=keep, start=start):
                u, r = _along(points[keep] - x[:3], x[3 + count :].reshape(-1, 2)[turn[keep]])
                e = r - np.interp(u, self.low + LEVEL * np.arange(count), x[3 : 3 + count])
                e = np.sign(e) * np.sqrt(2 * (np.sqrt(1 + (e / ROUGH) ** 2) - 1))  # large errors count less
                return np.concatenate([e, (x[:3] - start) / [0.05, 0.05, 0.05], np.diff(x[3 : 3 + count], 2) / 0.01])

            x = least_squares(wrong, x, jac_sparsity=sparse, max_nfev=12, x_scale="jac").x
        self.outline = x[3 : 3 + count]
        if not self._find_neck(np.bincount(np.clip(part, 0, count - 1), minlength=count)):
            self.outline = None  # so it goes on collecting turns, and can try again with more of them
            return False
        self.hook, self.times, self.slopes = x[:3], times, list(x[3 + count :].reshape(-1, 2))
        return True

    def _middle(self, p):
        """of the points near the place on the map, step by step closer"""
        p = p[np.hypot(*(p[:, :2] - self.place[:2]).T) < 0.42]
        p = p[abs(p[:, 2] - self.place[2]) < 0.30]
        middle = np.median(p, 0) if len(p) > 30 else None
        for _ in range(4):
            if middle is None:
                break
            near = p[np.linalg.norm(p - middle, axis=1) < 0.24]
            middle = near.mean(0) if len(near) > 30 else None
        return middle

    def _find_neck(self, seen):
        """the lowest part that is narrow enough for the gripper, but thicker than the cable"""
        fits = (self.outline > NECK[0]) & (self.outline < NECK[1]) & (seen > 3)
        ends = np.flatnonzero(np.diff(np.r_[0, fits, 0]))
        parts = [(a, b) for a, b in zip(ends[::2], ends[1::2]) if (b - a) * LEVEL > 0.03]
        if not parts:
            return False
        self.top = self.low + LEVEL * (parts[-1][0] - 0.5)
        self.below = self.top + min(GRIP_BELOW, LEVEL * (parts[-1][1] - parts[-1][0]) / 2)
        return True

    # Following it

    def _hangs(self, t, points):
        """the direction in which the lamp hangs in this turn"""
        x, v = self.at(t)[2] if t - self.times[-1] < 0.3 else self.slopes[-1].copy(), points - self.hook
        levels = self.low + LEVEL * np.arange(len(self.outline))
        for k in range(8):
            u, r = _along(v, x)
            near = (u > levels[0]) & (u < levels[-1]) & (r < (AWAY if k < 4 else 0.22))
            if near.sum() < 25:
                return None
            e = [(rr - np.interp(uu, levels, self.outline)) for uu, rr in (_along(v[near], x + s) for s in SMALL)]
            j = np.stack([(e[1] - e[2]) / (2 * TINY), (e[3] - e[4]) / (2 * TINY)], 1)
            w = 1 / (1 + (e[0] / ROUGH) ** 2)
            change = np.linalg.solve(j.T @ (w[:, None] * j) + 1e-3 * np.eye(2), -j.T @ (w * e[0]))
            x += np.clip(change, -0.1, 0.1)
            if abs(change).max() < 2e-4:
                break
        return x if (abs(e[0]) < 0.03).mean() > 0.5 else None

    def at(self, t):
        """place of the neck, its velocity and the slope of the lamp at a time. The lamp is a pendulum and the wind slowly
        moves the middle of its swing. Such a curve through the last few turns tells how it goes on"""
        times, slopes = np.array(self.times[-40:]) - self.times[-1], np.array(self.slopes[-40:])
        w, middle = np.sqrt(9.81 / (self.below + 0.03)), slopes.mean(0)

        def curve(t):
            t = np.atleast_1d(t)
            c, s = np.cos(w * t), np.sin(w * t)
            return np.stack([np.ones(len(t)), c, s, t - s / w], 1), np.stack([0 * t, -w * s, w * c, 1 - c], 1)

        a, new = curve(times)[0], np.exp(times / MEMORY)[:, None]
        x = np.linalg.solve(a.T @ (new * a) + 1e-3 * np.eye(4), a.T @ (new * (slopes - middle)))
        place, speed = (c[0] @ x for c in curve(t - self.times[-1]))
        slope = place + middle
        way = np.r_[slope, -1]
        far = np.linalg.norm(way)
        change = np.r_[speed, 0] / far - way * (slope @ speed) / far**3
        return self.hook + self.below * way / far, self.below * change, slope

    def places(self, seconds):
        """where the neck was in the last seconds"""
        way = np.array([[*s, -1] for t, s in zip(self.times, self.slopes) if t > self.times[-1] - seconds])
        return self.hook + self.below * way / np.linalg.norm(way, axis=1)[:, None]


def find_pole(flat, height, rough):
    """Where the pole of the lamp stands, all as seen from the lidar. The map only says it roughly. Returns None if nothing
    upright is there"""
    p = np.column_stack([flat, height])[np.hypot(*(flat - rough).T) < 0.30]
    for size in (0.15, 0.10, 0.10):
        if len(p) < 20:
            return None
        middle = np.median(p[:, :2], 0)
        p = p[np.hypot(*(p[:, :2] - middle).T) < size]
    if np.ptp(p[:, 2]) < 0.6:
        return None
    across = np.array([-middle[1], middle[0]]) / np.linalg.norm(middle)
    radius = np.ptp(np.quantile(p[:, :2] @ across, [0.03, 0.97])) / 2
    return p[:, :2].mean(0) + 0.8 * radius * np.array([across[1], -across[0]])  # it only sees the near side


TINY = 1e-3
SMALL = TINY * np.array([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]])


def _along(v, slope):
    """how far along the axis of the lamp are points, and how far from it?"""
    slope = np.atleast_2d(slope)
    axis = np.concatenate([slope, -np.ones((len(slope), 1))], 1)
    axis /= np.linalg.norm(axis, axis=1)[:, None]
    u = (v * axis).sum(1)
    return u, np.sqrt(np.maximum((v * v).sum(1) - u * u, 1e-12))
