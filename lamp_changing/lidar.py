"""The Ouster OS1 and the search for the lamp in its point cloud."""

import warnings

import mujoco
import numpy as np
from husky import add_robot
from scene import empty
from scipy.spatial import cKDTree

LINES, STEPS, VIEW, NOISE, RANGE = 32, 1024, np.radians(22.5), 0.015, 20.0


def scan(m, d, random, reach=RANGE):
    """One turn of the lidar, ten per second. The mast shakes a little, so every turn hits other places. The arms are in
    the way like everything else. A lidar cannot tell what it has hit, OwnShape finds out which points are the robot.
    Who only needs what is near can save time with `reach`"""
    return scan_with_truth(m, d, random, reach)[0]


def scan_with_truth(m, d, random, reach=RANGE):
    """also says which points are really on the robot. Only to check OwnShape"""
    at = d.site("lidar").xpos.copy()
    frame = d.site("lidar").xmat.reshape(3, 3)
    up = np.linspace(-VIEW, VIEW, LINES) + random.normal(0, 0.012)
    round_ = (np.arange(STEPS) + random.uniform()) * 2 * np.pi / STEPS
    e, a = np.meshgrid(up, round_, indexing="ij")
    rays = np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], -1).reshape(-1, 3) @ frame.T
    far, hit = np.zeros(len(rays)), np.zeros(len(rays), np.int32)
    groups = np.array([1, 1, 1, 0, 0, 0], np.uint8)
    lidar = m.body("lidar").id
    mujoco.mj_multiRay(m, d, at, rays.ravel(), groups, 1, lidar, hit, far, None, len(rays), reach)
    robot = m.body("robot").id
    own = m.body_rootid[m.geom_bodyid[hit]] == robot
    points = at + rays * (far + random.normal(0, NOISE, len(far)))[:, None]
    return points[far > 0], own[far > 0]


class OwnShape:
    """Which points of the lidar are the robot itself? As on a real robot, it knows its own model and measures its joint
    angles. From that follows how far away the lidar should see it in each direction."""

    CELL = np.radians(0.5)
    GAP = 0.07  # m, more than the noise of the lidar

    def __init__(self, random):
        s = empty()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            add_robot(s, (0, 0), 0.0)
        self.m, self.random, self.angles = s.compile(), random, None
        self.d = mujoco.MjData(self.m)
        self.q = [self.m.joint(j).qposadr[0] for j in range(self.m.njnt)]
        self.names = [self.m.joint(j).name for j in range(self.m.njnt)]
        self.crooked = random.normal(0, 0.003, 3)  # rad, the lidar is not mounted exactly as in the model
        self.low = -VIEW - 6 * self.CELL
        up, round_ = np.arange(self.low, -self.low, self.CELL), np.arange(-np.pi, np.pi - 1e-9, self.CELL)
        e, a = np.meshgrid(up, round_, indexing="ij")
        rays = np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], -1).reshape(-1, 3)
        rays += np.cross(self.crooked, rays)
        self.shape, self.rays = e.shape, rays / np.linalg.norm(rays, axis=1)[:, None]

    def measure(self, m, d):
        """the angles of all joints, as the encoders of the arms and grippers tell them"""
        return np.array([d.joint(n).qpos[0] for n in self.names]) + self.random.normal(0, 0.0005, len(self.names))

    def _look(self, angles):
        if self.angles is not None and abs(angles - self.angles).max() < 0.003:
            return
        self.angles, n = angles, len(self.rays)
        self.d.qpos[self.q] = angles
        mujoco.mj_kinematics(self.m, self.d)
        far, hit, groups = np.zeros(n), np.zeros(n, np.int32), np.array([1, 1, 1, 0, 0, 0], np.uint8)
        eye, lidar = self.d.site("lidar").xpos, self.m.body("lidar").id
        mujoco.mj_multiRay(self.m, self.d, eye, self.rays.ravel(), groups, 1, lidar, hit, far, None, n, RANGE)
        self.far = np.where(far > 0, far, np.inf).reshape(self.shape)

    def covers(self, points, angles):
        """`points` as seen from the lidar"""
        self._look(angles)
        far = np.linalg.norm(points, axis=1)
        i = np.round((np.arcsin(points[:, 2] / far) - self.low) / self.CELL).astype(int)
        j = np.round((np.arctan2(points[:, 1], points[:, 0]) + np.pi) / self.CELL).astype(int)
        own = np.zeros(len(points), bool)
        for di in (-1, 0, 1):  # also the directions beside it, as nothing is measured exactly
            for dj in (-1, 0, 1):
                near = self.far[np.clip(i + di, 0, self.shape[0] - 1), (j + dj) % self.shape[1]]
                own |= abs(near - far) < self.GAP
        return own


def find_lamp(p, own, eye, turns, size=0.20, low=1.1, high=2.3):
    """Looks for a small thing in the air: many points close together and few around them.

    If something nearer hides the space beside it (`own` is the robot itself), it could be a part of something large,
    so that counts against it. `turns` is the number of scans in the cloud.
    Returns places as (score, x, y, z), best first. Below a score of 0.5 the robot should look from another place."""
    everything = np.concatenate([p, own]) - eye
    c = p[(p[:, 2] > low) & (p[:, 2] < high)]
    p = p[(p[:, 2] > low - 0.8) & (p[:, 2] < high + 0.8)]
    if not len(c):
        return []
    tree, places = cKDTree(p), []
    length = np.linalg.norm(everything, axis=1)
    ways = everything / length[:, None]
    middles = np.unique(np.round(c / 0.08).astype(int), axis=0) * 0.08
    for k in middles[tree.query_ball_point(middles, size, return_length=True) >= 15]:
        near = tree.query_ball_point(k, size)
        k = p[near].mean(0)
        near = tree.query_ball_point(k, size)
        inner, outer = (tree.query_ball_point(k, size + x, return_length=True) for x in (0.07, 0.32))
        count, around, far = len(near), outer - inner, np.linalg.norm(k - eye)
        score = min(1, count * far**2 / 900) * count / (count + 2 * around + 5)
        if score > 0.5 and np.ptp(p[near][:, :2], axis=0).max() > 0.16:
            places.append((score * (1 - _hidden(ways, length, k - eye, size, turns)), *k))
    return sorted(places, reverse=True)


def _hidden(ways, length, to, size, turns):
    """How much of the ring around a place is hidden behind something nearer, from 0 to 1? `ways` and `length` are the
    directions and distances of all points"""
    far, inner, outer = np.linalg.norm(to), size + 0.07, size + 0.32
    angle = np.linalg.norm(ways[length < far - 0.4] - to / far, axis=1)
    hidden = ((angle > inner / far) & (angle < outer / far)).sum()
    rays = turns * LINES * STEPS / (4 * np.pi * np.sin(VIEW))  # per unit of solid angle
    return min(1.0, hidden / (rays * np.pi * (outer**2 - inner**2) / far**2))


def flat_scan(points, low, high, count=720):
    """The nearest point in each direction between two heights, as a flat lidar would see it. `points` are from the
    lidar. Directions start at -180 degrees, and inf means that there is nothing."""
    p = points[(points[:, 2] > low) & (points[:, 2] < high)]
    ranges = np.full(count, np.inf)
    angle = np.arctan2(p[:, 1], p[:, 0]) + np.pi
    np.minimum.at(ranges, np.round(angle * count / (2 * np.pi)).astype(int) % count, np.hypot(p[:, 0], p[:, 1]))
    return ranges
