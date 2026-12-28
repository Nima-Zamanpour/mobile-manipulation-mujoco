"""The simulated job: robot, swinging lamp and bulb. The robot only gets what its sensors measure (see Lidar and Eyes)."""

import mujoco
import numpy as np
from bulb import DEPTH, GLASS_AT, PITCH
from husky import PADS, STOWED
from lamp_map import LampMap, look
from lidar import OwnShape, scan
from robot import STEP, Arm
from scene import HANG, SOCKET, Wind, build


def kinds(m, prefix=""):
    """What every geom belongs to. `prefix` is in front of the names of the lamp"""
    names = [m.body(m.geom_bodyid[g]).name.removeprefix(prefix) for g in range(m.ngeom)]
    bulb = np.array([n == "bulb" for n in names])
    hand = np.array([n.startswith("right_gripper") or n in ("socket", "rack", "box") for n in names])
    shade = np.array([m.geom(g).name.removeprefix(prefix).startswith("shade") for g in range(m.ngeom)])
    return dict(
        pair=names,
        is_arm=np.array([n.startswith(("left_", "right_")) and "gripper" not in n for n in names]),
        is_tool=np.array(["gripper" in n for n in names]),
        is_glass=np.array([m.geom(g).name == "bulb_glass" for g in range(m.ngeom)]),
        is_bulb=bulb,
        goes_with_bulb=bulb | hand,
        wanted=np.array([n in ("bulb", "lamp") for n in names]) & ~shade,
    )


class Eyes:
    """Stands in for the right gripper camera until the vision is built. It only sees the socket, once the left arm holds the
    lamp: pictures arrive 60 ms late, with noise and an error that stays the same during a job."""

    def __init__(self, world, random):
        self.world, self.random, self.old = world, random, []
        self.socket_error = random.uniform(-1, 1, 3) * 0.002
        self.tilt_error = random.normal(0, np.radians(0.7), 3) * [1, 1, 0]

    def look(self):
        d = self.world.d
        self.old.append((d.time, *self.world.true_socket()))
        while len(self.old) > 1 and self.old[1][0] <= d.time - 0.06:
            self.old.pop(0)

    def socket(self):
        """opening of the socket and the direction into it, average of a few pictures"""
        _, place, axis = self.old[0]
        axis = axis + self.tilt_error
        return place + self.socket_error + self.random.normal(0, 0.0005, 3), axis / np.linalg.norm(axis)


class Lidar:
    """The lidar while the robot is parked. It turns 20 times per second then, and a turn arrives 40 ms late. It is not
    mounted exactly as the robot believes. The arms hide a part of the lamp, and OwnShape takes out the points on them."""

    EVERY, LATE, NEAR = 0.05, 0.04, 2.5  # s, s, m

    def __init__(self, world, random):
        self.world, self.random, self.shape = world, random, OwnShape(random)
        self.crooked, self.next, self.waiting = random.normal(0, 0.003, 3), 0.0, []
        self.on = False  # only saves computing time when nobody needs it

    def look(self):
        w, t = self.world, self.world.d.time
        if not self.on or t < self.next:
            return
        self.next = t + self.EVERY - STEP / 2
        eye = w.d.site("lidar").xpos
        p = w.to_robot(scan(w.true_m, w.true_d, self.random)) - eye
        p = p[np.linalg.norm(p, axis=1) < self.NEAR]
        p = p[~self.shape.covers(p, self.shape.measure(w.m, w.d))]
        self.waiting.append((t, p + np.cross(self.crooked, p) + eye))

    def new(self):
        """all turns that have arrived since the last call: when they were taken, and their points"""
        now = self.world.d.time - self.LATE
        new, self.waiting = [x for x in self.waiting if x[0] <= now], [x for x in self.waiting if x[0] > now]
        return new


def from_afar(m, names, lamp, parked, wind, random):
    """What the map would say about the lamp next to a parked robot: it looked at it from some places a few meters away,
    and never knew exactly where it stood. `lamp` only decides from where it looks. Returns None if it finds no lamp"""
    d, b, lamps = mujoco.MjData(m), m.body("robot").id, LampMap()
    before = m.body_pos[b].copy(), m.body_quat[b].copy(), m.opt.wind.copy()
    shape = OwnShape(random)
    for side, q in STOWED.items():
        for n, x in zip(names, q):
            d.joint(side + n).qpos[0] = x
    angles = None
    for k in range(10):
        a = random.uniform(-np.pi, np.pi)
        x, y = lamp[:2] - random.uniform(2.8, 4.2) * np.array([np.cos(a), np.sin(a)])
        m.body_pos[b, :2], m.body_quat[b] = [x, y], [np.cos(a / 2), 0, 0, np.sin(a / 2)]
        mujoco.mj_forward(m, d)
        angles, turns = shape.measure(m, d) if angles is None else angles, []
        wind.blow(d, 1.5, lambda turns=turns: turns.append(scan(m, d, random)))
        p, eye, body = np.concatenate(turns), d.site("lidar").xpos, d.body("robot").xmat.reshape(3, 3)
        p = (p - eye) @ body
        mine = shape.covers(p, angles)
        x, y, a = np.array([x, y, a]) + random.normal(0, [0.03, 0.03, np.radians(0.5)])  # where it thinks it is
        c, s = np.cos(a), np.sin(a)
        eye = np.array([x, y, 0]) + np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ (body.T @ (eye - m.body_pos[b]))
        eye[2] = d.site("lidar").xpos[2]
        p = p @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]).T + eye
        lamps.picture(*look(p[~mine], p[mine], eye, len(turns)))
        sure = [x.known for x in lamps.sure if x.known]
        if k > 1 and sure:
            break
    m.body_pos[b], m.body_quat[b], m.opt.wind[:] = before
    near = [x for x in sure if np.hypot(*(x.hook[:2] - parked[:2])) < 1.2]
    return min(near, key=lambda x: np.hypot(*(x.hook[:2] - parked[:2]))) if near else None


class World:
    def __init__(self, seed=0, at=(0.6, 0.0), wind=(4.0, 1.5), hang=HANG, night=True, pole=0.0):
        r = self.random = np.random.default_rng(seed)
        self.robot_at = np.array([hang[0] - at[0], hang[1] - at[1]])
        self.m, self.names = build(self.robot_at, 0.0, hang, night, bulb=True, pole=pole)
        self.d = mujoco.MjData(self.m)
        for side, q in STOWED.items():
            for n, x in zip(self.names, q):
                self.d.joint(side + n).qpos[0] = x
        mujoco.mj_forward(self.m, self.d)
        self.arms = {side: Arm(self.m, self.d, side, self.names, r) for side in ("left_", "right_")}
        self.left, self.right = self.arms.values()
        for arm in self.arms.values():
            arm.aim(arm.angles)
        way = r.uniform(0, 2 * np.pi)
        self.true_m, self.true_d, self.prefix = self.m, self.d, ""
        self.wind = Wind(self.m, (wind[0] * np.cos(way), wind[0] * np.sin(way), 0), wind[1], seed)
        self.known = from_afar(
            self.m, self.names, hang, self.robot_at, Wind(self.m, self.wind.mean, wind[1], seed + 1), r
        )
        self.eyes, self.lidar = Eyes(self, r), Lidar(self, r)
        self.eyes.look()
        self.on_step, self.bumps, self.hardest = None, {}, 0.0
        for name, x in kinds(self.m).items():
            setattr(self, name, x)
        self.true = kinds(self.m)

    def true_socket(self):
        """opening of the socket and the direction into it, as seen from the origin of the skills"""
        socket = self.true_d.body(self.prefix + "socket")
        return socket.xpos.copy(), socket.xmat.reshape(3, 3)[:, 2].copy()

    def to_robot(self, points):
        """from the real scene to the origin of the skills"""
        return points

    # Running

    def run(self, *motions):
        """runs motions at the same time. Returns their results"""
        results, active = [None] * len(motions), dict(enumerate(motions))
        while active:
            for i in list(active):
                try:
                    next(active[i])
                except StopIteration as end:
                    results[i] = end.value
                    del active[i]
            self.tick()
        return results if len(results) > 1 else results[0]

    def tick(self):
        m, d = self.m, self.d
        self.wind.gust_for(STEP)
        for _ in range(round(STEP / m.opt.timestep)):
            mujoco.mj_step(m, d)
        self._watch()
        self.eyes.look(), self.lidar.look()
        if self.on_step:
            self.on_step()

    def _watch(self):
        """notes every unwanted touch and the hardest squeeze of the glass"""
        d, f, t = self.true_d, np.zeros(6), self.true
        for i in range(d.ncon):
            a, b = d.contact[i].geom1, d.contact[i].geom2
            bad = t["is_arm"][a] or t["is_arm"][b]
            bad |= t["is_bulb"][a] and not t["goes_with_bulb"][b] or t["is_bulb"][b] and not t["goes_with_bulb"][a]
            for x, y in ((a, b), (b, a)):
                bad |= (
                    t["is_tool"][x] and not t["wanted"][y] and t["pair"][x].split("_")[0] != t["pair"][y].split("_")[0]
                )
            if bad and d.contact[i].dist < 0:  # note when it began and the largest force in N
                mujoco.mj_contactForce(self.true_m, d, i, f)
                bump = self.bumps.setdefault(tuple(sorted((t["pair"][a], t["pair"][b]))), [round(d.time, 1), 0])
                bump[1] = max(bump[1], round(f[0]))
            if t["is_glass"][a] or t["is_glass"][b]:
                mujoco.mj_contactForce(self.true_m, d, i, f)
                self.hardest = max(self.hardest, f[0])

    # Setting up and checking. The robot does not get to know these

    def bulb_in_hand(self):
        """the right gripper holds a new bulb, turned somehow"""
        arm, bulb = self.right, self.d.joint("bulb")
        turn = self.random.uniform(0, 2 * np.pi)
        spin = np.array([np.cos(turn / 2), 0, 0, np.sin(turn / 2)])
        motion = arm.grip(True, 0.8)
        for _ in motion:
            tool = self.d.body("right_tool0")
            q = np.empty(4)
            mujoco.mju_mulQuat(q, tool.xquat, spin)
            bulb.qpos[:] = [*(tool.xpos + tool.xmat.reshape(3, 3) @ [0, 0, PADS - GLASS_AT]), *q]
            bulb.qvel[:] = 0
            self.tick()
        for _ in arm.wait(0.3):
            self.tick()
        self.hardest, arm.most[:] = 0, 0

    def bulb_in_lamp(self, depth=0.0222):
        """an old bulb is in the socket, almost to the end"""
        s, turn = self.true_d.body(self.prefix + "socket"), 2 * np.pi * ((depth - 0.0075) / PITCH - 0.5)
        q = np.empty(4)
        mujoco.mju_mulQuat(q, s.xquat, np.array([np.cos(turn / 2), 0, 0, np.sin(turn / 2)]))
        self.true_d.joint("bulb").qpos[:] = [*(s.xpos + s.xmat.reshape(3, 3) @ [0, 0, depth]), *q]
        mujoco.mj_forward(self.true_m, self.true_d)

    @property
    def depth(self):
        """how deep the bulb is in the socket, in mm. It touches the contact at 22.5"""
        s = self.true_d.body(self.prefix + "socket")
        return 1000 * float((self.true_d.body("bulb").xpos - s.xpos) @ s.xmat.reshape(3, 3)[:, 2])

    @property
    def in_hand(self):
        tool = self.true_d.body("right_tool0")
        glass = self.true_d.geom("bulb_glass").xpos - tool.xpos - tool.xmat.reshape(3, 3) @ [0, 0, PADS]
        return float(np.linalg.norm(glass)) < 0.015


__all__ = ["DEPTH", "SOCKET", "World", "from_afar"]
