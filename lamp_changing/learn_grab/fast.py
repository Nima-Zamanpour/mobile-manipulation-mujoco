"""A fast simulation of only the last part of the grab, to train the network: the left arm, the lamp in the wind, and the rest of
the robot standing still. The physics is the same as in the garden.

The lidar is not simulated ray by ray. Whether it sees the lamp is calculated with a few rays, and its errors are drawn as they
were measured in the garden (errors.npz). So the network gets a lamp position that is as wrong, late and incomplete as the real one.
The same goes for the camera of the hand: camera.npz tells how wrong learn_see is about the neck in drawn pictures.
The true position only goes into the reward, and to a teacher: a network that shows the other one how to move, but is never on the
robot."""

import math
import sys
import warnings
from pathlib import Path

import mujoco
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]
from bulb import DEPTH, add_bulb  # noqa: E402
from husky import STOWED, add_robot, tune_motors  # noqa: E402
from robot import STEP  # noqa: E402
from scene import add_lamp, add_pole, empty  # noqa: E402
from sense import (  # noqa: E402
    CLOSING,
    DEVELOP,
    EVERY,
    FAST,
    PICTURE,
    TURNING,
    Sense,
    beyond,
    from_camera,
    joint_speed,
)
from skills import HELD, TOUCH  # noqa: E402

DOWN = 0.86  # m below the true hook the pads should hold the lamp
PATIENCE = 12.0  # s, as for the current grab
LATE, BETWEEN = 0.04, 0.05  # s, of the lidar
VIEW = np.tan(np.radians(21)) * np.array([4 / 3, 1])  # how far a picture reaches to the side and up, for 1 m ahead
ALONG = np.linspace(-0.035, 0.055, 7)  # m, points on the neck, from the place where the fingers should hold it
ROOM = 0.05  # m, the left arm should stay so far away from the rest of the robot


def model():
    s = empty()
    pole = s.worldbody.add_body(name="pole_body")
    add_pole(pole, (0, 0, 0))
    add_lamp(s, (0, 0, 0))
    add_bulb(s.body("socket").add_body(name="old_bulb", pos=[0, 0, DEPTH]), touch=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        names = add_robot(s, (0, 0), 0.0)
        for n, x in zip(names, STOWED["right_"]):  # the right arm stands still, so it needs no joints
            j = s.joint("right_" + n)
            q, turn = np.empty(4), np.empty(4)
            mujoco.mju_axisAngle2Quat(turn, np.array(j.axis), x)
            mujoco.mju_mulQuat(q, np.array(j.parent.quat), turn)
            j.parent.quat = q
        for kind in ("equalities", "actuators", "sensors", "tendons", "joints"):
            for x in list(getattr(s, kind)):
                if x.name.startswith("right_") or getattr(x, "name1", "").startswith("right_"):
                    s.delete(x)
        m = s.compile()
    tune_motors(m, "left_", names)
    for g in range(m.ngeom):  # tells when something is near, but without a force before it touches
        if m.body(m.geom_bodyid[g]).name.startswith("right_") and m.geom_contype[g]:
            m.geom_gap[g] = ROOM
    m.opt.density, m.opt.viscosity = 1.2, 1.8e-5
    m.opt.integrator = mujoco.mjtIntegrator.mjINT_EULER  # twice as fast, and the motors are soft enough for it
    return m, names


def _rays():
    """points on the lamp, seen from the side: how far below the hook, and how far to the side"""
    low = np.array([0.835, 0.855, 0.875, 0.895, 0.93, 0.95, 0.97, 0.99, 1.01, 1.03, 1.045])
    wide = np.where(low < 0.9, 0.028, np.interp(low, [0.93, 1.05], [0.06, 0.17]))
    return np.array([(u, 0.9 * r * k) for u, r in zip(low, wide) for k in (-1, -0.5, 0, 0.5, 1)])


class Fast:
    """One arm that practises. `starts` and `errors` are the files that starts.py and errors.py make. Beside `errors` is
    camera.npz from learn_see/camera_errors.py. For the `teacher`, reset and step return what it gets"""

    def __init__(self, seed, starts, errors, teacher=False):
        self.random, self.teacher = np.random.default_rng(seed), teacher
        self.starts, self.errors = dict(np.load(starts)), dict(np.load(errors))
        self.sight = dict(np.load(Path(errors).with_name("camera.npz")))
        self.m, self.names = model()
        m = self.m
        self.d, self.plan, self.rays = mujoco.MjData(m), mujoco.MjData(m), _rays()
        joints = [m.joint("left_" + n) for n in self.names]
        self.q = np.array([j.qposadr[0] for j in joints])
        self.v = np.array([j.dofadr[0] for j in joints])
        self.motors = np.array([m.actuator("left_" + n).id for n in self.names])
        self.fingers = m.actuator("left_gripper_fingers_actuator").id
        self.driver = m.joint("left_gripper_right_driver_joint").qposadr[0]
        self.swing = m.joint("swing").qposadr[0], m.joint("swing").dofadr[0]
        self.grip, self.lamp, self.pole = m.site("left_grip").id, m.body("lamp").id, m.body("pole_body").id
        self.eye, self.robot, self.lens = m.site("lidar").id, m.body("robot").id, m.camera("left_camera").id
        self.sensor = np.concatenate([np.arange(3) + m.sensor("left_" + k).adr[0] for k in ("force", "torque")])
        names = [m.body(b).name for b in m.geom_bodyid]
        self.is_lamp = np.array([n in ("lamp", "socket", "old_bulb") for n in names])
        self.is_tool = np.array([n.startswith("left_gripper") for n in names])
        self.is_arm = np.array([n.startswith("left_") for n in names]) & ~self.is_tool
        self.jac = np.zeros((6, m.nv))

    def reset(self, start=None):
        m, d, r, s, e = self.m, self.d, self.random, self.starts, self.errors
        i = int(r.integers(len(s["q"]))) if start is None else start
        k = s["error"][i]
        self.hook = s["true_hook"][i]
        m.body_pos[self.lamp] = m.body_pos[self.pole] = self.hook
        a = s["pole"][i] / 2
        m.body_quat[self.pole] = [np.cos(a), 0, 0, np.sin(a)]
        mujoco.mj_resetData(m, d)
        shot = s["shots"][i][r.integers(s["shots"].shape[1])]
        d.qpos[self.swing[0] :][:4], d.qvel[self.swing[1] :][:3] = shot[:4], shot[4:7]
        self.mean, self.gust, self.now = s["mean"][i], s["gust"][i], shot[7:].copy()
        self.angles = s["q"][i].copy()
        d.qpos[self.q] = self.angles
        self._aim()
        mujoco.mj_forward(m, d)
        self.bias, self.noise = e["bias"][k], e["noise"][k]
        self.shift, self.offset = np.zeros(3), r.normal(0, [1.0] * 3 + [0.03] * 3)
        self.felt, self.times, self.slopes, self.waiting = np.zeros(6), [], [], []
        self.hardest, self.nearest, self.twist, self.far = 0.0, ROOM, 0.0, 0.0  # only for the statistics
        self.finger, self.closed_for, self.hits, self.steps, self.missed = 0.0, 0.0, 0, 0, 0
        self.next, self.told, self.pushed = 0.0, False, False
        c = self.sight  # what stays the same for this lamp, and what changes from picture to picture
        self.lamp_off, self.lamp_sure = c["stays"] * r.normal(size=5), c["lamp"] * r.normal(size=5)
        self.worse = r.uniform(1, 1.6)  # in the garden, the camera was sometimes more wrong than in the measurement
        self.flow, self.shoot, self.film = r.normal(size=5), 0.0, []
        self.sense = Sense(
            s["hook"][i],
            float(s["below"][i]),
            s["rest"][i],
            s["home"][i],
            s["turn"][i],
            s["away"][i],
            s["wide"][i],
            0.0,
        )
        s = self.sense  # the teacher gets the same numbers, but from a lidar without errors that is never late
        self.exact = Sense(self.hook, DOWN, s.rest, s.home, s.turn, s.away, s.wide, 0.0)
        self.true_times, self.true_slopes = [], []
        self.start = 1e9
        self._pose()
        for _ in range(25):  # it has watched the lamp before
            self._run(np.zeros(6), 0.0)
        self.start = self.sense.start = self.exact.start = d.time
        if r.random() < 0.5:  # the camera has only just begun
            self.film, self.sense.shots, self.sense.sight = [], [], None
        self.worth, self.last = self._worth(), np.zeros(7)
        return self._look()

    def _aim(self):
        self.d.ctrl[self.motors] = -self.m.actuator_biasprm[self.motors, 1] * self.angles

    def _pose(self):
        m, p = self.m, self.plan
        p.qpos[self.q] = self.angles
        mujoco.mj_kinematics(m, p)
        mujoco.mj_comPos(m, p)
        mujoco.mj_jacSite(m, p, self.jac[:3], self.jac[3:], self.grip)
        self.place, self.frame = p.site_xpos[self.grip].copy(), p.site_xmat[self.grip].reshape(3, 3).copy()

    def _run(self, speed, finger):
        """20 ms with constant joint speeds. Returns the hardest unwanted touch of the lamp and how much room there is between
        the arm and the rest of the robot, at most ROOM"""
        m, d, r, bad, room = self.m, self.d, self.random, 0.0, ROOM
        t = STEP * EVERY
        self.now += -t * self.now / 1.5 + r.normal(0, 1, 3) * [1, 1, 0.15] * self.gust * np.sqrt(2 * t / 1.5)
        m.opt.wind[:] = self.mean + self.now
        noise = r.normal(0, 1, (EVERY, 6)) * [1, 1, 1, 0.03, 0.03, 0.03]
        for k in range(EVERY):
            self.angles = self.angles + speed * STEP
            self._aim()
            self.finger = float(np.clip(self.finger + finger * CLOSING * STEP, 0, 255))
            d.ctrl[self.fingers] = self.finger
            mujoco.mj_step(m, d, round(STEP / m.opt.timestep))
            raw = -d.sensordata[self.sensor] + self.offset + noise[k]
            self.felt += 0.15 * (raw - self.felt)
            self.hits = self.hits + 1 if self.finger < 1 and self.felt[:3] @ self.felt[:3] > TOUCH**2 else 0
            if self.hits > 5:
                self.pushed = True
            if d.ncon:
                a, b = d.contact.geom.T
                arm, tool, lamp = (x[a] | x[b] for x in (self.is_arm, self.is_tool, self.is_lamp))
                wrong = arm | (tool & ~lamp & ~(self.is_tool[a] & self.is_tool[b]))
                for i in np.flatnonzero(wrong):
                    if not lamp[i]:
                        room = min(room, d.contact.dist[i])
                    if lamp[i]:
                        f = np.zeros(6)
                        mujoco.mj_contactForce(m, d, i, f)
                        bad = max(bad, f[0])
            if d.time > self.next - STEP / 2:
                self.next = d.time + BETWEEN
                self._lidar()
            if d.time > self.shoot - STEP / 2:
                self.shoot = d.time + PICTURE
                self.film.append((d.time, *self._picture()))
        while self.film and self.film[0][0] <= d.time - DEVELOP + 1e-6:
            self.sense.shot(*self.film.pop(0))
        while self.waiting and self.waiting[0][0] <= d.time - LATE + 1e-6:
            t, slope = self.waiting.pop(0)
            self.times.append(t), self.slopes.append(slope)
        down = self._neck()[1]
        self.true_times.append(d.time), self.true_slopes.append(-down[:2] / down[2])
        return bad, room

    def _neck(self):
        down = -self.d.xmat[self.lamp].reshape(3, 3)[:, 2]
        return self.hook + DOWN * down, down

    def visible(self):
        """which part of the lamp is not hidden by the robot"""
        m, d, eye = self.m, self.d, self.d.site_xpos[self.eye]
        down = -d.xmat[self.lamp].reshape(3, 3)[:, 2]
        side = np.cross(down, self.hook + down - eye)
        side /= np.linalg.norm(side)
        way = self.hook + self.rays[:, :1] * down + self.rays[:, 1:] * side - eye
        far, hit = np.zeros(len(way)), np.zeros(len(way), np.int32)
        groups = np.array([1, 1, 1, 0, 0, 0], np.uint8)
        mujoco.mj_multiRay(m, d, eye, way.ravel(), groups, 1, m.body("lidar").id, hit, far, None, len(way), 1.0)
        return 1 - (m.body_rootid[m.geom_bodyid[hit]] == self.robot)[hit >= 0].sum() / len(way)

    def _lidar(self):
        r, e = self.random, self.errors
        seen = self.visible()
        if self.start < 1e8 and r.random() > np.interp(seen, e["part"], e["chance"]):
            return
        rough = np.interp(seen, e["part"], e["rough"]) * self.noise
        self.shift = 0.6 * self.shift + 0.8 * r.normal(0, 1, 3) * rough
        way = self._neck()[0] + self.bias + self.shift - self.sense.hook
        self.waiting.append((self.d.time, -way[:2] / way[2]))

    def _picture(self):
        """what the network of the camera would say now"""
        d, r, c = self.d, self.random, self.sight
        self.flow = c["keeps"] * self.flow + np.sqrt(1 - c["keeps"] ** 2) * r.normal(size=5)
        neck, down = self._neck()
        eye, turn = d.cam_xpos[self.lens].copy(), d.cam_xmat[self.lens].reshape(3, 3) * [1, -1, -1]
        far, neck, down = np.linalg.norm(neck - d.site_xpos[self.grip]), (neck - eye) @ turn, down @ turn
        x = neck + ALONG[:, None] * down
        outside = (np.abs(x[:, :2]) - VIEW * np.maximum(x[:, 2:], 0.05)).max(1)
        part = np.mean((x[:, 2] > 0.05) & (outside < 0))
        if neck[2] < 0.05 or outside.min() > 0.015 or r.random() > np.interp(part, c["parts"], c["chance"]):
            return (False,)
        sure = c["sure"][int(part > 0.99)]
        sure = (
            np.array([np.interp(far, c["far"], x) for x in sure.T]) + self.lamp_sure + c["flicker"] * r.normal(size=5)
        )
        like = np.array([0.5 + 0.5 * math.erf(x / math.sqrt(2)) for x in self.flow])
        wave = [np.interp(x, np.linspace(0.005, 0.995, 41), s) for x, s in zip(like, c["shape"])]
        wrong = self.worse * (self.lamp_off + c["vary"] * wave) * np.exp(sure)
        true = np.array([neck[0] / neck[2], neck[1] / neck[2], np.log(neck[2] / 0.2), down[0], down[2]])
        return True, *from_camera(true + wrong, sure, eye, turn)

    def _look(self):
        self.sense.lamp(self.times, self.slopes)
        self._pose()
        return self.told_teacher() if self.teacher else self._seen_by(self.sense)

    def _seen_by(self, sense):
        d = self.d
        q, v, width = d.qpos[self.q], d.qvel[self.v], d.qpos[self.driver]
        return sense.look(d.time, self.place, self.frame, self.angles, q, v, width, self.finger, self.felt)

    def told_teacher(self):
        self.exact.lamp(self.true_times, self.true_slopes)
        return self._seen_by(self.exact)

    def _worth(self):
        """how good the true situation is, only for the reward"""
        neck, down = self._neck()
        hand, frame = self.d.site_xpos[self.grip], self.d.site_xmat[self.grip].reshape(3, 3)
        way = frame.T @ (neck - hand)
        self.way = way - [0, 0, 0.004]
        tilt = np.arccos(np.clip(abs(frame[:, 1] @ down), -1, 1))
        far = np.sqrt(self.way @ self.way)
        return -3 * min(far, 0.5) - 1.0 * max(0, 0.08 - far) / 0.08 * min(tilt, 1) + 1.0 * max(0, 1 - far / 0.05)

    def speed(self, action):
        """joint speeds for an action of the network"""
        return joint_speed(self.jac[:, self.v], self.frame, action)

    def step(self, action):
        """Returns what the network sees, the reward, and None or how it ended"""
        action = np.clip(action, -1, 1)
        self.pushed = False
        bad, room = self._run(self.speed(action), 1.0 if action[6] > 0 else -1.0)
        d, self.steps = self.d, self.steps + 1
        width = d.qpos[self.driver]
        self.closed_for = self.closed_for + STEP * EVERY if self.finger > 254 else 0.0
        self.told &= self.finger > 1
        worth, end = self._worth(), None
        reward = 2 * (worth - self.worth) - 0.02 - 0.003 * ((action - self.last)[:6] ** 2).sum()
        self.worth = worth
        push = np.linalg.norm(d.sensordata[self.sensor[:3]])
        reward -= 0.002 * max(0, push - 20) + 0.02 * bad + 0.1 * (1 - max(0, room) / ROOM)
        twist = np.arccos(np.clip((np.trace(self.sense.turn.T @ self.frame) - 1) / 2, -1, 1))  # from how it waited
        # only near where it waited did the planner check that the arm is free
        far = np.clip(beyond(self.place, self.sense.home, self.sense.turn, self.sense.wide) / 0.05, 0, 1)
        reward -= 0.02 * twist + 0.05 * far
        if self.closed_for > 0.45 and not self.told:  # closed, but not around the neck
            self.told = True
            self.missed += 1
            reward -= 3.0
        if self.closed_for > 0.4 and HELD[0] < width < HELD[1]:
            x, y, z = self.way
            good = abs(x) < 0.012 and abs(y) < 0.03 and -0.015 < z < 0.02
            reward += 10 + 2 * np.exp(-((z / 0.008) ** 2)) - 3 * min(1, twist) - 3 * far if good else -4
            end = "caught" if good else "badly held"
        elif room < 0:
            reward, end = reward - 12, "touched itself"
        elif self.pushed or bad > 60 or push > 200:
            reward, end = reward - 10, "pushed"
        elif d.time - self.start > PATIENCE:
            end = "too late"
        self.last = action
        self.hardest, self.nearest, self.twist = max(self.hardest, bad), min(self.nearest, room), twist
        self.far = far
        return self._look(), float(reward), end


class Expert:
    """The current grab (Job._follow_and_close) as an action every 20 ms"""

    def __init__(self):
        self.back, self.close = None, None

    def __call__(self, e):
        s = e.sense
        if self.back is None:
            self.back = s.away
        z, now, back = s.turn[:, 2], e.d.time, self.back
        blind = now - s.times[-1] > 0.25
        place, velocity, _ = s.at(now + 0.04)
        place = place + 0.008 * z
        away = place - s.home
        far = np.linalg.norm(away[:2])
        if blind and self.close is None:
            place, velocity = s.home, 0 * velocity
        elif far > s.wide:
            place, velocity, back = s.home + away * s.wide / far, 0 * velocity, max(back, 0.08)
        way, w = place - back * z - e.place, turned(s.turn, e.frame)
        across, _, ahead = np.abs(s.turn.T @ way)
        near = across < 0.010 and abs(way[2]) < 0.020 and not blind
        if self.close is None:
            back = np.clip(back + (-0.25 if near else 0.15) * STEP * EVERY, 0, s.away)
            if back == 0 and near and ahead < 0.015:
                self.close = now
        else:
            slow = np.clip(1 - (now - self.close - 0.25) / 0.4, 0, 1)
            velocity, way = slow * velocity, slow * way
            if slow == 0:  # it did not catch the lamp, once more
                self.close, back = None, s.away
        self.back = back
        turn = e.frame.T @ (velocity + 7 * way) / FAST, e.frame.T @ (8 * w) / TURNING
        return np.r_[turn[0], turn[1], 1.0 if self.close else -1.0]


def turned(goal, frame):
    q, w = np.empty(4), np.empty(3)
    mujoco.mju_mat2Quat(q, (goal @ frame.T).ravel())
    mujoco.mju_quat2Vel(w, q, 1.0)
    return w
