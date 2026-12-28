#!/usr/bin/env python3
"""Drive the robot and move its arms by hand, and see what its cameras see.   ./run.sh drive [SEED]

It prints the address of a page for the browser. No ROS, SLAM or skills are involved, only the garden, the robot and the wind."""

import copy
import json
import multiprocessing
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import mujoco
import numpy as np
from garden import START, build_garden, fold_arms
from husky import STOWED
from night import LIT, OLD, Bulbs
from robot import STEP, Arm
from scene import Wind

PORT = 8090
SIDES = {"left": "left_", "right": "right_"}
VIEWS = {"world": (800, 500), "left": (480, 360), "right": (480, 360)}  # the RealSense sees 4:3 here
FASTEST, SPEED_UP = np.array([0.8, 1.2]), np.array([1.0, 2.0])  # m/s and rad/s, and how fast they change
HAND, TWIST, JOINT = 0.15, 0.6, 1.0  # m/s, rad/s and the limit of a joint in rad/s
FORGET = 0.5  # s without a message from the page, then everything stops
BEHIND = 0.1  # rad, a pushed arm goes no further than this ahead of its joints
STUCK = 0.2  # rad, a planned motion stops when a joint is so far behind
TINY = 0.004  # a thing smaller than this part of its distance is not drawn
# Both arms in front of the robot, cameras forward. The straight way there from the folded arms is free
READY = {
    "left_": [-0.157, -1.694, 2.049, -0.506, 1.416, 0.023],
    "right_": [-0.609, 0.222, -2.056, 1.652, 0.969, 0.103],
}
LIGHTS = {"mast": True, "left": True, "right": True, "lamps": False, "day": False, "shadows": True}


def around(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


class Robot:
    """The simulation. The page only changes `wish`, everything else happens in `step`"""

    def __init__(self, seed=1, lamps=4):
        self.garden = build_garden(seed, lamps)
        m = self.m = self.garden.model
        d = self.d = mujoco.MjData(m)
        fold_arms(m, d, self.garden.joints)
        self.wind, self.bulbs = Wind(m, seed=seed), Bulbs(m, d, lamps)
        self.body, self.pose, self.v = m.body("robot").id, np.array(START), np.zeros(2)
        mujoco.mj_forward(m, d)
        random = np.random.default_rng(seed)
        self.arms = {s: Arm(m, d, s, self.garden.joints, random) for s in STOWED}
        self.lock = threading.Lock()
        self.wish, self.heard = {}, 0.0
        self.closed = dict.fromkeys(STOWED, False)
        self.motion, self.says, self.steps, self.blocked = {}, "", 0, False
        self._find_things()

    def _find_things(self):
        m, d = self.m, self.d
        names = [m.body(b).name for b in m.geom_bodyid]
        self.own = m.body_rootid[m.geom_bodyid] == self.body
        self.hull = np.flatnonzero(self.own & (m.body_weldid[m.geom_bodyid] == 0))  # all but the arms
        lamp = np.array([n.endswith(("_lamp", "_socket", "_shown")) or n == "bulb" for n in names])
        top = d.geom_xpos[:, 2] + m.geom_aabb[:, 5]
        plane = m.geom_type == mujoco.mjtGeom.mjGEOM_PLANE
        self.fixed = ~self.own & ~lamp & ~plane & (top > 0.05)
        self.others = np.flatnonzero(self.fixed)
        self.try_m, self.try_d = copy.copy(m), mujoco.MjData(m)  # to look ahead

    # What the page asks for

    def press(self, name, side=None):
        """a button that is pressed once"""
        with self.lock:
            self.says = ""
            if name == "grip":
                self.closed[side] = not self.closed[side]
                self.d.ctrl[self.arms[side].fingers] = 255 * self.closed[side]
            elif name in ("ready", "fold"):
                self.motion[side] = self._move(side, name)
            elif name == "stop":
                self.wish, self.motion, self.v[:] = {}, {}, 0
                self.says = "stopped"

    def _move(self, side, name):
        arm = self.arms[side]
        goals = [READY[side]] if name == "ready" else [READY[side], STOWED[side]]
        if name == "fold" and abs(arm.angles - STOWED[side]).max() < 0.05:
            return
        for goal in goals:
            yield from arm.move_joints(goal, 0.5)

    # One step of 4 ms

    def step(self):
        with self.lock:
            wish = self.wish if time.monotonic() - self.heard < FORGET else {}
            self._drive(np.array(wish.get("drive", (0, 0)), float))
            for side, arm in self.arms.items():
                self._arm(side, arm, np.array(wish.get(side, [0] * 6), float))
            self.wind.gust_for(STEP)
            self.bulbs.rest()
            mujoco.mj_step(self.m, self.d, round(STEP / self.m.opt.timestep))
            self.steps += 1

    def _drive(self, command):
        most = SPEED_UP * STEP
        self.v += np.clip(np.clip(command, -1, 1) * FASTEST - self.v, -most, most)
        if not self.v.any():
            self.blocked = False
            return
        if self.steps % 5 == 0:
            now, soon = self._room(self.pose), self._room(self._after(0.04))
            self.blocked = soon < 0.01 and soon < now
        if self.blocked:
            self.v[:], self.says = 0, "something is in the way"
            return
        self.says = ""
        self.pose = self._after(STEP)
        self._put(self.m, self.pose)

    def _after(self, seconds):
        x, y, a = self.pose
        middle = a + self.v[1] * seconds / 2
        way = self.v[0] * seconds
        return np.array([x + way * np.cos(middle), y + way * np.sin(middle), a + self.v[1] * seconds])

    def _put(self, m, pose):
        m.body_pos[self.body, :2] = pose[:2]
        m.body_quat[self.body] = [np.cos(pose[2] / 2), 0, 0, np.sin(pose[2] / 2)]

    def _room(self, pose):
        """distance to the next thing if the robot stood there, below 0 if it is inside of it"""
        m, d, room = self.try_m, self.try_d, 0.05
        self._put(m, pose)
        d.qpos[:] = self.d.qpos
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        mujoco.mj_collision(m, d)
        near = np.linalg.norm(d.geom_xpos[self.others, :2] - pose[:2], axis=1) - m.geom_rbound[self.others] < 0.9
        for g in self.others[near]:
            for h in self.hull:
                room = min(room, mujoco.mj_geomDistance(m, d, h, g, 0.05, None))
        for c in d.contact[: d.ncon]:  # the arms
            if any(self.own[c.geom]) and any(self.fixed[c.geom]):
                room = min(room, c.dist)
        return room

    def _arm(self, side, arm, jog):
        now = self.d.qpos[arm.qpos]
        arm.feel()
        if jog.any():
            self.says = ""
            self.motion.pop(side, None)
            self._jog(arm, np.clip(jog, -1, 1), now)
        elif side in self.motion:
            if abs(arm.angles - now).max() > STUCK:
                self.motion.pop(side)
                arm.aim(now)
                self.says = f"the {side[:-1]} arm is stuck, stopped"
            elif next(self.motion[side], "end") == "end":
                self.motion.pop(side, None)

    def _jog(self, arm, jog, now):
        """the first three numbers move the hand forward, left and up as seen from the robot. The others turn it: left and
        up as in the picture of its camera, and around the direction in which it points"""
        _, turn, jac = arm.pose()
        way = around(self.pose[2]) @ jog[:3] * HAND
        twist = turn @ np.array([-jog[4], jog[3], jog[5]]) * TWIST
        speed = jac.T @ np.linalg.solve(jac @ jac.T + 2e-3 * np.eye(6), np.r_[way, twist])
        speed *= min(1, JOINT / max(1e-9, abs(speed).max()))
        low, high = self.m.jnt_range[[self.m.dof_jntid[v] for v in arm.dofs]].T
        arm.aim(np.clip(np.clip(arm.angles + speed * STEP, now - BEHIND, now + BEHIND), low, high))

    # What the page shows

    def state(self):
        """for the pictures"""
        with self.lock:
            return self.d.qpos.copy(), self.pose.copy()

    def report(self):
        with self.lock:
            touch = set()
            for c in self.d.contact[: self.d.ncon]:
                mine = self.own[c.geom]
                if mine.any() and not mine.all() and c.dist < 0:
                    touch.add(self.m.body(self.m.geom_bodyid[c.geom[int(mine[0])]]).name or "world")
            return dict(
                x=round(self.pose[0], 2), y=round(self.pose[1], 2), speed=round(float(self.v[0]), 2),
                force={s[:-1]: round(float(np.linalg.norm(a.felt[:3]))) for s, a in self.arms.items()},
                closed={s[:-1]: c for s, c in self.closed.items()}, busy=[s[:-1] for s in self.motion],
                touch=sorted(touch), says=self.says,
            )  # fmt: skip

    def run(self):
        begin, done = time.monotonic(), 0
        while True:
            self.step()
            done += 1
            late = time.monotonic() - begin - done * STEP
            if late < 0:
                time.sleep(-late)
            elif late > 0.2:  # too slow: go on from here
                begin, done = time.monotonic(), 0


class Painter:
    """Draws one view. It lives in its own process, as drawing without a graphics card is slow"""

    def __init__(self, view, seed, lamps):
        self.view, self.seed, self.lamps, self.scenes = view, seed, lamps, {}
        self.look = mujoco.MjvOption()
        self.look.sitegroup[:] = 0  # marks of the simulator, such as a ball between the fingers. No camera sees them
        self.scene(False)

    def scene(self, day):
        if day not in self.scenes:
            m = build_garden(self.seed, self.lamps, night=not day).model
            d = mujoco.MjData(m)
            m.vis.quality.shadowsize = 2048
            for i in range(m.nlight):  # one shadow for each hand is enough
                if m.light(i).name.endswith("flash+"):
                    m.light_castshadow[i] = 0
            w, h = VIEWS[self.view]
            self.scenes[day] = m, d, mujoco.Renderer(m, h, w), Bulbs(m, d, self.lamps)
        return self.scenes[day]

    def paint(self, qpos, pose, lights, orbit):
        m, d, renderer, bulbs = self.scene(lights["day"])
        for i in range(m.nlight):
            name = m.light(i).name
            if "flash" in name:
                m.light_active[i] = lights["mast" if name == "flash_mast" else name.split("_")[0]]
            elif name.endswith("glow"):
                m.light_active[i] = lights["lamps"]
        for k in range(self.lamps):
            bulbs.show(f"{k}_shown", LIT if lights["lamps"] else OLD)
        robot = m.body("robot").id
        m.body_pos[robot, :2] = pose[:2]
        m.body_quat[robot] = [np.cos(pose[2] / 2), 0, 0, np.sin(pose[2] / 2)]
        d.qpos[:] = qpos
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        mujoco.mj_camlight(m, d)
        camera = f"{self.view}_camera"
        if self.view == "world":
            camera = mujoco.MjvCamera()
            camera.lookat[:] = [*pose[:2], 0.9]
            camera.azimuth, camera.elevation = np.degrees(pose[2]) + orbit[0], orbit[1]
            camera.distance = orbit[2]
        renderer.update_scene(d, camera, self.look)
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = lights["shadows"]
        leave_out_tiny(m, renderer.scene)
        picture = renderer.render()
        if not lights["day"]:  # a camera exposes longer at night
            picture = (255 * (picture / 255) ** 0.6).astype(np.uint8)
        return picture


def leave_out_tiny(m, scene):
    """most shapes are the threads of the sockets, too small to see, but they take most of the time"""
    eye, kept = (np.array(scene.camera[0].pos) + np.array(scene.camera[1].pos)) / 2, 0
    same = "type dataid objtype objid category matid texcoord segid emission specular shininess reflectance camdist"
    for i in range(scene.ngeom):
        g = scene.geoms[i]
        if g.objtype == mujoco.mjtObj.mjOBJ_GEOM and g.type != mujoco.mjtGeom.mjGEOM_PLANE:
            if g.rgba[3] == 0 or 0 < m.geom_rbound[g.objid] < TINY * np.linalg.norm(g.pos - eye):
                continue
        if kept != i:
            to = scene.geoms[kept]
            for name in (*same.split(), "modelrbound", "transparent"):
                setattr(to, name, getattr(g, name))
            to.size[:], to.pos[:], to.mat[:], to.rgba[:] = g.size, g.pos, g.mat, g.rgba
        kept += 1
    scene.ngeom = kept


def paint_forever(pipe, *settings):
    import cv2

    painter = Painter(*settings)
    try:
        while True:
            picture = painter.paint(*pipe.recv())
            pipe.send(cv2.imencode(".jpg", picture[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes())
    except (EOFError, KeyboardInterrupt):
        pass


class Studio:
    """Keeps the newest picture of every view"""

    def __init__(self, robot, seed, lamps=4):
        self.robot, self.lights, self.orbit = robot, dict(LIGHTS), [35.0, -20.0, 4.0]
        self.news, self.pictures = threading.Condition(), dict.fromkeys(VIEWS, (0, b""))
        self.processes = multiprocessing.get_context("spawn")
        for view in VIEWS:
            threading.Thread(target=self.ask, args=(view, seed, lamps), daemon=True).start()

    def ask(self, view, *settings):
        here, there = self.processes.Pipe()
        self.processes.Process(target=paint_forever, args=(there, view, *settings), daemon=True).start()
        there.close()
        try:
            while True:
                here.send((*self.robot.state(), dict(self.lights), list(self.orbit)))
                picture = here.recv()
                with self.news:
                    self.pictures[view] = self.pictures[view][0] + 1, picture
                    self.news.notify_all()
        except (EOFError, OSError):
            print(f"the view {view} has stopped", flush=True)

    def next(self, view, last):
        with self.news:
            self.news.wait_for(lambda: self.pictures[view][0] != last, timeout=20)
            return self.pictures[view]


def handler(robot, studio):
    class Page(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def answer(self, body, kind, code=200):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            view = self.path.partition("?")[0].strip("/")
            if view == "":
                return self.answer((Path(__file__).parent / "drive.html").read_bytes(), "text/html; charset=utf-8")
            if view not in VIEWS:
                return self.answer(b"not here", "text/plain", 404)
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=next")
            self.end_headers()
            last = 0
            try:
                while True:
                    last, picture = studio.next(view, last)
                    if picture:
                        head = f"--next\r\nContent-Type: image/jpeg\r\nContent-Length: {len(picture)}\r\n\r\n"
                        self.wfile.write(head.encode() + picture + b"\r\n")
            except OSError:
                pass  # the page was closed

        def do_POST(self):
            try:
                ask = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                if "wish" in ask:
                    with robot.lock:
                        robot.wish, robot.heard = check(ask["wish"]), time.monotonic()
                if "press" in ask:
                    side = SIDES[ask["side"]] if ask["press"] != "stop" else None
                    robot.press(ask["press"], side)
                if ask.get("light") in LIGHTS:
                    studio.lights[ask["light"]] = not studio.lights[ask["light"]]
                if "orbit" in ask:
                    a, e, far = map(float, ask["orbit"])
                    studio.orbit = [a, float(np.clip(e, -89, 0)), float(np.clip(far, 1, 25))]
            except (KeyError, TypeError, ValueError):
                return self.answer(b"{}", "application/json", 400)
            self.answer(json.dumps({**robot.report(), "lights": studio.lights}).encode(), "application/json")

    return Page


def check(wish):
    """only numbers of the right count"""
    out = {}
    for name, key, count in (("drive", "drive", 2), *((n, s, 6) for n, s in SIDES.items())):
        if name in wish:
            numbers = [float(x) for x in wish[name]]
            if len(numbers) != count or not np.isfinite(numbers).all():
                raise ValueError(name)
            out[key] = numbers
    return out


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    robot = Robot(seed)
    studio = Studio(robot, seed)
    server = ThreadingHTTPServer(("0.0.0.0", PORT), handler(robot, studio))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    page = os.environ.get("PAGE", f"http://localhost:{PORT}")
    print(f"Garden {seed}: open {page} in the browser. Ctrl+C ends it.", flush=True)
    try:
        robot.run()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
