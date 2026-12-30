"""Makes the pictures of the left gripper camera for the recordings of approach.py, each lamp with other shapes, colors and
light.   pictures.py RECORDINGS OUT LOOKS [PROCESSES] [PICTURES] [ASIDE]        PICTURES of each look, and for which part of
them the lamp is put somewhere else, so that the neck is also at the edge or out of sight

The labels come from the simulation. They are only for training and for scoring, the robot never gets them. As on a real robot,
the camera is mounted a little crooked, blurs what moves fast, and has noise."""

import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from garden import build_garden  # noqa: E402
from night import OLD  # noqa: E402

WIDE, HIGH = 160, 120  # of the pictures. They are drawn twice as large, which makes smooth edges
KINDS = "cone", "drum", "bell", "globe", "plate"
BOTTOM = 0.915  # m below the hook, here the neck ends in the shade
HOLD = 0.39  # part of the neck above the place where the fingers should hold it, as for the first lamp
AT_SHADE = 0.91  # m below the hook, the origin of the mesh of the shade
# The lamp shows a copy of its bulb. Drawing the others takes most of the time, and this camera hardly ever sees them
HIDDEN = "bulb", "husky", "lidar", "left_gripper_base_mount", "right_gripper_base_mount", "right_gripper_base"
LABELS = "neck 3, axis 3, radius, pixels, lidar neck 3, lidar axis 3, lidar age, hand to neck, try, time"


def profile(kind, r):
    """the outline of a shade: six pairs of radius and height, four on the outside and two on the inside"""
    wide, high = r.uniform(0.11, 0.20), r.uniform(0.07, 0.17)
    if kind == "cone":
        out = [(r.uniform(0.035, 0.07), -0.02), (0.5 * wide, -0.4 * high), (wide, -high)]
        out[1] = tuple((np.array(out[0]) + out[2]) / 2)
    elif kind == "drum":
        out = [(0.9 * wide, -0.008), (0.95 * wide, -0.015), (wide, -high)]
    elif kind == "bell":
        out = [(0.45 * wide, -0.06 * high), (0.8 * wide, -0.45 * high), (wide, -high)]
    elif kind == "globe":
        out = [(0.5 * wide, -0.08 * high), (0.8 * wide, -0.5 * high), (0.6 * wide, -high)]
    else:  # a plate
        out = [(0.05, -0.006), (0.6 * wide, -0.12 * high), (1.1 * wide, -0.3 * high)]
    return [(0.015, 0), *out, (out[-1][0] - 0.004, out[-1][1]), (0.015, -0.004)]


class Shade:
    """changes the mesh of the shade without building the garden again"""

    def __init__(self, m):
        k = m.mesh("shade").id
        v, n, f = m.mesh_vertadr[k], m.mesh_vertnum[k], slice(m.mesh_faceadr[k], m.mesh_faceadr[k] + m.mesh_facenum[k])
        assert n == 6 * 48 and m.mesh_normalnum[k] == n
        self.m, self.k, self.v = m, k, slice(v, v + n)
        self.n = slice(m.mesh_normaladr[k], m.mesh_normaladr[k] + n)
        self.faces, self.to = m.mesh_face[f], np.empty(9)
        mujoco.mju_quat2Mat(self.to, m.mesh_quat[k])
        self.to = self.to.reshape(3, 3)

    def set(self, outline):
        a = np.arange(48) * 2 * np.pi / 48
        p = np.concatenate([np.stack([x * np.cos(a), x * np.sin(a), np.full(48, z)], 1) for x, z in outline])
        a, b, c = p[self.faces].transpose(1, 0, 2)
        out, normal = np.cross(b - a, c - a), np.zeros_like(p)
        for i in range(3):
            np.add.at(normal, self.faces[:, i], out)
        normal /= np.linalg.norm(normal, axis=1)[:, None] + 1e-12
        self.m.mesh_vert[self.v] = (p - self.m.mesh_pos[self.k]) @ self.to
        self.m.mesh_normal[self.n] = normal @ self.to


class Studio:
    """one garden, in which the look of the lamp and the light can change"""

    def __init__(self, seed, lamp, robot):
        self.m = m = build_garden(seed).model
        self.d, self.lamp = mujoco.MjData(m), m.body(f"{lamp}_lamp").id
        b = m.body("robot").id
        m.body_pos[b], m.body_quat[b] = robot[:3], robot[3:]
        bodies = [m.body(b).name for b in m.geom_bodyid]
        for g, name in enumerate(bodies):
            if name in HIDDEN or name.endswith("socket") and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE:
                m.geom_group[g] = 5
        for k in range(4):
            for part in ("cap", "neck", "glass"):
                m.geom(f"{k}_shown_{part}").rgba = OLD if part == "glass" else [0.7, 0.7, 0.72, 1]
        for i in range(m.nlight):  # shadows take long, so only the lights beside the camera have them
            m.light_castshadow[i] = m.light(i).name.startswith("left_flash")
        m.vis.quality.shadowsize = 1024
        self.shade, self.cam, self.head = Shade(m), m.camera("left_camera").id, m.body("left_head").id
        self.fixed = m.cam_pos[self.cam].copy(), m.cam_quat[self.cam].copy()
        self.colors, self.lights = m.geom_rgba.copy(), m.light_diffuse.copy()
        self.ambient, self.moon = np.array(m.vis.headlight.ambient), m.light("moon").id
        self.neck, self.cable = m.geom(f"{lamp}_neck").id, m.geom(f"{lamp}_cable").id
        self.real = m.geom_size[self.neck, :2].copy()  # radius and half length of the neck in the garden
        self.cover = next(g for g in range(m.ngeom) if m.geom_bodyid[g] == self.lamp and m.geom_type[g] == 7)
        self.around = np.array([m.geom_bodyid[g] == 0 for g in range(m.ngeom)])
        parts = [
            f"left_gripper_{f}_{p}_joint" for f in ("right", "left") for p in ("driver", "spring_link", "follower")
        ]
        self.fingers = [m.joint(p).qposadr[0] for p in parts]
        self.show = mujoco.Renderer(m, 2 * HIGH, 2 * WIDE)
        self.option = mujoco.MjvOption()
        self.option.sitegroup[:] = 0  # the marks of the simulator would give away where the fingers are

    def look(self, r, own_neck=False):
        """another lamp in another light, or only with another shade and other colors"""
        m, c = self.m, self.colors.copy()
        self.kind = int(r.integers(len(KINDS)))
        self.shade.set(profile(KINDS[self.kind], r))
        mujoco.mjr_uploadMesh(m, self.show._mjr_context, self.shade.k)
        self.radius, half = self.real if own_neck else (r.uniform(0.018, 0.034), r.uniform(0.03, 0.06))
        m.geom_size[self.neck, :2], m.geom_pos[self.neck, 2] = [self.radius, half], half - BOTTOM
        self.hold = BOTTOM - 2 * half * (1 - HOLD)
        m.geom_size[self.cable, 0] = r.uniform(0.003, 0.009)
        c[self.neck, :3] = r.uniform(0.15, 0.95) if r.random() < 0.6 else r.uniform(0.1, 0.9, 3)
        c[self.cover, :3] = r.uniform(0.05, 0.95, 3) if r.random() < 0.7 else r.uniform(0.1, 0.95)
        c[self.cable, :3] = r.uniform(0.03, 0.6)
        n = self.around.sum()
        c[self.around, :3] = np.clip(c[self.around, :3] * r.uniform(0.5, 1.6, (n, 1)) + r.normal(0, 0.05, (n, 3)), 0, 1)
        m.geom_rgba[:] = c
        m.light_diffuse[:] = self.lights * r.uniform(0.4, 1.5)
        m.light_diffuse[self.moon] = self.lights[self.moon] * r.uniform(0.2, 2.5)
        m.vis.headlight.ambient[:] = self.ambient * r.uniform(0.3, 2.0)
        turn, q = r.normal(0, np.radians(0.6), 3), np.empty(4)  # the camera is not mounted exactly
        mujoco.mju_mulQuat(q, self.fixed[1], np.r_[1, turn / 2] / np.linalg.norm(np.r_[1, turn / 2]))
        m.cam_pos[self.cam], m.cam_quat[self.cam] = self.fixed[0] + r.normal(0, 0.001, 3), q
        self.open = r.uniform(0.002, 0.016)  # s, how long the shutter is open
        self.bright, self.grain, self.soft = r.uniform(0.18, 0.5), r.uniform(0.004, 0.03), r.uniform(0.3, 1.1)
        self.tint = r.uniform(0.88, 1.12, 3)
        self.gain = None

    def place(self, qpos, qvel, late):
        self.d.qpos[:] = qpos
        widest = 0.8 * (1 - self.radius / 0.0425)  # the recorded fingers closed around another neck
        self.d.qpos[self.fingers] = np.clip(qpos[self.fingers], -widest, widest)
        mujoco.mj_integratePos(self.m, self.d.qpos, qvel, late)
        mujoco.mj_kinematics(self.m, self.d), mujoco.mj_comPos(self.m, self.d), mujoco.mj_camlight(self.m, self.d)

    def swing(self, qpos, r):
        """lets the lamp hang in another direction, but not into the hand. Changes `qpos`"""
        k = self.m.joint(self.m.body_jntadr[self.lamp]).qposadr[0]
        way, angle = r.uniform(-np.pi, np.pi), r.uniform(0.05, 0.4)
        turned = np.array([np.cos(angle / 2), np.sin(angle / 2) * np.cos(way), np.sin(angle / 2) * np.sin(way), 0])
        before = qpos[k : k + 4].copy()
        qpos[k : k + 4] = turned
        self.place(qpos, np.zeros(self.m.nv), 0)
        neck = self.d.xpos[self.lamp] - self.hold * self.d.xmat[self.lamp].reshape(3, 3)[:, 2]
        eye, turn = self.camera()
        if np.linalg.norm(neck - self.d.site("left_grip").xpos) > 0.12 and ((neck - eye) @ turn)[2] > 0.15:
            return True
        qpos[k : k + 4] = before
        return False

    def camera(self, at=None, turn=None):
        """where the robot believes its camera to be: place and directions right, down and ahead. `at` and `turn` are those of
        the hand, if not the ones in the picture"""
        at, turn = (self.d.xpos[self.head], self.d.xmat[self.head]) if at is None else (at, turn)
        turn, place = turn.reshape(3, 3), np.empty(9)
        mujoco.mju_quat2Mat(place, self.fixed[1])
        return at + turn @ self.fixed[0], turn @ place.reshape(3, 3) * [1, -1, -1]

    def picture(self, qpos, qvel, r):
        """a picture, and how many of its pixels show the neck"""
        ways = []
        for late in (-0.5, 0.5):  # how far does the lamp move in the picture while the shutter is open?
            self.place(qpos, qvel, late * self.open)
            eye, turn = self.camera()
            x, y, z = (self.d.xpos[self.lamp] - self.hold * self.d.xmat[self.lamp].reshape(3, 3)[:, 2] - eye) @ turn
            ways.append(np.array([x, y]) / max(z, 0.05) * HIGH / 2 / np.tan(np.radians(21)))
        light, parts = 0, (-0.5, 0, 0.5) if np.linalg.norm(ways[1] - ways[0]) > 0.4 else (0,)
        for late in parts:
            self.place(qpos, qvel, late * self.open)
            self.show.update_scene(self.d, self.cam, self.option)
            light = light + (self.show.render() / 255.0) ** 2.2 / len(parts)
        self.place(qpos, qvel, 0)
        self.show.enable_segmentation_rendering()
        self.show.update_scene(self.d, self.cam, self.option)
        pixels = int((self.show.render()[..., 0] == self.neck).sum()) // 4
        self.show.disable_segmentation_rendering()
        light = cv2.GaussianBlur(cv2.resize(light, (WIDE, HIGH), interpolation=cv2.INTER_AREA), (0, 0), self.soft)
        wish = self.bright / max(0.01, light.mean() ** (1 / 2.2)) if light.mean() > 0 else 1.0
        wish = np.clip(wish, 0.5, 4) ** 2.2
        self.gain = wish if self.gain is None else self.gain + 0.3 * (wish - self.gain)  # it needs time to adapt
        light = light * self.gain * self.tint
        light += r.normal(0, 1, light.shape) * self.grain * np.sqrt(0.02 + light)
        return (np.clip(light, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8), pixels


def one(a):
    file, out, looks, count, aside = a
    t, z, name = time.time(), np.load(file), int(Path(file).stem)
    r, rows, nq = np.random.default_rng([name, looks, count]), z["rows"], int(z["nq"])
    s, yaw = Studio(name, int(z["lamp"]), z["robot"]), np.empty(9)
    mujoco.mju_quat2Mat(yaw, z["robot"][3:])
    yaw, at, pictures, labels, kinds = yaw.reshape(3, 3), z["robot"][:3] * [1, 1, 0], [], [], []
    for _ in range(looks):
        s.look(r)
        for k in np.sort(r.permutation(len(rows))[:count]):  # not too much from the same garden
            row = rows[k]
            qpos, qvel = row[15 : 15 + nq].copy(), row[15 + nq :]
            elsewhere = r.random() < aside and s.swing(qpos, r)
            picture, pixels = s.picture(qpos, qvel, r)
            eye, turn = s.camera()
            down = -s.d.xmat[s.lamp].reshape(3, 3)[:, 2]
            neck = s.d.xpos[s.lamp] + s.hold * down
            lidar, hang = at + yaw @ row[3:6], yaw @ row[6:9]
            lidar = lidar + (s.hold - 0.86) * hang  # the lidar measures the height of the neck of any lamp
            hand = s.d.site("left_grip").xpos
            if elsewhere:  # there was no lidar measurement of this
                lidar, hang = np.full((2, 3), np.nan)
            labels.append(
                [*(neck - eye) @ turn, *down @ turn, s.radius, pixels, *(lidar - eye) @ turn, *hang @ turn]
                + [row[2], np.linalg.norm(neck - hand), row[1], row[0]]
            )
            pictures.append(cv2.imencode(".jpg", picture[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])[1])
            kinds.append(s.kind)
    ends = np.cumsum([len(p) for p in pictures])
    labels = np.array(labels, np.float32)
    np.savez(f"{out}/{name}.npz", jpg=np.concatenate(pictures), ends=ends, labels=labels, kinds=kinds)
    return name, len(pictures), round(time.time() - t)


if __name__ == "__main__":
    files, out, looks = sorted(Path(sys.argv[1]).glob("*.npz")), sys.argv[2], int(sys.argv[3])
    Path(out).mkdir(exist_ok=True)
    files = [f for f in files if not (Path(out) / f.name).exists()]
    given = sys.argv[4:]
    processes, count, aside = given + ["12", "60", "0"][len(given) :]
    with Pool(int(processes)) as p:
        for r in p.imap_unordered(one, [(f, out, looks, int(count), float(aside)) for f in files], chunksize=1):
            print(*r, sep=" | ", flush=True)
