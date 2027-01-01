"""The camera at the right hand looks up into the lamp. It finds the socket from the edges in the picture. The sizes of the
socket, the neck and a usual bulb are known, so one picture is enough to say how far away they are. This needs no training."""

import cv2
import mujoco
import numpy as np
from bulb import DEPTH, GLASS, GLASS_AT

WIDE, HIGH, FOCAL = 640, 480, 240 / np.tan(np.radians(21))  # pixels
# Radius of the socket and of what the shade leaves free of the neck, and how far behind the opening their edges are
RIM, NECK = (0.021, 0.001), (0.026, 0.030)
IN_LAMP = DEPTH + GLASS_AT  # the middle of the glass of a bulb that is in, seen from the opening
AROUND = np.linspace(0, 2 * np.pi, 48, endpoint=False)
LATE = (
    0.8  # s until the robot knows what is in the pictures: 60 ms until they arrive, and the search in them (measured)
)
# A bulb in the hand, as balls that hide what is behind them: how far above the middle of the glass, and how large
IN_HAND = (0, GLASS + 0.004), (0.02, 0.028), (0.035, 0.022), (0.05, 0.019), (0.065, 0.019), (0.075, 0.018)


class SocketCamera:
    """Draws what the camera would see. It is not mounted exactly as the robot believes, and has blur and noise"""

    def __init__(self, world, random, crooked=np.radians(0.6), shifted=0.001):
        self.w, self.random, self.show, m = world, random, None, world.true_m
        cam, place = m.camera("right_camera"), np.empty(9)
        self.at, q = cam.pos.copy(), np.empty(4)
        mujoco.mju_quat2Mat(place, cam.quat)
        self.turn = place.reshape(3, 3) * [1, -1, -1]  # right, down and ahead
        turn = np.r_[1, random.normal(0, crooked, 3) / 2]
        mujoco.mju_mulQuat(q, cam.quat.copy(), turn / np.linalg.norm(turn))
        self.real = self.at + random.normal(0, shifted, 3), q
        self.lights = [i for i in range(m.nlight) if m.light(i).name.startswith("right_flash")]
        self.head = world.m.body("right_head").id
        self.soft, self.grain = random.uniform(0.5, 1.0), random.uniform(0.005, 0.02)

    def picture(self, flash=True):
        """a gray picture from 0 to 1, and where the robot believes the camera to be: place and directions"""
        m, d, w = self.w.true_m, self.w.true_d, self.w
        if self.show is None:
            self.show, self.option = mujoco.Renderer(m, HIGH, WIDE), mujoco.MjvOption()
            self.option.sitegroup[:] = 0  # the marks of the simulator
        cam = m.camera("right_camera")
        kept, on = (cam.pos.copy(), cam.quat.copy()), m.light_active[self.lights].copy()
        cam.pos[:], cam.quat[:] = self.real
        m.light_active[self.lights] = flash
        mujoco.mj_camlight(m, d)
        self.show.update_scene(d, "right_camera", self.option)
        light = (self.show.render() / 255.0).mean(2) ** 2.2
        cam.pos[:], cam.quat[:] = kept
        m.light_active[self.lights] = on
        mujoco.mj_camlight(m, d)
        light = cv2.GaussianBlur(light, (0, 0), self.soft)
        light += self.random.normal(0, 1, light.shape) * self.grain * np.sqrt(0.02 + light)
        gray = np.round(np.clip(light, 0, 1) ** (1 / 2.2) * 255) / 255
        turn = w.d.xmat[self.head].reshape(3, 3)
        return gray, w.d.xpos[self.head] + turn @ self.at, turn @ self.turn

    def close(self):
        if self.show:
            self.show.close()
            self.show = None


def _across(axis):
    x = np.cross(axis, [0.0, 1.0, 0.0])
    x /= np.linalg.norm(x, axis=-1, keepdims=True)
    return x, np.cross(axis, x)


def outlines(eye, place, axis, glass, held=None):
    """Points on the edges that the camera should see of a socket at `place`: of its rim, of the neck and of the glass of a bulb,
    `glass` m along the axis (None: no bulb). `held` are the middle of the glass and the direction of a bulb in the hand, which
    hides what is behind it. All for many places at once. Returns the points and which ones are not hidden"""
    x, y = _across(axis)
    circle = lambda c, r, x, y: (
        c[:, None] + r * (np.cos(AROUND)[:, None] * x[:, None] + np.sin(AROUND)[:, None] * y[:, None])
    )
    points = [circle(place + z * axis, r, x, y) for r, z in (RIM, NECK)]
    ways = [p - eye for p in points]
    free = [np.ones(p.shape[:2], bool) for p in points]
    for z in (0.001, 0.009, 0.018, 0.027):  # the socket hides a part of the neck
        c = place + z * axis
        t = ((c - eye) * axis).sum(1)[:, None] / (ways[1] * axis[:, None]).sum(2)
        free[1] &= np.linalg.norm(eye + t[..., None] * ways[1] - c[:, None], axis=2) > RIM[0]

    def hidden(way, c, r):
        far = np.linalg.norm(c - eye, axis=1)
        close = (way * (c - eye)[:, None]).sum(2) / np.linalg.norm(way, axis=2) / far[:, None]
        return close > np.sqrt(1 - (r / far[:, None]) ** 2)

    if glass is not None:
        c = place + np.reshape(glass, (-1, 1)) * axis
        to = c - eye
        far = np.linalg.norm(to, axis=1, keepdims=True)
        to /= far
        size = GLASS * np.sqrt(1 - (GLASS / far) ** 2)  # the edge of a ball, as seen from the camera, is a circle
        edge = circle(c - GLASS**2 / far * to, size[:, None], *_across(to))
        for k in range(2):
            free[k] &= ~hidden(ways[k], c, GLASS + 0.001)
            free[k] &= ~hidden(ways[k], c + 0.045 * axis, 0.016)
        points.append(edge), free.append(np.ones(edge.shape[:2], bool)), ways.append(edge - eye)
    if held is not None:
        c, a = held
        for k in range(len(points)):
            for up, r in IN_HAND:
                free[k] &= ~hidden(ways[k], np.broadcast_to(c + up * a, place.shape), r)
    return np.stack(points, 1), np.stack(free, 1)


def project(points, eye, turn):
    p = (points - eye) @ turn
    return p[..., :2] / np.maximum(p[..., 2:], 0.02) * FOCAL + [WIDE / 2 - 0.5, HIGH / 2 - 0.5]


def _normals(pixels):
    t = np.roll(pixels, -1, -2) - np.roll(pixels, 1, -2)
    return np.stack([t[..., 1], -t[..., 0]], -1) / (np.linalg.norm(t, axis=-1, keepdims=True) + 1e-9)


def _slopes(gray, soft):
    """How fast the light changes, compared with the light around it. In real light and not in gray values, because there the edge
    of something bright stays at its place when it is blurred"""
    light = gray.astype(np.float32) ** 2.2
    around = 2.2 * cv2.GaussianBlur(light, (0, 0), 3 * soft + 2) + 0.004
    light = cv2.GaussianBlur(light, (0, 0), soft)
    return tuple(cv2.Sobel(light, cv2.CV_32F, *way, scale=0.125) / around for way in ((1, 0), (0, 1)))


def _read(image, pixels):
    p = pixels.reshape(-1, 1, 2).astype(np.float32)
    parts = [cv2.remap(image, p[i : i + 30000], None, cv2.INTER_LINEAR) for i in range(0, len(p), 30000)]
    return np.concatenate(parts).reshape(pixels.shape[:-1])


def _places(gray, eye, turn, place, axis, bulb, held, count=8):
    """compares many places with the edges of a blurred picture. Returns the best ones, some mm away from each other"""
    gx, gy = _slopes(gray, 2.5)
    side, deep = np.arange(-0.042, 0.0421, 0.003), np.arange(-0.024, 0.0241, 0.006)
    tries = place + np.stack(np.meshgrid(side, side, deep), -1).reshape(-1, 3) @ turn.T
    points, free = outlines(eye, tries, np.broadcast_to(axis, tries.shape), IN_LAMP if bulb else None, held)
    pixels = project(points, eye, turn)
    n = _normals(pixels)
    slope = abs(_read(gx, pixels) * n[..., 0] + _read(gy, pixels) * n[..., 1])
    score = ((np.minimum(slope, 0.05) * free).sum(2) / (free.sum(2) + 8)).sum(1)
    good = []
    for i in np.argsort(-score):
        if all(np.linalg.norm(tries[i] - g) > 0.005 for g in good):
            good.append(tries[i])
            if len(good) == count:
                break
    return good


def _pull(gx, gy, eye, turn, place, axis, bulb, held):
    """the edges near the outlines pull them to the right place. Returns it, the direction, and how well all outlines fit"""
    x, y = _across(axis)
    size = np.array([0.001, 0.001, 0.001, 0.02, 0.02, 0.001])[: 6 if bulb else 5]  # of one step of each number
    trust = np.array([0, 0, 0, np.radians(2.0), np.radians(2.0), 0.0015])[
        : len(size)
    ]  # how far off it can be, if known
    v = np.zeros(len(size))

    def lines(v):
        v = np.atleast_2d(v) * size
        a = axis + v[:, 3:4] * x + v[:, 4:5] * y
        a /= np.linalg.norm(a, axis=1, keepdims=True)
        points, free = outlines(eye, place + v[:, :3], a, IN_LAMP + v[:, 5] if bulb else None, held)
        return project(points, eye, turn), free, place + v[:, :3], a

    for reach in (8, 6, 5, 4, 3, 3, 3, 3, 3):
        pixels, free, *_ = lines(np.vstack([v, v + 0.1 * np.eye(len(v))]))
        n, free = _normals(pixels[0]), free[0]
        s = np.arange(-reach, reach + 0.1, 0.5)
        along = pixels[0][..., None, :] + s[:, None] * n[..., None, :]
        slope = abs(_read(gx, along) * n[..., None, 0] + _read(gy, along) * n[..., None, 1])
        best = (slope * np.exp(-0.5 * (s / reach) ** 2)).argmax(-1)
        i = np.clip(best, 1, len(s) - 2)
        a, b, c = (np.take_along_axis(slope, (i + k)[..., None], -1)[..., 0] for k in (-1, 0, 1))
        off = s[i] + 0.25 * np.clip((a - c) / (a - 2 * b + c - 1e-9), -1, 1)
        J = ((pixels[1:] - pixels[0]) * n).sum(-1) / 0.1
        J, off = J.reshape(len(v), -1).T, off.ravel()
        weight = (free & (b > 0.008)).ravel() / (1 + (off / max(1.0, reach / 4)) ** 2)
        known = np.divide(size, trust, out=np.zeros(len(v)), where=trust > 0) ** 2
        A = (J * weight[:, None]).T @ J + np.diag(known * 4 + 1e-6)
        v = v + np.clip(np.linalg.solve(A, J.T @ (weight * off) - known * 4 * v), -5, 5)
    _, _, where, a = lines(v)
    fits = free * np.clip(b / 0.02, 0, 1) * np.exp(-0.5 * off.reshape(free.shape) ** 2)
    return where[0], a[0], fits.sum() / max(1, free.sum())


def find(gray, eye, turn, place, axis, bulb, held=None, also=()):
    """Where the opening of the socket is and the direction into it, starting from a rough guess that can be 4 cm wrong.
    `bulb`: is one in the lamp? `also` are other guesses, places with their directions. Also returns how well the outlines fit,
    1 is best"""
    gx, gy = _slopes(gray, 1.0)
    good = [(p, axis) for p in _places(gray, eye, turn, place, axis, bulb, held)] + list(also)
    return max((_pull(gx, gy, eye, turn, *guess, bulb, held) for guess in good), key=lambda x: x[2])


def find_both(first, second):
    """A camera that is not mounted exactly sees everything a little too far to one side. After half a turn of the hand, it is the
    other side. So the middle of what `find` says about two such pictures is right. What one of them shows is also a good guess for
    the other one. Returns place, direction, how sure"""
    a = find(*first)
    b = find(*second, also=[a[:2]])
    if b[2] > a[2]:
        a = find(*first, also=[b[:2]])
    axis = a[1] + b[1]
    return (a[0] + b[0]) / 2, axis / np.linalg.norm(axis), min(a[2], b[2])


def bulb_in(gray, dark, eye, turn, place, axis):
    """ "lit", "dark" (a bulb is in it) or "empty", and how well the outlines of that fit. `dark` is a picture without flashlights"""
    empty, full = (find(gray, eye, turn, place, axis, bulb) for bulb in (False, True))
    gx, gy = _slopes(gray, 1.5)
    pixels = project(outlines(eye, empty[0][None], empty[1][None], None)[0][0, 0], eye, turn)
    n, s = _normals(pixels), np.arange(-2, 2.1, 0.5)
    along = pixels[:, None] + s[:, None] * n[:, None]
    slope = abs(_read(gx, along) * n[:, None, 0] + _read(gy, along) * n[:, None, 1]).max(1)
    rim = (slope > 0.02).mean()  # the part of the socket's edge that is in the picture. A bulb hides the rest
    x, y = project((full[0] + IN_LAMP * full[1])[None], eye, turn)[0].round().astype(int)
    shine = np.median(dark[max(0, y - 20) : y + 21, max(0, x - 20) : x + 21]) if 0 < x < WIDE and 0 < y < HIGH else 0
    if rim >= 0.75:
        return "empty", empty[2]
    return "lit" if shine > 0.6 else "dark", full[2]
