"""Keeps a list of the lamps on the map. A lamp counts once the lidar has seen it from two different places, and the beam
on which it hangs. The edge of a tree can look like a lamp, but it has no beam."""

from dataclasses import dataclass, field

import numpy as np
from lidar import find_lamp

SAME = 0.7  # m, two finds closer than this are the same lamp
APART = 0.8  # m between two places that count as different
SHADE = 0.07  # m from the middle of the points to the middle of the lamp
UNDER_BEAM = 0.10  # m, about so much below the beam the cable begins. The lidar sees it better from close up
STANDS = 3  # so many points under a thing mean that it stands on something and does not hang


@dataclass
class Known:
    """what the map says about a lamp. From far away, so it may be some centimeters off"""

    place: np.ndarray  # the middle of the lamp
    hook: np.ndarray  # what it hangs from
    pole: np.ndarray  # x and y
    beam: float  # height of the beam

    def seen_from(self, x, y, a):
        """as seen from a robot at this place of the map"""
        c, s = np.cos(a), np.sin(a)
        turn, at = np.array([[c, -s], [s, c]]), np.array([x, y])
        place, hook = (np.r_[(p[:2] - at) @ turn, p[2]] for p in (self.place, self.hook))
        return Known(place, hook, (self.pole - at) @ turn, self.beam)


def from_markers(message):
    """all sure lamps, from the markers that lamp_map_node.py puts on the map: {number: Known}"""
    at = {(m.ns, m.id): np.array([m.pose.position.x, m.pose.position.y, m.pose.position.z]) for m in message.markers}
    numbers = {m.id: int(m.text) for m in message.markers if m.ns == "number"}
    return {
        n: Known(at["lamp", i], at["hook", i] - [0, 0, UNDER_BEAM], at["pole", i][:2], at["hook", i][2])
        for i, n in numbers.items()
        if ("hook", i) in at and ("pole", i) in at
    }


@dataclass
class Lamp:
    number: int = 0  # 0 until it is sure
    state: str = "maybe"  # maybe, found, done
    finds: list = field(default_factory=list)
    eyes: list = field(default_factory=list)  # from where it was seen
    beam: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))  # points of what it hangs on
    missed: int = 0  # so often the robot looked from nearby and saw nothing there

    @property
    def place(self):
        return np.median(self.finds[-5:], axis=0)  # the newest ones fit the newest map

    @property
    def hook(self):
        """Where the lamp is attached. The wind pushes the lamp about 10 cm to the side, but the beam above it stays:
        its free end is next to the lamp, the other one at the pole. None if the lidar has not seen enough of it."""
        ends = self.beam_ends
        return ends and ends[0]

    @property
    def beam_ends(self):
        """the hook, the pole and the height of the beam"""
        if len(self.beam) < 60:
            return None
        p = self.beam[:, :2]
        middle = np.median(p, 0)
        way = np.linalg.svd(p - p.mean(0), full_matrices=False)[2][0]
        way *= np.sign(way @ (self.place[:2] - middle)) or 1  # towards the free end
        along = (p - middle) @ way
        pole, end = np.quantile(along, [0.02, 0.98])
        if end - pole < 0.5:
            return None
        height = float(np.median(self.beam[:, 2]))
        return middle + (end - 0.05) * way, middle + pole * way, height  # the beam goes on 5 cm behind the hook

    @property
    def known(self):
        ends = self.beam_ends
        if ends is None:
            return None
        hook, pole, height = ends
        return Known(self.place, np.r_[hook, height - UNDER_BEAM], pole, height)


def beam_above(points, p, most=400):
    """the points of the beam above a lamp"""
    up = points[:, 2] - p[2]
    found = points[(up > 0.85) & (up < 1.45) & (np.hypot(*(points[:, :2] - p[:2]).T) < 1.05)]
    return found[:: max(1, len(found) // most)]


def hangs(points, p):
    """A lamp has nothing under it, but a bird house has a pole"""
    side = np.hypot(*(points[:, :2] - p[:2]).T)
    under = (side < 0.15) & (points[:, 2] < p[2] - 0.35) & (points[:, 2] > max(0.2, p[2] - 1.1))
    return under.sum() < STANDS


def look(points, own, eye, turns):
    """all lamps in some turns of the lidar, and the points of their beams"""
    found = []
    for _, *p in find_lamp(points, own, eye, turns):
        p = np.array(p)
        p[:2] += SHADE * (p - eye)[:2] / np.hypot(*(p - eye)[:2])  # it only sees the near side of the shade
        if all(np.linalg.norm(p - q) > SAME for q in found) and hangs(points, p):
            found.append(p)
    return found, [beam_above(points, p) for p in found], eye


class LampMap:
    def __init__(self):
        self.lamps = []

    @property
    def sure(self):
        return [x for x in self.lamps if x.number]

    def picture(self, places, beams, eye, near=5.0):
        """enters all finds of one picture and forgets unsure ones that it should show but does not"""
        for p in places:
            self.add(p, eye)
        for p, beam in zip(places, beams):
            x = min(self.lamps, key=lambda x: np.hypot(*(x.place - p)[:2]))
            x.beam = np.concatenate([x.beam, beam])[-6000:]
        new = []
        for x in self.lamps:
            if not x.number and len(x.eyes) >= 2 and len(x.finds) >= 3 and x.hook is not None:
                x.number, x.state = len(self.sure) + 1, "found"
                new.append(x)
        for x in self.lamps:
            if not x.number and np.hypot(*(x.place - eye)[:2]) < near:
                x.missed += all(np.hypot(*(x.place - p)[:2]) > SAME for p in places)
        self.lamps = [x for x in self.lamps if x.number or x.missed < 2 + 2 * len(x.finds)]
        return new

    def add(self, p, eye):
        """`p` is a find on the map, `eye` the place of the lidar"""
        near = [x for x in self.lamps if np.hypot(*(x.place - p)[:2]) < SAME]
        lamp = min(near, key=lambda x: np.hypot(*(x.place - p)[:2])) if near else Lamp()
        if not near:
            self.lamps.append(lamp)
        lamp.finds.append(np.asarray(p, float))
        if all(np.hypot(*(eye - e)[:2]) > APART for e in lamp.eyes):
            lamp.eyes.append(np.asarray(eye, float))
