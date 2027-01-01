"""Records how the left hand approaches the swinging lamp, from the waiting place until the fingers are closed. From this,
pictures.py makes the pictures of its camera.   approach.py FOLDER FIRST LAST [PROCESSES]

Next to the true state, which is only for the pictures and their labels, it keeps where the lidar believed the lamp to be."""

import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent.parent / "learn_grab")]
import grab  # noqa: E402
from record import parked, true_neck  # noqa: E402
from robot import STEP  # noqa: E402

EVERY = round(0.04 / STEP)  # STEPs between two pictures, 25 per second


class Kept(grab.Sense):
    now = None

    def __init__(self, *a):
        super().__init__(*a)
        Kept.now = self


grab.Sense = Kept


class Watched(grab.LearnedChange):
    grabbing = 0  # which try it is, 0 in between

    def _follow_and_close(self, arm, turn, patience=6.0):
        self.tries = getattr(self, "tries", 0) + 1
        self.grabbing = self.tries
        closed = yield from super()._follow_and_close(arm, turn, patience)
        self.grabbing = 0
        return closed


def one(a):
    folder, seed = a
    t, wind = time.time(), np.random.default_rng(seed).uniform(0.7, 1.6)
    p = parked(seed, wind, Watched)
    if p is None:
        return seed, "not on the map", 0, round(time.time() - t)
    (w, j), rows, k = p, [], 0

    def note(w):
        nonlocal k
        k += 1
        if not j.grabbing or k % EVERY or not hasattr(Kept.now, "x"):
            return
        now, d = w.d.time, w.true_d
        lidar = Kept.now.at(now)
        rows.append(
            np.concatenate(
                [[now, j.grabbing, now - Kept.now.times[-1]], lidar[0], lidar[2], *true_neck(w), d.qpos, d.qvel]
            )
        )

    def catch():
        why = yield from j.learn_lamp()
        if why:
            return why
        j.plan.bulb_at = ["lamp", "hand"]
        return (yield from j.catch())

    w.on_step = note
    says = w.run(catch())
    if rows:
        b, m = w.true_m.body("robot").id, w.true_m
        robot = np.r_[m.body_pos[b], m.body_quat[b]]
        rows = np.array(rows, np.float64)
        np.savez_compressed(f"{folder}/{seed}.npz", rows=rows, nq=m.nq, robot=robot, lamp=w.k, wind=wind)
    return seed, says or "caught", len(rows), round(time.time() - t)


if __name__ == "__main__":
    folder, first, last = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    with Pool(int(sys.argv[4]) if len(sys.argv) > 4 else 12) as p:
        for r in p.imap_unordered(one, [(folder, s) for s in range(first, last)], chunksize=1):
            print(*r, sep=" | ", flush=True)
