"""Records how the current grab catches the lamp in many gardens, as examples for the network.   record.py FOLDER FIRST LAST [PROCESSES]

Saved is what the robot itself measures and commands. `true_*` is only there to measure how wrong the lidar is, and the network
never gets it."""

import sys
import time
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from change import Change  # noqa: E402
from garden import build_garden, fold_arms  # noqa: E402
from night import Bulbs, Night  # noqa: E402
from robot import STEP  # noqa: E402
from scene import Wind  # noqa: E402
from skills import HELD, _level  # noqa: E402
from world import from_afar  # noqa: E402

SECONDS = 60  # of grabbing in one garden


def parked(seed, wind=1.0, job=Change):
    """A robot next to a lamp in a new garden, from a place where it could have parked. `wind` times the usual wind.
    Returns the world and the job, or None if the lamp is not on the map"""
    r = np.random.default_rng(seed)
    g = build_garden(seed)
    m, d, k = g.model, mujoco.MjData(g.model), int(r.integers(4))
    fold_arms(m, d, g.joints)
    a = g.poles[k] - r.uniform(-np.pi / 2, np.pi / 2)  # the pole is behind the lamp or beside it
    ahead, left = 0.62 + r.normal(0, 0.035), r.normal(0, 0.04)  # as measured in test_park.py
    c, s = np.cos(a), np.sin(a)
    x, y = g.hooks[k][:2] - [c * ahead - s * left, s * ahead + c * left]
    b = m.body("robot").id
    m.body_pos[b, :2], m.body_quat[b] = [x, y], [np.cos(a / 2), 0, 0, np.sin(a / 2)]
    mujoco.mj_forward(m, d)
    known = from_afar(m, g.joints, g.hooks[k], np.array([x, y]), Wind(m, seed=seed + 1), r)
    if known is None:
        return None
    known = known.seen_from(*(np.array([x, y, a]) + r.normal(0, [0.03, 0.03, np.radians(0.5)])))  # SLAM is not exact
    bulbs, blow = Bulbs(m, d, 4), Wind(m, (3.5 * wind, 2.0 * wind, 0), 1.5 * wind, seed)
    for _ in range(300):  # the lamps begin to swing
        blow.gust_for(0.01)
        bulbs.rest()
        mujoco.mj_step(m, d, 10)
    w = Night(g, d, bulbs, k, (x, y, a), blow, known, seed)
    return w, job(w, [0, 1, 2, 3])


def true_neck(w):
    """where the pads should hold the lamp, and the direction in which it hangs. Only for scoring"""
    down = -w.true_d.body(f"{w.k}_lamp").xmat.reshape(3, 3)[:, 2]
    return w.turn.T @ (w.true_d.body(f"{w.k}_lamp").xpos + 0.86 * down - w.at), w.turn.T @ down


def go_near(j):
    """as the first part of Job.catch: brings the arm in front of the lamp"""
    arm = j.w.left
    why = yield from j.learn_lamp()
    if why:
        return why
    j.plan.bulb_at = ["lamp", "hand"]
    yield from arm.grip(False)
    for _ in range(4):
        way = j._way_to_lamp(arm)
        if way:
            j.reached_by = [arm.angles.copy(), *way]
            if (yield from j._go_to_lamp(arm, way)):
                j.held_from = arm.angles.copy()
                j.home, j.tilted, _ = arm.pose()
                j.home = j.home + j.away * j.tilted[:, 2]
                return None
            j.bad.append(way[-1])
        yield from j.watch(3)
    return "no way to the lamp"


def grabs(j, log, tries, random):
    """catches the lamp, lets it go, and again"""
    arm, turn, start = j.w.left, j.tilted, j.w.d.time
    # after two tries without closing the fingers, it is hopeless here
    while j.w.d.time - start < SECONDS and not (len(tries) > 1 and all(t[2] < 0.05 for t in tries[-2:])):
        log.append([])
        closed = yield from j._follow_and_close(arm, turn)
        inside, slipped = closed and HELD[0] < arm.width < HELD[1], False
        width, rows = arm.width, len(log[-1])
        log.append(None)  # not the way back
        if j.caught:
            tries.append((rows, False, width))
            return
        if inside:
            yield from j.w_both(arm.move_straight(j.lamp.hook - [0, 0, j.lamp.below - 0.002], _level(turn), 0.08))
            yield from j.watch(0.3)
            slipped = not j.holds_lamp()
        tries.append((rows, bool(inside and not slipped), width))
        if inside:
            yield from j.w_both(arm.move_straight(j.home, turn, 0.15))
        yield from arm.grip(False, 0.3)
        if inside:
            yield from j.w_both(j._back(arm, j.away))
            yield from j.w_both(arm.move_straight(j.home - j.away * turn[:, 2], turn, 0.3))
            yield from j.watch(random.uniform(0.5, 5))


class Recorded(Change):
    def w_both(self, motion):
        """follows the lamp during a motion"""
        for _ in motion:
            self._look()
            yield


def one(a):
    folder, seed = a
    t, random = time.time(), np.random.default_rng(seed)
    wind = random.uniform(0.7, 1.6)
    p = parked(seed, wind, Recorded)
    if p is None:
        return seed, "not on the map", round(time.time() - t)
    w, j = p
    why = w.run(go_near(j))
    if why:
        return seed, why, round(time.time() - t)
    log, tries = [], []

    def note(w):
        if log and log[-1] is not None:
            arm = w.left
            q, v = w.d.qpos[arm.qpos], w.d.qvel[arm.dofs]
            log[-1].append(
                [w.d.time, *arm.angles, *q, *v, arm.width, w.d.ctrl[arm.fingers], *arm.felt, len(j.lamp.times)]
                + [*np.concatenate(true_neck(w))]
            )

    w.on_step = note
    w.run(grabs(j, log, tries, random))
    rows = [np.array(x) for x in log if x is not None]
    seen = j.lamp
    np.savez(
        f"{folder}/{seed}.npz",
        rows=np.concatenate(rows[: len(tries)]),
        tries=np.array(tries),
        times=seen.times,
        slopes=seen.slopes,
        hook=seen.hook,
        below=seen.below,
        home=j.home,
        turn=j.tilted,
        away=j.away,
        wide=j.wide,
        wind=wind,
        true_hook=w.turn.T @ (w.true_d.body(f"{w.k}_lamp").xpos - w.at),
        step=STEP,
    )
    good = sum(x[1] for x in tries)
    return seed, f"{good} of {len(tries)}", round(time.time() - t), {k: v for k, v in w.bumps.items() if v[1] > 20}


if __name__ == "__main__":
    folder, first, last = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    with Pool(int(sys.argv[4]) if len(sys.argv) > 4 else 12) as p:
        for r in p.imap_unordered(one, [(folder, s) for s in range(first, last)], chunksize=1):
            print(*r, sep=" | ", flush=True)
