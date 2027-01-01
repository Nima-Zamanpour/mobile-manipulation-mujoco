"""Finds many places where the arm can wait in front of a lamp, as the current grab chooses them. From there the network practises.
Only the way to these places is left out, because planning it is slow.   starts.py ERRORS OUT COUNT [PROCESSES] [SEED]"""

import sys
from multiprocessing import Pool
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from husky import STOWED  # noqa: E402
from lamp_watch import LampWatch  # noqa: E402
from robot import Arm  # noqa: E402
from scene import Wind, add_lamp, build, empty  # noqa: E402
from skills import Job, Planner  # noqa: E402


def swing(hook, mean, gust, seed):
    """a lamp alone in the wind: its state every 50 ms for some seconds"""
    s = empty()
    add_lamp(s, hook)
    s.body("socket").add_geom(size=[0.01, 0, 0], mass=0.05, pos=[0, 0, -0.055], contype=0, conaffinity=0)  # a bulb
    m = s.compile()
    m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    d, wind, seen = mujoco.MjData(m), Wind(m, mean, gust, seed), []
    for i in range(1100):
        wind.gust_for(0.01)
        mujoco.mj_step(m, d, 10)
        if i >= 300 and i % 5 == 0:
            seen.append([*d.qpos, *d.qvel, *wind.now, *-d.body("lamp").xmat.reshape(3, 3)[:, 2]])
    return np.array(seen)


def one(a):
    file, seed = a
    r, e = np.random.default_rng(seed), np.load(file)
    ahead, left, height = 0.62 + r.normal(0, 0.035), r.normal(0, 0.04), r.uniform(2.25, 2.5)
    true_hook, pole = np.array([ahead, left, height]), r.uniform(-np.pi / 2, np.pi / 2)
    way, strength, k = r.uniform(-np.pi, np.pi), r.uniform(0.7, 1.7), int(r.integers(len(e["below"])))
    mean = 4.03 * strength * np.array([np.cos(way), np.sin(way), 0])
    shots = swing(true_hook, mean, 1.5 * strength, seed)
    hook, below = true_hook + e["hook"][k], float(e["below"][k])
    m, names = build((0, 0), 0.0, hook, bulb=True, garden=False)
    d = mujoco.MjData(m)
    for side, q in STOWED.items():
        for n, x in zip(names, q):
            d.joint(side + n).qpos[0] = x
    mujoco.mj_forward(m, d)
    w = SimpleNamespace(m=m, d=d, names=names, robot_at=np.zeros(2), known=None)
    w.arms = {side: Arm(m, d, side, names, r) for side in STOWED}
    w.left, w.right = w.arms.values()
    j, lamp = Job(w), LampWatch(hook - [0, 0, 1], hook)
    lamp.below = below
    neck = true_hook + 0.86 * shots[-80:, 10:] + e["bias"][k]
    lamp.times, lamp.slopes = list(0.05 * np.arange(80)), [(p[:2] - hook[:2]) / (hook[2] - p[2]) for p in neck]
    j.lamp, foot = lamp, hook[:2] + 0.75 * np.array([np.cos(pole), np.sin(pole)])
    j.plan = Planner(w, hook, foot, hook[2] + 0.15)
    j.plan.bulb_at = ["lamp", "hand"]
    j.plan.way = lambda side, goal, tries=400: [goal]  # here it does not matter how the arm gets there
    q = j._way_to_lamp(w.left)
    if not q:
        return None
    place, turn, _ = w.left.pose(q[-1])
    return dict(
        q=q[-1],
        home=place + j.away * turn[:, 2],
        turn=turn,
        away=j.away,
        wide=j.wide,
        hook=hook,
        below=below,
        true_hook=true_hook,
        rest=j._rest(),
        pole=pole,
        mean=mean,
        gust=1.5 * strength,
        error=k,
        shots=shots[20::10, :10],
    )


if __name__ == "__main__":
    file, out, count = sys.argv[1], sys.argv[2], int(sys.argv[3])
    seed = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    with Pool(int(sys.argv[4]) if len(sys.argv) > 4 else 12) as p:
        found = [x for x in p.imap_unordered(one, [(file, seed + s) for s in range(count)], chunksize=2) if x]
    np.savez(out, **{k: np.array([x[k] for x in found]) for k in found[0]})
    print(f"{len(found)} of {count} places")
