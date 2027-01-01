"""The network for the robot learns from the teacher, which knows the true place of the lamp (practise.py ... teacher). The network
only gets what the lidar and the camera measure, and has to do the same as the teacher does in this moment.
taught.py TEACHER FIRST ERRORS STARTS OUT [ROUNDS] [PROCESSES] [lidar]        FIRST is the network that it starts from
With "lidar", it does not get the camera. This shows how much the camera helps.

The network moves the arm itself most of the time. So it also learns what to do after its own mistakes."""

import sys
import time
from multiprocessing import Pool

import numpy as np
from fast import Fast
from imitate import fit
from net import Policy
from practise import SPREAD, with_camera
from sense import LIDAR

STEPS = 5000  # of every process in each round


def lessons(a):
    """what the network saw, and what the teacher would have done"""
    teacher, file, errors, starts, seed, share = a
    teacher, policy, e, see, do = Policy.load(teacher), Policy.load(file), Fast(seed, starts, errors), [], []
    while len(see) < STEPS:
        x, end = e.reset(), None
        own = e.random.random() < share
        while not end:
            y = np.clip(teacher(e.told_teacher()), -1.2, 1.2)
            see.append(x), do.append(y)
            x, _, end = e.step(y if own else policy(x))
    return np.array(see, np.float32), np.array(do, np.float32)


if __name__ == "__main__":
    given = [x for x in sys.argv[1:] if x != "lidar"]
    teacher, first, errors, starts, out = given[:5]
    rounds, processes = (int(x) for x in given[5:] + ["10", "14"][len(given) - 5 :])
    begin, random, policy, xs, ys = time.time(), np.random.default_rng(0), Policy.load(first), [], []
    if len(policy.middle) == LIDAR and "lidar" not in sys.argv:
        policy = with_camera(policy)
    policy.save(out)
    with Pool(processes) as p:
        for k in range(rounds):
            jobs = [
                (teacher, out, errors, starts, 5000 + 100 * k + i, 0.5 if k == 0 else 0.1) for i in range(processes)
            ]
            for x, y in p.map(lessons, jobs, chunksize=1):
                xs.append(x), ys.append(y)
            x, y = np.concatenate(xs), np.concatenate(ys)
            off = ((policy(x[-STEPS:]) - y[-STEPS:]) ** 2).mean(0)
            policy.net.moments = None
            policy = fit(x, y, policy.middle, policy.size, random, 24 if k == rounds - 1 else 10, policy.net)
            policy.save(out, spread=SPREAD.astype(np.float32))
            print(
                f"round {k + 1}: {len(x)} examples, off before {off.round(3)}, {time.time() - begin:.0f} s", flush=True
            )
