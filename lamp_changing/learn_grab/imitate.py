"""Trains the network to do the same as the good catches in the recordings.   imitate.py FOLDER OUT [ERRORS STARTS PROCESSES]

The recordings do not show what to do after a mistake. So then the network tries it in the fast simulation, and the current grab
tells what it would do there. That gets added to the examples, a few times."""

import sys
import time
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np
from fast import EVERY, FAST, TURNING, Expert, Fast, model, turned
from net import Net, Policy
from robot import STEP
from sense import Sense


class Hand:
    """where the gripper is for the angles of the arm"""

    def __init__(self):
        self.m, names = model()
        self.d, self.grip = mujoco.MjData(self.m), self.m.site("left_grip").id
        self.q = np.array([self.m.joint("left_" + n).qposadr[0] for n in names])

    def __call__(self, angles):
        self.d.qpos[self.q] = angles
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.site_xpos[self.grip].copy(), self.d.site_xmat[self.grip].reshape(3, 3).copy()


def examples(file, hand):
    """what the robot saw and did in the good catches of one garden"""
    z = np.load(file)
    rows, times, slopes, see, do, first = z["rows"], z["times"], z["slopes"], [], [], 0
    way = np.c_[slopes, -np.ones(len(slopes))]
    neck = z["hook"] + float(z["below"]) * way / np.linalg.norm(way, axis=1)[:, None]
    for count, good, _ in z["tries"]:
        part, first = rows[first : first + int(count)], first + int(count)
        if not good:
            continue
        start = part[0, 0]
        before = (times > start - 4) & (times < start)
        rest = neck[before].mean(0) if before.sum() > 20 else z["home"]
        s = Sense(z["hook"], float(z["below"]), rest, z["home"], z["turn"], z["away"], z["wide"], start)
        place, frame = hand(part[0, 1:7])
        for i in range(0, len(part) - EVERY, EVERY):
            x, after = part[i], part[i + EVERY]
            n = int(x[27])
            s.lamp(times[max(0, n - 40) : n], slopes[max(0, n - 40) : n])
            s.known = -1  # the lists have always the same length here
            seen = s.look(x[0], place, frame, x[1:7], x[7:13], x[13:19], x[19], x[20], x[21:27])
            place2, frame2 = hand(after[1:7])
            t = STEP * EVERY
            move = frame.T @ (place2 - place) / t / FAST
            turn = frame.T @ turned(frame2, frame) / t / TURNING
            see.append(seen), do.append([*move, *turn, 1.0 if after[20] > x[20] or after[20] > 254 else -1.0])
            place, frame = place2, frame2
    return np.array(see, np.float32), np.array(do, np.float32)


def advice(a):
    """the network acts and the current grab says what it would do. In some tries, the current grab acts itself"""
    file, errors, starts, seed, steps, share = a
    policy, e, see, do = Policy.load(file), Fast(seed, starts, errors), [], []
    while len(see) < steps:
        x, end, act = e.reset(), None, Expert()
        own = e.random.random() < share
        while not end:
            y = np.clip(act(e), -1, 1)
            see.append(x), do.append(y)
            x, _, end = e.step(y if own else np.clip(policy(x), -1, 1))
    return np.array(see, np.float32), np.array(do, np.float32)


def fit(x, y, middle, size, random, epochs=60, net=None):
    policy = Policy(middle, size, net or Net(x.shape[1], y.shape[1], random))
    x, batch = policy.scale(x), 512
    total = epochs * (len(x) // batch)
    for k in range(total):
        i = random.integers(0, len(x), batch)
        out = policy.net.forward(x[i] + random.normal(0, 0.03, (batch, x.shape[1])).astype(np.float32))
        policy.net.learn(
            policy.net.backward(out, 2 * (out[-1] - y[i]) / batch), 1e-3 * 0.5 * (1 + np.cos(np.pi * k / total))
        )
    return policy


if __name__ == "__main__":
    t, random, hand = time.time(), np.random.default_rng(0), Hand()
    files = sorted(Path(sys.argv[1]).glob("*.npz"))
    parts = [examples(f, hand) for f in files]
    parts = [p for p in parts if len(p[0])]
    print(f"{sum(len(p[0]) for p in parts)} examples from {len(parts)} gardens, {time.time() - t:.0f} s", flush=True)
    kept = len(parts) // 10  # gardens
    x, y = (np.concatenate([p[i] for p in parts[kept:]]) for i in (0, 1))
    middle, size = x.mean(0), np.maximum(x.std(0), 0.05)
    print("inputs", x.shape[1], "largest motions", np.quantile(abs(y), 0.99, axis=0).round(2))
    y = np.clip(y, -1, 1)
    policy = fit(x, y, middle, size, random)
    cx, cy = (np.concatenate([p[i] for p in parts[:kept]]) for i in (0, 1))
    for name, a, b in (("learned", x, y), ("other gardens", cx, cy)):
        e = policy(a) - b
        right = ((policy(a)[:, 6] > 0) == (b[:, 6] > 0)).mean()
        print(f"{name}: explains {(1 - (e**2).mean(0) / b.var(0)).round(2)}, fingers right in {right:.3f}")
    policy.save(sys.argv[2])
    if len(sys.argv) > 3:
        errors, starts, processes = sys.argv[3], sys.argv[4], int(sys.argv[5])
        with Pool(processes) as p:
            for k in range(4):
                jobs = [
                    (sys.argv[2], errors, starts, 1000 * k + i, 4000, 0.3 if k == 0 else 0.1) for i in range(processes)
                ]
                new = p.map(advice, jobs)
                x, y = (np.concatenate([a, *[n[i] for n in new]]) for i, a in ((0, x), (1, y)))
                if k == 0:
                    middle, size = x.mean(0), np.maximum(x.std(0), 0.05)
                policy = fit(x, y, middle, size, random, 12)
                policy.save(sys.argv[2])
                print(f"round {k + 1}: {len(x)} examples, {time.time() - t:.0f} s", flush=True)
    i = random.permutation(len(x))[:60000]
    policy.save(sys.argv[2], examples_x=x[i], examples_y=y[i])
    print(f"{sum(p.size for p in policy.net.p)} weights, {time.time() - t:.0f} s")
