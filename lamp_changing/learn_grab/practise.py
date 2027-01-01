"""The network practises in the fast simulation and gets better by itself (PPO).
practise.py START ERRORS STARTS OUT MILLION_STEPS [PROCESSES]        START is the network that imitates the current grab
                                                                     or one that has practised before, also without the camera
practise.py test NETWORK|current ERRORS STARTS COUNT [PROCESSES]     how often does it catch the lamp in the fast simulation?

With "teacher" at the end, the network gets the true place of the lamp. It never goes on the robot, taught.py learns from it."""

import sys
import time
from collections import Counter
from multiprocessing import Pipe, Pool, Process
from pathlib import Path

import numpy as np
from fast import Expert, Fast
from net import Net, Policy, adam
from sense import APART, CAMERA, LIDAR, SHOTS

STEPS = 1024  # of every process between two improvements
LATER, SMOOTH = 0.995, 0.95  # how much later rewards count, and lambda of the advantage
BATCH, ROUNDS, CLIP, KL = 2048, 5, 0.2, 0.015
SPREAD = np.log([0.12] * 3 + [0.10] * 3 + [0.35])  # of the tried actions at the start
COPY = 0.1  # how much it has to stay like the current grab at the start. This fades away


def with_camera(policy):
    """Gives a network that only knows the lidar the inputs of the camera. At first it acts as if the lidar had measured the
    neck where the camera sees it. What it really makes of the two, it learns by practising"""
    old, size = (
        policy.net.p[0],
        np.r_[policy.size, [0.5, 0.3, 0.5, 0.5, 0.5] * SHOTS, [0.08] * 3, [0.1] * 3, 0.3, [1.0] * 3],
    )
    new, place, way = np.zeros((CAMERA, old.shape[1]), np.float32), APART - LIDAR, APART - LIDAR + 3
    for k in [*range(0, 9, 3), *range(15, 33, 3)]:  # inputs with a place of the neck, see Sense.look
        new[place : place + 3] += old[k : k + 3] * (size[APART : APART + 3] / size[k : k + 3])[:, None]
    new[way : way + 3] = old[12:15] * (size[APART + 3 : APART + 6] / size[12:15])[:, None]
    policy.net.p[0] = np.concatenate([old, new])
    return Policy(np.r_[policy.middle, np.zeros(CAMERA)], size, policy.net)


def work(pipe, seed, errors, starts, teacher):
    """one process: tries the actions of the network and tells what happened"""
    env, r = Fast(seed, starts, errors, teacher), np.random.default_rng(seed + 1000)
    see, ends, total, begun = env.reset(), [], 0.0, 0
    while True:
        policy, spread = pipe.recv()
        x, a, noise = (
            np.empty((STEPS + 1, len(policy.middle)), np.float32),
            np.empty((STEPS, 7), np.float32),
            np.exp(spread),
        )
        reward, over = np.empty(STEPS, np.float32), np.zeros(STEPS, bool)
        for k in range(STEPS):
            x[k] = policy.scale(see)
            a[k] = policy.net(x[k]) + noise * r.normal(size=7)
            see, reward[k], end = env.step(a[k])
            total, begun = total + reward[k], begun + 1
            if end:
                over[k] = True
                ends.append((end, total, env.missed, begun * 0.02))
                see, total, begun = env.reset(), 0.0, 0
        x[STEPS] = policy.scale(see)
        pipe.send((x, a, reward, over, ends))
        ends = []


def practise(first, errors, starts, out, steps, processes, teacher=False):
    r, old = np.random.default_rng(0), np.load(first)
    policy, copied = Policy.load(first), "examples_x" in old.files  # otherwise it goes on from earlier practice
    if len(policy.middle) == LIDAR and not teacher:
        policy = with_camera(policy)
        policy.save(out.replace(".npz", "_first.npz"))
    spread = (SPREAD if copied else old["spread"]).astype(np.float32)
    value = Net(policy.net.p[0].shape[0], 1, r, 1.0)
    if copied:
        like_x, like_y = policy.scale(old["examples_x"]), old["examples_y"]
    pipes = []
    for i in range(processes):
        a, b = Pipe()
        Process(target=work, args=(b, i, errors, starts, teacher), daemon=True).start()
        pipes.append(a)
    rate, done, best, k, begin, recent, moments, log = 1e-4, 0, -99, 0, time.time(), [], None, open(out + ".log", "w")
    while done < steps:
        policy.net.moments, keep = None, policy.net.moments  # not worth sending
        for p in pipes:
            p.send((policy, spread))
        parts = [p.recv() for p in pipes]
        policy.net.moments = keep
        done, k, part = done + STEPS * processes, k + 1, done / steps
        x, a, gain, goal = [], [], [], []
        for sx, sa, reward, over, ends in parts:
            v = value(sx)[:, 0] * 5
            g, last = np.empty(STEPS, np.float32), 0.0
            for i in reversed(range(STEPS)):
                go_on = 0.0 if over[i] else 1.0
                last = reward[i] + LATER * go_on * v[i + 1] - v[i] + LATER * SMOOTH * go_on * last
                g[i] = last
            x.append(sx[:-1]), a.append(sa), gain.append(g), goal.append(g + v[:-1])
            recent += ends
        x, a, gain, goal = (np.concatenate(y) for y in (x, a, gain, goal))
        gain = (gain - gain.mean()) / (gain.std() + 1e-6)
        before, first_spread, turns = policy.net(x), spread.copy(), k > 8  # first it only learns to judge
        z0 = (a - before) / np.exp(first_spread)
        logp0 = -0.5 * (z0**2).sum(1) - first_spread.sum()
        kl = 0.0
        for _ in range(ROUNDS):
            for i in np.array_split(r.permutation(len(x)), len(x) // BATCH):
                o = value.forward(x[i])
                value.learn(value.backward(o, 2 * (o[-1] - goal[i, None] / 5) / len(i)), 5e-4)
                if not turns:
                    continue
                o, noise = policy.net.forward(x[i]), np.exp(spread)
                z = (a[i] - o[-1]) / noise
                ratio = np.exp(np.clip(-0.5 * (z**2).sum(1) - spread.sum() - logp0[i], -10, 10))
                used = np.where(gain[i] > 0, ratio < 1 + CLIP, ratio > 1 - CLIP) * ratio * gain[i] / len(i)
                g = -used[:, None] * z / noise
                g += 0.02 * np.sign(o[-1]) * np.maximum(0, abs(o[-1]) - 1.2) / len(i)  # not far beyond the limits
                grads = policy.net.backward(o, g)
                weight = copied * COPY * max(0, 1 - 4 * part)
                if weight:
                    j = r.integers(0, len(like_x), 512)
                    o = policy.net.forward(like_x[j])
                    grads = [
                        p + q for p, q in zip(grads, policy.net.backward(o, 2 * weight * (o[-1] - like_y[j]) / 512))
                    ]
                policy.net.learn(grads, rate, 0.5)
                gs = [(-used[:, None] * (z**2 - 1)).sum(0) - 0.0005]
                moments = adam_one(spread, gs, moments, rate)
                np.clip(spread, np.log(0.04), np.log(0.5), out=spread)
            if turns:
                now = policy.net(x)
                e = np.exp(2 * (first_spread - spread))
                kl = (spread - first_spread + 0.5 * (e + ((now - before) / np.exp(spread)) ** 2) - 0.5).sum(1).mean()
                if kl > 1.5 * KL:
                    break
        if turns:
            rate = float(np.clip(rate * (1 / 1.3 if kl > 1.5 * KL else 1.3 if kl < 0.5 * KL else 1), 1e-5, 6e-4))
        if k % 10 == 0:
            recent = recent[-1500:]
            how, score = Counter(e[0] for e in recent), np.mean([e[1] for e in recent])
            clean = np.mean([e[0] == "caught" and e[2] == 0 for e in recent])
            seconds = np.mean([e[3] for e in recent if e[0] == "caught"])
            line = f"{done / 1e6:.2f}M {time.time() - begin:.0f}s score {score:.2f} first try {clean:.3f} in {seconds:.1f}s "
            line += f"{ {a: round(b / len(recent), 3) for a, b in how.items()} } kl {kl:.4f} rate {rate:.1e} "
            line += f"spread {np.exp(spread).mean():.3f} explained {1 - np.var(goal - value(x)[:, 0] * 5) / np.var(goal):.2f}"
            print(line, flush=True)
            print(line, file=log, flush=True)
            recent = recent[-600:]
            policy.save(out, spread=spread)
            if score > best and k > 20:
                best = score
                policy.save(out.replace(".npz", "_best.npz"), spread=spread)


def adam_one(x, grads, moments, rate):
    return adam([x], grads, moments, 3 * rate, 0.5)


def try_out(a):
    """catches the lamp from some of the places, without trying anything new"""
    file, errors, starts, count, i, processes, teacher = a
    e, found = Fast(77 + i, starts, errors, teacher), []
    policy = None if file == "current" else Policy.load(file)
    for k in range(i, count, processes):
        see, end, act = e.reset(k % len(e.starts["q"])), None, Expert()
        while not end:
            see, _, end = e.step(act(e) if policy is None else policy(see))
        found.append((end, e.missed, e.d.time - e.start, e.hardest, e.nearest, e.far))
    return found


def test(file, errors, starts, count, processes, teacher=False):
    with Pool(processes) as p:
        jobs = [(file, errors, starts, count, i, processes, teacher) for i in range(processes)]
        found = [x for y in p.map(try_out, jobs) for x in y]
    clean = np.mean([x[0] == "caught" and x[1] == 0 for x in found])
    how = {k: round(v / len(found), 3) for k, v in Counter(x[0] for x in found).items()}
    seconds = np.mean([x[2] for x in found if x[0] == "caught"] or [0])
    hard, near, far = (np.array([x[i] for x in found]) for i in (3, 4, 5))
    print(
        f"{Path(file).stem}: first try {clean:.3f}, in {seconds:.1f} s, misses {np.mean([x[1] for x in found]):.2f}, {how}\n"
        f"    lamp against the arm over 20 N {np.mean(hard > 20):.3f}, other arm nearer than 2 cm {np.mean(near < 0.02):.3f}, "
        f"hand outside the checked area in the end {np.mean(far > 0.5):.3f}"
    )


if __name__ == "__main__":
    a, teacher = [x for x in sys.argv[1:] if x != "teacher"], sys.argv[-1] == "teacher"
    if a[0] == "test":
        test(a[1], a[2], a[3], int(a[4]), int(a[5]) if len(a) > 5 else 14, teacher)
    else:
        practise(*a[:4], float(a[4]) * 1e6, int(a[5]) if len(a) > 5 else 14, teacher)
