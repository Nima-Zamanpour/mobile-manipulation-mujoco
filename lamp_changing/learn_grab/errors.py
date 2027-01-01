"""Measures in the recordings how wrong the lidar is about the lamp, so that the fast simulation can imitate it.
errors.py FOLDER"""

import sys
from pathlib import Path

import mujoco
import numpy as np
from fast import Fast, _rays, model

PART = np.array([0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0])  # of the lamp that is visible


def viewer():
    """a Fast without its files, only to calculate what is hidden"""
    f = Fast.__new__(Fast)
    f.m, f.names = model()
    f.d, f.rays = mujoco.MjData(f.m), _rays()
    f.q = np.array([f.m.joint("left_" + n).qposadr[0] for n in f.names])
    f.lamp, f.eye, f.robot = f.m.body("lamp").id, f.m.site("lidar").id, f.m.body("robot").id
    parts = ("driver", "spring_link", "follower")
    f.fingers = [f.m.joint(f"left_gripper_{s}_{p}_joint").qposadr[0] for s in ("right", "left") for p in parts]
    return f


def one(file, f):
    z = np.load(file)
    rows, times, slopes = z["rows"], z["times"], z["slopes"]
    t, way = rows[:, 0], np.c_[slopes, -np.ones(len(slopes))]
    neck = z["hook"] + float(z["below"]) * way / np.linalg.norm(way, axis=1)[:, None]
    f.hook = z["true_hook"]
    f.m.body_pos[f.lamp] = f.hook
    swing = f.m.joint("swing").qposadr[0]
    turns = [(times[0], 0)]  # when the lidar turned, every 48 ms, and which one it was if it saw the lamp
    for k in range(1, len(times)):
        missed = round((times[k] - times[k - 1]) / 0.048) - 1
        turns += [(x, None) for x in np.linspace(times[k - 1], times[k], missed + 2)[1:-1]] + [(times[k], k)]
    seen, part, wrong = [], [], []
    for x, k in turns:
        i, ok = min(np.searchsorted(t, x - 0.002), len(t) - 1), k is not None
        if abs(t[i] - x) > 0.004:
            continue  # not recorded
        down = rows[i, -3:]
        s = np.array([1 - down[2], down[1], -down[0], 0])
        f.d.qpos[swing : swing + 4] = s / np.linalg.norm(s)
        f.d.qpos[f.q], w = rows[i, 7:13], rows[i, 19]
        f.d.qpos[f.fingers] = [w, w, -w] * 2
        mujoco.mj_kinematics(f.m, f.d)
        seen.append(ok), part.append(f.visible())
        wrong.append(neck[k] - rows[i, -6:-3] if ok else [np.nan] * 3)
    return z, np.array(seen), np.array(part), np.array(wrong)


if __name__ == "__main__":
    f, bias, below, hook, noise, seen, part, rough = viewer(), [], [], [], [], [], [], []
    for file in sorted(Path(sys.argv[1]).glob("*.npz")):
        z, s, p, w = one(file, f)
        clear = s & (p > 0.6)
        if clear.sum() < 20:
            continue
        b = np.median(w[clear], 0)
        n = np.sqrt(np.nanmean((w[clear] - b) ** 2, 0))
        bias.append(b), below.append(float(z["below"])), hook.append(z["hook"] - z["true_hook"]), noise.append(n)
        seen.append(s), part.append(p), rough.append(np.linalg.norm((w - b) / n, axis=1) / np.sqrt(3))
    seen, part, rough = (np.concatenate(x) for x in (seen, part, rough))
    chance, more = [], []
    for a in PART:
        near = abs(part - a) < 0.04
        chance.append(seen[near].mean() if near.sum() > 10 else np.nan)
        more.append(np.sqrt(np.nanmean(rough[near & seen] ** 2)) if (near & seen).sum() > 10 else np.nan)
        print(f"visible {a:.2f}: {near.sum()} turns, sees the lamp in {chance[-1]:.2f}, error x{more[-1]:.1f}")
    chance, more = (
        np.interp(PART, PART[~np.isnan(x)], np.array(x)[~np.isnan(x)]) for x in map(np.array, (chance, more))
    )
    print("offset mm", (1000 * np.array(bias)).round(1).tolist())
    print("noise mm", (1000 * np.array(noise)).round(1).tolist())
    print("hook mm", (1000 * np.array(hook)).round(0).tolist())
    print("below", np.round(below, 3).tolist())
    folder = Path(sys.argv[1])
    np.savez(
        folder.parent / "errors.npz",
        bias=bias,
        below=below,
        hook=hook,
        noise=noise,
        part=PART,
        chance=chance,
        rough=more,
    )
