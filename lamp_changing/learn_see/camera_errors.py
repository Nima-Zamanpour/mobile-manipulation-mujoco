"""How wrong is the network about the neck of the lamp, picture after picture on the way to the lamp? The fast simulation of the
grab imitates these errors, because drawing pictures there would take far too long.
camera_errors.py RECORDINGS NETWORK OUT FIRST LAST [LOOKS] [PROCESSES]

FIRST to LAST are gardens from which the network did not learn. The simulator only tells how large the errors are."""

import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from pictures import Studio
from train import goals, read

LONGEST = 100  # pictures of one approach
VIEW = np.tan(np.radians(21)) * np.array([4 / 3, 1])  # how far the picture reaches to the side and up, for 1 m ahead
ALONG = np.linspace(-0.035, 0.055, 7)  # m, points on the neck, from the place where the fingers should hold it
FAR = np.array([0.0, 0.03, 0.06, 0.1, 0.15, 0.2, 0.3, 0.45])  # m, from the hand to the neck


def inside(neck, down):
    """which part of the neck is in the picture. Both as seen from the camera"""
    x = neck + ALONG[:, None] * down
    return np.mean((x[:, 2] > 0.05) & (np.abs(x[:, :2]) < VIEW * np.maximum(x[:, 2:], 0.05)).all(1))


def one(a):
    file, network, looks = a
    torch.set_num_threads(1)
    net, z, name = read(network), np.load(file), int(Path(file).stem)
    r, rows, nq, out = np.random.default_rng([name, 5]), z["rows"], int(z["nq"]), []
    s, tries = Studio(name, int(z["lamp"]), z["robot"]), np.unique(rows[:, 1])
    for look in range(looks):
        s.look(r)
        for row in rows[rows[:, 1] == r.choice(tries)][-LONGEST:]:
            picture, pixels = s.picture(row[15 : 15 + nq], row[15 + nq :], r)
            eye, turn = s.camera()
            down = -s.d.xmat[s.lamp].reshape(3, 3)[:, 2]
            neck = s.d.xpos[s.lamp] + s.hold * down
            far = np.linalg.norm(neck - s.d.site("left_grip").xpos)
            neck, down = (neck - eye) @ turn, down @ turn
            with torch.no_grad():
                says, unsure, seen = net(torch.from_numpy(picture.copy()).permute(2, 0, 1)[None])
            true = goals(torch.tensor([[*neck, *down]]))[0].numpy()
            out.append([100 * name + look, row[0], far, inside(neck, down), pixels, float(seen)])
            out[-1] += [*(says[0].numpy() - true), *unsure[0].numpy()]
    return out


def table(far, part, x):
    """the mean for each distance, for a neck that is completely in the picture and for one that is not"""
    whole, out = part > 0.99, np.full((2, len(FAR), x.shape[1]), np.nan)
    for i, group in enumerate((~whole, whole)):
        for k, middle in enumerate(FAR):
            near = group & (abs(far - middle) < 0.25 * middle + 0.015)
            if near.sum() >= 15:
                out[i, k] = x[near].mean(0)
        for j in range(x.shape[1]):
            known = ~np.isnan(out[i, :, j])
            out[i, :, j] = np.interp(FAR, FAR[known], out[i, known, j])
    return out


if __name__ == "__main__":
    folder, network, to, first, last = *sys.argv[1:4], int(sys.argv[4]), int(sys.argv[5])
    looks, processes = (int(x) for x in (sys.argv[6:] + ["3", "12"][len(sys.argv) - 6 :]))
    files, begin = [f for f in sorted(Path(folder).glob("*.npz")) if first <= int(f.stem) <= last], time.time()
    with Pool(processes) as p:
        x = np.array([y for o in p.imap_unordered(one, [(f, network, looks) for f in files], chunksize=1) for y in o])
    np.save(f"{to}.all.npy", x)
    names, t, far, part, seen = x[:, 0], x[:, 1], x[:, 2], x[:, 3], x[:, 5] > 0
    wrong, unsure = x[:, 6:11], x[:, 11:16]
    print(f"{len(x)} pictures of {len(np.unique(names))} approaches, {time.time() - begin:.0f} s")
    parts = np.linspace(0, 1, 8)
    chance = np.array(
        [seen[abs(part - a) < 0.07].mean() if (abs(part - a) < 0.07).sum() > 10 else np.nan for a in parts]
    )
    chance = np.interp(parts, parts[~np.isnan(chance)], chance[~np.isnan(chance)])
    print("says that it sees the neck, for the part that is in the picture:", chance.round(2))
    sure = table(far[seen], part[seen], unsure[seen])
    level = np.stack([[np.interp(f, FAR, sure[int(q > 0.99), :, j]) for j in range(5)] for f, q in zip(far, part)])
    # errors in units of what it says itself: one part stays the same for a whole approach, the rest changes slowly
    z, extra = wrong / np.exp(unsure), unsure - level
    stays, vary, keeps, lamp, flicker, shape = [], [], [], [], [], []
    groups = [np.flatnonzero((names == n) & seen) for n in np.unique(names)]
    groups = [g for g in groups if len(g) >= 15]
    for j in range(5):
        most = np.quantile(abs(z[seen, j]), 0.98)
        c = np.clip(z[:, j], -most, most)
        middle, rest = np.array([c[g].mean() for g in groups]), [c[g] - c[g].mean() for g in groups]
        stays.append(middle.std()), vary.append(np.sqrt(np.mean(np.concatenate(rest) ** 2)))
        pairs = [(e[:-1], e[1:]) for g, e in zip(groups, rest)]
        steps = [np.diff(t[g]) < 0.05 for g in groups]
        a, b = (np.concatenate([p[k][s] for p, s in zip(pairs, steps)]) for k in (0, 1))
        keeps.append((a * b).mean() / np.sqrt((a**2).mean() * (b**2).mean()))
        lamp.append(np.std([extra[g, j].mean() for g in groups]))
        flicker.append(np.sqrt(np.mean(np.concatenate([extra[g, j] - extra[g, j].mean() for g in groups]) ** 2)))
        shape.append(np.quantile(np.concatenate(rest) / vary[-1], np.linspace(0.005, 0.995, 41)))
    for what, v in zip(
        ("stays", "varies", "from picture to picture", "sure: lamp", "sure: picture"),
        (stays, vary, keeps, lamp, flicker),
    ):
        print(f"{what:24s}", np.round(v, 2))
    print("off by, at", FAR, "m:", np.exp(sure[1]).round(4).tolist())
    np.savez(to, parts=parts, chance=chance, far=FAR, sure=sure, stays=stays, vary=vary, keeps=keeps, lamp=lamp,
             flicker=flicker, shape=shape)  # fmt: skip
