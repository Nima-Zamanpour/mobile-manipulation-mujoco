"""The current grab and the network catch the same lamp in the same gardens, with the full lidar and without anything from the
simulator. Up to the place in front of the lamp both runs are the same one, there it splits.
compare.py FIRST LAST WIND REPEATS PROCESSES OUT NETWORK [NETWORK ...]

A network that also knows the camera gets drawn pictures, which takes much longer."""

import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from grab import LearnedChange
from net import Policy
from record import parked
from sense import LIDAR

REPEATS = 1


class Split(LearnedChange):
    """at the first grab, it splits into one process for each candidate"""

    who, result, ways = None, None, ()

    def _follow_and_close(self, arm, turn, patience=12.0):
        if self.who is None:
            self.split()
        self.tries += 1
        if self.who == "current":
            return super(LearnedChange, self)._follow_and_close(arm, turn, patience)
        return super()._follow_and_close(arm, turn, patience)

    def split(self):
        self.result = []
        for way in self.ways:
            for repeat in range(REPEATS):
                get, put = os.pipe()
                child = os.fork()
                if child == 0:
                    os.close(get)
                    self.who, self.put, self.tries, self.begin = way, put, 0, self.w.d.time
                    self.w.wind.random = np.random.default_rng([self.seed, repeat])  # the same gusts for each candidate
                    self.w.left.most[:], self.w.bumps = 0, {}
                    if way != "current":
                        self.policy = Policy.load(way)
                        if len(self.policy.middle) > LIDAR:
                            sys.path.append(str(Path(__file__).resolve().parent.parent / "learn_see"))
                            from hand_camera import HandCamera  # it needs PyTorch, the others do not

                            self.camera = HandCamera(self.w, self.seed)
                    return
                os.close(put)
                with os.fdopen(get) as f:
                    text = f.read()
                os.waitpid(child, 0)
                self.result.append(json.loads(text) if text else dict(who=way, says="crashed"))
        raise StopIteration  # ends the original run


def one(a):
    seed, wind, ways = a
    t = time.time()
    p = parked(seed, wind, Split)
    if p is None:
        return []
    w, j = p
    j.ways, j.seed = ways, seed

    def job():
        why = yield from j.learn_lamp()
        if not why:
            j.plan.bulb_at = ["lamp", "hand"]
            why = yield from j.catch()
        return why

    says = None
    try:
        says = w.run(job())
    except RuntimeError:  # the original run, after the split
        return [dict(x, seed=seed, wind=wind) for x in j.result]
    except Exception as e:
        if j.who is None:
            raise
        says = f"error {e!r}"
    if j.who is None:
        print(seed, says, f"{time.time() - t:.0f} s", flush=True)
        return []
    bump = max([v[1] for v in w.bumps.values()], default=0)
    x = dict(who=j.who, says=says or "caught", tries=j.tries, seconds=round(w.d.time - j.begin, 1), bump=int(bump))
    x.update(force=round(float(w.left.most[0])), notes=j.notes[-12:])
    x["touched"] = [(*pair, round(t - j.begin, 1), int(f)) for pair, (t, f) in w.bumps.items() if f > 5]
    os.write(j.put, json.dumps(x).encode())
    os._exit(0)


if __name__ == "__main__":
    first, last, wind, REPEATS, processes, out = *sys.argv[1:3], *sys.argv[3:7]
    REPEATS, ways, found = int(REPEATS), ["current", *sys.argv[7:]], []
    with Pool(int(processes)) as p:
        for r in p.imap_unordered(one, [(s, float(wind), ways) for s in range(int(first), int(last))], chunksize=1):
            found += r
            Path(out).write_text(json.dumps(found))
    for way in ways:
        x = [y for y in found if y["who"] == way]
        good = [y for y in x if y["says"] == "caught"]
        clean = np.mean([y["says"] == "caught" and y["tries"] == 1 for y in x])
        print(
            f"{Path(way).stem}: {len(x)} jobs in {len({y['seed'] for y in x})} gardens, first try {clean:.2f}, caught in the end "
            f"{len(good) / len(x):.2f}, tries {np.mean([y['tries'] for y in x]):.2f}, "
            f"median {np.median([y['seconds'] for y in good]):.1f} s, mean {np.mean([y['seconds'] for y in good]):.1f} s, "
            f"arm bumps over 20 N {np.mean([y['bump'] > 20 for y in x]):.2f}, median force {np.median([y['force'] for y in x]):.0f} N"
        )
