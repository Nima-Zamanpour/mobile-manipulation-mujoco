"""Films the current grab and the network side by side: the same lamp and the same gusts, as fast as in reality.
film.py SEED WIND NETWORK FOLDER"""

import os
import sys
from pathlib import Path

import compare
import cv2
import mujoco
import numpy as np

W, H, RATE, LONGEST = 640, 560, 20, 40  # s
CALLED = {True: "current grab", False: "trained network"}


class Filmed(compare.Split):
    renderer, state, misses, end = None, "", 0, None

    def split(self):
        super().split()  # only the two new processes come back from it
        self.first, self.shots, self.next = self.w.d.time, [], 0.0
        self.tell, self.w.on_step = self.hear, self.shoot

    def hear(self, text):
        if text.startswith("lamp caught"):
            self.state = f"caught after {self.w.d.time - self.first:.1f} s"
        elif text.startswith(("missed", "trying")):
            self.misses += 1
            self.state = f"missed {self.misses}x"

    def shoot(self, w):
        m, d = w.true_m, w.true_d
        if d.time < self.next or d.time - self.first > LONGEST:
            return
        self.next = d.time + 1 / RATE - 0.002
        if self.renderer is None:
            for i in range(m.nlight):
                m.light_active[i] |= "flash" in m.light(i).name
            m.vis.global_.offwidth, m.vis.global_.offheight = 1280, 960
            self.renderer = mujoco.Renderer(m, H, W)
        camera, front = mujoco.MjvCamera(), np.degrees(np.arctan2(w.turn[1, 0], w.turn[0, 0]))
        camera.lookat[:] = w.at + w.turn @ [0.42, 0.05, 1.42]
        camera.distance, camera.azimuth, camera.elevation = 1.75, front - 125, -8
        self.renderer.update_scene(d, camera)
        image = (255 * (self.renderer.render()[:, :, ::-1] / 255) ** 0.55).astype(np.uint8)
        self.shots.append(write(image, CALLED[self.who == "current"], f"{d.time - self.first:4.1f} s   {self.state}"))


def write(image, above, below):
    image = image.copy()
    for text, y, size in ((above, 36, 1.0), (below, H - 20, 0.8)):
        for color, thick in (((0, 0, 0), 5), ((255, 255, 255), 2)):
            cv2.putText(image, text, (16, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, thick, cv2.LINE_AA)
    return image


def film(seed, wind, network, folder):
    w, j = compare.parked(seed, wind, Filmed)
    j.ways, j.seed = ["current", network], seed

    def job():
        why = yield from j.learn_lamp()
        if not why:
            j.plan.bulb_at = ["lamp", "hand"]
            why = yield from j.catch()
        return why

    try:
        says = w.run(job())
    except RuntimeError:  # the original run, after both are done
        both = [np.load(f"{folder}/{seed}_{i}.npy") for i in range(2)]
        long = max(map(len, both)) + 2 * RATE
        both = [np.concatenate([x, np.repeat(x[-1:], long - len(x), 0)]) for x in both]
        return np.concatenate(both, 2)
    print(seed, j.who, says or "caught", j.notes[-3:], flush=True)
    np.save(f"{folder}/{seed}_{int(j.who != 'current')}.npy", np.array(j.shots))
    os._exit(0)


if __name__ == "__main__":
    seed, wind, network, folder = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3], sys.argv[4]
    images = film(seed, wind, network, folder)
    out = cv2.VideoWriter(f"{folder}/{seed}.webm", cv2.VideoWriter_fourcc(*"VP80"), RATE, images.shape[2:0:-1])
    for x in images:
        out.write(x)
    out.release()
    cv2.imwrite(f"{folder}/{seed}.png", np.concatenate(images[[RATE, len(images) // 3, -1]], 0))
    print(seed, len(images) / RATE, "s", Path(f"{folder}/{seed}.webm").stat().st_size)
