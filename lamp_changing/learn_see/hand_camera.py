"""The camera of the left hand while the robot grabs the lamp. The simulator draws what it would see, and the network of train.py
says from the picture alone where the neck is. Nothing else about the lamp gets to the robot."""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "learn_grab")]
from pictures import Studio  # noqa: E402
from robot import STEP  # noqa: E402
from sense import DEVELOP, PICTURE, from_camera  # noqa: E402
from train import read  # noqa: E402


class HandCamera:
    def __init__(self, world, seed, network=Path(__file__).resolve().parent / "see.pt"):
        """`seed` of the garden. It also chooses how the lamp and the light look"""
        self.w, self.next, self.film, m = world, 0.0, [], world.true_m
        b = m.body("robot").id
        self.studio, self.random = (
            Studio(seed, world.k, np.r_[m.body_pos[b], m.body_quat[b]]),
            np.random.default_rng(seed),
        )
        self.studio.look(self.random, own_neck=True)
        self.net, self.head = read(network), world.m.body("left_head").id
        torch.set_num_threads(1)

    def look(self):
        """takes a picture if it is time for the next one"""
        w, s = self.w, self.studio
        if w.d.time < self.next:
            return
        self.next = w.d.time + PICTURE - STEP / 2
        picture, _ = s.picture(w.true_d.qpos, w.true_d.qvel, self.random)
        # the robot knows from its joints where the camera was, if it is mounted as planned
        eye, turn = s.camera(w.d.xpos[self.head], w.d.xmat[self.head])
        self.film.append((w.d.time, picture, eye.copy(), turn))

    def new(self):
        """what was in the pictures that have arrived since the last call, for Sense.shot"""
        while self.film and self.film[0][0] <= self.w.d.time - DEVELOP + 1e-6:
            time, picture, eye, turn = self.film.pop(0)
            with torch.no_grad():
                says, unsure, seen = self.net(torch.from_numpy(picture.copy()).permute(2, 0, 1)[None])
            if seen[0] > 0:
                yield time, True, *from_camera(says[0].double().numpy(), unsure[0].double().numpy(), eye, turn)
            else:
                yield time, False
