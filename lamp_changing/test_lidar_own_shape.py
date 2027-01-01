import time

import mujoco
import numpy as np
from drive import READY
from garden import build_garden, fold_arms
from husky import STOWED
from lidar import OwnShape, scan_with_truth


def test_robot_recognizes_itself_but_not_its_surroundings():
    """with folded arms, with arms in front, and everything between"""
    g, r = build_garden(3), np.random.default_rng(0)
    m, d = g.model, mujoco.MjData(g.model)
    fold_arms(m, d, g.joints)
    shape, body = OwnShape(r), m.body("robot").id
    own = missed = around = lost = 0
    for k in range(40):
        a = r.uniform(-np.pi, np.pi)
        m.body_pos[body, :2], m.body_quat[body] = r.uniform([3, 6.5], [15, 9.5]), [np.cos(a / 2), 0, 0, np.sin(a / 2)]
        part = [0, 1][k % 2] if k < 10 else r.uniform()
        for side in STOWED:
            for n, x, y in zip(g.joints, STOWED[side], READY[side]):
                d.joint(side + n).qpos[0] = x + part * (y - x)
        mujoco.mj_forward(m, d)
        points, true = scan_with_truth(m, d, r)
        points = (points - d.site("lidar").xpos) @ d.body("robot").xmat.reshape(3, 3)
        begin = time.time()
        mine = shape.covers(points, shape.measure(m, d))
        slow = time.time() - begin
        own, missed = own + true.sum(), missed + (true & ~mine).sum()
        around, lost = around + (~true).sum(), lost + (~true & mine).sum()
    print(f"missed {missed} of {own} own points, lost {lost} of {around} others, last took {1000 * slow:.0f} ms")
    assert missed < 0.0005 * own
    assert lost < 0.002 * around
