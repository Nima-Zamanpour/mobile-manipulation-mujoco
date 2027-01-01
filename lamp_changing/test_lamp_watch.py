import numpy as np
from husky import STOWED
from lamp_watch import find_pole
from scene import NECK
from skills import Job
from world import World


def test_lidar_alone_finds_and_follows_a_swinging_lamp():
    """The robot gets no place of the lamp from the simulation. The true one is only used here, to check the result"""
    w = World(seed=5, at=(0.6, 0.05), wind=(3.0, 1.2), pole=0.6)
    assert w.known, "not on the map"
    job, off = Job(w), []

    def check():
        if job.plan:
            lamp = w.d.body("lamp")
            neck = lamp.xpos + lamp.xmat.reshape(3, 3) @ [0, 0, -NECK]
            off.append(np.linalg.norm((job.lamp.at(w.d.time)[0] - neck)[:2]))

    w.on_step = check
    assert w.run(job.learn_lamp()) is None
    w.run(job.watch(6))
    print(f"middle {1000 * np.median(off):.0f} mm, worst of 100 {1000 * np.quantile(off, 0.99):.0f} mm")
    assert np.median(off) < 0.012  # the gripper has 14 mm of room on each side
    assert np.quantile(off, 0.99) < 0.030
    assert abs(w.left.angles - STOWED["left_"]).max() < 1e-6


def test_watches_longer_if_it_does_not_find_the_neck_at_first():
    w = World(seed=5, at=(0.6, 0.05), wind=(3.0, 1.2), pole=0.6)
    job, tries = Job(w), []
    find = job.lamp._find_neck
    job.lamp._find_neck = lambda seen: tries.append(1) or (len(tries) > 1 and find(seen))
    assert w.run(job.learn_lamp()) is None
    assert len(tries) == 2 and abs(job.lamp.below - NECK) < 0.04


def test_no_pole_where_nothing_stands():
    r = np.random.default_rng(0)
    assert find_pole(r.uniform(-1, 1, (300, 2)), r.normal(0, 0.05, 300), np.array([1.0, 0.0])) is None
