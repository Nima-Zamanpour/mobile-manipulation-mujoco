import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "first_tests"))


@pytest.mark.parametrize("kind", ["out", "in"])
def test_arms_change_a_bulb_in_the_wind(kind):
    """One arm catches the swinging lamp, the other one takes the old bulb out or screws the new one in"""
    from test_screw import job

    r = job((kind, 1500))
    print(r)
    assert r["says"] == "done" and r["good"]
    assert not r["bumps"]
    assert r["glass"] < 100  # N


def test_left_hand_makes_room_without_letting_go():
    """In this garden, the left arm lies above the right one, which then finds no way to the box. The new bulb must only be on
    once it is in the lamp"""
    from test_change import one

    on = []
    seed, says, good, _, _, glass, bumps, notes = one(
        172, on_step=lambda w: on.append(w.true_d.time) if w.shines else None
    )
    print(says, bumps, notes)
    assert says == "done" and good and not bumps and glass < 100
    force = [int(n.split()[-2]) for n in notes if "to make room" in n]
    assert force and max(force) < 10  # N
    in_thread = next(float(n.split()[0]) for n in notes if "in the thread" in n)
    assert on and on[0] > in_thread


def test_robot_finds_all_lamps(tmp_path):
    """SLAM, Nav2 and the lidar: explores an unknown garden, marks the four lamps and nothing else"""
    from test_map import explore

    found = explore(seed=2, seconds=600, speed=3.0, picture=tmp_path / "map.png")
    if not found or not found["finished"]:
        print((tmp_path / "map.log").read_text()[-5000:])
    assert found == dict(finished=True, found=4, wrong=0, touched=0)
