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


def test_robot_finds_all_lamps(tmp_path):
    """SLAM, Nav2 and the lidar: explores an unknown garden, marks the four lamps and nothing else"""
    from test_map import explore

    found = explore(seed=2, seconds=600, speed=3.0, picture=tmp_path / "map.png")
    if not found or not found["finished"]:
        print((tmp_path / "map.log").read_text()[-5000:])
    assert found == dict(finished=True, found=4, wrong=0, touched=0)
