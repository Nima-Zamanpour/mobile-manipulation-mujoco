import numpy as np
import pytest
from drive import READY, Robot, around
from husky import STOWED


@pytest.fixture
def robot():
    return Robot(seed=1)


def go(robot, seconds, **wish):
    """as if the page held the buttons down"""
    for _ in range(round(seconds / 0.004)):
        robot.wish, robot.heard = wish, float("inf")
        robot.step()


def test_drives_and_stops(robot):
    start = robot.pose.copy()
    go(robot, 2, drive=[1, 0])
    assert 0.8 < robot.pose[0] - start[0] < 1.6
    go(robot, 1.5)
    assert not robot.v.any()


def test_stops_without_a_page(robot):
    robot.wish, robot.heard = {"drive": [1, 0]}, 0.0
    for _ in range(100):
        robot.step()
    assert not robot.v.any()


def test_does_not_drive_through_the_hedge(robot):
    go(robot, 8, drive=[-1, 0])
    assert robot.says == "something is in the way"
    assert 0.4 < robot.pose[0] < 0.8  # half a robot in front of the hedge at x = 0
    before = robot.pose[0]
    go(robot, 1, drive=[1, 0])
    assert robot.pose[0] > before + 0.2


def test_arms_unfold_and_fold_without_touching(robot):
    for name, goal in (("ready", READY), ("fold", STOWED)):
        for side in STOWED:
            robot.press(name, side)
        for _ in range(60):
            go(robot, 0.5)
            assert not robot.report()["touch"] and not robot.says
            if not robot.motion:
                break
        for side, arm in robot.arms.items():
            assert abs(robot.d.qpos[arm.qpos] - goal[side]).max() < 0.03


@pytest.mark.parametrize("side", STOWED)
def test_hand_moves_and_turns_as_the_buttons_say(robot, side):
    robot.press("ready", side)
    go(robot, 12)
    arm = robot.arms[side]
    for k in range(3):
        before = arm.pose()[0]
        go(robot, 0.8, **{side: np.eye(6)[k]})
        way = around(robot.pose[2]).T @ (arm.pose()[0] - before)
        assert way[k] > 0.06 and np.linalg.norm(np.delete(way, k)) < 0.03
    camera = robot.d.camera(side + "camera")
    for k, axis in ((3, 0), (4, 1)):  # to the left and up in its picture
        right_up = camera.xmat.reshape(3, 3)[:, axis].copy() * (-1 if k == 3 else 1)
        before = arm.pose()[1][:, 2]
        go(robot, 0.5, **{side: np.eye(6)[k]})
        assert (arm.pose()[1][:, 2] - before) @ right_up > 0.15
