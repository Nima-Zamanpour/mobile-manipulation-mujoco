from learn_grab.record import parked


def test_network_catches_the_lamp():
    """The network catches a swinging lamp in a garden with the lidar only, and the arms stay away from each other"""
    from learn_grab.grab import LearnedChange

    w, job = parked(7003, job=LearnedChange)

    def catch():
        why = yield from job.learn_lamp()
        if not why:
            job.plan.bulb_at = ["lamp", "hand"]
            why = yield from job.catch()
        return why

    says = w.run(catch())
    print(says, job.notes, w.bumps)
    assert says is None and job.holds_lamp()
    assert not [pair for pair in w.bumps if all(name.startswith(("left_", "right_")) for name in pair)]
