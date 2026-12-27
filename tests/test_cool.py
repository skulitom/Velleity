from velleity.cool import Rest


def rest_with(readings, **settings):
    left = list(readings)
    waits = []
    rest = Rest(limit=75, cool_by=15, read=lambda: left.pop(0), wait=waits.append, **settings)
    return rest, waits


def test_a_cool_card_never_waits():
    rest, waits = rest_with([60, 74], every=1)
    rest(), rest()
    assert waits == []


def test_a_hot_card_waits_until_it_has_cooled_properly():
    rest, waits = rest_with([80, 72, 65, 60], every=1)
    rest()
    assert waits == [5, 5, 5]
    assert rest.seconds_rested == 15


def test_it_only_checks_every_few_steps():
    rest, waits = rest_with([90, 50], every=5)
    for _ in range(4):
        rest()
    assert waits == []
    rest()
    assert waits == [5]


def test_no_card_means_no_waiting():
    rest, waits = rest_with([None], every=1)
    rest()
    assert waits == []
