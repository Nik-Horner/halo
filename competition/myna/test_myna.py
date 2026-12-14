"""Small offline checks for the public generator, planner contract and verifier."""

import itertools

import audit
import data
import pytest
import score


@pytest.fixture(scope="module")
def fixtures():
    return list(data.jobs(data.SEEDS[0], pairs=4))


def test_order_partition_is_balanced():
    allowed = data.reserved_orders()
    assert len(allowed) == 30
    for index in range(5):
        for letter in "ABCDE":
            assert sum(order[index] == letter for order in allowed) == 6
    assert all(set(v) == set("ABCDE") for v in allowed)


def test_no_prompt_change_on_deployed_interface(fixtures):
    for r in fixtures:
        g = r["goal"]
        assert g == audit.reference(r)
        assert list(score.binding(r["lesson"], r["live"])) == [
            t[1:] for t in data.correspondence(r["lesson"], r["live"])
        ]
        for n in range(6):
            for installed in itertools.combinations("ABCDE", n):
                assert score.pick(g, installed) == data.decision(g, installed, 5)[0][1:]
        for p in "ABCDE":
            assert score.place(g, p) == [t[1:] for t in data.decision(g, [], 5, p)]


def test_order_and_stop_are_required(fixtures):
    a, b = fixtures[:2]
    x, y = a["goal"], b["goal"]
    assert score.grade([a, b], [(x, True), (y, True)])[0]["both"] == 1
    for wrong in [(x, False), ([*x[1:], x[0]], True), (y, True), (x[:-1], True)]:
        result, _ = score.grade([a, b], [wrong, (y, True)])
        assert result["both"] == 0 and result["completed"] == 1


def test_missing_lesson_never_provides_targets(fixtures):
    seen = []

    def stop(questions):
        seen.extend(questions)
        return ["F" for _ in questions]

    obs = [(x["lesson"], x["live"]) for x in fixtures]
    pred = score.execute(obs, stop, [None] * len(obs), "absent")
    assert all("Pick order: ?" in text for text, _ in seen)
    assert pred == [([], True)] * len(obs)
    assert not score.grade(fixtures, pred)[0]["completed"]


def test_operator_step_must_be_skipped(fixtures):
    rows = fixtures[2:4]
    assert all(x["interrupt"] for x in rows)
    want = [audit.reference(r) for r in rows]
    correct = [([g[0], g[2], g[1], *g[3:]], True) for g in want]
    assert score.grade(rows, correct)[0]["both"] == 1
    assert score.grade(rows, [(g, True) for g in want])[0]["completed"] == 0


def test_duplicate_placement_is_rejected(fixtures):
    row = fixtures[0]

    def first(questions):
        return [menu[0] for _, menu in questions]

    assert score.execute([(row["lesson"], row["live"])], first, [None]) == [([["A", "A", "+"]], False)]


def test_no_visible_leak_to_training(fixtures):
    forbidden = data.reserved_orders()
    for factory in (data.factor, data.refine):
        for example, _ in factory(range(3003)):
            g = data.target(example["scene"], example["program"])
            assert data.visible_order(g) not in forbidden
    for r in fixtures:
        assert data.visible_order(r["goal"]) in forbidden
        assert not data.subsets(r["goal"]) & data.training_subsets()
