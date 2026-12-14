"""Check disjointness and independently replay the logged model choices."""

import argparse
import gzip
import hashlib
import itertools
import json
import sys
from collections import Counter
from pathlib import Path

import data
import score


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def reference(row):
    """A hand-written position rule with the same demonstration and inventory."""
    before, slots, lesson = row["lesson"]
    live, holes = row["live"]
    return [[live[before.index(part)], holes[slots.index(slot)], turn] for part, slot, turn in lesson]


def verify_split(train_rows, training_programs, rows):
    questions = {digest(r["prompt"]) for r in train_rows}
    program_orders = set()
    destinations = set()
    visible = set()
    fragments = set()
    primitive = set()
    for x in training_programs:
        p = x["program"]
        g = data.target(x["scene"], p)
        program_orders.add(tuple(p["order"]))
        destinations.add(tuple(p["destination"]))
        fragments.update(data.subsets(g))
        visible.add(data.visible_order(g))
        primitive.update(tuple(m) for m in g)
    exact = set()
    prompts = Counter()
    goals = set()
    distinct = set()
    fixtures = set()
    plans = set()
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        assert a["live"] == b["live"] and a["interrupt"] == b["interrupt"]
        assert a["pair"] == b["pair"] and a["seed"] == b["seed"] and [a["version"], b["version"]] == [0, 1]
        assert a["goal"][0][0] != b["goal"][0][0] and sorted(a["goal"]) != sorted(b["goal"])
        assert data.js(a["live"]) not in fixtures
        fixtures.add(data.js(a["live"]))
    for r in rows:
        lesson = r["lesson"]
        g = reference(r)
        assert g == r["goal"] and len(g) == 5
        assert not (fragments & data.subsets(g))
        assert data.visible_order(g) not in visible
        assert all(tuple(m) in primitive for m in g)
        assert set(lesson[0]) == set("FGHIJ") and set(lesson[1]) == set("PQXYZ")
        for i, other in enumerate((program_orders, destinations)):
            x = tuple(lesson[i].index(v[i]) for v in lesson[2])
            assert x not in other
        gkey = data.js(g)
        assert gkey not in goals
        goals.add(gkey)
        physical = tuple((lesson[0].index(m[0]), lesson[1].index(m[1]), m[2]) for m in lesson[2])
        assert physical not in plans
        plans.add(physical)
        for alt in [False, True]:
            requests = list(score.binding(lesson, r["live"], alt))
            for n in range(6):
                for done in itertools.combinations("ABCDE", n):
                    requests.append(score.pick(g, done, alt))
            for part in "ABCDE":
                requests.extend(score.place(g, part, alt))
            prompts["reworded" if alt else "shown"] += len(requests)
            for text, _ in requests:
                q = digest(text)
                distinct.add(q)
                if q in questions:
                    exact.add(q)
    assert not exact
    assert not (set(data.reserved_orders()) & visible)
    return {
        "all_fit_rows": len(train_rows),
        "training_programs": len(training_programs),
        "test_programs": len(goals),
        "fixtures": len(fixtures),
        "known_moves": len(primitive),
        "train_five_part_orders": len([x for x in visible if len(x) == 5]),
        "test_five_part_orders": len({data.visible_order(r["goal"]) for r in rows}),
        "potential_prompts": dict(prompts),
        "distinct_potential_prompts": len(distinct),
        "exact_intersection": len(exact),
        "shared_four_move_subsequences": 0,
        "scope": "The full continuation is checked including unused later refinement. Shared task grammar and single moves are intentional. No assertion about pretraining.",
    }


def verify_record(record, rows, training_hashes):
    """Reconstruct every intermediate query from the previous recorded decisions."""
    stream = iter(record["questions"])
    hits = Counter()

    def respond(requests):
        result = []
        for text, menu in requests:
            q, choices, answer = next(stream)
            assert q == digest(text) and menu == choices and answer in menu
            if q in training_hashes:
                hits[text.splitlines()[0]] += 1
            result.append(answer)
        return result

    obs = [(t["lesson"], t["live"]) for t in rows]
    interventions = [t["goal"][2] if t["interrupt"] else None for t in rows]
    predictions = score.execute(obs, respond, interventions, record["condition"])
    assert next(stream, None) is None
    summary, trace = score.grade(rows, predictions)
    assert trace == record["trace"] and all(record[k] == v for k, v in summary.items())
    for r, j in zip(rows, trace, strict=True):
        want = reference(r)
        if r["interrupt"]:
            third = want.pop(2)
            want.insert(1, third)
        assert j["success"] == (j["stop"] and j["moves"] == want)
    return {
        "seed": record["seed"],
        "model": record["model"],
        "condition": record["condition"],
        **summary,
        "queries": len(record["questions"]),
        "generated_prompt_matches": dict(hits),
    }


def run(folder, ledger):
    if not __debug__:
        raise RuntimeError("Audit requires Python assertions")
    train = data.read(folder / "factor.jsonl") + data.read(folder / "refine.jsonl")
    programs = data.read(folder / "factor-programs.jsonl") + data.read(folder / "refine-programs.jsonl")
    test = data.read(folder / "evaluation.jsonl")
    assert len(train) == 24576 and len(programs) == 3072 and len(test) == 240
    assert hashlib.sha256((folder / "evaluation.jsonl").read_bytes()).hexdigest() == score.HASHES["evaluation.jsonl"]
    report = verify_split(train, programs, test)
    report["rule"] = []
    by_seed = {seed: [r for r in test if r["seed"] == seed] for seed in data.SEEDS}
    for seed, rows in by_seed.items():
        decisions = []
        for r in rows:
            goal = reference(r)
            moves = [goal[0]]
            if r["interrupt"]:
                moves.append(goal[2])
            moves.extend(m for m in goal if m not in moves)
            decisions.append((moves, True))
        result, _ = score.grade(rows, decisions)
        report["rule"].append({"seed": seed, **result})
    if ledger:
        raw = ledger.read_bytes()
        records = json.loads(gzip.decompress(raw) if ledger.suffix == ".gz" else raw)
        assert len(records) == 24
        targets = {("tuned", "absent"), ("tuned", "blind")} | set(
            itertools.product(["base", "parent", "tuned"], ["shown", "reworded"])
        )
        assert {(x["model"], x["condition"], x["seed"]) for x in records} == {
            (*m, s) for m in targets for s in data.SEEDS
        }
        known = {digest(x["prompt"]) for x in train}
        report["measurements"] = [verify_record(x, by_seed[x["seed"]], known) for x in records]
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--ledger", type=Path)
    args = parser.parse_args()
    sys.stdout.write(json.dumps(run(args.data, args.ledger), sort_keys=True, indent=2) + "\n")
