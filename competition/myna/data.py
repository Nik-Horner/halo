"""Regenerate the ordered continuation and the held-out five-part kit evaluation.

The old robotics examples are fixed source data. Every other example is procedural.
The release reserves complete visible pick orders as well as physical pickup
and destination patterns. A separate random stream reassigns conflicting labels
without changing the demonstrations, physical moves, batch order or replay.
"""

import argparse
import hashlib
import itertools
import json
import logging
import random
from functools import cache
from pathlib import Path
from string import ascii_uppercase as LETTERS

SEEDS = (4201231, 4201232, 4201233)
PAIRS = 40
REPLAY_SHA = "faa517cf2c92edc6fd4d005177c4459e51137ebc1e9db29bb87d93ec71cfd908"


def js(x):
    return json.dumps(x, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False)


def read(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def emit(path, rows):
    data = "".join(js(r) + "\n" for r in rows).encode()
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


@cache
def partitions(n, field):
    orders = list(map(list, itertools.permutations(range(n))))
    random.Random(f"myna-suite-73191-{field}-{n}").shuffle(orders)
    first, second = (14, 18) if n == 4 else (72, 92)
    return {"train": orders[:first], "dev": orders[first:second], "test": orders[second:]}


def perm(r, x):
    return r.sample(list(x), len(x))


def spec(r, n, split):
    return {
        "order": r.choice(partitions(n, "feed")[split]),
        "destination": r.choice(partitions(n, "socket")[split]),
        "angles": r.choices("+-", k=n),
    }


def scene(r, n):
    return {
        "teach": [perm(r, LETTERS[10 : 10 + n]), perm(r, LETTERS[18 : 18 + n])],
        "live": [perm(r, LETTERS[:n]), perm(r, LETTERS[:n])],
    }


def demo(scene, program):
    p, s = scene["teach"]
    return [
        p,
        s,
        [
            [p[i], s[j], sign]
            for i, j, sign in zip(program["order"], program["destination"], program["angles"], strict=True)
        ],
    ]


def target(world, program):
    a, b = world["live"]
    return [
        [a[i], b[j], z] for i, j, z in zip(program["order"], program["destination"], program["angles"], strict=True)
    ]


def correspondence(lesson, live):
    parts, slots, steps = lesson
    n = len(parts)
    requests = []
    for p, s, _ in steps:
        for event, before, after, pick in [("part", parts, live[0], p), ("socket", slots, live[1], s)]:
            prompt = (
                f"Transfer the demonstrated {event} to the live rack. Answer with a letter only.\n"
                f"Teaching rack: {' '.join(before)}\nSelection: {pick}\nLive rack: {' '.join(after)}\nSelection:"
            )
            requests.append(("bind_" + event, prompt, LETTERS[:n]))
    return requests


def decision(records, placed, n, part=None):
    if part is None:
        order = " ".join(p for p, _, _ in records) or "?"
        state = " ".join(sorted(placed)) or "none"
        return [
            (
                "pick",
                f"Execute the taught sequence. Reply with one letter.\nPick order: {order}\n"
                f"Already installed: {state}\nNext unused part ({LETTERS[n]} means finished):",
                LETTERS[: n + 1],
            )
        ]
    moves = "\n".join(f"{p} into {s} turn {t}" for p, s, t in records) or "?"
    return [
        (
            "place",
            f"Read one demonstrated operation. Reply with one letter.\n{moves}\nPart: {part}\nSocket:",
            LETTERS[:n],
        ),
        (
            "turn",
            f"Read one demonstrated operation. Reply with one letter.\n{moves}\nPart: {part}\nTurn (A for + and B for -):",
            "AB",
        ),
    ]


def format_question(triple, answer, n):
    kind, prompt, menu = triple
    assert answer in menu
    return {"prompt": prompt, "source": kind + "/" + str(n), "label": answer, "menu": menu}


def group(w, p, placed):
    labels = target(w, p)
    n = len(labels)
    old = demo(w, p)
    binding = correspondence(old, w["live"])
    paired = [format_question(q, x, n) for q, x in zip(binding, [u for r in labels for u in r[:2]], strict=True)]
    follow = next((item for item, s, t in labels if item not in placed), LETTERS[n])
    pick = format_question(decision(labels, placed, n)[0], follow, n)
    actions = []
    for part, s, t in labels:
        a, b = decision(labels, placed, n, part)
        actions.append([format_question(a, s, n), format_question(b, ("A" if t == "+" else "B"), n)])
    return paired, pick, actions


@cache
def reserved_orders():
    """Pick six of 24 cyclic equivalence classes. Each letter occurs six times in each position."""
    choices = list(itertools.permutations(range(1, 5)))
    keep = random.Random(202612131).sample(choices, 6)
    return frozenset("".join(LETTERS[(k + offset) % 5] for k in (0, *order)) for order in keep for offset in range(5))


def visible_order(actions):
    return "".join(p for p, _, _ in actions)


def reserve_labels(w, program, rng):
    if len(program["order"]) == 5:
        while visible_order(target(w, program)) in reserved_orders():
            w["live"][0] = perm(rng, "ABCDE")


def factor(pool):
    alternate = random.Random(3178505)
    source = random.Random(3496271)
    rng = random.Random(419358)
    for step in range(2048):
        n = 4 + step % 2
        w = scene(source, n)
        program = spec(source, n, "train")
        # Reuse the same layouts and rehearsal draws as the six-question control.
        source.randrange(n)
        source.sample(w["live"][0], source.randrange(n + 1))
        source.sample(range(n), 2)
        source.shuffle(list(range(6)))
        replay = source.sample(pool, 2)
        reserve_labels(w, program, alternate)
        actions = target(w, program)
        i = rng.randrange(n)
        done = [r[0] for r in actions[:i]]
        if 1 <= i < n - 1 and rng.random() < 0.5:
            done.append(actions[i + 1][0])
        sample = rng.sample(w["live"][0], rng.randrange(n + 1))
        bindings, one, moves = group(w, program, done)
        _, two, _ = group(w, program, sample)
        batch = [rng.choice(bindings[::2]), rng.choice(bindings[1::2]), one, two, *moves[i]]
        rng.shuffle(batch)
        yield {"scene": w, "program": program}, batch + replay


def refine(pool):
    alternate = random.Random(3178506)
    rng = random.Random(82742934)
    for tick in range(1024):
        n = 4 + tick % 2
        w = scene(rng, n)
        p = spec(rng, n, "train")
        reserve_labels(w, p, alternate)
        jobs = target(w, p)
        i, j = rng.sample(range(n), 2)
        done = [x[0] for x in jobs[:i]]
        if i and i < n - 1 and rng.random() < 0.7:
            done.append(jobs[i + 1][0])
        bindings, x, moves = group(w, p, done)
        _, y, _ = group(w, p, rng.sample(w["live"][0], rng.randrange(n + 1)))
        batch = [rng.choice(bindings), x, y, moves[i][0], moves[i][1], moves[j][1]]
        rng.shuffle(batch)
        yield {"scene": w, "program": p}, batch + rng.sample(pool, 2)


def subsets(moves):
    """Reject even one-step variations of a five-action work order."""
    return {tuple(tuple(m) for m in group) for group in itertools.combinations(moves, 4)}


@cache
def training_subsets():
    # Replay contents do not affect programs, but the pool length sets RNG consumption.
    past = set()
    for fn in (factor, refine):
        for example, _ in fn(range(3003)):
            past.update(subsets(target(example["scene"], example["program"])))
    return frozenset(past)


def jobs(seed, pairs=PAIRS, reserved=None):
    """Same live rack, two different demonstrations. Half the pairs include operator work."""
    r = random.Random(seed)
    seen, fixtures, excluded = reserved if reserved is not None else (set(), set(), set(training_subsets()))
    for j in range(pairs):
        while True:
            world = {"teach": [perm(r, "FGHIJ"), perm(r, "PQXYZ")], "live": [perm(r, "ABCDE"), perm(r, "ABCDE")]}
            a, b = spec(r, 5, "test"), spec(r, 5, "test")
            if a["order"][0] == b["order"][0] or js(a) in seen or js(b) in seen:
                continue
            u, v = target(world, a), target(world, b)
            if not all(visible_order(job) in reserved_orders() for job in [u, v]):
                continue
            if sum(x[1:] != y[1:] for x, y in zip(sorted(u), sorted(v), strict=True)) < 2:
                continue
            fragments = subsets(u) | subsets(v)
            if fragments & excluded or js(world["live"]) in fixtures:
                continue
            fixtures.add(js(world["live"]))
            excluded.update(fragments)
            seen.update([js(a), js(b)])
            for version, program in enumerate([a, b]):
                yield {
                    "seed": seed,
                    "pair": j,
                    "version": version,
                    "live": world["live"],
                    "lesson": demo(world, program),
                    "interrupt": bool(j % 2),
                    "goal": target(world, program),
                }
            break


def generate(replay, out):
    if hashlib.sha256(replay.read_bytes()).hexdigest() != REPLAY_SHA:
        raise ValueError("Unexpected replay source")
    pool = read(replay)
    out.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name, fn in [("factor", factor), ("refine", refine)]:
        programs, batches = zip(*fn(pool), strict=True)
        hashes[name] = emit(out / f"{name}.jsonl", itertools.chain.from_iterable(batches))
        hashes[f"{name}-programs"] = emit(out / f"{name}-programs.jsonl", programs)
    reserved = (set(), set(), set(training_subsets()))
    hashes["evaluation"] = emit(
        out / "evaluation.jsonl", itertools.chain.from_iterable(jobs(s, reserved=reserved) for s in SEEDS)
    )
    return hashes


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    logging.warning("%s", generate(args.replay, args.out))
