"""Check camera, action and model records for both MLX runs. Standard library only."""

import argparse
import gzip
import hashlib
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "evidence"


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check_camera(entry, frames):
    moves = entry["moves"]
    assert len(frames) == len(moves) + 1
    state = dict.fromkeys(frames[0]["state"], "empty")
    assert state == frames[0]["state"]
    for frame, move in zip(frames[1:], moves, strict=True):
        p, s, t = move["item"]
        assert move["contact"] and frame["anchor_count"] == 4 and state[s] == "empty"
        assert all(not v.startswith(p + " ") for v in state.values())
        state[s] = p + " " + t + "45"
        assert frame["state"] == state
    return state


def summarize(tag, observations, rows):
    assert len(observations) == len(rows) == 240
    first = []
    subsequent = []
    counts = Counter()
    per_seed = Counter()
    outcomes = []
    for q, row in zip(observations, rows, strict=True):
        assert all(q[k] == row[k] for k in ("seed", "pair", "version", "interrupt", "lesson"))
        assert q["planner"]["code"] == digest(HERE / "edge.py")
        assert q["lesson"][2] == [x["item"] for x in q["demo"]["moves"]]
        check_camera(q["demo"], q["demo"]["sensor"])
        assert check_camera(q, q["camera"]) == q["final"]
        required = row["goal"][:]
        actors = ["robot"] * 5
        if row["interrupt"]:
            required[1], required[2] = required[2], required[1]
            actors[1] = "operator"
        actual = [m["item"] for m in q["moves"]]
        assert q["success"] == (q["stop"] and actual == required and actors == [m["issuer"] for m in q["moves"]])
        outcomes.append(q["success"])
        per_seed[q["seed"]] += int(q["success"])
        counts["interrupted_success"] += int(q["interrupt"] and q["success"])
        if not q["success"]:
            counts["false_stop" if q["stop"] else q["reason"]] += 1
        calls = q["calls"]
        assert calls[0]["kind"] == ["bind_part", "bind_socket"] * 5
        if len(calls) >= 3 and calls[2]["kind"] == ["place", "turn"]:
            first.append(sum(c["ns"] for c in calls[:3]) * 1e-6)
        for i in range(3, len(calls) - 1, 2):
            assert calls[i]["kind"] == ["pick"] and calls[i + 1]["kind"] == ["place", "turn"]
            subsequent.append((calls[i]["ns"] + calls[i + 1]["ns"]) * 1e-6)

    def times(xs):
        return {"calls": len(xs), "median_ms": statistics.median(xs)} if xs else None

    return {
        "tag": tag,
        "version": observations[0]["planner"]["version"],
        "weight_bytes": observations[0]["planner"]["weight_bytes"],
        "jobs": len(rows),
        "success": sum(outcomes),
        "pairs": len(rows) // 2,
        "both": sum(a and b for a, b in zip(outcomes[::2], outcomes[1::2], strict=True)),
        "by_seed": dict(per_seed),
        "outcomes": dict(counts),
        "first_action": times(first),
        "later_action": times(subsequent),
    }


def verify(path):
    if not __debug__:
        raise ValueError("Enable Python assertions for replay")
    rows = list(map(json.loads, path.read_text().splitlines()))
    runs = {
        k: list(map(json.loads, gzip.decompress((ROOT / f"camera-{k}.jsonl.gz").read_bytes()).splitlines()))
        for k in ["base", "tuned"]
    }
    for a, b in zip(runs["base"], runs["tuned"], strict=True):
        for key in ("version", "pair", "seed"):
            assert a[key] == b[key]
        assert a["camera"][0]["image_sha256"] == b["camera"][0]["image_sha256"]
        assert [x["image_sha256"] for x in a["demo"]["sensor"]] == [x["image_sha256"] for x in b["demo"]["sensor"]]
    return {k: summarize(k, v, rows) for k, v in runs.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("evaluation", type=Path)
    sys.stdout.write(json.dumps(verify(p.parse_args().evaluation), indent=2) + "\n")
