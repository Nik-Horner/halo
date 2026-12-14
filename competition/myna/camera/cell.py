import base64
import json
import random
import time
from pathlib import Path

import cv2
from gantry import Gantry
from kitting_vision import KittingVision

G = Path(__file__).resolve().parent


def read(p):
    return json.loads(p.read_bytes())


def physical_layout(arrangement, seed):
    """Only an inventory/survey: tag order, feed position, work-fixture centres. No assignments."""
    feed, holes = arrangement
    assert len(feed) == len(holes) and len(set(feed)) == len(feed) and len(set(holes)) == len(holes)
    template = read(G / "layout.json")
    rnd = random.Random(seed)
    y = rnd.choice((213, 257, 307, 369, 419))
    width = 174 if len(feed) == 5 else 194
    tags = rnd.sample(list(range(18, 49)), len(feed))
    slots = {
        s: {
            "empty_tag": 4 + i,
            "center": [int(500 + width * (i - (len(holes) - 1) / 2)) + rnd.randrange(-6, 7), y + rnd.randrange(-8, 9)],
        }
        for i, s in enumerate(holes)
    }
    # The unmodified gantry uses lexical sorting for the physical feeder order.
    parts = {str(t): f"{i}-{letter}" for i, (letter, t) in enumerate(zip(feed, tags, strict=True))}
    return {"anchors": template["anchors"], "slots": slots, "parts": parts}


class Cell:
    def __init__(self, arrangement, seed):
        survey = physical_layout(arrangement, seed)
        self.tags = {v[-1]: v for v in survey["parts"].values()}
        self.vision = KittingVision(survey)
        self.robot = Gantry(survey)
        self.inventory = [list(v) for v in arrangement]
        self.sensor = []
        self.moves = []
        self.observed = self.sense()
        assert set(self.observed.values()) == {"empty"}

    def sense(self):
        start = time.perf_counter_ns()
        pixels = self.robot.pixels()
        ok, image = cv2.imencode(".png", cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR))
        assert ok
        state, proof = self.vision.observe(base64.b64encode(image.tobytes()).decode())
        cleaned = {slot: ("empty" if label == "empty" else label.split("-", 1)[1]) for slot, label in state.items()}
        self.sensor.append(dict(**proof, ns=time.perf_counter_ns() - start, state=cleaned))
        return cleaned

    def place(self, item, issuer):
        part, slot, turn = item
        assert part in self.tags and slot in self.observed and turn in ("+", "-")
        if self.observed[slot] != "empty" or any(v.startswith(part + " ") for v in self.observed.values()):
            raise ValueError("Occupied target or absent part")
        before = self.observed
        start = time.perf_counter_ns()
        report = self.robot.place([slot, self.tags[part], turn])
        ns = time.perf_counter_ns() - start
        self.observed = self.sense()
        change = [s for s in before if before[s] != self.observed[s]]
        if change != [slot] or self.observed[slot] != part + " " + turn + "45" or not report["cup_contact"]:
            raise ValueError("Placement not verified by camera")
        self.moves.append(
            {
                "issuer": issuer,
                "item": item,
                "contact": bool(report["cup_contact"]),
                "physics_seconds": report["physics_seconds"],
                "ns": ns,
            }
        )
        return [self.observed[slot][0], slot, self.observed[slot][2]]

    def close(self):
        self.robot.close()
