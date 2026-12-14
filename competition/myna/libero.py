"""Recompute the earlier, separately labeled motor comparison from paired records."""

import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np


def summarize(rows, subset=False):
    tags = ["action", "controller"]
    if subset:
        tags.append("smolvla")
    groups = defaultdict(list)
    for key, r in rows.items():
        a, b = r["action"], r["controller"]
        assert a["pick" if subset else "planner_pick"] == b["pick" if subset else "planner_pick"]
        assert a["prompt" if subset else "planner_prompt"] == b["prompt" if subset else "planner_prompt"]
        if subset:
            assert len({entry["opening"] for entry in r.values()}) == 1
        else:
            assert a["initial_sha"] == b["initial_sha"]
        groups[key.rsplit("-", 1)[0]].append(r)
    assert len(groups) == 40 and all(len(group) == (3 if subset else 50) for group in groups.values())
    result = {"starts": len(rows)}
    for tag in tags:
        good = sum(r[tag]["success"] for r in rows.values())
        result[tag] = {
            "successes": good,
            "policy_ms_per_success": sum(r[tag]["policy_ns"] for r in rows.values()) * 1e-6 / good,
        }
        if subset:
            result[tag]["first_command_median_ms"] = median(r[tag]["first_ns"] for r in rows.values()) * 1e-6
    if not subset:
        result["same_opening"] = sum(
            r["action"]["opening_sha"] == r["controller"]["opening_sha"] for r in rows.values()
        )
        result["by_suite"] = {}
        for suite in sorted({r["action"]["suite"] for r in rows.values()}):
            result["by_suite"][suite] = {
                tag: sum(r[tag]["success"] for r in rows.values() if r[tag]["suite"] == suite) for tag in tags
            }
        # Pair the same initial states and resample tasks to preserve within-task dependence.
        group_keys = sorted(groups, key=lambda k: (k.split("-")[0], int(k.split("-")[1])))
        changes = [
            sum(int(r["action"]["success"]) - int(r["controller"]["success"]) for r in groups[k]) for k in group_keys
        ]
        boot = np.random.default_rng(731512).choice(changes, (10000, len(changes)), replace=True)
        result["interval_pp"] = np.percentile(100 * boot.sum(1) / len(rows), [2.5, 97.5]).tolist()
    return result


if __name__ == "__main__":
    path = Path(__file__).with_name("evidence") / "libero.json.gz"
    table = json.loads(gzip.decompress(path.read_bytes()))
    out = {
        "prior_adapter": table["historical_planner"],
        "standard": summarize(table["standard"]),
        "timing_subset": summarize(table["subset"], True),
    }
    sys.stdout.write(json.dumps(out, indent=2) + "\n")
