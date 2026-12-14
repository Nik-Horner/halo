"""Optional local camera replay on Apple silicon. Separate from the one-GPU scoring command."""

import argparse
import json
import os
import subprocess
import sys
from contextlib import closing, contextmanager
from pathlib import Path

import cv2
from cell import Cell
from data import correspondence, decision, js, read


@contextmanager
def worker(model):
    cmd = [
        "uv",
        "run",
        "--no-project",
        "--python",
        "3.11",
        "--with",
        "mlx==0.32.5",
        "--with",
        "mlx-lm==0.32.2",
        "--with",
        "transformers==5.26.0",
        "python",
        "-B",
        "-u",
        str(Path(__file__).with_name("edge.py")),
        model,
    ]
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"}
    env.pop("PYTHONPATH", None)
    with subprocess.Popen(cmd, env=env, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        for line in proc.stdout:
            if line.startswith("{"):
                info = json.loads(line)
                break
        else:
            raise RuntimeError("Local planner failed to start")

        def ask(requests):
            proc.stdin.write(js(requests) + "\n")
            proc.stdin.flush()
            response = json.loads(proc.stdout.readline())
            assert len(requests) == len(response["answers"])
            return response

        try:
            yield info, ask
        finally:
            proc.stdin.close()
            if proc.wait(timeout=20):
                raise RuntimeError("Planner failed")


def demonstrate(row, fixture):
    parts, sockets, actions = row["lesson"]
    with closing(Cell([parts, sockets], fixture + 1)) as machine:
        moves = [machine.place(m, "demonstrator") for m in actions]
        return [*machine.inventory, moves], {"moves": machine.moves, "sensor": machine.sensor}


def play(lesson, live, operator, fixture, respond):
    calls = []

    def ask(requests):
        r = respond(requests)
        calls.append({"kind": [q[0] for q in requests], **r})
        if any(v not in q[-1] for q, v in zip(requests, r["answers"], strict=True)):
            raise ValueError("Answer outside menu")
        return r["answers"]

    with closing(Cell(live, fixture)) as unit:
        labels = iter(ask(correspondence(lesson, live)))
        memory = [[next(labels), next(labels), m[2]] for m in lesson[2]]
        reason = "budget"
        for step in range(6):
            seen = [x.split()[0] for x in unit.observed.values() if x != "empty"]
            (piece,) = ask(decision(memory, seen, 5))
            if piece == "F":
                reason = "stop"
                break
            if step == 5:
                break
            socket, sign = ask(decision(memory, seen, 5, piece))
            try:
                unit.place([piece, socket, "+" if sign == "A" else "-"], "robot")
                if step == 0 and operator:
                    unit.place(operator, "operator")
            except (ValueError, RuntimeError) as err:
                reason = str(err)
                break
        return {
            "moves": unit.moves,
            "camera": unit.sensor,
            "calls": calls,
            "reason": reason,
            "stop": reason == "stop",
            "final": unit.observed,
        }


def run(row, ask):
    seed = row["seed"] * 100 + row["pair"]
    lesson, proof = demonstrate(row, seed)
    expected = row["goal"][:]
    other = expected[2] if row["interrupt"] else None
    trial = play(lesson, row["live"], other, seed, ask)
    if other:
        expected[1], expected[2] = expected[2], expected[1]
    moves = [m["item"] for m in trial["moves"]]
    correct = trial["stop"] and moves == expected and trial["final"] == {s: p + " " + z + "45" for p, s, z in expected}
    return {
        "seed": row["seed"],
        "pair": row["pair"],
        "version": row["version"],
        "interrupt": row["interrupt"],
        "fixture_seed": seed,
        "lesson": lesson,
        "demo": proof,
        "success": correct,
        **trial,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="Directory with LoRA files, or base")
    p.add_argument("--evaluation", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pairs", type=int, default=120)
    a = p.parse_args()
    cv2.setNumThreads(1)
    rows = read(a.evaluation)
    if not 1 <= a.pairs <= len(rows) // 2:
        p.error("Invalid panel length")
    rows = rows[: 2 * a.pairs]
    with worker(a.model) as (model, ask), a.out.open("x", buffering=1) as dst:
        good = 0
        for j, row in enumerate(rows):
            trial = run(row, ask)
            good += int(trial["success"])
            dst.write(js({"planner": model, **trial}) + "\n")
            if (j + 1) % 20 == 0 or j + 1 == len(rows):
                sys.stdout.write(f"Completed {good} of {j + 1} jobs.\n")
                sys.stdout.flush()


if __name__ == "__main__":
    main()
