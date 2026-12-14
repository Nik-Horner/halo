"""Five-part kitting. Batched online decisions, no teacher forcing or target feedback."""

import argparse
import hashlib
import json
import os
import shutil
import sys
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from huggingface_hub import hf_hub_download
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "Qwen/Qwen3-0.6B"
REV = "c1899de289a04d12100db370d81485cdf75e47ca"
MODEL = "Nik6/myna-1"
DATA = "Nik6/myna-1-data"
MODEL_REV = "9005c4dcb1ed5ed025074ed01678fc96a093d271"
DATA_REV = "849222aef80a47ab1b7414c46fffdbaa272c427c"
HASHES = {
    "evaluation.jsonl": "1339791761a156e244749f36128b30f4de4772286cf7df7b9fb07e96548d0776",
    "adapter_model.safetensors": "9266ad969b90082c1bafbc06b5fb468bf954c82a3c9a3413b3e2a70fdbf24275",
    "adapter_config.json": "25eb60de4ab761caf90b1dd5151391fcda1bfc40144ccb881a9c6b74b8735c0a",
    "parent.safetensors": "5a5b6af60f53031426fac1b6fc8c033e7c28ecd997f71ae85f73ca1d7e6f01f1",
}
PARTS = "ABCDE"
SEEDS = (4201231, 4201232, 4201233)


def fetch(name, checksum=None):
    dataset = name.endswith(".jsonl")
    if root := os.getenv("MYNA_INPUTS"):
        path = Path(root) / ("data" if dataset else "model") / name
    else:
        path = Path(
            hf_hub_download(
                DATA if dataset else MODEL,
                name,
                repo_type="dataset" if dataset else "model",
                revision=DATA_REV if dataset else MODEL_REV,
                token=False,
            )
        )
    if hashlib.sha256(path.read_bytes()).hexdigest() != (checksum or HASHES[name]):
        raise ValueError(f"Unexpected contents for {name}")
    return path


def binding(lesson, live, alternate=False):
    before, slots, actions = lesson
    for part, socket, _ in actions:
        for kind, old, new, chosen in [("part", before, live[0], part), ("socket", slots, live[1], socket)]:
            instruction = (
                f"Match this {kind} by position across two rows. Give its new letter."
                if alternate
                else f"Transfer the demonstrated {kind} to the live rack. Answer with a letter only."
            )
            yield (
                f"{instruction}\nTeaching rack: {' '.join(old)}\nSelection: {chosen}\nLive rack: {' '.join(new)}\nSelection:",
                PARTS,
            )


def pick(memory, installed, alternate=False):
    order = " ".join(x[0] for x in memory) or "?"
    done = " ".join(sorted(installed)) or "none"
    instruction = (
        "Resume the assembly from the observed state. Skip parts that are already in place."
        if alternate
        else "Execute the taught sequence. Reply with one letter."
    )
    return (
        f"{instruction}\nPick order: {order}\nAlready installed: {done}\nNext unused part (F means finished):",
        "ABCDEF",
    )


def place(memory, part, alternate=False):
    lines = "\n".join(f"{p} into {s} turn {t}" for p, s, t in memory) or "?"
    where = turn = "Read one demonstrated operation. Reply with one letter."
    if alternate:
        where = "Find the destination for this part on the assembly card. Give its letter."
        turn = "Which way should the gripper rotate this part? Use the work instructions below."
    return [
        (
            f"{where}\n{lines}\nPart: {part}\nSocket:",
            PARTS,
        ),
        (
            f"{turn}\n{lines}\nPart: {part}\nTurn (A for + and B for -):",
            "AB",
        ),
    ]


def execute(obs, ask, interventions, condition="shown"):
    """A symbolic fixture rejects occupied destinations and unavailable parts."""
    alternate = condition == "reworded"
    ids = range(len(obs))
    memories = [[] for _ in ids]
    if condition != "absent":
        letters = iter(ask([q for lesson, live in obs for q in binding(lesson, live, alternate)]))
        for i, (lesson, _) in enumerate(obs):
            memories[i] = [[next(letters), next(letters), t] for _, _, t in lesson[2]]
    state = [[] for _ in ids]
    stops = [False for _ in ids]
    active = list(ids)
    for step in range(6):
        if not active:
            break
        requests = []
        for i in active:
            seen = [m[0] for k, m in enumerate(state[i]) if condition != "blind" or k != 1 or not interventions[i]]
            requests.append(pick(memories[i], seen, alternate))
        parts = dict(zip(active, ask(requests), strict=True))
        pending = []
        for i, p in parts.items():
            if p == "F":
                stops[i] = True
            elif step < 5:
                pending.append(i)
        fields = iter(ask([q for i in pending for q in place(memories[i], parts[i], alternate)]))
        active = []
        for i in pending:
            action = [parts[i], next(fields), "+" if next(fields) == "A" else "-"]
            trial = [action]
            if step == 0 and interventions[i]:
                trial.append(interventions[i])
            for move in trial:
                if any(move[0] == p or move[1] == s for p, s, _ in state[i]):
                    break
                state[i].append(move)
            else:
                active.append(i)
    return list(zip(state, stops, strict=True))


def grade(rows, predictions):
    jobs = []
    for row, (moves, stop) in zip(rows, predictions, strict=True):
        want = row["goal"].copy()
        if row["interrupt"]:
            want[1], want[2] = want[2], want[1]
        jobs.append(
            {
                "pair": row["pair"],
                "version": row["version"],
                "interrupt": row["interrupt"],
                "moves": moves,
                "stop": stop,
                "success": bool(stop and moves == want),
            }
        )
    ok = [j["success"] for j in jobs]
    if not ok or len(ok) % 2:
        raise ValueError("Expected complete pairs")
    both = sum(a and b for a, b in zip(ok[::2], ok[1::2], strict=True))
    return {
        "jobs": len(ok),
        "completed": sum(ok),
        "interrupted": sum(j["success"] and j["interrupt"] for j in jobs),
        "pairs": len(ok) // 2,
        "both": both,
        "rate": both / (len(ok) // 2),
        "false_stops": sum(j["stop"] and not j["success"] for j in jobs),
    }, jobs


def predict(model, tok, questions, batch=48):
    idx = [tok.encode(c, add_special_tokens=False) for c in "ABCDEF"]
    if any(len(v) != 1 for v in idx):
        raise ValueError("Expected single token labels")
    out = []
    with torch.inference_mode():
        for offset in range(0, len(questions), batch):
            group = questions[offset : offset + batch]
            chat = [
                tok.apply_chat_template(
                    [{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
                for q, _ in group
            ]
            x = tok(chat, padding=True, return_tensors="pt").to(model.device)
            pos = (x.attention_mask.cumsum(-1) - 1).clamp_min(0)
            y = (
                model(**x, position_ids=pos, use_cache=False, logits_to_keep=1)
                .logits[:, -1, [v[0] for v in idx]]
                .float()
                .cpu()
            )
            out.extend(menu[int(v[: len(menu)].argmax())] for (_, menu), v in zip(group, y, strict=True))
    return out


def evaluate(tag, tok, panels, conditions, output):
    model = AutoModelForCausalLM.from_pretrained(BASE, revision=REV, dtype=torch.float32, token=False).cuda().eval()
    if tag not in ("base", BASE):
        with TemporaryDirectory() as tmp:
            if tag in ("parent", "tuned", MODEL):
                shutil.copy(fetch("adapter_config.json"), tmp)
                name = "parent.safetensors" if tag == "parent" else "adapter_model.safetensors"
                shutil.copy(fetch(name), Path(tmp) / "adapter_model.safetensors")
            else:
                tmp = Path(tag).resolve(strict=True)
            model = PeftModel.from_pretrained(model, str(tmp)).merge_and_unload().eval()
    for condition in conditions:
        for seed, rows in panels.items():
            torch.manual_seed(seed)
            obs = [(r["lesson"], r["live"]) for r in rows]
            interventions = [r["goal"][2] if r["interrupt"] else None for r in rows]
            asked = []

            def ask(questions, log=asked):
                answers = predict(model, tok, questions)
                if output is not None:
                    log.extend(
                        [hashlib.sha256(q.encode()).hexdigest(), menu, answer]
                        for (q, menu), answer in zip(questions, answers, strict=True)
                    )
                return answers

            preds = execute(obs, ask, interventions, condition)
            stats, trace = grade(rows, preds)
            report = dict(model=tag, seed=seed, condition=condition, **stats)
            sys.stdout.write(json.dumps(report) + "\n")
            sys.stdout.flush()
            output.append(dict(**report, trace=trace, questions=asked))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", help="base, tuned, parent, Qwen/Qwen3-0.6B, Nik6/myna-1 or local adapter directory")
    p.add_argument("--seed", type=int)
    p.add_argument("--controls", action="store_true")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    rows = list(map(json.loads, fetch("evaluation.jsonl").read_text().splitlines()))
    panels = {s: [r for r in rows if r["seed"] == s] for s in SEEDS}
    if args.seed is not None:
        if args.seed in panels:
            panels = {args.seed: panels[args.seed]}
        else:
            # Extra seeds use the local procedural generator in the competition checkout.
            panels = {args.seed: list(import_module("data").jobs(args.seed))}
    tok = AutoTokenizer.from_pretrained(BASE, revision=REV, padding_side="left", token=False)
    reports = []
    for tag in [args.model] if args.model else ["base", "tuned"]:
        evaluate(tag, tok, panels, ["shown", "reworded"], reports)
    if args.controls:
        evaluate("parent", tok, panels, ["shown", "reworded"], reports)
        evaluate("tuned", tok, panels, ["absent", "blind"], reports)
    for tag, condition in sorted({(r["model"], r["condition"]) for r in reports}):
        group = [r for r in reports if (r["model"], r["condition"]) == (tag, condition)]
        total = sum(r["pairs"] for r in group)
        passed = sum(r["both"] for r in group)
        sys.stdout.write(
            json.dumps(
                {
                    "model": tag,
                    "condition": condition,
                    "total_pairs": total,
                    "passed": passed,
                    "paired_success": passed / total,
                }
            )
            + "\n"
        )
    if args.output:
        args.output.write_text(json.dumps(reports, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
