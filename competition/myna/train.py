"""Repeat the two Halo SFT stages in isolated processes, keeping the chosen midpoint."""

import argparse
import hashlib
import json
import os
import runpy
import subprocess
import sys
import tempfile
from pathlib import Path
from types import MethodType

import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
import yaml
from datasets import Dataset
from peft import get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import load_file
from score import fetch

from halo.entrypoints import script

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1]
TRAINING = {
    "factor": "44dee60278962e9a1573de363cc0a081a0c578f6594a98de6abb808a57bce78b",
    "refine": "ffc79237ff901c976daead4a11ba2d5388a81bc1d57306e83a0ae22fb838316e",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encode(tok, row):
    x = tok.apply_chat_template(
        [{"role": "user", "content": row["prompt"]}],
        add_generation_prompt=True,
        enable_thinking=False,
        tokenize=True,
        return_dict=False,
    )
    y = tok.encode(row["label"], add_special_tokens=False) + [tok.eos_token_id]
    if len(x) + len(y) > 384 or len(y) < 2:
        raise ValueError("Invalid token budget")
    return {"input_ids": x + y, "labels": [-100] * len(x) + y}


def collate(rows, pad):
    width = max(len(r["input_ids"]) for r in rows)

    def pad_to(x, v):
        return x + [v] * (width - len(x))

    return {
        "input_ids": torch.tensor([pad_to(r["input_ids"], pad) for r in rows]),
        "attention_mask": torch.tensor([pad_to([1] * len(r["labels"]), 0) for r in rows]),
        "labels": torch.tensor([pad_to(r["labels"], -100) for r in rows]),
    }


def train(stage, base):
    output = base / stage
    output.mkdir(parents=True, exist_ok=False)
    adapter = (
        fetch("parent.safetensors")
        if stage == "factor"
        else base / "factor/trained/checkpoint-2048/adapter_model.safetensors"
    )
    path = fetch(stage + ".jsonl", TRAINING[stage])
    rows = list(map(json.loads, path.read_bytes().splitlines()))
    jsonl = output / "examples.jsonl"
    jsonl.write_text("".join(json.dumps(r) + "\n" for r in rows))
    ordered = output / "ordered.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {"messages": [{"role": "user", "content": r["prompt"]}, {"role": "assistant", "content": r["label"]}]}
                for r in rows
            ]
        ),
        ordered,
    )
    config = yaml.safe_load((HERE / "configs" / (stage + ".yaml")).read_text())
    config.update(dataset=[str(ordered)], output_dir=str(output / "trained"))
    steps = config["max_steps"]
    recipe = output / "recipe.yaml"
    recipe.write_text(yaml.safe_dump(config, sort_keys=False))
    original = script.run_trainer

    def wrapped(trainer, *args, **kwargs):
        for parameter in trainer.model.parameters():
            if parameter.requires_grad:
                parameter.data = parameter.data.float()
        expected = load_file(str(adapter))
        set_peft_model_state_dict(trainer.model, expected)
        actual = get_peft_model_state_dict(trainer.model)
        assert set(actual) == set(expected) and all(torch.equal(actual[k].cpu(), expected[k]) for k in expected)
        tok = trainer.processing_class
        for name, param in trainer.model.named_parameters():
            if param.requires_grad and ".layers." in name and int(name.split(".layers.")[1].split(".")[0]) < 14:
                param.requires_grad_(False)
        letters = [tok.encode(v, add_special_tokens=False) for v in "ABCDEFGHIJ"]
        assert all(len(v) == 1 for v in letters)
        action_tokens = torch.tensor([x[0] for x in letters], device=next(trainer.model.parameters()).device)
        encoded = [encode(tok, r) for r in rows]
        assert all([v for v in e["labels"] if v != -100][0] in [x[0] for x in letters] for e in encoded)
        assert len(trainer.train_dataset) == len(encoded) == steps * 8
        trainer.train_dataset = Dataset.from_list(encoded)
        trainer.data_collator = lambda batch: collate(batch, tok.pad_token_id)

        def sequential(self, dataset=None):
            return torch.utils.data.SequentialSampler(self.train_dataset if dataset is None else dataset)

        trainer._get_train_sampler = MethodType(sequential, trainer)

        def completion(self, model, inputs, return_outputs=False, num_items_in_batch=None, **kw):
            labels = inputs["labels"][:, 1:]
            mask = labels.ne(-100)
            result = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"], use_cache=False)
            # The deployed model only selects candidates. Supervise the first assistant token.
            position = mask.long().argmax(dim=1)
            ids = torch.arange(labels.shape[0], device=labels.device)
            correct = labels[ids, position]
            vals = result.logits[ids, position].float()[:, action_tokens]
            slot = (correct[:, None] == action_tokens).long().argmax(dim=1)
            loss = F.cross_entropy(vals, slot)
            return (loss, result) if return_outputs else loss

        trainer.compute_loss = MethodType(completion, trainer)
        (output / "receipt.json").write_text(
            json.dumps(
                {
                    "arm": "myna1",
                    "rows": len(rows),
                    "steps": steps,
                    "lr": config["learning_rate"],
                    "seed": config["seed"],
                    "target_tokens": len(encoded),
                    "examples": sha(jsonl),
                    "initial": sha(adapter),
                    "loss": "first action, ten-choice cross entropy, q/v LoRA layers 14 to 27",
                },
                indent=2,
            )
        )
        return original(trainer, *args, **kwargs)

    script.run_trainer = wrapped
    sys.argv = [str(SOURCE / "scripts/training/sft.py"), str(recipe)]
    try:
        runpy.run_path(sys.argv[0], run_name="__main__")
    finally:
        script.run_trainer = original


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path)
    p.add_argument("--stage", choices=list(TRAINING))
    a = p.parse_args()
    root = a.out.resolve() if a.out else Path(tempfile.mkdtemp(prefix="myna-"))
    if root.is_relative_to(SOURCE):
        raise ValueError("Use a scratch directory outside the source checkout")
    if a.stage:
        train(a.stage, root)
    else:
        env = dict(
            os.environ,
            PYTHONPATH=str(SOURCE),
            HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
            WANDB_MODE="disabled",
            CUBLAS_WORKSPACE_CONFIG=":4096:8",
            TOKENIZERS_PARALLELISM="false",
        )
        for stage in TRAINING:
            subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--out", str(root), "--stage", stage],
                cwd=SOURCE,
                env=env,
                check=True,
            )
        selected = root / "refine/trained/checkpoint-512"
        sys.stdout.write(f"Selected adapter {selected} {sha(selected / 'adapter_model.safetensors')}\n")
