"""Myna local 8-bit single-token inference, extracted from the evaluated edge worker."""

import hashlib
import json
import os
import sys
import time
from pathlib import Path
from string import ascii_uppercase as LETTERS

import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_lm import load
from mlx_lm.utils import quantize_model

ROOT = Path(__file__).resolve().parent


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def locate(tag):
    return None if tag == "base" else Path(tag)


class Edge:
    def __init__(self, tag):
        self.mx = mx
        self.tag = tag
        self.base = (
            Path.home()
            / ".cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca"
        )
        self.base = Path(os.getenv("MYNA_QWEN_DIR", str(self.base))).expanduser()
        for n, h in read(ROOT / "qwen.json").items():
            with (self.base / n).open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != h:
                    raise RuntimeError("Mismatched base file " + n)
        clock = time.perf_counter()
        model, tok, cfg = load(str(self.base), return_config=True)
        weights = dict(tree_flatten(model.parameters()))
        path = locate(tag)
        self.id = self.base.name
        if path is not None:
            self.id = sha(path / "adapter_model.safetensors")

            info = read(path / "adapter_config.json")
            assert info["bias"] == "none" and not info.get("use_rslora") and info["r"] == 8
            factors = mx.load(str(path / "adapter_model.safetensors"))
            assert len(factors) == 112
            for a, mat in factors.items():
                if not a.endswith(".lora_A.weight"):
                    continue
                key = a.removesuffix(".lora_A.weight")
                delta = factors[key + ".lora_B.weight"].astype(mx.float32) @ mat.astype(mx.float32)
                name = key.removeprefix("base_model.model.") + ".weight"
                weights[name] = weights[name].astype(mx.float32) + delta * (info["lora_alpha"] / info["r"])
        model.load_weights([(k, v.astype(mx.float16)) for k, v in weights.items()], strict=True)
        del weights
        mx.eval(model.parameters())
        cfg["torch_dtype"] = "float16"
        self.model, cfg = quantize_model(model, cfg, group_size=64, bits=8, mode="affine")
        self.model.eval()
        self.tok = tok
        self.table = self.model.model.embed_tokens(
            mx.array([tok.encode(s, add_special_tokens=False)[0] for s in LETTERS[:10]])
        )
        mx.eval(self.model.parameters(), self.table)
        mx.clear_cache()
        self.size = sum(x.nbytes for _, x in tree_flatten(self.model.parameters()))
        self.load_s = time.perf_counter() - clock
        self.clocks = []

    def infer(self, requests):
        mx = self.mx
        tok = self.tok
        start = time.perf_counter_ns()
        ids = [
            tok.apply_chat_template(
                [{"role": "user", "content": prompt}], add_generation_prompt=True, enable_thinking=False, tokenize=True
            )
            for _, prompt, _ in requests
        ]
        lengths = list(map(len, ids))
        width = ((max(lengths) + 31) // 32) * 32
        assert (
            width <= 384 and min(lengths) > 0 and all(letters == LETTERS[: len(letters)] for _, _, letters in requests)
        )
        batch = mx.array([v + [tok.pad_token_id] * (width - len(v)) for v in ids])
        h = self.model.model(batch)[mx.arange(len(ids)), mx.array(lengths) - 1]
        scores = (h @ self.table.T).astype(mx.float32).tolist()
        pred = [
            letter[max(range(len(letter)), key=lambda i: x[i])]
            for x, (_, _, letter) in zip(scores, requests, strict=True)
        ]
        ns = time.perf_counter_ns() - start
        self.clocks.append([len(pred), ns])
        return pred

    def info(self):
        return {
            "tag": self.tag,
            "version": self.id,
            "base": self.base.name,
            "weight_bytes": self.size,
            "load_s": self.load_s,
            "peak_mlx_bytes": self.mx.get_peak_memory(),
            "device": "local MLX, 8-bit affine, original Qwen3-0.6B, group 64",
            "code": sha(Path(__file__)),
        }

    def warm(self):
        for k in (40, 72, 100, 130):
            self.infer([("warm", " bench" * k, "ABCDEF")])
        self.clocks.clear()


def serve(tag):
    model = Edge(tag)
    model.warm()
    info = model.info()
    info.pop("tag")
    send(info)
    for s in sys.stdin:
        asks = json.loads(s)
        send({"answers": model.infer(asks), "ns": model.clocks[-1][1]})


def send(value):
    sys.stdout.write(json.dumps(value) + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    serve(sys.argv[1])
