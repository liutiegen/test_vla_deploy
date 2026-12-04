"""OpenVLA policy served by vLLM (in-process, no HTTP hop).

Deploying a VLA is *not* the same as deploying a chat LM, and the differences
are what this file encodes:

1. The output is not text. OpenVLA is a Llama-2-7B that emits 7 *action tokens*;
   each token id in ``[31744, 31999]`` indexes one of 256 bins over [-1, 1] per
   action dimension. The mapping back to a continuous action is implemented in
   the checkpoint's own ``predict_action`` and is reproduced here:
   ``vocab_size - token_id -> bin -> centre -> unnormalise with q01/q99``.
2. The prompt is fixed-format, and the reference implementation appends the
   whitespace token 29871 after ``Out:`` because that is what the training data
   looked like. It is appended here as a token id, not as text.
3. The image is one 224x224 RGB frame, resized the same way as at fine-tune
   time, and the processor inserts 256 image tokens right after BOS.

Why vLLM at all: the native HF path for this checkpoint needs
``transformers==4.40.1`` remote code, which cannot coexist with vLLM 0.34
(``transformers>=5.16``). vLLM 0.34 ships a first-party ``OpenVLAForActionPrediction``
implementation (no remote code, no transformers pin), so a single image can host
the policy and the simulator together. The measured reference numbers for
LIBERO-Object (88.4%) were produced with the HF path, so an offset is expected;
what matters for this deliverable is that the deployment demonstrably runs
closed-loop in the simulator.
"""
from __future__ import annotations

import json
import os
import time
from typing import Any

import numpy as np

from common.io_utils import log

# token ids appended by the caller after "Out:" (OpenVLA v0.1 uses 29871)
_EMPTY_TOKEN_ID = 29871
_ACTION_TOKEN_MIN = 31744
_ACTION_TOKEN_MAX = 31999


def _read_model_meta(model_dir: str) -> dict[str, Any]:
    with open(os.path.join(model_dir, "config.json")) as f:
        cfg = json.load(f)
    vocab = cfg["text_config"]["vocab_size"]
    pad = cfg.get("pad_to_multiple_of", 64)
    return {
        "config": cfg,
        "vocab_size": vocab - pad,          # de-tokenisation vocab (32000)
        "n_action_bins": cfg.get("n_action_bins", 256),
        "image_sizes": cfg.get("image_sizes", [224, 224]),
        "norm_stats": cfg.get("norm_stats", {}),
        "pad_to_multiple_of": pad,
    }


class VllmOpenVLA:
    """7-dim action per call. ``act(image, instruction) -> np.ndarray``."""

    name = "openvla-7b-vllm"

    def __init__(self, model_dir: str, *, unnorm_key: str, max_model_len: int = 2048,
                 gpu_mem_util: float = 0.90, enforce_eager: bool = False,
                 batch_steps: bool = False):
        from vllm import LLM, SamplingParams

        self.model_dir = model_dir
        self.meta = _read_model_meta(model_dir)
        self.unnorm_key = unnorm_key
        self._resolve_norm_key()

        self.tokenizer_path = model_dir
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False,
                                                 use_fast=True)

        log(f"loading vLLM LLM from {model_dir} (this is the 15 GiB bf16 load)")
        t0 = time.time()
        self.llm = LLM(
            model=model_dir,
            tokenizer=model_dir,
            dtype="bfloat16",
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_mem_util,
            enforce_eager=enforce_eager,
            limit_mm_per_prompt={"image": 1},
            disable_log_stats=True,
            trust_remote_code=False,
        )
        log(f"vLLM ready in {time.time() - t0:.1f}s")

        # exactly 7 decode steps, greedy: the action is deterministic
        self.sp = SamplingParams(max_tokens=7, temperature=0.0, top_p=1.0,
                                 ignore_eos=True, min_tokens=7,
                                 skip_special_tokens=False)
        bins = np.linspace(-1.0, 1.0, self.meta["n_action_bins"])
        self.bin_centers = (bins[:-1] + bins[1:]) / 2.0
        self._stats = None
        self.calls = 0
        self.act_s = 0.0

    # ---- action statistics -------------------------------------------------
    def _resolve_norm_key(self) -> str:
        stats = self.meta["norm_stats"]
        if not stats:
            raise KeyError("checkpoint has no norm_stats; cannot unnormalise actions")
        key = self.unnorm_key
        if key not in stats:
            alt = f"{key}_no_noops"
            if alt in stats:
                key = alt
            else:
                raise KeyError(f"unnorm key {self.unnorm_key!r} not in {sorted(stats)}")
        self.unnorm_key = key
        return key

    def stats(self) -> dict[str, Any]:
        if self._stats is None:
            a = self.meta["norm_stats"][self.unnorm_key]["action"]
            self._stats = {
                "q01": np.asarray(a["q01"], dtype=np.float64),
                "q99": np.asarray(a["q99"], dtype=np.float64),
                "mask": np.asarray(a.get("mask", [True] * len(a["q01"])), dtype=bool),
            }
        return self._stats

    # ---- prompt ------------------------------------------------------------
    def build_token_ids(self, instruction: str) -> list[int]:
        text = f"In: What action should the robot take to {instruction.lower()}?\nOut:"
        ids = self.tok(text, add_special_tokens=True)["input_ids"]
        # the reference implementation appends this emptiness token so the model
        # sees the same prefix it was trained on
        if not ids or ids[-1] != _EMPTY_TOKEN_ID:
            ids = ids + [_EMPTY_TOKEN_ID]
        return ids

    # ---- decode ------------------------------------------------------------
    def _tokens_to_action(self, token_ids: list[int]) -> np.ndarray:
        st = self.stats()
        n = len(st["q01"])
        toks = np.asarray(token_ids[:n], dtype=np.int64)
        if toks.shape[0] < n:
            raise ValueError(f"expected {n} action tokens, got {len(token_ids)}: {token_ids}")
        discretized = self.meta["vocab_size"] - toks
        discretized = np.clip(discretized - 1, 0, self.bin_centers.shape[0] - 1)
        normalized = self.bin_centers[discretized]
        high, low = st["q99"], st["q01"]
        return np.where(st["mask"],
                        0.5 * (normalized + 1.0) * (high - low) + low,
                        normalized)

    # ---- policy interface --------------------------------------------------
    def act(self, image_rgb: np.ndarray, instruction: str) -> np.ndarray:
        from PIL import Image

        t0 = time.time()
        img = Image.fromarray(image_rgb).convert("RGB")
        prompt = {"prompt_token_ids": self.build_token_ids(instruction),
                  "multi_modal_data": {"image": img}}
        out = self.llm.generate([prompt], self.sp, use_tqdm=False)
        ids = list(out[0].outputs[0].token_ids)
        self.calls += 1
        self.act_s += time.time() - t0
        if self.calls == 1:
            lo = min(ids) if ids else -1
            log(f"first action tokens {ids} (in [{_ACTION_TOKEN_MIN},"
                f"{_ACTION_TOKEN_MAX}]? {lo >= _ACTION_TOKEN_MIN})")
        return self._tokens_to_action(ids)

    def probe(self, image_rgb: np.ndarray, instruction: str) -> dict[str, Any]:
        """One real call plus the facts a report needs (tokens, latency, device)."""
        t0 = time.time()
        action = self.act(image_rgb, instruction)
        dt = time.time() - t0
        import torch
        dev = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        return {
            "device": dev,
            "cuda_capability": torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None,
            "torch": torch.__version__,
            "action": [round(float(x), 5) for x in action],
            "latency_s": round(dt, 3),
            "unnorm_key": self.unnorm_key,
            "vocab_size": self.meta["vocab_size"],
        }

    def close(self) -> None:
        try:
            from vllm.distributed.parallel_state import (
                destroy_distributed_environment, destroy_model_parallel)
            destroy_model_parallel()
            destroy_distributed_environment()
        except Exception:
            pass
        import torch
        import gc
        del self.llm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class RandomPolicy:
    """Smoke-test policy: no weights, no GPU. Only used to prove the simulator
    and the video writer work before anything expensive starts."""

    name = "random"

    def act(self, image_rgb: np.ndarray, instruction: str) -> np.ndarray:
        a = np.random.uniform(-0.2, 0.2, size=7)
        a[6] = np.random.choice([-1.0, 1.0])
        return a

    def close(self) -> None:
        pass


def build_policy(kind: str, model_dir: str, unnorm_key: str, **kw):
    if kind in ("vllm", "openvla"):
        return VllmOpenVLA(model_dir, unnorm_key=unnorm_key, **kw)
    if kind == "random":
        return RandomPolicy()
    raise ValueError(f"unknown policy kind {kind!r}")