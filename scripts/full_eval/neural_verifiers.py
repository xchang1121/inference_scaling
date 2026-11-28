"""Thread-safe GPU-batched neural verifiers (RM / PRM) for Conditional IS & Best-of-N.

Supported neural verifiers (all ungated HuggingFace checkpoints):
- ``acecode`` (``TIGER-Lab/AceCodeRM-7B``): Qwen2 backbone + TRL ``v_head.summary`` linear head.
- ``qwen_prm`` (``Qwen/Qwen2.5-Math-PRM-7B``): step-level process reward model scored at ``<extra_0>``.
- ``skywork_8b`` (``Skywork/Skywork-Reward-V2-Qwen3-8B``): sequence classification scalar RM.
- ``skywork_4b`` (``Skywork/Skywork-Reward-V2-Qwen3-4B``): sequence classification scalar RM.

Every verifier implements :class:`BaseTextVerifier`, exposing a single thread-safe
``score_texts(question, responses) -> list[float]`` method that plugs directly into
:func:`make_neural_token_reward` to produce a memoized :class:`Reward` for
``run_conditional_is`` and ``best_of_n`` without touching any core algorithm file.
"""

from __future__ import annotations

import gc
import json
import math
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from inference_scaling.app.rewards import Reward, memoized
from inference_scaling.shared.types import TokenSequence

VERIFIER_PRESETS: dict[str, tuple[str, str, float]] = {
    # alias -> (kind, hf_repo_id, default_reward_temperature)
    "acecode": ("acecode", "TIGER-Lab/AceCodeRM-7B", 2.5),
    "qwen_prm": ("qwen_prm", "Qwen/Qwen2.5-Math-PRM-7B", 0.15),
    "skywork_8b": ("skywork", "Skywork/Skywork-Reward-V2-Qwen3-8B", 2.0),
    "skywork_4b": ("skywork", "Skywork/Skywork-Reward-V2-Qwen3-4B", 2.0),
}


class BaseTextVerifier(ABC):
    """Thread-safe batched text reward scorer."""

    model_id: str
    default_temperature: float

    def __init__(self, model_id: str, default_temperature: float, *, batch_size: int = 8) -> None:
        self.model_id = model_id
        self.default_temperature = float(default_temperature)
        self.batch_size = max(1, int(batch_size))
        self._lock = threading.Lock()

    @abstractmethod
    def _score_chunk(self, question: str, responses: Sequence[str]) -> list[float]:
        """Score one mini-batch of responses for a single question."""

    def score_texts(self, question: str, responses: Sequence[str]) -> list[float]:
        if not responses:
            return []
        outputs: list[float] = []
        with self._lock:
            for start in range(0, len(responses), self.batch_size):
                chunk = responses[start : start + self.batch_size]
                vals = self._score_chunk(question, chunk)
                if len(vals) != len(chunk):
                    raise RuntimeError(f"verifier {self.model_id} returned {len(vals)} scores for {len(chunk)} items")
                outputs.extend(0.0 if not math.isfinite(float(v)) else float(v) for v in vals)
        return outputs

    def self_test(self) -> dict[str, Any]:
        """Sanity-check ordering on an original synthetic positive/negative pair."""
        q = "Write a Python function `add_two(a, b)` that returns the sum of two integers `a` and `b`."
        good = "```python\ndef add_two(a: int, b: int) -> int:\n    return a + b\n```"
        bad = "```python\ndef add_two(a: int, b: int) -> int:\n    return a - b - 100\n```"
        scores = self.score_texts(q, [good, bad])
        return {"model_id": self.model_id, "good": scores[0], "bad": scores[1], "ordered": scores[0] > scores[1]}

    def close(self) -> None:
        """Release GPU memory held by the verifier."""


class MockTextVerifier(BaseTextVerifier):
    """Deterministic lightweight CPU verifier for local unit tests."""

    def __init__(self, scorer: Callable[[str, str], float] | None = None, *, default_temperature: float = 1.0) -> None:
        super().__init__("mock-verifier", default_temperature, batch_size=16)
        self._scorer = scorer or (lambda _q, resp: float(len(resp) % 17) / 10.0)
        self.calls = 0

    def _score_chunk(self, question: str, responses: Sequence[str]) -> list[float]:
        self.calls += len(responses)
        return [float(self._scorer(question, r)) for r in responses]


def _load_v_head_tensors(checkpoint_dir: Path) -> tuple[Any, Any]:
    """Read ``v_head.summary.weight`` and ``v_head.summary.bias`` from safetensors."""
    from safetensors import safe_open

    index_file = checkpoint_dir / "model.safetensors.index.json"
    if index_file.is_file():
        weight_map = json.loads(index_file.read_text(encoding="utf-8"))["weight_map"]
        files = {checkpoint_dir / weight_map[k] for k in ("v_head.summary.weight", "v_head.summary.bias") if k in weight_map}
    else:
        files = set(checkpoint_dir.glob("*.safetensors"))
    weight = bias = None
    for path in sorted(files):
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            keys = set(handle.keys())
            if "v_head.summary.weight" in keys:
                weight = handle.get_tensor("v_head.summary.weight")
            if "v_head.summary.bias" in keys:
                bias = handle.get_tensor("v_head.summary.bias")
    if weight is None or bias is None:
        raise RuntimeError(f"could not locate v_head.summary tensors in {checkpoint_dir}")
    return weight, bias


class AceCodeRMVerifier(BaseTextVerifier):
    """``TIGER-Lab/AceCodeRM-7B``: Qwen2Model backbone + TRL ``v_head.summary`` linear head."""

    def __init__(
        self,
        model_name: str = "TIGER-Lab/AceCodeRM-7B",
        *,
        device: str = "cuda",
        batch_size: int = 8,
        max_length: int = 3072,
        default_temperature: float = 2.5,
    ) -> None:
        super().__init__(model_name, default_temperature, batch_size=batch_size)
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoModel, AutoTokenizer

        self._torch = torch
        self._device = torch.device(device)
        self._max_length = int(max_length)
        local_dir = Path(model_name) if Path(model_name).is_dir() else Path(snapshot_download(model_name))
        self._tokenizer = AutoTokenizer.from_pretrained(str(local_dir), trust_remote_code=False)
        if self._tokenizer.pad_token_id is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
        self._tokenizer.padding_side = "right"
        self._model = AutoModel.from_pretrained(
            str(local_dir),
            dtype=torch.bfloat16,
            trust_remote_code=False,
        ).to(self._device)
        self._model.eval()
        weight, bias = _load_v_head_tensors(local_dir)
        self._v_weight = weight.to(device=self._device, dtype=torch.float32)
        self._v_bias = bias.to(device=self._device, dtype=torch.float32)

    def _format(self, question: str, response: str) -> str:
        messages = [
            {"role": "user", "content": question},
            {"role": "assistant", "content": response},
        ]
        return str(self._tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False))

    def _score_chunk(self, question: str, responses: Sequence[str]) -> list[float]:
        torch = self._torch
        texts = [self._format(question, r) for r in responses]
        encoded = self._tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self._max_length,
            return_tensors="pt",
        )
        input_ids = encoded["input_ids"].to(self._device)
        attention_mask = encoded["attention_mask"].to(self._device)
        with torch.inference_mode():
            hidden = self._model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            last_idx = attention_mask.sum(dim=1).clamp_min(1) - 1
            batch_idx = torch.arange(hidden.size(0), device=self._device)
            pooled = hidden[batch_idx, last_idx].float()
            scores = torch.nn.functional.linear(pooled, self._v_weight, self._v_bias).squeeze(-1)
        return [float(x) for x in scores.cpu().tolist()]

    def close(self) -> None:
        if hasattr(self, "_model") and self._model is not None:
            del self._model, self._v_weight, self._v_bias
            self._model = None
            gc.collect()
            if self._torch.cuda.is_available():
                self._torch.cuda.empty_cache()


def _load_named_tensors(checkpoint_dir: Path, names: Sequence[str]) -> dict[str, Any]:
    """Read specific named tensors directly from safetensors shards."""
    from safetensors import safe_open

    index_file = checkpoint_dir / "model.safetensors.index.json"
    if index_file.is_file():
        weight_map = json.loads(index_file.read_text(encoding="utf-8"))["weight_map"]
        files = {checkpoint_dir / weight_map[k] for k in names if k in weight_map}
    else:
        files = set(checkpoint_dir.glob("*.safetensors"))
    found: dict[str, Any] = {}
    wanted = set(names)
    for path in sorted(files):
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            for key in wanted.intersection(handle.keys()):
                found[key] = handle.get_tensor(key)
    missing = sorted(wanted - set(found))
    if missing:
        raise RuntimeError(f"missing tensors {missing} in {checkpoint_dir}")
    return found


class QwenMathPRMVerifier(BaseTextVerifier):
    """``Qwen/Qwen2.5-Math-PRM-7B``: native Qwen2Model backbone + 2-layer MLP ``score`` head.

    Loading ``Qwen2Model`` directly and reading ``score.{0,2}.{weight,bias}`` from
    safetensors matches ``Qwen2ForProcessRewardModel`` bit-for-bit without depending
    on legacy ``trust_remote_code`` modules across Transformers 5.x releases.
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-Math-PRM-7B",
        *,
        device: str = "cuda",
        batch_size: int = 8,
        max_length: int = 3072,
        aggregation: str = "min",
        default_temperature: float = 0.15,
    ) -> None:
        super().__init__(model_name, default_temperature, batch_size=batch_size)
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoTokenizer, Qwen2Config, Qwen2Model

        if aggregation not in {"min", "geo_mean", "mean"}:
            raise ValueError(f"unsupported PRM aggregation {aggregation!r}")
        self._torch = torch
        self._device = torch.device(device)
        self._max_length = int(max_length)
        self._aggregation = aggregation
        local_dir = Path(model_name) if Path(model_name).is_dir() else Path(snapshot_download(model_name))
        self._tokenizer = AutoTokenizer.from_pretrained(str(local_dir), trust_remote_code=False)
        if self._tokenizer.pad_token_id is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
        self._tokenizer.padding_side = "right"
        step_ids = self._tokenizer.encode("<extra_0>", add_special_tokens=False)
        if len(step_ids) != 1:
            raise RuntimeError(f"expected single token for <extra_0>, got {step_ids}")
        self._step_sep_id = int(step_ids[0])

        raw_cfg = json.loads((local_dir / "config.json").read_text(encoding="utf-8"))
        raw_cfg.pop("auto_map", None)
        raw_cfg["model_type"] = "qwen2"
        raw_cfg["architectures"] = ["Qwen2Model"]
        cfg = Qwen2Config(**{k: v for k, v in raw_cfg.items() if k != "quantization_config"})
        self._model = Qwen2Model.from_pretrained(
            str(local_dir),
            config=cfg,
            dtype=torch.bfloat16,
            ignore_mismatched_sizes=False,
        ).to(self._device)
        self._model.eval()
        head_tensors = _load_named_tensors(
            local_dir,
            ("score.0.weight", "score.0.bias", "score.2.weight", "score.2.bias"),
        )
        self._w0 = head_tensors["score.0.weight"].to(device=self._device, dtype=torch.float32)
        self._b0 = head_tensors["score.0.bias"].to(device=self._device, dtype=torch.float32)
        self._w2 = head_tensors["score.2.weight"].to(device=self._device, dtype=torch.float32)
        self._b2 = head_tensors["score.2.bias"].to(device=self._device, dtype=torch.float32)

    @staticmethod
    def _split_steps(response: str) -> list[str]:
        parts = [p.strip() for p in response.split("\n\n") if p.strip()]
        if len(parts) <= 1:
            parts = [p.strip() for p in response.splitlines() if p.strip()]
        return parts or [response.strip() or " "]

    def _format(self, question: str, response: str) -> str:
        steps = self._split_steps(response)
        assistant = "<extra_0>".join(steps) + "<extra_0>"
        messages = [
            {"role": "system", "content": "Please reason step by step, and put your final answer within \\boxed{}."},
            {"role": "user", "content": question},
            {"role": "assistant", "content": assistant},
        ]
        return str(self._tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False))

    def _score_chunk(self, question: str, responses: Sequence[str]) -> list[float]:
        torch = self._torch
        texts = [self._format(question, r) for r in responses]
        encoded = self._tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self._max_length,
            return_tensors="pt",
        )
        input_ids = encoded["input_ids"].to(self._device)
        attention_mask = encoded["attention_mask"].to(self._device)
        with torch.inference_mode():
            hidden = self._model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
            token_mask = (input_ids == self._step_sep_id) & (attention_mask.bool())
            results: list[float] = []
            for row_idx in range(input_ids.size(0)):
                step_h = hidden[row_idx][token_mask[row_idx]].float()
                if step_h.size(0) == 0:
                    results.append(0.0)
                    continue
                h1 = torch.nn.functional.relu(torch.nn.functional.linear(step_h, self._w0, self._b0))
                logits = torch.nn.functional.linear(h1, self._w2, self._b2)
                step_probs = torch.softmax(logits, dim=-1)[..., 1].cpu().tolist()
                if self._aggregation == "min":
                    results.append(float(min(step_probs)))
                elif self._aggregation == "mean":
                    results.append(float(sum(step_probs) / len(step_probs)))
                else:
                    logs = [math.log(max(1e-6, float(p))) for p in step_probs]
                    results.append(float(math.exp(sum(logs) / len(logs))))
        return results

    def self_test(self) -> dict[str, Any]:
        q = "Compute 12 + 15."
        good = "First, add the tens: 10 + 10 = 20.\n\nNext, add the ones: 2 + 5 = 7.\n\nCombining gives 20 + 7 = 27. Final answer: \\boxed{27}."
        bad = "First, 12 + 15 = 100.\n\nTherefore the final answer is \\boxed{100}."
        scores = self.score_texts(q, [good, bad])
        return {"model_id": self.model_id, "good": scores[0], "bad": scores[1], "ordered": scores[0] > scores[1]}

    def close(self) -> None:
        if hasattr(self, "_model") and self._model is not None:
            del self._model, self._w0, self._b0, self._w2, self._b2
            self._model = None
            gc.collect()
            if self._torch.cuda.is_available():
                self._torch.cuda.empty_cache()


class SkyworkRMVerifier(BaseTextVerifier):
    """``Skywork/Skywork-Reward-V2-Qwen3-{4B,8B}`` scalar sequence-classification RM."""

    def __init__(
        self,
        model_name: str = "Skywork/Skywork-Reward-V2-Qwen3-8B",
        *,
        device: str = "cuda",
        batch_size: int = 8,
        max_length: int = 3072,
        default_temperature: float = 2.0,
    ) -> None:
        super().__init__(model_name, default_temperature, batch_size=batch_size)
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._torch = torch
        self._device = torch.device(device)
        self._max_length = int(max_length)
        self._tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False)
        if self._tokenizer.pad_token_id is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
        self._tokenizer.padding_side = "right"
        self._model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=1,
            dtype=torch.bfloat16,
            trust_remote_code=False,
        ).to(self._device)
        self._model.eval()

    def _format(self, question: str, response: str) -> str:
        messages = [
            {"role": "user", "content": question},
            {"role": "assistant", "content": response},
        ]
        rendered = str(self._tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False))
        bos = self._tokenizer.bos_token
        if bos and rendered.startswith(bos):
            rendered = rendered[len(bos) :]
        return rendered

    def _score_chunk(self, question: str, responses: Sequence[str]) -> list[float]:
        torch = self._torch
        texts = [self._format(question, r) for r in responses]
        encoded = self._tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self._max_length,
            return_tensors="pt",
        )
        input_ids = encoded["input_ids"].to(self._device)
        attention_mask = encoded["attention_mask"].to(self._device)
        with torch.inference_mode():
            logits = self._model(input_ids=input_ids, attention_mask=attention_mask).logits
            scores = logits.squeeze(-1).float()
            if scores.ndim == 0:
                scores = scores.unsqueeze(0)
        return [float(x) for x in scores.cpu().tolist()]

    def close(self) -> None:
        if hasattr(self, "_model") and self._model is not None:
            del self._model
            self._model = None
            gc.collect()
            if self._torch.cuda.is_available():
                self._torch.cuda.empty_cache()


def load_neural_verifier(
    spec: str,
    *,
    device: str = "cuda",
    batch_size: int = 8,
    max_length: int = 3072,
) -> BaseTextVerifier:
    """Instantiate a neural verifier by alias (``acecode``, ``qwen_prm``, ``skywork_8b``, ``skywork_4b``)."""
    key = spec.strip()
    if key == "mock":
        return MockTextVerifier()
    if key in VERIFIER_PRESETS:
        kind, repo_id, default_tau = VERIFIER_PRESETS[key]
    elif "AceCodeRM" in key:
        kind, repo_id, default_tau = "acecode", key, 2.5
    elif "PRM" in key:
        kind, repo_id, default_tau = "qwen_prm", key, 0.15
    elif "Skywork-Reward" in key:
        kind, repo_id, default_tau = "skywork", key, 2.0
    else:
        raise ValueError(f"unsupported verifier spec {spec!r}; choose from {sorted(VERIFIER_PRESETS)}")

    if kind == "acecode":
        return AceCodeRMVerifier(repo_id, device=device, batch_size=batch_size, max_length=max_length, default_temperature=default_tau)
    if kind == "qwen_prm":
        return QwenMathPRMVerifier(repo_id, device=device, batch_size=batch_size, max_length=max_length, default_temperature=default_tau)
    return SkyworkRMVerifier(repo_id, device=device, batch_size=batch_size, max_length=max_length, default_temperature=default_tau)


def make_neural_token_reward(
    verifier: BaseTextVerifier,
    question: str,
    decode_fn: Callable[[TokenSequence], str],
    *,
    temperature: float | None = None,
) -> Reward:
    """Adapt any :class:`BaseTextVerifier` into a memoized :class:`Reward` for Conditional IS / BoN."""
    tau = verifier.default_temperature if temperature is None else float(temperature)

    def _batch(_prompt: TokenSequence, sequences: Sequence[TokenSequence]) -> list[float]:
        texts = [decode_fn(tuple(seq)) for seq in sequences]
        return verifier.score_texts(question, texts)

    return Reward(
        temperature=tau,
        batch=memoized(_batch),
        description={"source": "neural_verifier", "model_id": verifier.model_id, "temperature": tau},
        model=verifier,
    )


__all__ = [
    "AceCodeRMVerifier",
    "BaseTextVerifier",
    "MockTextVerifier",
    "QwenMathPRMVerifier",
    "SkyworkRMVerifier",
    "VERIFIER_PRESETS",
    "load_neural_verifier",
    "make_neural_token_reward",
]
