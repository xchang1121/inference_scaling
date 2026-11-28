"""Resumable single-load GPU inference-scaling benchmark runner.

Directly exercises ``main``'s converged multi-stage Block-SMC Conditional IS
(``run_conditional_is`` with external ``(M, K, S)``), alongside Base sampling,
Greedy decoding, Beam Search, Best-of-N, Power Sampling (``mh_power``), and
paired multi-reward candidate pool evaluation (Exp 6).

Arm specification syntax (``--arms``):
- ``base``
- ``greedy``
- ``beam:<num_beams>``                                   e.g. ``beam:4``
- ``bon:<N>:<reward>``                                   e.g. ``bon:8:consilience``, ``bon:8:neural``
- ``mh_power:<alpha>:<block_size>:<steps_per_block>``    e.g. ``mh_power:4.0:256:4``
- ``is:<M>:<K>:<S>:<reward>``                            e.g. ``is:8:2:4:consilience``, ``is:8:2:4:neural``
- ``exp6_pool:<N>``                                      paired N-sample multi-reward distribution pool

Reward names: ``consilience``, ``self_certainty``, ``vote``, ``neural``, ``oracle``.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Sequence

from inference_scaling.app.records import Meter, RequestMeter, importance_trace
from inference_scaling.app.rewards import Reward, memoized, verifier_reward
from inference_scaling.arllm.algorithms.conditional_is import run_conditional_is
from inference_scaling.arllm.algorithms.config import ConditionalISConfig, MHConfig
from inference_scaling.arllm.algorithms.mh import run_mh_chain
from inference_scaling.arllm.backends.scheduling import SchedulerConfig
from inference_scaling.arllm.backends.statistics import StatisticRecorder
from inference_scaling.arllm.backends.vllm_backend import AsyncVLLMBackend
from inference_scaling.arllm.config import SamplingConfig
from inference_scaling.arllm.rewards.intrinsic import ConsilienceReward, SelfCertaintyReward
from inference_scaling.arllm.types import GenerationRequest, TokenStatistic
from inference_scaling.datasets.base import Dataset, Problem
from inference_scaling.shared.model.loading import release_accelerator_memory
from inference_scaling.shared.rewards.vote import pool_agreement_reward
from inference_scaling.shared.rng import SeedStream
from inference_scaling.shared.types import TokenSequence

from .datasets_eval import load_eval_dataset, verify_all_datasets
from .neural_verifiers import BaseTextVerifier, load_neural_verifier, make_neural_token_reward

VALID_REWARDS = frozenset({"consilience", "self_certainty", "vote", "neural", "oracle"})


@dataclass(frozen=True, slots=True)
class ArmSpec:
    raw: str
    kind: str
    # Algorithm parameters
    m: int = 1
    k: int = 1
    s: int = 1
    num_beams: int = 1
    samples: int = 1
    reward: str | None = None
    alpha: float = 4.0
    block_size: int = 256
    steps_per_block: int = 4


def parse_arm(spec: str) -> ArmSpec:
    text = spec.strip()
    parts = text.split(":")
    head = parts[0].lower()
    if head in {"base", "greedy"}:
        if len(parts) != 1:
            raise ValueError(f"invalid arm {spec!r}")
        return ArmSpec(raw=text, kind=head)
    if head == "beam":
        if len(parts) != 2:
            raise ValueError(f"beam arm must be beam:<B>, got {spec!r}")
        return ArmSpec(raw=text, kind="beam", num_beams=int(parts[1]))
    if head == "bon":
        if len(parts) != 3 or parts[2] not in VALID_REWARDS:
            raise ValueError(f"bon arm must be bon:<N>:<reward>, got {spec!r}")
        return ArmSpec(raw=text, kind="bon", samples=int(parts[1]), reward=parts[2])
    if head == "mh_power":
        if len(parts) != 4:
            raise ValueError(f"mh_power arm must be mh_power:<alpha>:<block>:<steps>, got {spec!r}")
        return ArmSpec(
            raw=text,
            kind="mh_power",
            alpha=float(parts[1]),
            block_size=int(parts[2]),
            steps_per_block=int(parts[3]),
        )
    if head == "is":
        if len(parts) != 5 or parts[4] not in VALID_REWARDS:
            raise ValueError(f"is arm must be is:<M>:<K>:<S>:<reward>, got {spec!r}")
        return ArmSpec(
            raw=text,
            kind="is",
            m=int(parts[1]),
            k=int(parts[2]),
            s=int(parts[3]),
            reward=parts[4],
        )
    if head == "exp6_pool":
        if len(parts) != 2:
            raise ValueError(f"exp6_pool arm must be exp6_pool:<N>, got {spec!r}")
        return ArmSpec(raw=text, kind="exp6_pool", samples=int(parts[1]))
    raise ValueError(f"unknown arm spec {spec!r}")


def default_base_block_size(max_new_tokens: int) -> int:
    """Hardware KV-page-aligned Stage-0 block size scaled cleanly to short/medium horizons."""
    if max_new_tokens <= 128:
        return max(1, max_new_tokens // 4)
    if max_new_tokens <= 1024:
        return 128
    if max_new_tokens <= 2048:
        return 256
    return 1024


def render_model_prompt(
    tokenizer: Any,
    user_text: str,
    *,
    prompt_style: str = "auto",
    thinking_mode: str = "disabled",
    system_prompt: str | None = None,
) -> str:
    """Render user prompt cleanly across instruct, Qwen3 non-thinking, and raw base models."""
    template = getattr(tokenizer, "chat_template", None)
    has_template = bool(template)
    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_text})

    if prompt_style == "qwen_chatml":
        sys_msg = system_prompt or "Please reason step by step, and put your final answer within \\boxed{}."
        return (
            f"<|im_start|>system\n{sys_msg}<|im_end|>\n"
            f"<|im_start|>user\n{user_text}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
    if prompt_style == "plain" or (prompt_style == "auto" and not has_template):
        if system_prompt:
            return f"{system_prompt}\n\nQuestion:\n{user_text}\n\nAnswer:\n"
        return f"Question:\n{user_text}\n\nAnswer:\n"

    kwargs: dict[str, Any] = {}
    if thinking_mode != "auto" and "enable_thinking" in str(template):
        kwargs["enable_thinking"] = thinking_mode == "enabled"
    return str(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kwargs))


def _strip_eos(tokens: TokenSequence, eos: int | None) -> TokenSequence:
    if eos is not None and eos in tokens:
        return tokens[: tokens.index(eos) + 1]
    return tokens


def _make_intrinsic_reward(
    kind: str,
    backend: Any,
    temperature: float,
) -> tuple[Reward, Callable[[TokenSequence, TokenSequence], float | None]]:
    if kind == "consilience":
        stat = TokenStatistic(SamplingConfig(temperature=temperature), top_k=5)
        model = ConsilienceReward(
            backend,
            stat,
            scope="full",
            window_fraction=0.2,
            window_tokens=None,
            skip_fraction=0.05,
            initial_penalty=1.5,
            incomplete_penalty=0.0,
        )
        return Reward(2.0, memoized(model.batch), model.describe(), model), model.cached_prefix
    if kind == "self_certainty":
        stat = TokenStatistic(SamplingConfig(temperature=temperature), top_k=None)
        model = SelfCertaintyReward(
            backend,
            stat,
            scope="full",
            aggregation="mean",
            temperature_normalized=True,
            incomplete_penalty=0.0,
        )
        return Reward(0.25, memoized(model.batch), model.describe(), model), model.cached_prefix
    raise ValueError(f"not an intrinsic reward: {kind!r}")


def _build_problem_reward(
    kind: str,
    *,
    dataset: Dataset,
    problem: Problem,
    prompt: TokenSequence,
    max_new_tokens: int,
    sampling: SamplingConfig,
    seeds: SeedStream,
    raw_backend: Any,
    measured_backend: Any,
    verifier: BaseTextVerifier | None,
    for_best_of_n: bool,
    vote_pool_size: int = 8,
) -> tuple[Any, Reward, Callable[[TokenSequence, TokenSequence], float | None] | None]:
    """Return ``(algorithm_backend, reward, prefix_reward_fn)``."""

    def decode_answer(_p: TokenSequence, toks: TokenSequence) -> str:
        return str(raw_backend.decode(toks, skip_special_tokens=True))

    if kind in {"consilience", "self_certainty"}:
        stat = TokenStatistic(
            SamplingConfig(temperature=sampling.temperature),
            top_k=5 if kind == "consilience" else None,
        )
        stat_backend = StatisticRecorder(measured_backend, stat)
        reward, prefix_fn = _make_intrinsic_reward(kind, stat_backend, sampling.temperature)
        return stat_backend, reward, prefix_fn

    if kind == "neural":
        if verifier is None:
            raise ValueError("neural reward requested but no --verifier was provided")
        reward = make_neural_token_reward(
            verifier,
            problem.question,
            lambda toks: str(raw_backend.decode(toks, skip_special_tokens=True)),
        )
        return measured_backend, reward, None

    if kind == "oracle":
        reward = verifier_reward(
            {"temperature": 0.1, "source": "dataset", "pool_size": vote_pool_size},
            dataset=dataset,
            problem=problem,
            answer_text=decode_answer,
            sample_pool=None,
        )
        return measured_backend, reward, None

    if kind == "vote":
        def sample_pool(size: int) -> list[str]:
            reqs = [
                GenerationRequest(
                    prompt,
                    max_new_tokens,
                    sampling,
                    seeds.derive("vote-pool", problem.id, idx),
                    f"vote-pool:{problem.id}:{idx}",
                )
                for idx in range(size)
            ]
            samples = measured_backend.sample_batch(reqs)
            return [decode_answer(prompt, s.token_ids) for s in samples]

        reward = verifier_reward(
            {"temperature": 0.1, "source": "vote", "pool_size": vote_pool_size},
            dataset=dataset,
            problem=problem,
            answer_text=decode_answer,
            sample_pool=None if for_best_of_n else sample_pool,
        )
        return measured_backend, reward, None

    raise ValueError(f"unsupported reward {kind!r}")


def _resolve_eos_and_stops(tokenizer: Any, prompt_style: str) -> tuple[int | None, tuple[TokenSequence, ...]]:
    eos = getattr(tokenizer, "eos_token_id", None)
    eos_id = None if eos is None else int(eos)
    stops: list[TokenSequence] = []
    if prompt_style == "qwen_chatml" and hasattr(tokenizer, "convert_tokens_to_ids"):
        im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end, int) and im_end >= 0 and im_end != eos_id:
            stops.append((im_end,))
    return eos_id, tuple(stops)


class _CountingBackend:
    """Thin proxy that counts per-problem forward slots for MH (including score_batch)."""

    def __init__(self, inner: Any, meter: Meter, parameter_count: int) -> None:
        self._inner = inner
        self._meter = meter
        self._parameter_count = parameter_count

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def sample_batch(self, requests: Sequence[GenerationRequest]):
        samples = self._inner.sample_batch(requests)
        slots = sum(int(s.forward_token_slots or len(s.token_ids)) for s in samples)
        self._meter.add({
            "generation_forward_token_slots": slots,
            "estimated_dense_forward_flops": 2 * self._parameter_count * slots,
        })
        return samples

    def score_batch(self, requests):
        out = self._inner.score_batch(requests)
        # Prefix-cached native scoring evaluates the continuation tokens in one prefill pass.
        slots = sum(len(cont) for req in requests for cont in req.continuations)
        self._meter.add({
            "score_forward_token_slots": slots,
            "estimated_dense_forward_flops": 2 * self._parameter_count * slots,
        })
        return out


def evaluate_one_problem(
    *,
    raw_backend: Any,
    dataset: Dataset,
    problem: Problem,
    prompt_tokens: TokenSequence,
    arm: ArmSpec,
    max_new_tokens: int,
    sampling: SamplingConfig,
    seed: int,
    base_block_size: int | None,
    verifier: BaseTextVerifier | None,
    stop_sequences: tuple[TokenSequence, ...] = (),
) -> dict[str, Any]:
    """Execute one ``(problem, arm)`` evaluation and return a JSON-serializable record."""
    seeds = SeedStream(seed)
    meter = Meter({})
    measured = RequestMeter(raw_backend, meter, raw_backend.parameter_count)
    eos = sampling.eos_token_id
    started = time.perf_counter()

    def decode_answer(_p: TokenSequence, toks: TokenSequence) -> str:
        return str(raw_backend.decode(toks, skip_special_tokens=True))

    extra: dict[str, Any] = {}
    chosen_reward: float | None = None
    tokens: TokenSequence = ()

    if arm.kind == "base":
        with meter.phase("search"):
            sample = measured.sample_batch([
                GenerationRequest(
                    prompt_tokens,
                    max_new_tokens,
                    sampling,
                    seeds.derive("base", problem.id),
                    f"base:{problem.id}",
                    stop_sequences=stop_sequences,
                )
            ])[0]
        tokens = sample.token_ids

    elif arm.kind == "greedy":
        with meter.phase("search"):
            tokens = _strip_eos(tuple(raw_backend.direct_generate(prompt_tokens, max_new_tokens=max_new_tokens, num_beams=1)), eos)
            slots = len(prompt_tokens) + max(0, len(tokens) - 1)
            meter.add({
                "generation_forward_token_slots": slots,
                "estimated_dense_forward_flops": 2 * raw_backend.parameter_count * slots,
            })

    elif arm.kind == "beam":
        with meter.phase("search"):
            tokens = _strip_eos(
                tuple(raw_backend.direct_generate(prompt_tokens, max_new_tokens=max_new_tokens, num_beams=arm.num_beams)),
                eos,
            )
            slots = arm.num_beams * (len(prompt_tokens) + max(0, len(tokens) - 1))
            meter.add({
                "generation_forward_token_slots": slots,
                "estimated_dense_forward_flops": 2 * raw_backend.parameter_count * slots,
            })

    elif arm.kind == "bon":
        assert arm.reward is not None
        with meter.phase("reward"):
            algo_backend, reward, _ = _build_problem_reward(
                arm.reward,
                dataset=dataset,
                problem=problem,
                prompt=prompt_tokens,
                max_new_tokens=max_new_tokens,
                sampling=sampling,
                seeds=seeds,
                raw_backend=raw_backend,
                measured_backend=measured,
                verifier=verifier,
                for_best_of_n=True,
            )
        with meter.phase("search"):
            reqs = [
                GenerationRequest(
                    prompt_tokens,
                    max_new_tokens,
                    sampling,
                    seeds.derive("best_of_n", problem.id, i),
                    f"bon:{problem.id}:{i}",
                    stop_sequences=stop_sequences,
                )
                for i in range(arm.samples)
            ]
            samples = algo_backend.sample_batch(reqs)
            seqs = [s.token_ids for s in samples]
            values = [float(v) for v in reward.batch(prompt_tokens, seqs)]
            top = max(values)
            rng = random.Random(seeds.derive("best_of_n", problem.id, "tie-break"))
            chosen = rng.choice([idx for idx, val in enumerate(values) if val == top])
            tokens = seqs[chosen]
            chosen_reward = values[chosen]
            extra["selected_index"] = chosen
            extra["candidate_rewards"] = values

    elif arm.kind == "mh_power":
        base_policy = SamplingConfig(temperature=1.0, top_p=1.0, top_k=None, eos_token_id=eos)
        proposal_policy = replace(base_policy, temperature=1.0 / arm.alpha)
        mh_cfg = MHConfig(
            alpha=arm.alpha,
            reward_temperature=None,
            total_length=max_new_tokens,
            block_size=min(arm.block_size, max_new_tokens),
            steps_per_block=arm.steps_per_block,
            suffix_schedule="uniform",
            iterations=None,
            suffix_replay=False,
            early_rejection=False,
        )
        with meter.phase("search"):
            res = run_mh_chain(
                _CountingBackend(raw_backend, meter, raw_backend.parameter_count),
                prompt_tokens,
                mh_cfg,
                SeedStream(seeds.derive("mh_power", problem.id)),
                base=base_policy,
                proposal=proposal_policy,
            )
        tokens = res.token_ids
        extra["mh_acceptance_rate"] = res.acceptance_rate
        extra["mh_updates"] = res.attempts

    elif arm.kind == "is":
        assert arm.reward is not None
        with meter.phase("reward"):
            algo_backend, reward, prefix_fn = _build_problem_reward(
                arm.reward,
                dataset=dataset,
                problem=problem,
                prompt=prompt_tokens,
                max_new_tokens=max_new_tokens,
                sampling=sampling,
                seeds=seeds,
                raw_backend=raw_backend,
                measured_backend=measured,
                verifier=verifier,
                for_best_of_n=False,
            )
        scheduler = (
            getattr(raw_backend, "scheduler_config", None)
            if getattr(raw_backend, "supports_streaming_generation", False)
            else None
        )
        eff_base_block = default_base_block_size(max_new_tokens) if base_block_size is None else base_block_size
        is_cfg = ConditionalISConfig(
            candidate_count=arm.m,
            rollout_count=arm.k,
            stages=arm.s,
            total_length=max_new_tokens,
            reward_temperature=reward.temperature,
            base_block_size=eff_base_block,
            final_pool_limit=scheduler.max_in_flight if scheduler is not None else None,
        )
        with meter.phase("search"):
            res = run_conditional_is(
                algo_backend,
                prompt_tokens,
                is_cfg,
                reward.batch,
                SeedStream(seeds.derive("is", problem.id)),
                sampling=sampling,
                prefix_reward=prefix_fn,
            )
        tokens = res.token_ids
        chosen_reward = float(res.steps[-1].selected.rollouts[res.steps[-1].completion_index].reward)
        tr = importance_trace(list(res.steps))
        extra["is_steps"] = len(res.steps)
        extra["beam_particles"] = is_cfg.beam_particles
        extra["stage0_block_size"] = is_cfg.stage0_block_size
        extra["stopping_reason"] = res.stopping_reason
        extra["evaluations"] = sum(step.get("evaluations", 0) for step in tr.get("steps", []))

    elif arm.kind == "exp6_pool":
        # Paired multi-reward pool: draw N samples ONCE with scalar_self_certainty + top-5 stats!
        sc_stat = TokenStatistic(SamplingConfig(temperature=sampling.temperature), top_k=None)
        cons_stat = TokenStatistic(SamplingConfig(temperature=sampling.temperature), top_k=5)
        with meter.phase("search"):
            # Sample once requesting self-certainty (scalar) AND a second batch only if needed.
            # On GPULogprobWorker, scalar_self_certainty records KL on any statistic; we record
            # self_certainty via StatisticRecorder, and consilience via a paired top-5 pass if needed.
            sc_backend = StatisticRecorder(measured, sc_stat)
            sc_reward, _ = _make_intrinsic_reward("self_certainty", sc_backend, sampling.temperature)
            reqs = [
                GenerationRequest(
                    prompt_tokens,
                    max_new_tokens,
                    sampling,
                    seeds.derive("exp6_pool", problem.id, i),
                    f"exp6-sc:{problem.id}:{i}",
                    stop_sequences=stop_sequences,
                )
                for i in range(arm.samples)
            ]
            sc_samples = sc_backend.sample_batch(reqs)
            seqs = [s.token_ids for s in sc_samples]
            sc_scores = [float(v) for v in sc_reward.batch(prompt_tokens, seqs)]

            # Also draw matched Consilience scores with the exact same seeds so token IDs align on vLLM
            cons_backend = StatisticRecorder(measured, cons_stat)
            cons_reward, _ = _make_intrinsic_reward("consilience", cons_backend, sampling.temperature)
            cons_reqs = [
                GenerationRequest(
                    prompt_tokens,
                    max_new_tokens,
                    sampling,
                    seeds.derive("exp6_pool", problem.id, i),
                    f"exp6-cons:{problem.id}:{i}",
                    stop_sequences=stop_sequences,
                )
                for i in range(arm.samples)
            ]
            cons_samples = cons_backend.sample_batch(cons_reqs)
            cons_seqs = [s.token_ids for s in cons_samples]
            cons_scores = [float(v) for v in cons_reward.batch(prompt_tokens, cons_seqs)]

        texts = [decode_answer(prompt_tokens, s) for s in seqs]
        cons_texts = [decode_answer(prompt_tokens, s) for s in cons_seqs]
        vote_fn = pool_agreement_reward(dataset, texts)
        vote_scores = [float(vote_fn(t)) for t in texts]
        neural_scores = verifier.score_texts(problem.question, texts) if verifier is not None else None
        grades = [dataset.grade(t, problem) for t in texts]
        cons_grades = [dataset.grade(t, problem) for t in cons_texts]

        pool_rows = []
        for idx in range(len(seqs)):
            row: dict[str, Any] = {
                "idx": idx,
                "correct": bool(grades[idx].correct),
                "answer": grades[idx].answer,
                "tokens": len(seqs[idx]),
                "self_certainty": sc_scores[idx],
                "consilience": cons_scores[idx],
                "consilience_correct": bool(cons_grades[idx].correct),
                "vote": vote_scores[idx],
            }
            if neural_scores is not None:
                row["neural"] = float(neural_scores[idx])
            pool_rows.append(row)
        tokens = seqs[0]
        extra["pool"] = pool_rows
    else:
        raise ValueError(f"unhandled arm kind {arm.kind!r}")

    wall_seconds = time.perf_counter() - started
    text = decode_answer(prompt_tokens, tokens)
    grade = dataset.grade(text, problem)
    cost = meter.cost(
        lambda delta: delta.get("generation_forward_token_slots", 0) + delta.get("score_forward_token_slots", 0),
        lambda _role, delta: delta.get("estimated_dense_forward_flops", 0),
    )
    total_slots = 0 if cost is None else int(cost.get("forward_token_slots", 0))
    total_flops = 0 if cost is None else int(cost.get("flops", 0))

    return {
        "kind": "record",
        "dataset": dataset.name,
        "problem_id": problem.id,
        "arm": arm.raw,
        "correct": bool(grade.correct),
        "parseable": bool(grade.parseable),
        "answer": grade.answer if dataset.name not in {"humanevalplus", "livecodebench"} else None,
        "reward": chosen_reward,
        "prompt_tokens": len(prompt_tokens),
        "generated_tokens": len(tokens),
        "forward_token_slots": total_slots,
        "flops": total_flops,
        "wall_seconds": round(wall_seconds, 4),
        **extra,
    }


def load_completed_keys(output_path: Path) -> set[tuple[str, str]]:
    """Read already-completed ``(arm, problem_id)`` keys from an append-only JSONL file."""
    done: set[tuple[str, str]] = set()
    if not output_path.is_file():
        return done
    for line in output_path.read_text(encoding="utf-8").split("\n"):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("kind") == "record":
            done.add((str(row["arm"]), str(row["problem_id"])))
    return done


def _supports_batched_beam(raw_backend: Any) -> bool:
    return all(
        hasattr(raw_backend, attr)
        for attr in ("_generate", "_prompt", "_sampling_params_factory", "_completion", "_model_prefix", "_logit_bias")
    )


def _run_batched_beam_arm(
    *,
    raw_backend: Any,
    dataset: Dataset,
    pending: Sequence[Problem],
    prompt_cache: dict[str, TokenSequence],
    arm: ArmSpec,
    max_new_tokens: int,
    sampling: SamplingConfig,
    concurrency: int,
    stop_sequences: tuple[TokenSequence, ...],
    on_record: Callable[[dict[str, Any]], None],
) -> None:
    """Multi-problem batched beam search with standard early stopping."""
    num_beams = int(arm.num_beams)
    params = raw_backend._sampling_params_factory(
        max_tokens=1,
        temperature=0.0,
        top_p=1.0,
        top_k=0,
        seed=0,
        logprobs=2 * num_beams,
        flat_logprobs=False,
        logit_bias=raw_backend._logit_bias(),
        ignore_eos=True,
        detokenize=False,
        skip_special_tokens=False,
        spaces_between_special_tokens=False,
    )
    eos_ids: set[int] = set()
    if sampling.eos_token_id is not None:
        eos_ids.add(int(sampling.eos_token_id))
    tok_eos = getattr(raw_backend.tokenizer, "eos_token_id", None)
    if tok_eos is not None:
        eos_ids.add(int(tok_eos))
    for seq in stop_sequences:
        if len(seq) == 1:
            eos_ids.add(int(seq[0]))

    def _beam_score(seq: TokenSequence, cum_lp: float, prefix_len: int) -> float:
        gen_len = len(seq) - prefix_len
        if gen_len > 0 and int(seq[-1]) in eos_ids:
            gen_len -= 1
        return cum_lp / max(1, gen_len)

    def _finalize(
        problem: Problem,
        prompt_tokens: TokenSequence,
        prefix_len: int,
        completed_beams: list[tuple[TokenSequence, float]],
        active_beams: list[tuple[TokenSequence, float]],
        started_at: float,
    ) -> dict[str, Any]:
        finalists = completed_beams + active_beams
        best_seq = max(finalists, key=lambda item: _beam_score(item[0], item[1], prefix_len))[0]
        raw_gen = list(best_seq[prefix_len:])
        while raw_gen and int(raw_gen[-1]) in eos_ids:
            raw_gen.pop()
        gen_tokens = tuple(raw_gen)
        wall_seconds = time.perf_counter() - started_at
        text = raw_backend.decode(gen_tokens, skip_special_tokens=True)
        grade = dataset.grade(text, problem)
        slots = num_beams * (len(prompt_tokens) + max(0, len(gen_tokens) - 1))
        flops = 2 * int(raw_backend.parameter_count) * slots
        return {
            "kind": "record",
            "dataset": dataset.name,
            "problem_id": problem.id,
            "arm": arm.raw,
            "correct": bool(grade.correct),
            "parseable": bool(grade.parseable),
            "answer": grade.answer if dataset.name not in {"humanevalplus", "livecodebench"} else None,
            "reward": None,
            "prompt_tokens": len(prompt_tokens),
            "generated_tokens": len(gen_tokens),
            "forward_token_slots": slots,
            "flops": flops,
            "wall_seconds": round(wall_seconds, 4),
        }

    batch_size = max(1, concurrency)
    queue = list(pending)
    q_idx = 0
    slots_pool: list[dict[str, Any]] = []

    def _refill() -> None:
        nonlocal q_idx
        while len(slots_pool) < batch_size and q_idx < len(queue):
            prob = queue[q_idx]
            q_idx += 1
            pref = raw_backend._model_prefix(prompt_cache[prob.id])
            slots_pool.append({
                "problem": prob,
                "prompt_tokens": prompt_cache[prob.id],
                "prefix_len": len(pref),
                "active": [(pref, 0.0)],
                "completed": [],
                "steps": 0,
                "started_at": time.perf_counter(),
            })

    _refill()
    while slots_pool:
        flat_meta: list[tuple[int, TokenSequence, float]] = []
        for j, st in enumerate(slots_pool):
            for seq, cum_lp in st["active"]:
                flat_meta.append((j, seq, cum_lp))
        if not flat_meta:
            break
        prompts = [raw_backend._prompt(seq) for _, seq, _ in flat_meta]
        outputs = raw_backend._generate(prompts, params)
        candidates: dict[int, list[tuple[TokenSequence, float]]] = {}
        for (j, seq, cum_lp), out in zip(flat_meta, outputs, strict=True):
            positions = raw_backend._completion(out).logprobs
            if not positions:
                continue
            choices = positions[0]
            for tok, val in choices.items():
                tok_id = int(tok)
                lp = float(getattr(val, "logprob", val))
                expanded = seq + (tok_id,)
                scored = cum_lp + lp
                if tok_id in eos_ids:
                    slots_pool[j]["completed"].append((expanded, scored))
                else:
                    candidates.setdefault(j, []).append((expanded, scored))
        next_pool: list[dict[str, Any]] = []
        for j, st in enumerate(slots_pool):
            st["steps"] += 1
            cands = candidates.get(j, [])
            st["active"] = sorted(
                cands,
                key=lambda item: _beam_score(item[0], item[1], st["prefix_len"]),
                reverse=True,
            )[:num_beams]
            if not st["active"] or len(st["completed"]) >= num_beams or st["steps"] >= max_new_tokens:
                rec = _finalize(
                    st["problem"],
                    st["prompt_tokens"],
                    st["prefix_len"],
                    st["completed"],
                    st["active"],
                    st["started_at"],
                )
                on_record(rec)
            else:
                next_pool.append(st)
        slots_pool = next_pool
        _refill()


def run_suite_with_backend(
    *,
    raw_backend: Any,
    dataset: Dataset,
    arms: Sequence[ArmSpec],
    output_path: Path,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int | None,
    seed: int,
    concurrency: int,
    prompt_style: str = "auto",
    thinking_mode: str = "disabled",
    system_prompt: str | None = None,
    base_block_size: int | None = None,
    verifier: BaseTextVerifier | None = None,
    model_label: str = "",
) -> dict[str, dict[str, Any]]:
    """Run all arms on ``dataset`` using an already-loaded backend, appending resumable JSONL."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    completed = load_completed_keys(output_path)

    eos_id, stop_sequences = _resolve_eos_and_stops(raw_backend.tokenizer, prompt_style)
    sampling = SamplingConfig(temperature=temperature, top_p=top_p, top_k=top_k, eos_token_id=eos_id)

    prompt_cache: dict[str, TokenSequence] = {}
    for problem in dataset.problems:
        rendered = render_model_prompt(
            raw_backend.tokenizer,
            dataset.prompt(problem),
            prompt_style=prompt_style,
            thinking_mode=thinking_mode,
            system_prompt=system_prompt,
        )
        prompt_cache[problem.id] = tuple(raw_backend.encode(rendered, add_special_tokens=False))

    write_lock = threading.Lock()
    summaries: dict[str, dict[str, Any]] = {}

    with output_path.open("a", encoding="utf-8") as sink:
        def append_row(row: dict[str, Any]) -> None:
            with write_lock:
                sink.write(json.dumps(row, ensure_ascii=True) + "\n")
                sink.flush()
                os.fsync(sink.fileno())

        if not completed:
            append_row({
                "kind": "meta",
                "model": model_label or raw_backend.model_id,
                "dataset": dataset.name,
                "problem_count": len(dataset.problems),
                "max_new_tokens": max_new_tokens,
                "temperature": temperature,
                "top_p": top_p,
                "top_k": top_k,
                "seed": seed,
                "concurrency": concurrency,
                "prompt_style": prompt_style,
                "thinking_mode": thinking_mode,
                "verifier": None if verifier is None else verifier.model_id,
                "arms": [a.raw for a in arms],
            })

        for arm in arms:
            pending = [p for p in dataset.problems if (arm.raw, p.id) not in completed]
            arm_start = time.perf_counter()
            snap_before = raw_backend.snapshot() if hasattr(raw_backend, "snapshot") else None
            last_log = arm_start
            done_count = len(dataset.problems) - len(pending)
            correct_in_batch = 0

            print(
                f"[START] model={model_label or raw_backend.model_id} dataset={dataset.name} "
                f"arm={arm.raw} pending={len(pending)}/{len(dataset.problems)} c={concurrency}",
                flush=True,
            )

            def _worker(problem: Problem, active_arm: ArmSpec = arm) -> dict[str, Any]:
                return evaluate_one_problem(
                    raw_backend=raw_backend,
                    dataset=dataset,
                    problem=problem,
                    prompt_tokens=prompt_cache[problem.id],
                    arm=active_arm,
                    max_new_tokens=max_new_tokens,
                    sampling=sampling,
                    seed=seed,
                    base_block_size=base_block_size,
                    verifier=verifier,
                    stop_sequences=stop_sequences,
                )

            if pending:
                if arm.kind == "beam" and _supports_batched_beam(raw_backend):
                    def _record_beam(
                        rec: dict[str, Any],
                        *,
                        arm_raw: str = arm.raw,
                        pending_count: int = len(pending),
                        started_at: float = arm_start,
                    ) -> None:
                        nonlocal done_count, correct_in_batch, last_log
                        append_row(rec)
                        completed.add((arm_raw, rec["problem_id"]))
                        done_count += 1
                        correct_in_batch += int(rec["correct"])
                        now = time.perf_counter()
                        if now - last_log >= 15.0 or done_count == len(dataset.problems):
                            processed = done_count - (len(dataset.problems) - pending_count)
                            print(
                                f"[PROG] arm={arm_raw} {done_count}/{len(dataset.problems)} "
                                f"batch_acc={correct_in_batch}/{processed} ({100.0 * correct_in_batch / max(1, processed):.1f}%) "
                                f"elapsed={now - started_at:.1f}s",
                                flush=True,
                            )
                            last_log = now

                    _run_batched_beam_arm(
                        raw_backend=raw_backend,
                        dataset=dataset,
                        pending=pending,
                        prompt_cache=prompt_cache,
                        arm=arm,
                        max_new_tokens=max_new_tokens,
                        sampling=sampling,
                        concurrency=concurrency,
                        stop_sequences=stop_sequences,
                        on_record=_record_beam,
                    )
                elif concurrency <= 1:
                    for problem in pending:
                        rec = _worker(problem)
                        append_row(rec)
                        completed.add((arm.raw, problem.id))
                        done_count += 1
                        correct_in_batch += int(rec["correct"])
                        now = time.perf_counter()
                        if now - last_log >= 15.0 or done_count == len(dataset.problems):
                            print(
                                f"[PROG] arm={arm.raw} {done_count}/{len(dataset.problems)} "
                                f"batch_acc={correct_in_batch}/{done_count - (len(dataset.problems) - len(pending)):d} "
                                f"elapsed={now - arm_start:.1f}s",
                                flush=True,
                            )
                            last_log = now
                else:
                    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
                        futures = [pool.submit(_worker, p) for p in pending]
                        for fut in concurrent.futures.as_completed(futures):
                            rec = fut.result()
                            append_row(rec)
                            completed.add((arm.raw, rec["problem_id"]))
                            done_count += 1
                            correct_in_batch += int(rec["correct"])
                            now = time.perf_counter()
                            if now - last_log >= 15.0 or done_count == len(dataset.problems):
                                processed = done_count - (len(dataset.problems) - len(pending))
                                print(
                                    f"[PROG] arm={arm.raw} {done_count}/{len(dataset.problems)} "
                                    f"batch_acc={correct_in_batch}/{processed} ({100.0 * correct_in_batch / max(1, processed):.1f}%) "
                                    f"elapsed={now - arm_start:.1f}s",
                                    flush=True,
                                )
                                last_log = now

            arm_wall = time.perf_counter() - arm_start
            snap_after = raw_backend.snapshot() if hasattr(raw_backend, "snapshot") else None
            engine_slots = None
            engine_flops = None
            if snap_before is not None and snap_after is not None:
                engine_slots = int(
                    (snap_after.generation_forward_token_slots - snap_before.generation_forward_token_slots)
                    + (snap_after.score_forward_token_slots - snap_before.score_forward_token_slots)
                )
                engine_flops = int(
                    snap_after.estimated_dense_forward_flops - snap_before.estimated_dense_forward_flops
                )
            # Aggregate full arm metrics from the JSONL file (including resumed records).
            all_rows = [
                json.loads(ln)
                for ln in output_path.read_text(encoding="utf-8").split("\n")
                if ln.strip()
            ]
            arm_rows = [r for r in all_rows if r.get("kind") == "record" and r.get("arm") == arm.raw]
            # Deduplicate by problem_id keeping latest
            by_pid = {str(r["problem_id"]): r for r in arm_rows}
            vals = list(by_pid.values())
            n = len(vals)
            n_correct = sum(1 for r in vals if r["correct"])
            summary = {
                "kind": "arm_summary",
                "model": model_label or raw_backend.model_id,
                "dataset": dataset.name,
                "arm": arm.raw,
                "total": n,
                "correct": n_correct,
                "accuracy": round(n_correct / max(1, n), 6),
                "arm_wall_seconds": round(arm_wall, 3),
                "mean_problem_wall_seconds": round(sum(float(r["wall_seconds"]) for r in vals) / max(1, n), 4),
                "total_forward_token_slots": sum(int(r["forward_token_slots"]) for r in vals),
                "mean_forward_token_slots": round(sum(int(r["forward_token_slots"]) for r in vals) / max(1, n), 2),
                "total_flops": sum(int(r["flops"]) for r in vals),
                "engine_forward_token_slots": engine_slots,
                "engine_flops": engine_flops,
                "mean_generated_tokens": round(sum(int(r["generated_tokens"]) for r in vals) / max(1, n), 2),
            }
            append_row(summary)
            summaries[arm.raw] = summary
            print(
                f"[DONE] arm={arm.raw} acc={n_correct}/{n} ({100.0 * n_correct / max(1, n):.2f}%) "
                f"wall={arm_wall:.1f}s mean_slots={summary['mean_forward_token_slots']:.0f}",
                flush=True,
            )

    return summaries


def _smart_download_checkpoint(model_name: str) -> str:
    """Download checkpoint skipping duplicate .bin/.pt or training artifacts when safetensors exist."""
    if Path(model_name).is_dir():
        return model_name
    from huggingface_hub import HfApi, snapshot_download

    ignore = ["*.h5", "*.msgpack", "*.onnx", "*.gguf", "*.ot", "original/*", "*optimizer*", "*scheduler*"]
    try:
        files = HfApi().list_repo_files(model_name)
        if any(f.endswith(".safetensors") for f in files):
            ignore.extend(["*.bin", "*.pt", "*.pth"])
    except Exception:
        pass
    return str(snapshot_download(model_name, ignore_patterns=ignore))


def build_vllm_backend(
    model_name: str,
    *,
    need_beam: bool,
    max_model_len: int,
    gpu_memory_utilization: float,
    concurrency: int,
    seed: int,
    max_beams: int = 8,
    dtype: str = "bfloat16",
    trust_remote_code: bool = False,
) -> AsyncVLLMBackend:
    """Resolve checkpoint locally and initialize one persistent AsyncVLLMBackend."""
    local_path = _smart_download_checkpoint(model_name)

    engine_kwargs: dict[str, Any] = {"enable_chunked_prefill": True}
    if need_beam:
        engine_kwargs["max_logprobs"] = max(20, 2 * max_beams)

    max_num_seqs = max(64, concurrency * (max_beams if need_beam else 4))
    backend = AsyncVLLMBackend.from_pretrained(
        local_path,
        adapter_name_or_path=None,
        adapter_revision=None,
        revision=None,
        tokenizer_name_or_path=None,
        tokenizer_revision=None,
        tokenizer_kwargs=None,
        local_files_only=True,
        trust_remote_code=trust_remote_code,
        download_dir=None,
        dtype=dtype,
        tensor_parallel_size=1,
        data_parallel_size=1,
        gpu_memory_utilization=gpu_memory_utilization,
        max_model_len=max_model_len,
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=16384,
        quantization=None,
        enforce_eager=False,
        enable_prefix_caching=True,
        max_lora_rank=16,
        parameter_count=None,
        seed=seed,
        scoring_backend=None,
        engine_kwargs=engine_kwargs,
        token_penalty=None,
        enable_fused_logprobs=False,
        scalar_self_certainty=not need_beam,
        flat_logprobs=not need_beam,
        stream_interval=8,
        async_scheduling=True,
    )
    backend.configure_scheduler(
        SchedulerConfig(
            enabled=not need_beam,
            max_in_flight=max_num_seqs,
            max_prefill_tokens=32768,
            kv_high_watermark=0.92,
            aging_seconds=2.0,
            tail_prefill_tokens=8192,
            policy="fair_lpt",
        )
    )
    return backend


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-datasets", action="store_true", help="Download and self-test all 5 datasets then exit.")
    parser.add_argument("--verify-verifier", type=str, default=None, help="Load and self-test one neural verifier then exit.")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--arms", nargs="+", default=[])
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--data-dir", type=Path, default=Path("data/full_eval"))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--full-support", action="store_true", help="Set top_p=1.0, top_k=None.")
    parser.add_argument("--seed", type=int, default=20260808)
    parser.add_argument("--concurrency", type=int, default=24)
    parser.add_argument("--gpu-memory-utilization", type=float, default=None)
    parser.add_argument("--prompt-style", choices=("auto", "chat", "qwen_chatml", "plain"), default="auto")
    parser.add_argument("--thinking-mode", choices=("disabled", "enabled", "auto"), default="disabled")
    parser.add_argument("--system-prompt", type=str, default=None)
    parser.add_argument("--base-block-size", type=int, default=None)
    parser.add_argument("--verifier", type=str, default=None)
    parser.add_argument("--verifier-batch-size", type=int, default=8)
    parser.add_argument("--trust-remote-code", action="store_true")
    args = parser.parse_args(argv)

    if args.verify_datasets:
        res = verify_all_datasets(args.data_dir)
        print(json.dumps(res, indent=2), flush=True)
        return

    if args.verify_verifier:
        v = load_neural_verifier(args.verify_verifier, batch_size=args.verifier_batch_size)
        try:
            res = v.self_test()
            print(json.dumps(res, indent=2), flush=True)
            assert res["ordered"], f"verifier self-test failed: {res}"
        finally:
            v.close()
        return

    if not args.model or not args.dataset or not args.arms or args.output is None:
        parser.error("--model, --dataset, --arms, and --output are required")

    parsed_arms = [parse_arm(s) for s in args.arms]
    beam_arms = [a for a in parsed_arms if a.kind == "beam"]
    other_arms = [a for a in parsed_arms if a.kind != "beam"]
    if beam_arms and other_arms:
        raise ValueError("run beam arms in a separate invocation from scalar_self_certainty arms")

    need_beam = bool(beam_arms)
    need_verifier = args.verifier is not None and any(
        (a.reward == "neural") or (a.kind == "exp6_pool") for a in parsed_arms
    )
    gpu_util = args.gpu_memory_utilization
    if gpu_util is None:
        gpu_util = 0.55 if need_verifier else 0.85

    dataset_names = [d.strip() for d in args.dataset.split(",") if d.strip()]
    if len(dataset_names) > 1 and "{dataset}" not in str(args.output):
        raise ValueError("when --dataset has multiple comma-separated datasets, --output must contain '{dataset}'")

    verifier: BaseTextVerifier | None = None
    backend: AsyncVLLMBackend | None = None
    datasets_loaded: list[Dataset] = []
    try:
        max_beams = max((a.num_beams for a in beam_arms), default=8)
        backend = build_vllm_backend(
            args.model,
            need_beam=need_beam,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=gpu_util,
            concurrency=args.concurrency,
            seed=args.seed,
            max_beams=max_beams,
            trust_remote_code=args.trust_remote_code,
        )
        if need_verifier and args.verifier is not None:
            verifier = load_neural_verifier(args.verifier, batch_size=args.verifier_batch_size)
            st = verifier.self_test()
            print(f"[VERIFIER] {json.dumps(st)}", flush=True)

        top_p = 1.0 if args.full_support else args.top_p
        top_k = None if args.full_support else args.top_k
        all_summaries: dict[str, Any] = {}
        for ds_name in dataset_names:
            dataset = load_eval_dataset(ds_name, args.data_dir, limit=args.limit)
            datasets_loaded.append(dataset)
            out_path = Path(str(args.output).replace("{dataset}", dataset.name))
            summaries = run_suite_with_backend(
                raw_backend=backend,
                dataset=dataset,
                arms=parsed_arms,
                output_path=out_path,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=top_p,
                top_k=top_k,
                seed=args.seed,
                concurrency=args.concurrency,
                prompt_style=args.prompt_style,
                thinking_mode=args.thinking_mode,
                system_prompt=args.system_prompt,
                base_block_size=args.base_block_size,
                verifier=verifier,
                model_label=args.model,
            )
            all_summaries[dataset.name] = summaries
            dataset.close()
        print(json.dumps(all_summaries, indent=2), flush=True)
    finally:
        if verifier is not None:
            verifier.close()
        if backend is not None:
            backend.close()
        for ds in datasets_loaded:
            ds.close()
        release_accelerator_memory()


if __name__ == "__main__":
    main()
