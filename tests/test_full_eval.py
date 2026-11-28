"""CPU unit tests for the full-scale GPU evaluation harness and figure utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from tabular import TabularAutoregressiveBackend

from inference_scaling.datasets.base import Dataset, Grade, Problem
from scripts.full_eval.datasets_eval import (
    extract_code_block,
    extract_mc_answer,
    run_humaneval_check,
    run_lcb_check,
)
from scripts.full_eval.neural_verifiers import MockTextVerifier, make_neural_token_reward
from scripts.full_eval.plot_figures import compute_auroc, load_jsonl_records
from scripts.full_eval.run_full_suite import parse_arm, run_suite_with_backend


class _ToyTokenizer:
    eos_token_id = 0
    chat_template = None


class _ToyBackend(TabularAutoregressiveBackend):
    parameter_count = 1000
    tokenizer = _ToyTokenizer()
    _VOCAB = ("<eos>", "A", "B", "C")

    def __init__(self) -> None:
        super().__init__(
            {
                (1,): [0.1, 0.45, 0.25, 0.2],
                (2,): [0.1, 0.2, 0.45, 0.25],
            },
            fallback=[0.2, 0.3, 0.3, 0.2],
            model_id="toy-ar",
        )

    def encode(self, text: str, *, add_special_tokens: bool = True) -> tuple[int, ...]:
        del add_special_tokens
        return (1,) if "1 + 1" in text else (2,)

    def decode(self, tokens: tuple[int, ...], *, skip_special_tokens: bool = True) -> str:
        return "".join(
            self._VOCAB[t]
            for t in tokens
            if not (skip_special_tokens and t == 0)
        )


class _ToyDataset(Dataset):
    name = "toy"

    def __init__(self) -> None:
        problems = (
            Problem("p0", "Compute 1 + 1", "A"),
            Problem("p1", "Compute 2 + 2", "B"),
        )
        super().__init__({"path": "toy", "prompt_template": "{question}"}, problems, "0" * 64)

    def answer(self, text: str) -> str | None:
        return text.strip()[:1] if text.strip() else None

    def same(self, left: Any, right: Any) -> bool:
        return left == right

    def grade(self, text: str, problem: Problem) -> Grade:
        ans = self.answer(text)
        return Grade(ans, ans is not None, ans == problem.answer)


def _toy_backend() -> _ToyBackend:
    return _ToyBackend()


def test_extract_mc_answer_formats() -> None:
    assert extract_mc_answer("Reasoning...\nTherefore \\boxed{C}.") == "C"
    assert extract_mc_answer("We get \\boxed{\\text{b}} as final.") == "B"
    assert extract_mc_answer("The correct answer is (D).") == "D"
    assert extract_mc_answer("Checking...\n(A)") == "A"
    assert extract_mc_answer("No clear choice here.") is None


def test_extract_code_and_graders() -> None:
    resp = "Thinking...\n```python\ndef add(a, b):\n    return a + b\n```\n"
    assert "return a + b" in extract_code_block(resp)

    raw_prompt = "def add_nums(a: int, b: int) -> int:\n    \"\"\"Return sum.\"\"\"\n"
    test_code = "def check(candidate):\n    assert candidate(2, 3) == 5\n    assert candidate(-1, 1) == 0\n"
    assert run_humaneval_check(raw_prompt, "add_nums", test_code, "def add_nums(a, b):\n    return a + b")
    assert run_humaneval_check(raw_prompt, "add_nums", test_code, "return a + b")
    assert not run_humaneval_check(raw_prompt, "add_nums", test_code, "def add_nums(a, b):\n    return a - b")

    stdin_tests = [{"input": "3 4\n", "output": "7\n"}, {"input": "10 -2\n", "output": "8\n"}]
    assert run_lcb_check(stdin_tests, None, "a, b = map(int, input().split())\nprint(a + b)")
    assert not run_lcb_check(stdin_tests, None, "print(999)")

    func_tests = [{"input": "[2, 5]\n", "output": "7"}]
    assert run_lcb_check(func_tests, "total", "class Solution:\n    def total(self, xs):\n        return sum(xs)")
    assert not run_lcb_check(func_tests, "total", "class Solution:\n    def total(self, xs):\n        return 0")


def test_parse_arm_specs() -> None:
    assert parse_arm("base").kind == "base"
    assert parse_arm("beam:4").num_beams == 4
    bon = parse_arm("bon:8:neural")
    assert bon.kind == "bon" and bon.samples == 8 and bon.reward == "neural"
    is_spec = parse_arm("is:8:2:4:consilience")
    assert (is_spec.m, is_spec.k, is_spec.s, is_spec.reward) == (8, 2, 4, "consilience")
    mh = parse_arm("mh_power:4.0:256:3")
    assert (mh.alpha, mh.block_size, mh.steps_per_block) == (4.0, 256, 3)
    with pytest.raises(ValueError):
        parse_arm("is:8:2:4:invalid_reward")


def test_neural_reward_memoization() -> None:
    verifier = MockTextVerifier(lambda _q, resp: float(len(resp)))
    reward = make_neural_token_reward(verifier, "Q", lambda toks: "x" * len(toks))
    s1 = reward.batch((1,), [(1, 2), (1, 2), (1, 2, 3)])
    assert s1 == [2.0, 2.0, 3.0]
    assert verifier.calls == 2
    s2 = reward.batch((1,), [(1, 2)])
    assert s2 == [2.0]
    assert verifier.calls == 2


def test_end_to_end_suite_and_resume(tmp_path: Path) -> None:
    backend = _toy_backend()
    dataset = _ToyDataset()
    verifier = MockTextVerifier(lambda _q, resp: 1.0 if "A" in resp else 0.1)
    out_file = tmp_path / "suite.jsonl"
    arms = [
        parse_arm("base"),
        parse_arm("bon:4:neural"),
        parse_arm("is:4:2:2:neural"),
        parse_arm("is:4:2:4:consilience"),
        parse_arm("mh_power:2.0:4:2"),
        parse_arm("exp6_pool:4"),
    ]
    summaries = run_suite_with_backend(
        raw_backend=backend,
        dataset=dataset,
        arms=arms,
        output_path=out_file,
        max_new_tokens=6,
        temperature=1.0,
        top_p=1.0,
        top_k=None,
        seed=42,
        concurrency=1,
        prompt_style="plain",
        base_block_size=2,
        verifier=verifier,
        model_label="toy-ar",
    )
    assert set(summaries.keys()) == {a.raw for a in arms}
    for s in summaries.values():
        assert s["total"] == 2

    # Resuming on the exact same output file must skip already-completed records (0 new records).
    lines_before = len(out_file.read_text(encoding="utf-8").splitlines())
    run_suite_with_backend(
        raw_backend=backend,
        dataset=dataset,
        arms=arms,
        output_path=out_file,
        max_new_tokens=6,
        temperature=1.0,
        top_p=1.0,
        top_k=None,
        seed=42,
        concurrency=1,
        prompt_style="plain",
        base_block_size=2,
        verifier=verifier,
        model_label="toy-ar",
    )
    recs, parsed_summaries = load_jsonl_records(out_file)
    assert len(recs) == 2 * len(arms)
    assert len(parsed_summaries) == len(arms)
    # Only arm_summary lines added on resume, zero duplicate record lines
    all_rows = [json.loads(ln) for ln in out_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert sum(1 for r in all_rows if r["kind"] == "record") == 2 * len(arms)
    assert len(all_rows) >= lines_before


def test_auroc_exact() -> None:
    assert compute_auroc([0.1, 0.2, 0.8, 0.9], [False, False, True, True]) == pytest.approx(1.0)
    assert compute_auroc([0.9, 0.8, 0.2, 0.1], [False, False, True, True]) == pytest.approx(0.0)
    assert compute_auroc([0.5, 0.5, 0.5, 0.5], [False, True, False, True]) == pytest.approx(0.5)


def test_batched_beam_early_stopping(tmp_path: Path) -> None:
    class _FakeLogprob:
        def __init__(self, lp: float) -> None:
            self.logprob = lp

    class _FakeOut:
        def __init__(self, lps: dict[int, float]) -> None:
            self.logprobs = [{k: _FakeLogprob(v) for k, v in lps.items()}]

    class _FakeBeamBackend:
        model_id = "fake-beam"
        parameter_count = 1000
        tokenizer = _ToyTokenizer()
        _VOCAB = ("<eos>", "A", "B", "C")

        def __init__(self) -> None:
            self.generate_calls = 0

        def encode(self, text: str, *, add_special_tokens: bool = True) -> tuple[int, ...]:
            del add_special_tokens
            return (1,) if "1 + 1" in text else (2,)

        def decode(self, tokens: tuple[int, ...], *, skip_special_tokens: bool = True) -> str:
            return "".join(self._VOCAB[t] for t in tokens if not (skip_special_tokens and t == 0))

        def _model_prefix(self, prefix: tuple[int, ...]) -> tuple[int, ...]:
            return tuple(prefix)

        def _prompt(self, tokens: tuple[int, ...]) -> tuple[int, ...]:
            return tuple(tokens)

        def _logit_bias(self) -> None:
            return None

        def _sampling_params_factory(self, **kwargs: Any) -> dict[str, Any]:
            return kwargs

        def _completion(self, out: _FakeOut) -> _FakeOut:
            return out

        def _generate(self, prompts: list[tuple[int, ...]], _params: Any) -> list[_FakeOut]:
            self.generate_calls += 1
            outs = []
            for p in prompts:
                if len(p) == 1:
                    # Step 1: pick "A" for prompt (1,) and "B" for prompt (2,)
                    outs.append(_FakeOut({1: -0.1, 2: -1.2} if p[0] == 1 else {2: -0.1, 1: -1.2}))
                else:
                    # Step 2: both beams emit EOS (token 0) -> early stop at step 2 instead of max_new_tokens=20!
                    outs.append(_FakeOut({0: -0.05, 3: -2.0}))
            return outs

    backend = _FakeBeamBackend()
    out_file = tmp_path / "beam.jsonl"
    summaries = run_suite_with_backend(
        raw_backend=backend,
        dataset=_ToyDataset(),
        arms=[parse_arm("beam:2")],
        output_path=out_file,
        max_new_tokens=20,
        temperature=0.7,
        top_p=0.95,
        top_k=20,
        seed=42,
        concurrency=4,
        prompt_style="plain",
        model_label="fake-beam",
    )
    assert summaries["beam:2"]["accuracy"] == pytest.approx(1.0)
    # Early stopping must terminate in 2 batched _generate calls, NOT 20!
    assert backend.generate_calls == 2
