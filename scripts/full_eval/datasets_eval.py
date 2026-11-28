"""Full-scale loaders and isolated graders for all five evaluation benchmarks.

Supported benchmarks:
- ``math500``: all 500 problems from ``HuggingFaceH4/MATH-500``, graded via Math-Verify.
- ``gsm8k``: all 1,319 problems from the official test split, graded on final number.
- ``gpqa_diamond``: all 198 multiple-choice science questions from ``fingertap/GPQA-Diamond``.
- ``humanevalplus``: all 164 coding problems from ``evalplus/humanevalplus``, graded in
  isolated Python subprocesses against the full official test suite.
- ``livecodebench``: 100 difficulty-stratified problems (25 easy / 30 medium / 45 hard)
  from ``livecodebench/code_generation_lite`` ``test6.jsonl``, graded in isolated
  Python subprocesses supporting both stdin/stdout and ``class Solution`` formats.
"""

from __future__ import annotations

import ast
import base64
import hashlib
import json
import math
import os
import pickle
import re
import subprocess
import sys
import tempfile
import zlib
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

from inference_scaling.datasets.base import Dataset, Grade, Problem, file_sha256
from inference_scaling.datasets.gsm8k import GSM8K
from inference_scaling.datasets.math500 import MATH500

LCB_REVISION = "0fe84c3912ea0c4d4a78037083943e8f0c4dd505"
LCB_SEED = 20261104

_BOXED_MC_RE = re.compile(
    r"\\boxed\s*\{\s*(?:\\(?:text|textbf|mathrm|mathbf)\s*\{\s*)?\(?([A-Da-d])\)?(?:\s*\})?(?:[.)\s][^}]*)?\s*\}"
)
_EXPLICIT_MC_RE = re.compile(
    r"(?:final\s+answer|correct\s+answer|answer\s+is|answer|option|choice)\s*(?:is|:|=)?\s*\*?\*?\s*\(?([A-Da-d])\)?(?:\b|\*)",
    flags=re.IGNORECASE,
)
_TAIL_MC_RE = re.compile(r"^\s*\*?\*?\(?([A-Da-d])\)?[.)]?\*?\*?\s*$")


def extract_mc_answer(text: str) -> str | None:
    """Extract a single multiple-choice letter A/B/C/D from a model completion."""
    if not text:
        return None
    boxed = _BOXED_MC_RE.findall(text)
    if boxed:
        return boxed[-1].upper()
    explicit = _EXPLICIT_MC_RE.findall(text)
    if explicit:
        return explicit[-1].upper()
    for line in reversed(text.splitlines()):
        stripped = line.strip()
        if not stripped:
            continue
        match = _TAIL_MC_RE.match(stripped)
        if match:
            return match.group(1).upper()
        break
    return None


def extract_code_block(text: str) -> str:
    """Extract Python code from the final fenced block, or fall back to raw code."""
    if not text:
        return ""
    lines = text.splitlines()
    fences = [idx for idx, line in enumerate(lines) if line.strip().startswith("```")]
    if len(fences) >= 2:
        return "\n".join(lines[fences[-2] + 1 : fences[-1]]).strip()
    if len(fences) == 1:
        # Handle truncated completion with an opening fence and no closing fence.
        return "\n".join(lines[fences[0] + 1 :]).strip()
    stripped = text.strip()
    if "def " in stripped or "class Solution" in stripped or "import " in stripped:
        return stripped
    return ""


def _lcb_rank(dataset: str, task_id: str) -> str:
    return hashlib.sha256(f"{LCB_SEED}:{dataset}:{task_id}".encode()).hexdigest()


def _format_lcb_prompt(row: dict[str, Any]) -> str:
    prompt = f"### Question:\n{row['question_content']}\n\n"
    if row.get("starter_code"):
        prompt += (
            "### Format: Use the following starter code to implement the solution "
            "and enclose your code within Python markdown fences.\n"
            f"```python\n{row['starter_code']}\n```\n\n"
        )
    else:
        prompt += (
            "### Format: Read inputs from stdin, solve the problem, and write the answer "
            "to stdout. Enclose your complete Python program within Python markdown fences.\n"
            "```python\n# YOUR CODE HERE\n```\n\n"
        )
    return prompt + "### Answer: (use the provided format with backticks)\n\n"


def _decode_lcb_tests(row: dict[str, Any]) -> tuple[list[dict[str, str]], str | None]:
    public = json.loads(row["public_test_cases"])
    raw_private = row["private_test_cases"]
    try:
        private = json.loads(raw_private)
    except json.JSONDecodeError:
        private = json.loads(pickle.loads(zlib.decompress(base64.b64decode(raw_private))))
    meta = json.loads(row["metadata"]) if isinstance(row.get("metadata"), str) else (row.get("metadata") or {})
    fn_name = meta.get("func_name")
    return list(public) + list(private), (str(fn_name) if fn_name else None)


def _extract_prompt_imports(raw_prompt: str) -> str:
    """Keep top-level imports and helper definitions preceding the target function."""
    lines = raw_prompt.splitlines()
    kept: list[str] = []
    for line in lines:
        if line.startswith(("import ", "from ")):
            kept.append(line)
    return "\n".join(kept)


def _prepare_humaneval_source(raw_prompt: str, entry_point: str, submitted: str) -> str:
    """Combine submitted code with prompt signature/imports when needed."""
    code = submitted.strip()
    if not code:
        return ""
    defines_entry = bool(re.search(rf"^\s*def\s+{re.escape(entry_point)}\s*\(", code, flags=re.MULTILINE))
    if defines_entry:
        imports = _extract_prompt_imports(raw_prompt)
        return f"{imports}\n\n{code}\n" if imports else f"{code}\n"
    # Continuation-only body: indent if top-level lines are unindented.
    first_nonempty = next((ln for ln in code.splitlines() if ln.strip()), "")
    if first_nonempty and not first_nonempty.startswith((" ", "\t")):
        body = "\n".join(("    " + ln if ln.strip() else "") for ln in code.splitlines())
    else:
        body = code
    return raw_prompt.rstrip() + "\n" + body + "\n"


def run_humaneval_check(
    raw_prompt: str,
    entry_point: str,
    test_code: str,
    submitted_code: str,
    *,
    timeout_seconds: float = 6.0,
) -> bool:
    """Execute one HumanEval/HumanEval+ submission inside an isolated subprocess."""
    program = _prepare_humaneval_source(raw_prompt, entry_point, submitted_code)
    if not program.strip():
        return False
    harness = (
        f"{program}\n\n"
        f"{test_code}\n\n"
        f"check({entry_point})\n"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".py", encoding="utf-8", delete=False) as handle:
        handle.write(harness)
        script_path = Path(handle.name)
    try:
        completed = subprocess.run(
            [sys.executable, "-I", str(script_path)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout_seconds,
            check=False,
        )
        return completed.returncode == 0
    except (subprocess.TimeoutExpired, OSError):
        return False
    finally:
        script_path.unlink(missing_ok=True)


_LCB_FUNC_RUNNER = r"""
import json, math, sys, types
from typing import *

code_path, tests_path, fn_name = sys.argv[1], sys.argv[2], sys.argv[3]
code = open(code_path, "r", encoding="utf-8").read()
tests = json.load(open(tests_path, "r", encoding="utf-8"))

ns = {"__name__": "__main__"}
exec(compile(code, code_path, "exec"), ns)

def _resolve():
    if "Solution" in ns and hasattr(ns["Solution"], fn_name):
        return getattr(ns["Solution"](), fn_name)
    if fn_name in ns and callable(ns[fn_name]):
        return ns[fn_name]
    raise AttributeError(f"missing callable {fn_name}")

def _close(a, b):
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(float(a), float(b), rel_tol=1e-5, abs_tol=1e-5)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_close(x, y) for x, y in zip(a, b))
    return a == b

fn = _resolve()
for idx, case in enumerate(tests):
    raw_lines = [ln for ln in case["input"].splitlines() if ln.strip() != ""]
    args = [json.loads(ln) for ln in raw_lines]
    expected = json.loads(case["output"])
    got = fn(*args)
    if isinstance(got, tuple):
        got = list(got)
    if not _close(got, expected):
        sys.exit(1)
sys.exit(0)
"""


def _normalize_stdout(text: str) -> list[str]:
    return [line.rstrip() for line in text.strip().splitlines() if line.strip() != ""]


def _stdout_matches(got: str, expected: str) -> bool:
    got_lines = _normalize_stdout(got)
    exp_lines = _normalize_stdout(expected)
    if got_lines == exp_lines:
        return True
    if len(got_lines) != len(exp_lines):
        return False
    for g_line, e_line in zip(got_lines, exp_lines, strict=True):
        g_toks, e_toks = g_line.split(), e_line.split()
        if len(g_toks) != len(e_toks):
            return False
        for gt, et in zip(g_toks, e_toks, strict=True):
            if gt == et:
                continue
            try:
                if math.isclose(float(gt), float(et), rel_tol=1e-5, abs_tol=1e-5):
                    continue
            except ValueError:
                pass
            return False
    return True


def run_lcb_check(
    tests: Sequence[dict[str, str]],
    fn_name: str | None,
    submitted_code: str,
    *,
    per_test_timeout: float = 4.0,
    total_timeout: float = 20.0,
) -> bool:
    """Execute one LiveCodeBench submission against all public + private tests."""
    code = submitted_code.strip()
    if not code or not tests:
        return False
    try:
        ast.parse(code)
    except SyntaxError:
        return False

    with tempfile.TemporaryDirectory(prefix="lcb_eval_") as tmpdir:
        tmp = Path(tmpdir)
        code_path = tmp / "solution.py"
        code_path.write_text(code + "\n", encoding="utf-8")

        if fn_name:
            tests_path = tmp / "tests.json"
            tests_path.write_text(json.dumps(list(tests)), encoding="utf-8")
            runner_path = tmp / "runner.py"
            runner_path.write_text(_LCB_FUNC_RUNNER, encoding="utf-8")
            try:
                completed = subprocess.run(
                    [sys.executable, "-I", str(runner_path), str(code_path), str(tests_path), fn_name],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=total_timeout,
                    check=False,
                )
                return completed.returncode == 0
            except (subprocess.TimeoutExpired, OSError):
                return False

        # Stdin/stdout competitive programming mode: run all tests inside one driver or per test.
        env = {k: v for k, v in os.environ.items() if k in {"PATH", "SYSTEMROOT", "TEMP", "TMP"}}
        for case in tests:
            try:
                completed = subprocess.run(
                    [sys.executable, "-I", str(code_path)],
                    input=str(case["input"]),
                    text=True,
                    capture_output=True,
                    timeout=per_test_timeout,
                    check=False,
                    env=env,
                )
            except (subprocess.TimeoutExpired, OSError):
                return False
            if completed.returncode != 0:
                return False
            if not _stdout_matches(completed.stdout, str(case["output"])):
                return False
        return True


class GPQADiamondDataset(Dataset):
    """All 198 questions from ``fingertap/GPQA-Diamond``."""

    name = "gpqa_diamond"

    def __init__(self, path: Path, *, limit: int | None = None) -> None:
        if not path.is_file():
            from datasets import load_dataset

            ds = load_dataset("fingertap/GPQA-Diamond", split="test")
            path.parent.mkdir(parents=True, exist_ok=True)
            rows = [{"id": f"gpqa/{i}", "question": str(r["question"]), "answer": str(r["answer"]).strip().upper()}
                    for i, r in enumerate(ds)]
            path.write_text("\n".join(json.dumps(r, ensure_ascii=True) for r in rows) + "\n", encoding="utf-8")
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]
        if limit is not None:
            rows = rows[:limit]
        problems = tuple(Problem(str(r["id"]), str(r["question"]), str(r["answer"]).strip().upper(), {}) for r in rows)
        settings = {
            "path": str(path),
            "prompt_template": (
                "{question}\n\n"
                "Solve the problem carefully step by step, and put the single letter of your "
                "final choice (A, B, C, or D) inside \\boxed{}, for example \\boxed{A}."
            ),
        }
        super().__init__(settings, problems, file_sha256(path))

    def answer(self, text: str) -> str | None:
        return extract_mc_answer(text)

    def same(self, left: Any, right: Any) -> bool:
        return bool(left is not None and left == right)

    def grade(self, text: str, problem: Problem) -> Grade:
        pred = self.answer(text)
        return Grade(pred, pred is not None, pred is not None and pred == problem.answer)


class HumanEvalPlusDataset(Dataset):
    """All 164 tasks from ``evalplus/humanevalplus``."""

    name = "humanevalplus"

    def __init__(self, path: Path, *, limit: int | None = None, timeout_seconds: float = 6.0) -> None:
        self._timeout_seconds = float(timeout_seconds)
        if not path.is_file():
            from datasets import load_dataset

            ds = load_dataset("evalplus/humanevalplus", split="test")
            path.parent.mkdir(parents=True, exist_ok=True)
            rows = [
                {
                    "task_id": str(r["task_id"]),
                    "prompt": str(r["prompt"]),
                    "canonical_solution": str(r["canonical_solution"]),
                    "entry_point": str(r["entry_point"]),
                    "test": str(r["test"]),
                }
                for r in ds
            ]
            path.write_text("\n".join(json.dumps(r, ensure_ascii=True) for r in rows) + "\n", encoding="utf-8")
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]
        if limit is not None:
            rows = rows[:limit]
        problems = tuple(
            Problem(
                id=str(r["task_id"]),
                question=(
                    "Implement the Python function described below. Return the complete function "
                    "and any required imports in a single fenced Python code block.\n\n"
                    f"```python\n{r['prompt']}\n```"
                ),
                answer=str(r["canonical_solution"]),
                metadata={
                    "raw_prompt": str(r["prompt"]),
                    "entry_point": str(r["entry_point"]),
                    "test": str(r["test"]),
                },
            )
            for r in rows
        )
        settings = {"path": str(path), "prompt_template": "{question}"}
        super().__init__(settings, problems, file_sha256(path))

    def answer(self, text: str) -> str | None:
        code = extract_code_block(text)
        return code if code else None

    def same(self, left: Any, right: Any) -> bool:
        return bool(left and left == right)

    def grade(self, text: str, problem: Problem) -> Grade:
        code = extract_code_block(text)
        if not code:
            return Grade(None, False, False)
        ok = run_humaneval_check(
            str(problem.metadata["raw_prompt"]),
            str(problem.metadata["entry_point"]),
            str(problem.metadata["test"]),
            code,
            timeout_seconds=self._timeout_seconds,
        )
        return Grade(code, True, ok)


class LiveCodeBenchDataset(Dataset):
    """100 difficulty-stratified problems (25 easy, 30 medium, 45 hard) from LiveCodeBench v6."""

    name = "livecodebench"

    def __init__(self, path: Path, *, limit: int | None = None) -> None:
        if not path.is_file():
            from huggingface_hub import hf_hub_download

            path.parent.mkdir(parents=True, exist_ok=True)
            raw_path = Path(
                hf_hub_download(
                    "livecodebench/code_generation_lite",
                    "test6.jsonl",
                    repo_type="dataset",
                    revision=LCB_REVISION,
                )
            )
            raw_rows = [json.loads(line) for line in raw_path.read_text(encoding="utf-8").split("\n") if line.strip()]
            buckets = {
                diff: sorted(
                    (r for r in raw_rows if r["difficulty"] == diff),
                    key=lambda r: _lcb_rank("lcb", str(r["question_id"])),
                )[:quota]
                for diff, quota in (("easy", 25), ("medium", 30), ("hard", 45))
            }
            pilot = [buckets[d][i] for i in range(2) for d in ("easy", "medium", "hard")]
            remaining = sorted(
                [r for d, items in buckets.items() for r in items[2:]],
                key=lambda r: _lcb_rank("lcb-order", str(r["question_id"])),
            )
            selected = pilot + remaining
            path.write_text("\n".join(json.dumps(r, ensure_ascii=True) for r in selected) + "\n", encoding="utf-8")

        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]
        if limit is not None:
            rows = rows[:limit]
        problems = []
        for r in rows:
            tests, fn_name = _decode_lcb_tests(r)
            problems.append(
                Problem(
                    id="lcb/" + str(r["question_id"]),
                    question=_format_lcb_prompt(r),
                    answer="",
                    metadata={
                        "question_id": str(r["question_id"]),
                        "difficulty": str(r["difficulty"]),
                        "platform": str(r.get("platform", "")),
                        "fn_name": fn_name,
                        "tests": tests,
                    },
                )
            )
        settings = {"path": str(path), "prompt_template": "{question}"}
        super().__init__(settings, tuple(problems), file_sha256(path))

    def answer(self, text: str) -> str | None:
        code = extract_code_block(text)
        return code if code else None

    def same(self, left: Any, right: Any) -> bool:
        return bool(left and left == right)

    def grade(self, text: str, problem: Problem) -> Grade:
        code = extract_code_block(text)
        if not code:
            return Grade(None, False, False)
        ok = run_lcb_check(
            problem.metadata["tests"],
            problem.metadata["fn_name"],
            code,
        )
        return Grade(code, True, ok)


class SafeMATH500(MATH500):
    """MATH-500 wrapper that treats pathological SymPy judge timeouts as unparseable/incorrect."""

    def answer(self, text: str) -> Any | None:
        try:
            return super().answer(text)
        except TimeoutError:
            return None

    def same(self, left: Any, right: Any) -> bool:
        try:
            return super().same(left, right)
        except TimeoutError:
            return False

    def grade(self, text: str, problem: Problem) -> Grade:
        try:
            return super().grade(text, problem)
        except TimeoutError:
            return Grade(None, False, False)


def load_eval_dataset(name: str, data_dir: Path, *, limit: int | None = None) -> Dataset:
    """Load any of the five full-scale evaluation datasets by canonical name."""
    key = name.strip().lower()
    data_dir = Path(data_dir)
    if key == "math500":
        settings = {
            "path": str(data_dir / "math500" / "test.jsonl"),
            "download": True,
            "source": {
                "repository": "HuggingFaceH4/MATH-500",
                "revision": "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
                "filename": "test.jsonl",
            },
            "selection": {
                "seed": 20260911,
                "minimum_level": 1,
                "excluded_ids": [],
                "skip": 0,
                "count": 500 if limit is None else int(limit),
            },
            "prompt_template": "{question}\nPlease reason step by step, and put your final answer within \\boxed{}.",
            "judge_timeout_seconds": 5,
        }
        return SafeMATH500(settings)
    if key == "gsm8k":
        settings = {
            "path": str(data_dir / "gsm8k" / "test.jsonl"),
            "download": True,
            "source": {
                "url": "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl",
                "sha256": "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14",
                "rows": 1319,
            },
            "selection": {"count": None if limit is None else int(limit), "seed": 20260808},
            "prompt_template": (
                "{question}\n\nSolve the problem step by step. End your response with exactly "
                "`#### <number>`, where <number> is the final numeric answer."
            ),
        }
        return GSM8K(settings)
    if key in {"gpqa", "gpqa_diamond"}:
        return GPQADiamondDataset(data_dir / "gpqa_diamond" / "test.jsonl", limit=limit)
    if key in {"humaneval", "humanevalplus"}:
        return HumanEvalPlusDataset(data_dir / "humanevalplus" / "test.jsonl", limit=limit)
    if key in {"lcb", "livecodebench"}:
        return LiveCodeBenchDataset(data_dir / "livecodebench" / "selected100.jsonl", limit=limit)
    raise ValueError(f"unknown dataset {name!r}; expected math500|gsm8k|gpqa_diamond|humanevalplus|livecodebench")


def verify_all_datasets(data_dir: Path) -> dict[str, Any]:
    """Download/cache all five benchmarks and verify positive & negative grading controls."""
    summary: dict[str, Any] = {}
    for name in ("math500", "gsm8k", "gpqa_diamond", "humanevalplus", "livecodebench"):
        ds = load_eval_dataset(name, data_dir)
        try:
            p0 = ds.problems[0]
            if name == "humanevalplus":
                good = ds.grade(f"```python\n{p0.metadata['raw_prompt']}{p0.answer}\n```", p0).correct
                bad = ds.grade(f"```python\ndef {p0.metadata['entry_point']}(*a, **kw):\n    return None\n```", p0).correct
            elif name == "livecodebench":
                stdin_tests = [{"input": "2 3\n", "output": "5\n"}, {"input": "10 -4\n", "output": "6\n"}]
                func_tests = [{"input": "[1, 2, 3]\n", "output": "6"}, {"input": "[10]\n", "output": "10"}]
                good = (
                    run_lcb_check(stdin_tests, None, "a, b = map(int, input().split())\nprint(a + b)")
                    and run_lcb_check(func_tests, "sumVals", "class Solution:\n    def sumVals(self, x):\n        return sum(x)")
                )
                bad = (
                    run_lcb_check(stdin_tests, None, "print(0)")
                    or run_lcb_check(func_tests, "sumVals", "class Solution:\n    def sumVals(self, x):\n        return -1")
                )
                diffs = dict(Counter(p.metadata["difficulty"] for p in ds.problems))
                summary[name] = {"count": len(ds.problems), "difficulties": diffs, "good": good, "bad_rejected": not bad}
                assert good and not bad, f"self-test failed for {name}"
                continue
            elif name == "gpqa_diamond":
                good = ds.grade(f"Therefore the answer is \\boxed{{{p0.answer}}}.", p0).correct
                wrong_letter = "B" if p0.answer != "B" else "A"
                bad = ds.grade(f"Therefore the answer is \\boxed{{{wrong_letter}}}.", p0).correct
            elif name == "gsm8k":
                good = ds.grade(f"Step by step...\n#### {p0.answer}", p0).correct
                bad = ds.grade("Step by step...\n#### -99999999", p0).correct
            else:
                good = ds.grade(f"Final answer: \\boxed{{{p0.answer}}}", p0).correct
                bad = ds.grade("Final answer: \\boxed{-99999999}", p0).correct
            assert good and not bad, f"self-test failed for {name}: good={good}, bad={bad}"
            summary[name] = {"count": len(ds.problems), "good": good, "bad_rejected": not bad}
        finally:
            ds.close()
    return summary


__all__ = [
    "GPQADiamondDataset",
    "HumanEvalPlusDataset",
    "LiveCodeBenchDataset",
    "extract_code_block",
    "extract_mc_answer",
    "load_eval_dataset",
    "run_humaneval_check",
    "run_lcb_check",
    "verify_all_datasets",
]
