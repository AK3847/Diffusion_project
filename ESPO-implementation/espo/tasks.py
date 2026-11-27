"""Benchmark tasks, prompts, synthetic generators, and verifiable reward functions."""

import ast
import csv
import json
import operator
import os
import random
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Optional

SUDOKU_PROMPT_TEMPLATE = """Solve this 4x4 Sudoku puzzle (16 digits, '0' = empty cell).
Rules: each row, column, and 2x2 box must contain digits 1-4 exactly once.

Example:
Puzzle: 0401002010030310
<reasoning>
2 4 | 3 1
3 1 | 2 4
----+----
1 2 | 4 3
4 3 | 1 2
</reasoning>
<answer>
2431312412434312
</answer>

Respond in this exact format:
<reasoning>
[4x4 solved grid]
</reasoning>
<answer>
[16-character solution string with digits 1-4 only, no spaces]
</answer>

Now, solve the following Sudoku puzzle: {puzzle}"""

SUDOKU_DATA_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "sudoku_4x4_unique.csv"
)

# Countdown prompt copied verbatim from the ESPO repo (ESPO/espo/data_utils.py and
# ESPO/eval/data_utils.py): REASONING_SYSTEM_PROMPT + task text, as one user turn.
REASONING_SYSTEM_PROMPT = """
Respond in the following format:
<reasoning>
...
</reasoning>
<answer>
...
</answer>
"""

COUNTDOWN_PROMPT_TEMPLATE = (
    "{system_prompt}\nUsing only the numbers {nums}, create an arithmetic expression that evaluates to "
    "exactly {target}. You must use all numbers from the list, and each number must be used exactly once. "
    "You may use the operations +, -, *, and / as needed. After reasoning, provide only your final "
    "expression inside <answer></answer> tags without including an equals sign or the target number. "
    "For example, if the numbers are [2, 3, 4] and the target is 5, a valid answer is: <answer>\n2*4-3\n</answer>"
)

# Countdown data used by the ESPO paper.
COUNTDOWN_HF_DATASET = "Jiayi-Pan/Countdown-Tasks-3to4"  # training (3-number subset)
COUNTDOWN_TEST_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "countdown_cd3_test.jsonl"
)  # 256-problem test set, copied from ESPO/dataset/countdown_cd3_test.jsonl


@dataclass
class TaskSample:
    """Single prompt and ground-truth metadata for training or evaluation."""

    prompt: list[dict[str, str]]
    metadata: dict[str, Any]


# ---------------------------------------------------------------------------
# 4x4 Sudoku
# ---------------------------------------------------------------------------


def _make_sudoku_sample(puzzle: str, solution: str) -> TaskSample:
    return TaskSample(
        prompt=[{"role": "user", "content": SUDOKU_PROMPT_TEMPLATE.format(puzzle=puzzle)}],
        metadata={"puzzle": puzzle, "solution": solution},
    )


def generate_sudoku_samples(
    num_samples: int,
    seed: int = 42,
    min_holes: int = 6,
    max_holes: int = 10,
) -> list[TaskSample]:
    """Generate random valid 4x4 Sudoku puzzles with randomized grid permutations."""
    rng = random.Random(seed)
    base_grid = [
        [1, 2, 3, 4],
        [3, 4, 1, 2],
        [2, 1, 4, 3],
        [4, 3, 2, 1],
    ]
    samples: list[TaskSample] = []

    for _ in range(num_samples):
        digits = [1, 2, 3, 4]
        rng.shuffle(digits)
        digit_map = {i + 1: digits[i] for i in range(4)}

        row_groups = [[0, 1], [2, 3]]
        col_groups = [[0, 1], [2, 3]]
        rng.shuffle(row_groups)
        rng.shuffle(col_groups)
        rows = [r for grp in row_groups for r in rng.sample(grp, len(grp))]
        cols = [c for grp in col_groups for c in rng.sample(grp, len(grp))]

        solved = [str(digit_map[base_grid[r][c]]) for r in rows for c in cols]
        solution_str = "".join(solved)

        num_holes = rng.randint(min_holes, max_holes)
        hole_indices = set(rng.sample(range(16), num_holes))
        puzzle_str = "".join("0" if idx in hole_indices else ch for idx, ch in enumerate(solution_str))
        samples.append(_make_sudoku_sample(puzzle_str, solution_str))

    return samples


def load_sudoku_csv(csv_path: str, limit: Optional[int] = None) -> list[TaskSample]:
    """Load 4x4 Sudoku puzzles from a CSV with 'Puzzle' and 'Solution' columns."""
    samples: list[TaskSample] = []
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            samples.append(_make_sudoku_sample(row["Puzzle"].strip(), row["Solution"].strip()))
            if limit is not None and len(samples) >= limit:
                break
    return samples


def extract_answer_tag(text: str) -> Optional[str]:
    matches = re.findall(r"<answer>(.*?)</answer>", text, re.DOTALL)
    return matches[-1].strip() if matches else None


def score_sudoku(completion: str, metadata: dict[str, Any]) -> tuple[float, bool]:
    """Score 4x4 Sudoku completion using ESPO's empty-cell accuracy reward."""
    raw = extract_answer_tag(completion)
    if raw is None:
        return 0.0, False

    digits = "".join(ch for ch in raw if ch.isdigit())
    if not digits:
        return 0.0, False

    if len(digits) < 16:
        digits = digits + "0" * (16 - len(digits))
    elif len(digits) > 16:
        digits = digits[:16]

    puzzle = metadata["puzzle"]
    solution = metadata["solution"]
    empty_indices = [i for i, ch in enumerate(puzzle) if ch == "0"]
    if not empty_indices:
        return 0.0, False

    correct_cells = sum(1 for i in empty_indices if digits[i] == solution[i])
    return correct_cells / float(len(empty_indices)), (digits == solution)


# ---------------------------------------------------------------------------
# Countdown
# ---------------------------------------------------------------------------

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _safe_eval_ast(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _safe_eval_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return float(_UNARY_OPS[type(node.op)](_safe_eval_ast(node.operand)))
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _safe_eval_ast(node.left)
        right = _safe_eval_ast(node.right)
        if isinstance(node.op, ast.Div) and abs(right) < 1e-12:
            raise ZeroDivisionError("Division by zero")
        return float(_BIN_OPS[type(node.op)](left, right))
    raise ValueError(f"Disallowed AST node: {type(node).__name__}")


def safe_eval_countdown(expr: str, allowed_numbers: list[int]) -> Optional[float]:
    """Safely evaluate an arithmetic expression and verify exact multiset of numbers."""
    if not expr or not re.fullmatch(r"[0-9+\-*/().\s]+", expr):
        return None
    used_numbers = [int(tok) for tok in re.findall(r"\d+", expr)]
    if Counter(used_numbers) != Counter(int(n) for n in allowed_numbers):
        return None
    try:
        tree = ast.parse(expr.strip(), mode="eval")
        return _safe_eval_ast(tree)
    except Exception:
        return None


def _make_countdown_sample(nums: list[int], target: int) -> TaskSample:
    nums = [int(n) for n in nums]
    return TaskSample(
        prompt=[
            {
                "role": "user",
                "content": COUNTDOWN_PROMPT_TEMPLATE.format(
                    system_prompt=REASONING_SYSTEM_PROMPT, nums=nums, target=int(target)
                ),
            }
        ],
        metadata={"nums": nums, "target": int(target)},
    )


def load_countdown_train(num_samples: Optional[int] = None, seed: int = 42) -> list[TaskSample]:
    """ESPO training set: Jiayi-Pan/Countdown-Tasks-3to4 (train split), 3-number problems only."""
    from datasets import load_dataset

    ds = load_dataset(COUNTDOWN_HF_DATASET, split="train")
    ds = ds.filter(lambda x: len(x["nums"]) == 3)
    if num_samples is not None:
        ds = ds.shuffle(seed=seed).select(range(min(num_samples, len(ds))))
    return [_make_countdown_sample(row["nums"], row["target"]) for row in ds]


def load_countdown_test(path: Optional[str] = None, num_samples: Optional[int] = None) -> list[TaskSample]:
    """ESPO test set: 256 3-number problems ({"input": "a,b,c", "output": "target"} per line)."""
    path = path or COUNTDOWN_TEST_PATH
    samples: list[TaskSample] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            nums = [int(n) for n in row["input"].split(",")]
            samples.append(_make_countdown_sample(nums, int(row["output"])))
    return samples[:num_samples] if num_samples is not None else samples


def generate_countdown_samples(num_samples: int, seed: int = 42) -> list[TaskSample]:
    """Generate synthetic 3-number Countdown problems guaranteed to have an integer target."""
    rng = random.Random(seed)
    samples: list[TaskSample] = []

    while len(samples) < num_samples:
        nums = [rng.randint(1, 99) for _ in range(3)]
        a, b, c = nums
        op1 = rng.choice(["+", "-", "*"])
        op2 = rng.choice(["+", "-", "*"])
        expr = f"({a} {op1} {b}) {op2} {c}"
        val = safe_eval_countdown(expr, nums)
        if val is not None and 1 <= val <= 999 and abs(val - round(val)) < 1e-9:
            samples.append(_make_countdown_sample(nums, int(round(val))))

    return samples


def score_countdown(completion: str, metadata: dict[str, Any]) -> tuple[float, bool]:
    """ESPO's Countdown reward (ESPO/espo/rewards.py::compute_score).

    1.0 if the expression uses each number exactly once and hits the target,
    0.1 (format score) if an <answer> tag exists but the expression is invalid or wrong,
    0.0 if there is no <answer> tag.
    """
    raw = extract_answer_tag(completion)
    if raw is None:
        return 0.0, False

    val = safe_eval_countdown(raw.strip(), metadata["nums"])
    if val is not None and abs(val - float(metadata["target"])) < 1e-5:
        return 1.0, True
    return 0.1, False


# ---------------------------------------------------------------------------
# GSM8K
# ---------------------------------------------------------------------------


def extract_boxed_answer(text: str) -> Optional[str]:
    """Extract the last \\boxed{...} content (supports nested braces), or fallback to ####."""
    idx = text.rfind("\\boxed{")
    if idx != -1:
        depth = 0
        start = idx + len("\\boxed{")
        for pos in range(start, len(text)):
            if text[pos] == "{":
                depth += 1
            elif text[pos] == "}":
                if depth == 0:
                    return text[start:pos].strip()
                depth -= 1

    hash_match = re.findall(r"####\s*([^\n]+)", text)
    if hash_match:
        return hash_match[-1].strip()

    num_match = re.findall(r"-?\d[\d,]*\.?\d*", text)
    return num_match[-1] if num_match else None


def _normalize_number(ans: Optional[str]) -> Optional[float]:
    if ans is None:
        return None
    cleaned = ans.replace(",", "").replace("$", "").strip()
    cleaned = re.sub(r"\\text\{([^}]*)\}", r"\1", cleaned).strip()
    try:
        return float(cleaned)
    except ValueError:
        nums = re.findall(r"-?\d+\.?\d*", cleaned)
        if nums:
            try:
                return float(nums[-1])
            except ValueError:
                return None
    return None


def score_gsm8k(completion: str, metadata: dict[str, Any]) -> tuple[float, bool]:
    pred = _normalize_number(extract_boxed_answer(completion))
    gold = _normalize_number(metadata["answer"])
    if pred is not None and gold is not None and abs(pred - gold) < 1e-5:
        return 1.0, True
    return 0.0, False


# ---------------------------------------------------------------------------
# Unified task loader & scorer
# ---------------------------------------------------------------------------


def load_task(
    name: str,
    split: str = "train",
    num_samples: Optional[int] = None,
    seed: int = 42,
    data_path: Optional[str] = None,
) -> list[TaskSample]:
    """Load dataset samples for 'sudoku', 'countdown', or 'gsm8k'."""
    name = name.lower()

    if name == "sudoku":
        if data_path is not None:
            return load_sudoku_csv(data_path, limit=num_samples)
        if os.path.exists(SUDOKU_DATA_PATH):
            all_samples = load_sudoku_csv(SUDOKU_DATA_PATH)
            train_slice = all_samples[:2000]
            test_slice = all_samples[2000:]
            chosen = train_slice if split == "train" else (test_slice or train_slice)
            return chosen[:num_samples] if num_samples is not None else chosen
        count = num_samples if num_samples is not None else (2000 if split == "train" else 200)
        offset_seed = seed if split == "train" else seed + 100_000
        return generate_sudoku_samples(count, seed=offset_seed)

    if name == "countdown":
        if split == "train":
            return load_countdown_train(num_samples=num_samples, seed=seed)
        return load_countdown_test(path=data_path, num_samples=num_samples)

    if name == "gsm8k":
        from datasets import load_dataset

        hf_split = "train" if split == "train" else "test"
        ds = load_dataset("openai/gsm8k", "main", split=hf_split)
        if num_samples is not None:
            ds = ds.select(range(min(num_samples, len(ds))))
        samples: list[TaskSample] = []
        for row in ds:
            gold = row["answer"].split("####")[-1].strip()
            samples.append(
                TaskSample(
                    prompt=[
                        {
                            "role": "user",
                            "content": f"{row['question']}\nPlease reason step by step, and put your final answer within \\boxed{{}}.",
                        }
                    ],
                    metadata={"answer": gold},
                )
            )
        return samples

    raise ValueError(f"Unknown task '{name}'. Expected 'sudoku', 'countdown', or 'gsm8k'.")


def score_completion(task_name: str, completion: str, metadata: dict[str, Any]) -> tuple[float, bool]:
    """Return (reward, is_correct) for a model completion on the given task."""
    name = task_name.lower()
    if name == "sudoku":
        return score_sudoku(completion, metadata)
    if name == "countdown":
        return score_countdown(completion, metadata)
    if name == "gsm8k":
        return score_gsm8k(completion, metadata)
    raise ValueError(f"Unknown task '{task_name}'.")
