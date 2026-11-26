"""Benchmark tasks, prompts, synthetic generators, and verifiable reward functions."""

import ast
import csv
import operator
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
Fill empty cells row by row so each row, column, and 2x2 box has 1-4 once:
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
Your step-by-step solving process
</reasoning>
<answer>
[16-character solution string with digits 1-4 only, no spaces or separators]
</answer>

Now, solve the following Sudoku puzzle: {puzzle}"""

COUNTDOWN_PROMPT_TEMPLATE = (
    "Respond in the following format:\n"
    "<reasoning>\n"
    "...\n"
    "</reasoning>\n"
    "<answer>\n"
    "...\n"
    "</answer>\n"
    "Using only the numbers {nums}, create an arithmetic expression that evaluates to exactly {target}. "
    "You must use all numbers from the list, and each number must be used exactly once. "
    "You may use +, -, *, and / as needed. "
    "After reasoning, put ONLY your final expression inside <answer></answer> tags "
    "(no '=' sign and no target number).\n"
    "Example for [2, 3, 4] -> 5:\n<answer>\n2*4-3\n</answer>"
)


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
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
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
    """Score 4x4 Sudoku completion with smooth format + cell-accuracy reward."""
    raw = extract_answer_tag(completion)
    if raw is None:
        return 0.0, False

    digits = "".join(ch for ch in raw if ch.isdigit())
    if not digits:
        return 0.02, False

    puzzle = metadata["puzzle"]
    solution = metadata["solution"]
    padded = (digits + "0" * 16)[:16]

    given_indices = [i for i, ch in enumerate(puzzle) if ch != "0"]
    empty_indices = [i for i, ch in enumerate(puzzle) if ch == "0"]
    if not empty_indices:
        return 0.0, False

    given_acc = (
        sum(1 for i in given_indices if padded[i] == puzzle[i]) / float(len(given_indices))
        if given_indices
        else 1.0
    )
    empty_acc = sum(1 for i in empty_indices if padded[i] == solution[i]) / float(len(empty_indices))
    valid_grid = len(digits) == 16 and set(digits).issubset({"1", "2", "3", "4"})

    # Gate empty-cell reward on preserving all given clues to prevent 1-shot copying hacks
    if not valid_grid or given_acc < 1.0:
        return (0.05 if valid_grid else 0.02) * given_acc, False

    return 0.10 + 0.90 * empty_acc, (digits == solution)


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
    return TaskSample(
        prompt=[
            {
                "role": "user",
                "content": COUNTDOWN_PROMPT_TEMPLATE.format(nums=nums, target=target),
            }
        ],
        metadata={"nums": [int(n) for n in nums], "target": int(target)},
    )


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
    """Score Countdown completion: 1.0 exact, 0.15 valid nums expr, 0.05 <answer> tag, else 0.0."""
    raw = extract_answer_tag(completion)
    if raw is None:
        return 0.0, False

    expr = raw.strip().splitlines()[-1].strip() if raw.strip() else ""
    val = safe_eval_countdown(expr, metadata["nums"])
    if val is None:
        return 0.05, False

    if abs(val - float(metadata["target"])) < 1e-5:
        return 1.0, True
    return 0.15, False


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
        count = num_samples if num_samples is not None else (2000 if split == "train" else 200)
        offset_seed = seed if split == "train" else seed + 100_000
        return generate_sudoku_samples(count, seed=offset_seed)

    if name == "countdown":
        try:
            from datasets import load_dataset

            ds = load_dataset("Jiayi-Pan/Countdown-Tasks-3to4", split="train")
            ds = ds.filter(lambda x: len(x["nums"]) == 3)
            ds = ds.shuffle(seed=seed)
            if split == "train":
                total = num_samples if num_samples is not None else 2000
                subset = ds.select(range(min(total, len(ds))))
            else:
                total = num_samples if num_samples is not None else 200
                start = max(0, len(ds) - total)
                subset = ds.select(range(start, len(ds)))
            return [_make_countdown_sample(row["nums"], row["target"]) for row in subset]
        except Exception:
            count = num_samples if num_samples is not None else (2000 if split == "train" else 200)
            offset_seed = seed if split == "train" else seed + 100_000
            return generate_countdown_samples(count, seed=offset_seed)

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
