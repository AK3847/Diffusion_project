"""Cold-start block-diffusion SFT warmup on Countdown (train split only) before ESPO/CMPO."""

import argparse
from fractions import Fraction
import itertools
import json
import os
import random
from typing import Optional

import numpy as np
import torch
from tqdm import tqdm

from espo import estimate_elbo, load_mdlm
from espo.diffusion import get_stop_token_ids
from espo.tasks import TaskSample, load_task, safe_eval_countdown
from evaluate import evaluate_length


def _apply_frac(a: Fraction, b: Fraction, op: str) -> Optional[Fraction]:
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op == "*":
        return a * b
    if op == "/":
        return None if b == 0 else a / b
    return None


def _fmt_num(val: Fraction) -> str:
    """Format an exact Fraction cleanly as an integer string or p/q."""
    return str(val.numerator) if val.denominator == 1 else f"{val.numerator}/{val.denominator}"


def solve_countdown_3_steps(nums: list[int], target: int) -> Optional[dict]:
    """Find a valid 3-number solution with clean intermediate step metadata."""
    if len(nums) != 3:
        return None
    ops = ("+", "-", "*", "/")
    target_f = Fraction(int(target))
    candidates: list[tuple[tuple[int, int, int, int], dict]] = []

    for a, b, c in itertools.permutations([int(x) for x in nums]):
        fa, fb, fc = Fraction(a), Fraction(b), Fraction(c)
        for op1 in ops:
            ab = _apply_frac(fa, fb, op1)
            if ab is not None:
                for op2 in ops:
                    res = _apply_frac(ab, fc, op2)
                    if res == target_f:
                        need_p = op1 in ("+", "-") and op2 in ("*", "/")
                        left = f"({a} {op1} {b})" if need_p else f"{a} {op1} {b}"
                        expr = f"{left} {op2} {c}"
                        val = safe_eval_countdown(expr, nums)
                        if val is not None and abs(val - target) < 1e-6:
                            v1_s = f"({_fmt_num(ab)})" if ab < 0 else _fmt_num(ab)
                            rank = (
                                0 if ab.denominator == 1 else 1,
                                0 if ab >= 0 else 1,
                                1 if "/" in (op1, op2) else 0,
                                len(expr),
                            )
                            candidates.append((
                                rank,
                                {
                                    "expr": expr,
                                    "step1_expr": f"{a} {op1} {b}",
                                    "step1_val": ab,
                                    "step2_expr": f"{v1_s} {op2} {c}",
                                    "unused_num": c,
                                },
                            ))
            for op2 in ops:
                bc = _apply_frac(fb, fc, op2)
                if bc is None:
                    continue
                res = _apply_frac(fa, bc, op1)
                if res == target_f:
                    need_p = op1 == "/" or op1 == "-" or (op1 == "*" and op2 in ("+", "-"))
                    right = f"({b} {op2} {c})" if need_p else f"{b} {op2} {c}"
                    expr = f"{a} {op1} {right}"
                    val = safe_eval_countdown(expr, nums)
                    if val is not None and abs(val - target) < 1e-6:
                        v1_s = f"({_fmt_num(bc)})" if bc < 0 else _fmt_num(bc)
                        rank = (
                            0 if bc.denominator == 1 else 1,
                            0 if bc >= 0 else 1,
                            1 if "/" in (op1, op2) else 0,
                            len(expr),
                        )
                        candidates.append((
                            rank,
                            {
                                "expr": expr,
                                "step1_expr": f"{b} {op2} {c}",
                                "step1_val": bc,
                                "step2_expr": f"{a} {op1} {v1_s}",
                                "unused_num": a,
                            },
                        ))

    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1]


def solve_countdown_3(nums: list[int], target: int) -> Optional[str]:
    """Find a valid arithmetic expression using all 3 numbers once that equals target."""
    sol = solve_countdown_3_steps(nums, target)
    return None if sol is None else sol["expr"]


def _make_wrong_attempt(
    nums: list[int], target: int, rng: random.Random
) -> Optional[tuple[str, str, str, str]]:
    """Sample a plausible wrong 2-step arithmetic attempt (clean ints != target) for backtracking traces."""
    perms = list(itertools.permutations([int(x) for x in nums]))
    rng.shuffle(perms)
    ops = ["+", "-", "*"]
    target_f = Fraction(int(target))

    for a, b, c in perms[:3]:
        fa, fb, fc = Fraction(a), Fraction(b), Fraction(c)
        op1 = rng.choice(ops)
        op2 = rng.choice(ops)
        ab = _apply_frac(fa, fb, op1)
        if ab is None or ab.denominator != 1 or ab < 0:
            continue
        res = _apply_frac(ab, fc, op2)
        if res is not None and res.denominator == 1 and res != target_f:
            return f"{a} {op1} {b}", _fmt_num(ab), f"{_fmt_num(ab)} {op2} {c}", _fmt_num(res)
    return None


def format_countdown_reasoning(nums: list[int], target: int, sol: dict, rng: random.Random) -> str:
    """Format short, varied, accurate multi-step Countdown reasoning + <answer>."""
    expr = sol["expr"]
    s1 = sol["step1_expr"]
    v1 = _fmt_num(sol["step1_val"])
    s2 = sol["step2_expr"]
    unused = sol["unused_num"]

    style = rng.randrange(5)
    if style == 1:
        wrong = _make_wrong_attempt(nums, target, rng)
        if wrong is not None:
            w_s1, w_v1, w_s2, w_res = wrong
            body = (
                f"Target: {target} using {nums}.\n"
                f"Try {w_s1} = {w_v1}, then {w_s2} = {w_res}, not {target}.\n"
                f"Instead: {s1} = {v1}, and {s2} = {target}."
            )
        else:
            style = 0

    if style == 0:
        body = f"We need {target} from {nums}.\nFirst, {s1} = {v1}.\nThen, {s2} = {target}."
    elif style == 2:
        body = f"Target is {target} with {nums}.\nNotice {s2} = {target}, and {s1} = {v1}.\nSo {expr} = {target}."
    elif style == 3:
        body = f"Step 1: {s1} = {v1}\nStep 2: {s2} = {target}\nExpression: {expr}"
    elif style == 4:
        body = f"Combine to get {s1} = {v1}.\nWith {unused}, {s2} = {target}, matching {target}."

    return f"<reasoning>\n{body}\n</reasoning>\n<answer>\n{expr}\n</answer>"


def format_countdown_target(nums: list[int], target: int, expr: str) -> str:
    """Format concise Countdown reasoning + <answer> matching COUNTDOWN_PROMPT_TEMPLATE."""
    return (
        "<reasoning>\n"
        f"Numbers: {nums}, Target: {target}.\n"
        f"{expr} = {target}.\n"
        "</reasoning>\n"
        "<answer>\n"
        f"{expr}\n"
        "</answer>"
    )


def build_batch(
    samples_and_targets: list[tuple[TaskSample, str]],
    tokenizer,
    stop_id: int,
    gen_length: int,
    block_length: int,
    enable_thinking: bool,
    block_diffusion: bool,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Build [B, prompt_len + gen_length] sequences and attention masks for ELBO SFT."""
    prompt_texts: list[str] = []
    for sample, _ in samples_and_targets:
        try:
            txt = tokenizer.apply_chat_template(
                sample.prompt,
                add_generation_prompt=True,
                tokenize=False,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            txt = tokenizer.apply_chat_template(
                sample.prompt,
                add_generation_prompt=True,
                tokenize=False,
            )
        prompt_texts.append(txt)

    tok_kwargs = {"pad_to_multiple_of": block_length} if block_diffusion else {}
    enc_p = tokenizer(
        prompt_texts,
        return_tensors="pt",
        padding=True,
        padding_side="left",
        add_special_tokens=False,
        **tok_kwargs,
    )
    prompt_ids = enc_p["input_ids"].to(device)
    prompt_mask = enc_p["attention_mask"].to(device)
    bs, prompt_len = prompt_ids.shape

    comp_ids = torch.full((bs, gen_length), stop_id, dtype=torch.long, device=device)
    for i, (_, target_text) in enumerate(samples_and_targets):
        ids = tokenizer.encode(target_text, add_special_tokens=False)
        keep = min(len(ids), gen_length)
        comp_ids[i, :keep] = torch.tensor(ids[:keep], dtype=torch.long, device=device)

    full_seq = torch.cat([prompt_ids, comp_ids], dim=1)
    full_attn = torch.nn.functional.pad(prompt_mask, (0, gen_length), value=1)
    return full_seq, full_attn, prompt_len


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Cold-start block-diffusion SFT warmup on Countdown train split.")
    p.add_argument("--model", type=str, default="JetLM/SDAR-1.7B-Chat")
    p.add_argument("--steps", type=int, default=80)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--gen-length", type=int, default=128)
    p.add_argument("--eval-gen-length", type=int, default=256)
    p.add_argument("--block-length", type=int, default=4)
    p.add_argument("--diffusion-steps", type=int, default=256)
    p.add_argument("--confidence-threshold", type=float, default=0.9)
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--grad-ckpt", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--num-train-samples", type=int, default=2000)
    p.add_argument("--eval-samples", type=int, default=128)
    p.add_argument("--eval-batch-size", type=int, default=32)
    p.add_argument("--output-dir", type=str, default="runs/countdown_sft_warmstart")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        major, _ = torch.cuda.get_device_capability(0)
        dtype = torch.bfloat16 if major >= 8 else torch.float16
    else:
        dtype = torch.float32

    is_sdar = "sdar" in args.model.lower()
    all_test = load_task("countdown", split="test")
    test_keys = {(tuple(sorted(int(x) for x in s.metadata["nums"])), int(s.metadata["target"])) for s in all_test}
    test_samples = all_test[: args.eval_samples] if args.eval_samples else all_test

    trace_rng = random.Random(args.seed)
    raw_train = load_task("countdown", split="train", num_samples=args.num_train_samples, seed=args.seed)
    solved_pairs: list[tuple[TaskSample, str]] = []
    excluded_overlap = 0
    for sample in raw_train:
        key = (tuple(sorted(int(x) for x in sample.metadata["nums"])), int(sample.metadata["target"]))
        if key in test_keys:
            excluded_overlap += 1
            continue
        sol = solve_countdown_3_steps(sample.metadata["nums"], sample.metadata["target"])
        if sol is not None:
            text = format_countdown_reasoning(sample.metadata["nums"], sample.metadata["target"], sol, trace_rng)
            solved_pairs.append((sample, text))
    if not solved_pairs:
        raise RuntimeError("No solvable Countdown train samples found.")

    print(f"Excluded {excluded_overlap} overlapping train/test keys (0% test leakage). Sample SFT traces:")
    for idx in range(min(3, len(solved_pairs))):
        print(f"  [Trace {idx}] {solved_pairs[idx][1]!r}")

    model, tokenizer, mask_id = load_mdlm(
        model_name=args.model,
        device=device,
        dtype=dtype,
        use_lora=True,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        gradient_checkpointing=args.grad_ckpt,
    )
    stop_ids = get_stop_token_ids(tokenizer)
    stop_id = stop_ids[0] if stop_ids else (tokenizer.eos_token_id or 0)

    print(
        f"Countdown SFT Warmstart on {args.model} ({device}, {dtype}) | "
        f"solved_train={len(solved_pairs)}/{len(raw_train)} | held-out test={len(test_samples)} | steps={args.steps}"
    )

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and dtype == torch.float16))
    rng = random.Random(args.seed)

    model.train()
    pbar = tqdm(range(1, args.steps + 1), desc="Countdown SFT")
    for _ in pbar:
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        for _ in range(args.grad_accum):
            batch = [rng.choice(solved_pairs) for _ in range(args.batch_size)]
            full_seq, full_attn, prompt_len = build_batch(
                batch,
                tokenizer,
                stop_id=stop_id,
                gen_length=args.gen_length,
                block_length=args.block_length,
                enable_thinking=is_sdar,
                block_diffusion=is_sdar,
                device=device,
            )
            seed = rng.randint(0, 2**31 - 1)
            elbo = estimate_elbo(
                model,
                full_seq,
                prompt_len,
                mask_id,
                seeds=[seed],
                coupled=True,
                attention_mask=full_attn,
                block_diffusion=is_sdar,
                block_length=args.block_length,
            )
            loss = -elbo.mean() / float(args.gen_length)
            scaler.scale(loss / float(args.grad_accum)).backward()
            total_loss += float(loss.item()) / float(args.grad_accum)

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        scaler.step(optimizer)
        scaler.update()
        pbar.set_postfix(nll=f"{total_loss:.3f}")

    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved Countdown SFT warmstart adapter to {args.output_dir}")

    if test_samples:
        res = evaluate_length(
            model=model,
            tokenizer=tokenizer,
            mask_id=mask_id,
            samples=test_samples,
            task_name="countdown",
            gen_length=args.eval_gen_length,
            steps=args.diffusion_steps,
            block_length=args.block_length,
            temperature=0.0,
            batch_size=args.eval_batch_size,
            shift_logits=False,
            enable_thinking=is_sdar,
            use_prefix_cache=True,
            confidence_threshold=args.confidence_threshold if args.confidence_threshold > 0 else None,
            block_diffusion=is_sdar,
            device=device,
        )
        with open(os.path.join(args.output_dir, "sft_eval.json"), "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        print(f"[Held-out Countdown SFT Eval | n={res['num_samples']}] Acc={res['accuracy']:.2f}% | MeanReward={res['mean_reward']:.4f}")


if __name__ == "__main__":
    main()
