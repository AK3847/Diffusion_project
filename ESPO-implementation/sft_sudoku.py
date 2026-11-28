"""Cold-start block-diffusion SFT warmup on Sudoku (train split only) before ESPO RL."""

import argparse
import json
import os
import random

import numpy as np
import torch
from tqdm import tqdm

from espo import estimate_elbo, load_mdlm
from espo.diffusion import get_stop_token_ids
from espo.tasks import TaskSample, load_task
from evaluate import evaluate_length


def format_sudoku_target(solution: str) -> str:
    """Format a 16-digit 4x4 Sudoku solution to match SUDOKU_PROMPT_TEMPLATE."""
    s = solution.strip()
    return (
        "<reasoning>\n"
        f"{s[0]} {s[1]} | {s[2]} {s[3]}\n"
        f"{s[4]} {s[5]} | {s[6]} {s[7]}\n"
        "----+----\n"
        f"{s[8]} {s[9]} | {s[10]} {s[11]}\n"
        f"{s[12]} {s[13]} | {s[14]} {s[15]}\n"
        "</reasoning>\n"
        "<answer>\n"
        f"{s}\n"
        "</answer>"
    )


def build_batch(
    samples: list[TaskSample],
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
    for sample in samples:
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
    for i, sample in enumerate(samples):
        target_text = format_sudoku_target(sample.metadata["solution"])
        ids = tokenizer.encode(target_text, add_special_tokens=False)
        keep = min(len(ids), gen_length)
        comp_ids[i, :keep] = torch.tensor(ids[:keep], dtype=torch.long, device=device)

    full_seq = torch.cat([prompt_ids, comp_ids], dim=1)
    full_attn = torch.nn.functional.pad(prompt_mask, (0, gen_length), value=1)
    return full_seq, full_attn, prompt_len


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Cold-start block-diffusion SFT warmup on 4x4 Sudoku train split.")
    p.add_argument("--model", type=str, default="JetLM/SDAR-1.7B-Chat-b32")
    p.add_argument("--steps", type=int, default=120)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--gen-length", type=int, default=128)
    p.add_argument("--block-length", type=int, default=32)
    p.add_argument("--diffusion-steps", type=int, default=64)
    p.add_argument("--confidence-threshold", type=float, default=0.9)
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--grad-ckpt", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--num-train-samples", type=int, default=None)
    p.add_argument("--eval-samples", type=int, default=100)
    p.add_argument("--eval-batch-size", type=int, default=32)
    p.add_argument("--output-dir", type=str, default="runs/sudoku_sft_warmstart")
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

    train_samples = load_task("sudoku", split="train", num_samples=args.num_train_samples, seed=args.seed)
    test_samples = load_task("sudoku", split="test", num_samples=args.eval_samples, seed=args.seed)
    print(
        f"SFT Warmstart on {args.model} ({device}, {dtype}) | train={len(train_samples)} | "
        f"held-out test={len(test_samples)} | steps={args.steps}"
    )

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and dtype == torch.float16))
    rng = random.Random(args.seed)

    model.train()
    pbar = tqdm(range(1, args.steps + 1), desc="Sudoku SFT")
    for step in pbar:
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        for _ in range(args.grad_accum):
            batch = [rng.choice(train_samples) for _ in range(args.batch_size)]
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
            scaled = loss / float(args.grad_accum)
            scaler.scale(scaled).backward()
            total_loss += float(loss.item()) / float(args.grad_accum)

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        scaler.step(optimizer)
        scaler.update()
        pbar.set_postfix(nll=f"{total_loss:.3f}")

    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved SFT warmstart adapter to {args.output_dir}")

    if test_samples:
        res = evaluate_length(
            model=model,
            tokenizer=tokenizer,
            mask_id=mask_id,
            samples=test_samples,
            task_name="sudoku",
            gen_length=args.gen_length,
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
        print(f"[Held-out SFT Eval | n={res['num_samples']}] Acc={res['accuracy']:.2f}% | MeanReward={res['mean_reward']:.4f}")


if __name__ == "__main__":
    main()
