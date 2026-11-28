"""CLI entrypoint to evaluate a base or ESPO-tuned Masked Diffusion LM."""

import argparse
import json
import os

import torch
from tqdm import tqdm

from espo import ESPOConfig, generate, load_mdlm
from espo.diffusion import get_stop_token_ids
from espo.tasks import load_task, score_completion


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate a Masked Diffusion LM on reasoning benchmarks.")
    p.add_argument("--task", type=str, default="sudoku", choices=["sudoku", "countdown", "gsm8k"])
    p.add_argument("--model", type=str, default=ESPOConfig.model_name)
    p.add_argument("--adapter-path", type=str, default=None, help="Optional LoRA checkpoint directory.")
    p.add_argument("--init-adapter", type=str, default=None, help="Optional SFT LoRA adapter to merge before loading --adapter-path.")
    p.add_argument("--block-diffusion", action="store_true", help="Enable block-diffusion generation (auto-enabled for SDAR models).")
    p.add_argument("--shift-logits", action="store_true", help="Set for Dream-style shifted logits.")
    p.add_argument("--data-path", type=str, default=None, help="Optional test-set path (sudoku CSV or countdown jsonl).")
    p.add_argument("--num-samples", type=int, default=None, help="Cap on test samples (default: full test split; 256 for countdown).")
    p.add_argument("--gen-lengths", type=int, nargs="+", default=[128, 256])
    p.add_argument("--block-length", type=int, default=None, help="Default: 4 for SDAR models, 32 otherwise.")
    p.add_argument("--steps-divisor", type=int, default=2, help="diffusion_steps = gen_length // divisor (2 for planning, 1 for gsm8k).")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--no-prefix-cache", action="store_true", help="Disable Fast-dLLM v1 PrefixCache.")
    p.add_argument("--confidence-threshold", type=float, default=0.9, help="Fast-dLLM v1 parallel threshold (<=0 to disable).")
    p.add_argument("--enable-thinking", action="store_true")
    p.add_argument("--output-file", type=str, default=None)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def _format_batch(
    tokenizer, samples, device, enable_thinking: bool, pad_multiple: int | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    texts = []
    for sample in samples:
        try:
            text = tokenizer.apply_chat_template(
                sample.prompt,
                add_generation_prompt=True,
                tokenize=False,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            text = tokenizer.apply_chat_template(
                sample.prompt,
                add_generation_prompt=True,
                tokenize=False,
            )
        texts.append(text)

    encoded = tokenizer(
        texts,
        return_tensors="pt",
        padding=True,
        padding_side="left",
        add_special_tokens=False,
        pad_to_multiple_of=pad_multiple,
    )
    return encoded["input_ids"].to(device), encoded["attention_mask"].to(device)


@torch.no_grad()
def evaluate_length(
    model,
    tokenizer,
    mask_id: int,
    samples,
    task_name: str,
    gen_length: int,
    steps: int,
    block_length: int,
    temperature: float,
    batch_size: int,
    shift_logits: bool,
    enable_thinking: bool,
    use_prefix_cache: bool,
    confidence_threshold: float | None,
    block_diffusion: bool,
    device: str,
) -> dict:
    model.eval()
    total_reward = 0.0
    total_correct = 0

    for start in tqdm(range(0, len(samples), batch_size), desc=f"Eval {task_name} L={gen_length}"):
        batch = samples[start : start + batch_size]
        prompt_ids, prompt_mask = _format_batch(
            tokenizer, batch, device, enable_thinking, pad_multiple=block_length if block_diffusion else None
        )
        prompt_len = prompt_ids.shape[1]

        out = generate(
            model=model,
            prompt_ids=prompt_ids,
            attention_mask=prompt_mask,
            mask_id=mask_id,
            gen_length=gen_length,
            steps=steps,
            block_length=block_length,
            temperature=temperature,
            remasking="low_confidence",
            shift_logits=shift_logits,
            use_prefix_cache=use_prefix_cache,
            confidence_threshold=confidence_threshold,
            block_diffusion=block_diffusion,
            eos_token_id=get_stop_token_ids(tokenizer),
        )
        texts = tokenizer.batch_decode(out[:, prompt_len:], skip_special_tokens=True)
        for text, sample in zip(texts, batch):
            rew, is_correct = score_completion(task_name, text, sample.metadata)
            total_reward += rew
            total_correct += int(is_correct)

    n = len(samples)
    return {
        "gen_length": gen_length,
        "diffusion_steps": steps,
        "num_samples": n,
        "accuracy": round(100.0 * total_correct / max(1, n), 2),
        "mean_reward": round(total_reward / max(1, n), 4),
    }


def main() -> None:
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        major, _ = torch.cuda.get_device_capability(0)
        dtype = torch.bfloat16 if major >= 8 else torch.float16
    else:
        dtype = torch.float32

    model, tokenizer, mask_id = load_mdlm(
        model_name=args.model,
        device=device,
        dtype=dtype,
        use_lora=False,
        adapter_path=args.adapter_path,
        merge_adapter_path=args.init_adapter,
    )
    samples = load_task(
        args.task,
        split="test",
        num_samples=args.num_samples,
        seed=args.seed,
        data_path=args.data_path,
    )

    is_sdar = "sdar" in args.model.lower()
    if args.block_length is None:
        args.block_length = 4 if is_sdar else 32
    print(f"Evaluating {len(samples)} {args.task} samples | block_length={args.block_length}")

    results = []
    for gen_len in args.gen_lengths:
        steps = max(1, gen_len // args.steps_divisor)
        res = evaluate_length(
            model=model,
            tokenizer=tokenizer,
            mask_id=mask_id,
            samples=samples,
            task_name=args.task,
            gen_length=gen_len,
            steps=steps,
            block_length=args.block_length,
            temperature=args.temperature,
            batch_size=args.batch_size,
            shift_logits=args.shift_logits,
            enable_thinking=args.enable_thinking or is_sdar,
            use_prefix_cache=not args.no_prefix_cache,
            confidence_threshold=args.confidence_threshold if (args.confidence_threshold and args.confidence_threshold > 0) else None,
            block_diffusion=args.block_diffusion or is_sdar,
            device=device,
        )
        results.append(res)

    print("\n=== Evaluation Summary ===")
    print(f"Model: {args.model} | Adapter: {args.adapter_path or 'None (Base)'} | Task: {args.task}")
    for r in results:
        print(
            f"  SeqLen={r['gen_length']:>3} (steps={r['diffusion_steps']:>3}) | "
            f"Acc={r['accuracy']:6.2f}% | MeanReward={r['mean_reward']:.4f}"
        )

    out_path = args.output_file or os.path.join(
        args.adapter_path or ".", f"eval_{args.task}.json"
    )
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "model": args.model,
                "adapter_path": args.adapter_path,
                "task": args.task,
                "results": results,
            },
            f,
            indent=2,
        )
    print(f"Saved results to {out_path}")


if __name__ == "__main__":
    main()
