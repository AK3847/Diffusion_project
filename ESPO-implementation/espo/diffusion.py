"""Masked Diffusion Language Model loading, sampling, and ELBO estimation."""

from contextlib import contextmanager
import importlib.util
import json
import os
import sys
import types
from typing import Optional, Sequence

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import (
    AutoModel,
    AutoModelForMaskedLM,
    AutoTokenizer,
    Qwen3Config,
    Qwen3ForCausalLM,
)


@contextmanager
def _allow_optional_dllm_stub(model_name: str):
    """Allow loading dllm-hub checkpoints whose modeling files gate `import dllm` under __main__."""
    should_stub = (
        "dllm-hub" in model_name.lower()
        and "dllm" not in sys.modules
        and importlib.util.find_spec("dllm") is None
    )
    if should_stub:
        sys.modules["dllm"] = types.ModuleType("dllm")
    try:
        yield
    finally:
        if should_stub and "dllm" in sys.modules:
            sys.modules.pop("dllm", None)


def _from_pretrained_with_dtype(loader, model_name: str, dtype: torch.dtype):
    try:
        return loader.from_pretrained(model_name, dtype=dtype, trust_remote_code=True)
    except TypeError:
        return loader.from_pretrained(model_name, torch_dtype=dtype, trust_remote_code=True)


def _get_backbone_and_head(model: torch.nn.Module):
    """Return (backbone, lm_head) if available so we only project logits for needed tokens."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    backbone = getattr(base, "model", None)
    lm_head = getattr(base, "lm_head", None)
    if backbone is not None and lm_head is not None:
        return backbone, lm_head
    return None, None


def _load_sdar_as_qwen3(model_name: str, dtype: torch.dtype) -> torch.nn.Module:
    """Load Qwen3-based SDAR weights via native Qwen3ForCausalLM (pure PyTorch SDPA, no flash-attn)."""
    from huggingface_hub import hf_hub_download

    cfg_path = (
        os.path.join(model_name, "config.json")
        if os.path.isdir(model_name)
        else hf_hub_download(model_name, "config.json")
    )
    with open(cfg_path, "r", encoding="utf-8") as f:
        raw_cfg = json.load(f)
    for key in ("auto_map", "architectures", "model_type", "fuse_cross_entropy"):
        raw_cfg.pop(key, None)
    qwen3_cfg = Qwen3Config(**raw_cfg)
    try:
        return Qwen3ForCausalLM.from_pretrained(model_name, config=qwen3_cfg, dtype=dtype)
    except TypeError:
        return Qwen3ForCausalLM.from_pretrained(model_name, config=qwen3_cfg, torch_dtype=dtype)


def load_mdlm(
    model_name: str,
    device: torch.device | str,
    dtype: torch.dtype = torch.bfloat16,
    use_lora: bool = False,
    lora_r: int = 64,
    lora_alpha: int = 64,
    lora_target_modules: Sequence[str] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ),
    gradient_checkpointing: bool = False,
    adapter_path: Optional[str] = None,
    merge_adapter_path: Optional[str] = None,
):
    """Load an MDLM checkpoint and tokenizer, optionally attaching or loading LoRA."""
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token_id is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    mask_token_id = getattr(tokenizer, "mask_token_id", None)
    if mask_token_id is None:
        for tok_str in ("<|MASK|>", "<MASK>", "<|mask|>"):
            tid = tokenizer.convert_tokens_to_ids(tok_str)
            if isinstance(tid, int) and tid != tokenizer.unk_token_id and tid >= 0:
                mask_token_id = tid
                break
    if mask_token_id is None:
        mask_token_id = 126336  # Fallback for LLaDA if mask_token is unset

    if "sdar" in model_name.lower():
        model = _load_sdar_as_qwen3(model_name, dtype)
    else:
        with _allow_optional_dllm_stub(model_name):
            try:
                model = _from_pretrained_with_dtype(AutoModelForMaskedLM, model_name, dtype)
            except Exception:
                model = _from_pretrained_with_dtype(AutoModel, model_name, dtype)

    if merge_adapter_path is not None:
        model = PeftModel.from_pretrained(model, merge_adapter_path, is_trainable=False)
        model = model.merge_and_unload()

    if adapter_path is not None:
        model = PeftModel.from_pretrained(model, adapter_path, is_trainable=use_lora)
    elif use_lora:
        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            target_modules=list(lora_target_modules),
            lora_dropout=0.0,
            bias="none",
        )
        model = get_peft_model(model, lora_cfg)

    if gradient_checkpointing:
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    model.to(device)
    return model, tokenizer, int(mask_token_id)


def add_gumbel_noise(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Apply float64 Gumbel-max perturbation in log space; returns logits unchanged when temperature == 0."""
    if temperature == 0.0:
        return logits
    logits_f64 = logits.to(torch.float64)
    gumbel = torch.empty_like(logits_f64).uniform_(1e-20, 1.0)
    gumbel.log_().neg_().clamp_min_(1e-20).log_().mul_(-temperature).add_(logits_f64)
    return gumbel


def get_num_transfer_tokens(mask_index: torch.Tensor, steps: int) -> torch.Tensor:
    """Distribute masked token counts evenly across denoising steps."""
    mask_num = mask_index.sum(dim=1, keepdim=True)
    base = mask_num // steps
    remainder = mask_num % steps

    num_transfer = base.expand(-1, steps).clone()
    if remainder.sum() > 0:
        step_idx = torch.arange(steps, device=mask_index.device).unsqueeze(0)
        num_transfer += (step_idx < remainder).to(num_transfer.dtype)
    return num_transfer.to(torch.int64)


def _build_4d_pad_mask(
    attn_mask_2d: Optional[torch.Tensor],
    q_len: int,
    kv_len: int,
    dtype: torch.dtype,
    device: torch.device,
) -> Optional[torch.Tensor]:
    """Build a 4D bidirectional padding mask [B, 1, q_len, kv_len] for PrefixCache."""
    if attn_mask_2d is None:
        return None
    bs = attn_mask_2d.shape[0]
    neg_inf = torch.finfo(dtype).min
    pad = (1.0 - attn_mask_2d[:, :kv_len].to(dtype)) * neg_inf
    return pad[:, None, None, :].expand(bs, 1, q_len, kv_len)


def _build_4d_causal_pad_mask(
    attn_mask_2d: Optional[torch.Tensor],
    seq_len: int,
    dtype: torch.dtype,
    device: torch.device,
    block_length: int = 1,
) -> torch.Tensor:
    """Build a 4D block-causal + padding mask [B, 1, seq_len, seq_len] for prompt prefill.

    Query i may attend key j iff block(i) >= block(j), with block(p) = p // block_length.
    block_length=1 is plain causal attention. SDAR is trained with block-causal attention
    over the whole sequence (prompt included), so the prompt uses the same block grid.
    """
    neg_inf = torch.finfo(dtype).min
    blk = torch.arange(seq_len, device=device) // max(1, block_length)
    causal = blk.unsqueeze(1) >= blk.unsqueeze(0)
    if attn_mask_2d is not None:
        valid_kv = attn_mask_2d[:, :seq_len].bool()[:, None, None, :]
        allow = causal[None, None, :, :] & valid_kv
    else:
        allow = causal[None, None, :, :]
    return torch.where(allow, torch.zeros((), dtype=dtype, device=device), torch.tensor(neg_inf, dtype=dtype, device=device))


def get_stop_token_ids(tokenizer) -> list[int]:
    """Token ids that end a completion: eos plus chat end-of-turn (e.g. <|im_end|> for Qwen/SDAR).

    The first id is the one used to pad a finished row.
    """
    ids: list[int] = []
    if getattr(tokenizer, "eos_token_id", None) is not None:
        ids.append(int(tokenizer.eos_token_id))
    for tok in ("<|im_end|>", "<|eot_id|>"):
        try:
            tid = tokenizer.convert_tokens_to_ids(tok)
        except Exception:
            continue
        unk = getattr(tokenizer, "unk_token_id", None)
        if isinstance(tid, int) and tid >= 0 and tid != unk and tid not in ids:
            ids.append(tid)
    return ids


def _build_block_diffusion_elbo_mask(
    attn_mask_2d: Optional[torch.Tensor],
    prompt_len: int,
    comp_len: int,
    block_length: int,
    dtype: torch.dtype,
    device: torch.device,
    prompt_block_length: int = 1,
) -> torch.Tensor:
    """Build 4D block-diffusion attention mask for [clean_prompt, clean_comp, noisy_comp].

    - Clean prompt attends block-causally (prompt_block_length=1: causally) to valid prompt tokens.
    - Clean completion block b attends to valid prompt + clean blocks <= b.
    - Noisy completion block b attends to valid prompt + clean blocks < b + noisy block b (no leakage).
    """
    total = prompt_len + 2 * comp_len
    allow = torch.zeros((total, total), dtype=torch.bool, device=device)

    # 1. Clean prompt: block-causal on the absolute block grid (causal if prompt_block_length=1)
    p_blk = torch.arange(prompt_len, device=device) // max(1, prompt_block_length)
    allow[:prompt_len, :prompt_len] = p_blk.unsqueeze(1) >= p_blk.unsqueeze(0)

    # 2. Clean completion: attends to prompt + clean completion blocks <= b_q
    c_blocks = torch.arange(comp_len, device=device) // block_length
    allow[prompt_len : prompt_len + comp_len, :prompt_len] = True
    allow[prompt_len : prompt_len + comp_len, prompt_len : prompt_len + comp_len] = (
        c_blocks.unsqueeze(1) >= c_blocks.unsqueeze(0)
    )

    # 3. Noisy completion: attends to prompt + clean blocks < b_q + noisy block == b_q
    n_start = prompt_len + comp_len
    allow[n_start:, :prompt_len] = True
    allow[n_start:, prompt_len:n_start] = c_blocks.unsqueeze(1) > c_blocks.unsqueeze(0)
    allow[n_start:, n_start:] = c_blocks.unsqueeze(1) == c_blocks.unsqueeze(0)

    if attn_mask_2d is not None:
        bs = attn_mask_2d.shape[0]
        full_valid_kv = torch.ones((bs, total), dtype=torch.bool, device=device)
        full_valid_kv[:, :prompt_len] = attn_mask_2d[:, :prompt_len].bool()
        allow_4d = allow[None, None, :, :] & full_valid_kv[:, None, None, :]
    else:
        allow_4d = allow[None, None, :, :]

    neg_inf = torch.finfo(dtype).min
    return torch.where(
        allow_4d,
        torch.zeros((), dtype=dtype, device=device),
        torch.tensor(neg_inf, dtype=dtype, device=device),
    )


def _wrap_4d_mask(mask_4d: Optional[torch.Tensor]):
    """Wrap 4D float mask in a dict so Qwen3Model skips create_causal_mask()."""
    if mask_4d is None:
        return None
    return {"full_attention": mask_4d}


def _sample_transfer(
    block_logits: torch.Tensor,
    cur_block: torch.Tensor,
    step_block_mask: torch.Tensor,
    temperature: float,
    remasking: str,
    confidence_threshold: Optional[float],
    step_k: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample candidate tokens and select which masked positions to unmask this step."""
    logits_with_noise = add_gumbel_noise(block_logits, temperature=temperature)
    x0 = torch.argmax(logits_with_noise, dim=-1)
    bs = cur_block.shape[0]
    device = cur_block.device

    if remasking == "low_confidence":
        probs = F.softmax(block_logits.float(), dim=-1)
        x0_p = torch.gather(probs, dim=-1, index=x0.unsqueeze(-1)).squeeze(-1)
    elif remasking == "random":
        x0_p = torch.rand(x0.shape, device=device, dtype=torch.float32)
    else:
        raise NotImplementedError(f"Unsupported remasking strategy: {remasking}")

    x0 = torch.where(step_block_mask, x0, cur_block)
    confidence = torch.where(step_block_mask, x0_p, float("-inf"))

    if confidence_threshold is not None:
        above = step_block_mask & (x0_p >= confidence_threshold)
        has_above = above.any(dim=1, keepdim=True)
        best_idx = torch.argmax(confidence, dim=1, keepdim=True)
        best_one_hot = torch.zeros_like(step_block_mask).scatter_(1, best_idx, True) & step_block_mask
        transfer_index = torch.where(has_above, above, best_one_hot)
    else:
        transfer_index = torch.zeros_like(x0, dtype=torch.bool)
        for b in range(bs):
            k = int(step_k[b].item()) if step_k is not None else 1
            k = min(k, int(step_block_mask[b].sum().item()))
            if k > 0:
                _, select_idx = torch.topk(confidence[b], k=k)
                transfer_index[b, select_idx] = True

    return x0, x0_p, transfer_index


@torch.no_grad()
def generate(
    model: torch.nn.Module,
    prompt_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    mask_id: int,
    gen_length: int = 256,
    steps: int = 128,
    block_length: int = 32,
    temperature: float = 0.0,
    remasking: str = "low_confidence",
    shift_logits: bool = False,
    use_prefix_cache: bool = False,
    confidence_threshold: Optional[float] = None,
    block_diffusion: bool = False,
    eos_token_id: Optional[int | Sequence[int]] = None,
    return_confidence: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Semi-autoregressive masked diffusion decoding with Fast-dLLM v1 and block-diffusion support.

    eos_token_id: one id or a list of stop ids (block-diffusion only). A row stops as soon as
    a finished block contains any of them; its remaining positions are filled with the first id.
    """
    if gen_length % block_length != 0:
        raise ValueError(f"gen_length ({gen_length}) must be divisible by block_length ({block_length}).")

    bs, prompt_len = prompt_ids.shape
    total_len = prompt_len + gen_length
    device = prompt_ids.device
    x = torch.full((bs, total_len), mask_id, dtype=torch.long, device=device)
    x[:, :prompt_len] = prompt_ids

    if attention_mask is not None:
        full_attn_mask = F.pad(attention_mask, (0, gen_length), value=1)
    else:
        full_attn_mask = None

    token_conf = (
        torch.ones((bs, gen_length), device=device, dtype=torch.float32) if return_confidence else None
    )

    num_blocks = gen_length // block_length
    steps_per_block = max(1, steps // num_blocks)
    backbone, lm_head = _get_backbone_and_head(model)
    bd_active = bool(block_diffusion and backbone is not None and lm_head is not None and not shift_logits)
    prefix_cache_active = bool(
        (bd_active or use_prefix_cache) and backbone is not None and lm_head is not None and not shift_logits
    )

    stop_ids = None
    if eos_token_id is not None:
        ids = [eos_token_id] if isinstance(eos_token_id, int) else list(eos_token_id)
        if ids:
            stop_ids = torch.tensor(ids, dtype=torch.long, device=device)

    past_key_values = None
    if prefix_cache_active:
        model_dtype = next(backbone.parameters()).dtype
        prompt_4d = (
            _build_4d_causal_pad_mask(full_attn_mask, prompt_len, model_dtype, device, block_length=block_length)
            if bd_active
            else _build_4d_pad_mask(full_attn_mask, prompt_len, prompt_len, model_dtype, device)
        )
        prompt_pos = torch.arange(prompt_len, device=device).unsqueeze(0)
        past_key_values = backbone(
            x[:, :prompt_len],
            attention_mask=_wrap_4d_mask(prompt_4d),
            position_ids=prompt_pos,
            use_cache=True,
        ).past_key_values

    for block_idx in range(num_blocks):
        start_idx = prompt_len + block_idx * block_length
        end_idx = prompt_len + (block_idx + 1) * block_length
        block_mask = x[:, start_idx:end_idx] == mask_id
        num_transfer_tokens = (
            None if confidence_threshold is not None else get_num_transfer_tokens(block_mask, steps_per_block)
        )
        max_steps = block_length if confidence_threshold is not None else steps_per_block

        for step_idx in range(max_steps):
            step_block_mask = x[:, start_idx:end_idx] == mask_id
            if not step_block_mask.any():
                break

            if bd_active:
                # Exact block-diffusion: feed ONLY the active block [B, block_length] with exact KV cache
                step_4d = _build_4d_pad_mask(full_attn_mask, block_length, end_idx, model_dtype, device)
                step_pos = torch.arange(start_idx, end_idx, device=device).unsqueeze(0)
                hidden = backbone(
                    x[:, start_idx:end_idx],
                    attention_mask=_wrap_4d_mask(step_4d),
                    position_ids=step_pos,
                    past_key_values=past_key_values,
                    use_cache=True,
                ).last_hidden_state
                block_logits = lm_head(hidden)
                del hidden
                past_key_values.crop(start_idx)
            elif prefix_cache_active:
                q_len = total_len - start_idx
                step_4d = _build_4d_pad_mask(full_attn_mask, q_len, total_len, model_dtype, device)
                step_pos = torch.arange(start_idx, total_len, device=device).unsqueeze(0)
                hidden = backbone(
                    x[:, start_idx:],
                    attention_mask=_wrap_4d_mask(step_4d),
                    position_ids=step_pos,
                    past_key_values=past_key_values,
                    use_cache=True,
                ).last_hidden_state
                block_logits = lm_head(hidden[:, :block_length, :])
                del hidden
                past_key_values.crop(start_idx)
            else:
                slice_start = start_idx - 1 if shift_logits else start_idx
                slice_end = end_idx - 1 if shift_logits else end_idx
                if backbone is not None and lm_head is not None:
                    hidden = backbone(x, attention_mask=full_attn_mask, use_cache=False).last_hidden_state
                    block_logits = lm_head(hidden[:, slice_start:slice_end, :])
                    del hidden
                else:
                    logits = model(x, attention_mask=full_attn_mask).logits
                    block_logits = logits[:, slice_start:slice_end, :]
                    del logits

            step_k = num_transfer_tokens[:, step_idx] if num_transfer_tokens is not None else None
            x0, x0_p, transfer_index = _sample_transfer(
                block_logits,
                x[:, start_idx:end_idx],
                step_block_mask,
                temperature=temperature,
                remasking=remasking,
                confidence_threshold=confidence_threshold,
                step_k=step_k,
            )

            block_x = x[:, start_idx:end_idx]
            block_x[transfer_index] = x0[transfer_index]
            if token_conf is not None:
                b_rel_start = block_idx * block_length
                b_rel_end = (block_idx + 1) * block_length
                token_conf[:, b_rel_start:b_rel_end][transfer_index] = x0_p[transfer_index]

        if bd_active and stop_ids is not None and end_idx < total_len:
            # Block diffusion is left-to-right across blocks, so a row is finished once it has
            # emitted a stop token. Pad its remaining blocks instead of generating past the stop.
            done = torch.isin(x[:, prompt_len:end_idx], stop_ids).any(dim=1)
            if done.any():
                x[done, end_idx:] = stop_ids[0]
            if bool(done.all()):
                break

        if prefix_cache_active and block_idx < num_blocks - 1:
            blk_4d = _build_4d_pad_mask(full_attn_mask, block_length, end_idx, model_dtype, device)
            blk_pos = torch.arange(start_idx, end_idx, device=device).unsqueeze(0)
            past_key_values = backbone(
                x[:, start_idx:end_idx],
                attention_mask=_wrap_4d_mask(blk_4d),
                position_ids=blk_pos,
                past_key_values=past_key_values,
                use_cache=True,
            ).past_key_values

    return (x, token_conf) if token_conf is not None else x


@torch.no_grad()
def generate_counterfactual_branches(
    model: torch.nn.Module,
    base_seqs: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    prompt_len: int,
    mask_id: int,
    branch_mask: torch.Tensor,
    group_size: int,
    steps: int = 64,
    block_length: int = 32,
    temperature: float = 0.8,
    remasking: str = "low_confidence",
    shift_logits: bool = False,
    use_prefix_cache: bool = False,
    confidence_threshold: Optional[float] = None,
    block_diffusion: bool = False,
    eos_token_id: Optional[int | Sequence[int]] = None,
    branch_blocks: Optional[Sequence[int]] = None,
) -> torch.Tensor:
    """Generate G counterfactual completions per prompt from a shared partially masked state.

    Unmasked tokens inside branch_mask==False remain untouched (and for block diffusion,
    only blocks >= branch_blocks[p] are denoised so downstream blocks stay consistent).
    Returns tensor of shape [P * G, prompt_len + gen_length].
    """
    bs_p, total_len = base_seqs.shape
    gen_length = total_len - prompt_len
    if gen_length % block_length != 0:
        raise ValueError(f"gen_length ({gen_length}) must be divisible by block_length ({block_length}).")

    device = base_seqs.device
    num_blocks = gen_length // block_length
    steps_per_block = max(1, steps // num_blocks)
    backbone, lm_head = _get_backbone_and_head(model)
    bd_active = bool(block_diffusion and backbone is not None and lm_head is not None and not shift_logits)

    stop_ids = None
    if eos_token_id is not None:
        ids = [eos_token_id] if isinstance(eos_token_id, int) else list(eos_token_id)
        if ids:
            stop_ids = torch.tensor(ids, dtype=torch.long, device=device)

    out = base_seqs.repeat_interleave(group_size, dim=0).clone()

    if bd_active and branch_blocks is not None:
        model_dtype = next(backbone.parameters()).dtype
        by_block: dict[int, list[int]] = {}
        for p_idx, b_idx in enumerate(branch_blocks):
            by_block.setdefault(int(b_idx), []).append(p_idx)

        for start_blk, p_indices in by_block.items():
            idx_t = torch.tensor(p_indices, dtype=torch.long, device=device)
            sub_x = base_seqs[idx_t].repeat_interleave(group_size, dim=0).clone()
            sub_mask = branch_mask[idx_t].repeat_interleave(group_size, dim=0)
            sub_attn = attention_mask[idx_t].repeat_interleave(group_size, dim=0) if attention_mask is not None else None
            full_attn_mask = F.pad(sub_attn, (0, gen_length), value=1) if sub_attn is not None else None

            # Mask chosen positions in start_blk and all downstream blocks > start_blk
            b_rel_start = start_blk * block_length
            b_rel_end = (start_blk + 1) * block_length
            blk_slice = sub_x[:, prompt_len + b_rel_start : prompt_len + b_rel_end]
            blk_slice[sub_mask[:, b_rel_start:b_rel_end]] = mask_id
            if b_rel_end < gen_length:
                sub_x[:, prompt_len + b_rel_end :] = mask_id

            prefix_len = prompt_len + b_rel_start
            prefix_4d = _build_4d_causal_pad_mask(
                full_attn_mask, prefix_len, model_dtype, device, block_length=block_length
            )
            prefix_pos = torch.arange(prefix_len, device=device).unsqueeze(0)
            past_key_values = backbone(
                sub_x[:, :prefix_len],
                attention_mask=_wrap_4d_mask(prefix_4d),
                position_ids=prefix_pos,
                use_cache=True,
            ).past_key_values

            sub_bs = sub_x.shape[0]
            for block_idx in range(start_blk, num_blocks):
                start_idx = prompt_len + block_idx * block_length
                end_idx = prompt_len + (block_idx + 1) * block_length
                block_mask = sub_x[:, start_idx:end_idx] == mask_id
                if block_mask.any():
                    num_transfer = (
                        None
                        if confidence_threshold is not None
                        else get_num_transfer_tokens(block_mask, steps_per_block)
                    )
                    max_steps = int(block_mask.sum(dim=1).max().item()) if confidence_threshold is not None else steps_per_block
                    for step_idx in range(max_steps):
                        step_block_mask = sub_x[:, start_idx:end_idx] == mask_id
                        if not step_block_mask.any():
                            break
                        step_4d = _build_4d_pad_mask(full_attn_mask, block_length, end_idx, model_dtype, device)
                        step_pos = torch.arange(start_idx, end_idx, device=device).unsqueeze(0)
                        hidden = backbone(
                            sub_x[:, start_idx:end_idx],
                            attention_mask=_wrap_4d_mask(step_4d),
                            position_ids=step_pos,
                            past_key_values=past_key_values,
                            use_cache=True,
                        ).last_hidden_state
                        block_logits = lm_head(hidden)
                        del hidden
                        past_key_values.crop(start_idx)

                        step_k = num_transfer[:, step_idx] if num_transfer is not None else None
                        x0, _, transfer_index = _sample_transfer(
                            block_logits,
                            sub_x[:, start_idx:end_idx],
                            step_block_mask,
                            temperature=temperature,
                            remasking=remasking,
                            confidence_threshold=confidence_threshold,
                            step_k=step_k,
                        )
                        sub_x[:, start_idx:end_idx][transfer_index] = x0[transfer_index]

                if stop_ids is not None and end_idx < total_len:
                    done = torch.isin(sub_x[:, prompt_len:end_idx], stop_ids).any(dim=1)
                    if done.any():
                        sub_x[done, end_idx:] = stop_ids[0]
                    if bool(done.all()):
                        break

                if block_idx < num_blocks - 1:
                    blk_4d = _build_4d_pad_mask(full_attn_mask, block_length, end_idx, model_dtype, device)
                    blk_pos = torch.arange(start_idx, end_idx, device=device).unsqueeze(0)
                    past_key_values = backbone(
                        sub_x[:, start_idx:end_idx],
                        attention_mask=_wrap_4d_mask(blk_4d),
                        position_ids=blk_pos,
                        past_key_values=past_key_values,
                        use_cache=True,
                    ).past_key_values

            for local_i, p_idx in enumerate(p_indices):
                out[p_idx * group_size : (p_idx + 1) * group_size] = sub_x[
                    local_i * group_size : (local_i + 1) * group_size
                ]
        return out

    # Full-sequence MDLM branch path: denoise ONLY masked positions in branch_mask
    full_mask = branch_mask.repeat_interleave(group_size, dim=0)
    out[:, prompt_len:][full_mask] = mask_id
    full_attn_mask = (
        F.pad(attention_mask.repeat_interleave(group_size, dim=0), (0, gen_length), value=1)
        if attention_mask is not None
        else None
    )
    init_mask = out[:, prompt_len:] == mask_id
    if not init_mask.any():
        return out

    steps_eff = max(1, min(steps, int(init_mask.sum(dim=1).max().item())))
    num_transfer = None if confidence_threshold is not None else get_num_transfer_tokens(init_mask, steps_eff)
    max_steps = int(init_mask.sum(dim=1).max().item()) if confidence_threshold is not None else steps_eff

    for step_idx in range(max_steps):
        step_comp_mask = out[:, prompt_len:] == mask_id
        if not step_comp_mask.any():
            break
        if backbone is not None and lm_head is not None:
            hidden = backbone(out, attention_mask=full_attn_mask, use_cache=False).last_hidden_state
            slice_h = hidden[:, -gen_length - 1 : -1, :] if shift_logits else hidden[:, -gen_length:, :]
            comp_logits = lm_head(slice_h)
            del hidden
        else:
            logits = model(out, attention_mask=full_attn_mask).logits
            comp_logits = logits[:, -gen_length - 1 : -1, :] if shift_logits else logits[:, -gen_length:, :]
            del logits

        step_k = num_transfer[:, step_idx] if num_transfer is not None else None
        x0, _, transfer_index = _sample_transfer(
            comp_logits,
            out[:, prompt_len:],
            step_comp_mask,
            temperature=temperature,
            remasking=remasking,
            confidence_threshold=confidence_threshold,
            step_k=step_k,
        )
        out[:, prompt_len:][transfer_index] = x0[transfer_index]

    return out


def forward_shared_masked_logits(
    model: torch.nn.Module,
    base_seqs: torch.Tensor,
    prompt_len: int,
    mask_id: int,
    branch_mask: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    shift_logits: bool = False,
    block_diffusion: bool = False,
    block_length: int = 32,
    branch_blocks: Optional[Sequence[int]] = None,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Compute logits on ONLY the shared masked positions in a single [P] forward pass.

    Returns:
        logits_per_prompt: list of P tensors, each shape [M_p, vocab_size].
        mask_positions: list of P 1D index tensors inside [0, gen_length), each shape [M_p].
    """
    bs_p, total_len = base_seqs.shape
    gen_length = total_len - prompt_len
    device = base_seqs.device
    backbone, lm_head = _get_backbone_and_head(model)
    bd_active = bool(block_diffusion and backbone is not None and lm_head is not None and not shift_logits)

    noisy_seq = base_seqs.clone()
    noisy_seq[:, prompt_len:][branch_mask] = mask_id

    if bd_active and branch_blocks is not None:
        max_blk = max(int(b) for b in branch_blocks)
        seq_end = prompt_len + (max_blk + 1) * block_length
        seq_trunc = noisy_seq[:, :seq_end]
        model_dtype = next(backbone.parameters()).dtype
        attn_2d = F.pad(attention_mask, (0, (max_blk + 1) * block_length), value=1) if attention_mask is not None else None
        mask_4d = _build_4d_causal_pad_mask(attn_2d, seq_end, model_dtype, device, block_length=block_length)
        pos_ids = torch.arange(seq_end, device=device).unsqueeze(0)
        hidden = backbone(
            seq_trunc,
            attention_mask=_wrap_4d_mask(mask_4d),
            position_ids=pos_ids,
            use_cache=False,
        ).last_hidden_state
        comp_h = hidden[:, prompt_len:, :]

        # Project lm_head once on concatenated masked positions across all prompts
        mask_trunc = branch_mask[:, : (max_blk + 1) * block_length]
        flat_logits = lm_head(comp_h[mask_trunc])
        counts = mask_trunc.sum(dim=1).tolist()
        logits_per_prompt = list(torch.split(flat_logits, counts, dim=0))
        mask_positions = [torch.nonzero(mask_trunc[p], as_tuple=False).squeeze(-1) for p in range(bs_p)]
        return logits_per_prompt, mask_positions

    full_attn = F.pad(attention_mask, (0, gen_length), value=1) if attention_mask is not None else None
    if backbone is not None and lm_head is not None:
        hidden = backbone(noisy_seq, attention_mask=full_attn, use_cache=False).last_hidden_state
        comp_h = hidden[:, -gen_length - 1 : -1, :] if shift_logits else hidden[:, -gen_length:, :]
        flat_logits = lm_head(comp_h[branch_mask])
    else:
        logits = model(noisy_seq, attention_mask=full_attn).logits
        comp_logits = logits[:, -gen_length - 1 : -1, :] if shift_logits else logits[:, -gen_length:, :]
        flat_logits = comp_logits[branch_mask]

    counts = branch_mask.sum(dim=1).tolist()
    logits_per_prompt = list(torch.split(flat_logits, counts, dim=0))
    mask_positions = [torch.nonzero(branch_mask[p], as_tuple=False).squeeze(-1) for p in range(bs_p)]
    return logits_per_prompt, mask_positions


def forward_process(
    seq: torch.Tensor,
    prompt_len: int,
    mask_id: int,
    seed: int,
    row_offset: int = 0,
    total_batch: Optional[int] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Corrupt completion tokens using discrete stratified masking count l ~ U({0..L}).

    Deterministically indexes each row by (seed, row_offset + b, total_batch) so
    antithetic mask sharing is bit-for-bit identical across different batch chunk sizes.

    Returns:
        noisy_seq: Tensor [B, prompt_len + L] with prompt untouched.
        mask_ratio: Tensor [B, 1] equal to l / (L + 1).
    """
    bs, total_len = seq.shape
    comp_len = total_len - prompt_len
    if comp_len <= 0:
        raise ValueError(f"Completion length must be positive, got {comp_len}.")

    n_total = total_batch if total_batch is not None else bs
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    k = int(torch.randint(0, comp_len + 1, (), generator=gen).item())

    row_ids = torch.arange(row_offset, row_offset + bs, dtype=torch.float64)
    num_masked = torch.round(k + row_ids * ((comp_len + 1) / float(n_total))).long() % (comp_len + 1)

    indices = torch.arange(comp_len).unsqueeze(0).expand(bs, -1)
    comp_mask = indices < num_masked.unsqueeze(1)
    for b in range(bs):
        row_seed = (int(seed) * 1000003 + row_offset + b) & 0x7FFFFFFF
        row_gen = torch.Generator(device="cpu").manual_seed(row_seed)
        perm = torch.randperm(comp_len, generator=row_gen)
        comp_mask[b] = comp_mask[b][perm]

    comp_mask = comp_mask.to(seq.device)
    full_mask = torch.cat(
        [torch.zeros(bs, prompt_len, dtype=torch.bool, device=seq.device), comp_mask],
        dim=1,
    )
    noisy_seq = torch.where(full_mask, mask_id, seq)
    mask_ratio = (num_masked.float() / float(comp_len + 1)).unsqueeze(1).to(seq.device)
    return noisy_seq, mask_ratio


def _masked_completion_logits(
    model: torch.nn.Module,
    clean_seq: torch.Tensor,
    noisy_seq: torch.Tensor,
    prompt_len: int,
    comp_len: int,
    mask_kept: torch.Tensor,
    shift_logits: bool,
    attention_mask: Optional[torch.Tensor],
    block_diffusion: bool = False,
    block_length: int = 32,
) -> torch.Tensor:
    """Project logits ONLY for masked completion positions to avoid full-vocab VRAM spikes."""
    backbone, lm_head = _get_backbone_and_head(model)
    if backbone is not None and lm_head is not None:
        if block_diffusion:
            device = clean_seq.device
            model_dtype = next(backbone.parameters()).dtype
            combined = torch.cat([clean_seq, noisy_seq[:, prompt_len:]], dim=1)
            pos_ids = torch.cat(
                [
                    torch.arange(prompt_len + comp_len, device=device),
                    torch.arange(prompt_len, prompt_len + comp_len, device=device),
                ],
                dim=0,
            ).unsqueeze(0)
            mask_4d = _build_block_diffusion_elbo_mask(
                attention_mask, prompt_len, comp_len, block_length, model_dtype, device,
                prompt_block_length=block_length,
            )
            hidden = backbone(
                combined,
                attention_mask=_wrap_4d_mask(mask_4d),
                position_ids=pos_ids,
                use_cache=False,
            ).last_hidden_state
            comp_h = hidden[:, prompt_len + comp_len :, :]
            return lm_head(comp_h[mask_kept])

        hidden = backbone(noisy_seq, attention_mask=attention_mask, use_cache=False).last_hidden_state
        comp_h = hidden[:, -comp_len - 1 : -1, :] if shift_logits else hidden[:, -comp_len:, :]
        return lm_head(comp_h[mask_kept])

    logits = model(noisy_seq, attention_mask=attention_mask).logits
    comp_logits = logits[:, -comp_len - 1 : -1, :] if shift_logits else logits[:, -comp_len:, :]
    return comp_logits[mask_kept]


def estimate_elbo(
    model: torch.nn.Module,
    seq: torch.Tensor,
    prompt_len: int,
    mask_id: int,
    seeds: Sequence[int],
    coupled: bool = True,
    shift_logits: bool = False,
    attention_mask: Optional[torch.Tensor] = None,
    row_offset: int = 0,
    total_batch: Optional[int] = None,
    block_diffusion: bool = False,
    block_length: int = 32,
) -> torch.Tensor:
    """Monte Carlo ELBO estimator with antithetic mask sharing and coupled sampling (Eq. 3 & 34).

    Returns:
        elbo: Sequence-level ELBO estimate of shape [B].
    """
    if len(seeds) == 0:
        raise ValueError("seeds must contain at least one Monte Carlo seed.")

    bs, total_len = seq.shape
    comp_len = total_len - prompt_len
    targets = seq[:, prompt_len:]

    total_elbo = torch.zeros(bs, device=seq.device, dtype=torch.float32)

    for seed in seeds:
        noisy_seq, mask_ratio = forward_process(
            seq,
            prompt_len,
            mask_id,
            seed=seed,
            row_offset=row_offset,
            total_batch=total_batch,
        )
        mask_kept = noisy_seq[:, prompt_len:] == mask_id
        p_mask = mask_ratio.expand(-1, comp_len)

        loss_primary = torch.zeros(bs, comp_len, device=seq.device, dtype=torch.float32)
        if mask_kept.any():
            masked_logits = _masked_completion_logits(
                model,
                seq,
                noisy_seq,
                prompt_len,
                comp_len,
                mask_kept,
                shift_logits,
                attention_mask,
                block_diffusion=block_diffusion,
                block_length=block_length,
            )
            ce = F.cross_entropy(masked_logits.float(), targets[mask_kept], reduction="none")
            loss_primary[mask_kept] = ce / p_mask[mask_kept]

        if coupled:
            coupled_seq = seq.clone()
            coupled_seq[:, prompt_len:] = torch.where(mask_kept, targets, mask_id)
            comp_mask_kept = ~mask_kept
            comp_p_mask = (float(comp_len) / float(comp_len + 1)) - p_mask

            loss_comp = torch.zeros(bs, comp_len, device=seq.device, dtype=torch.float32)
            if comp_mask_kept.any():
                comp_masked_logits = _masked_completion_logits(
                    model,
                    seq,
                    coupled_seq,
                    prompt_len,
                    comp_len,
                    comp_mask_kept,
                    shift_logits,
                    attention_mask,
                    block_diffusion=block_diffusion,
                    block_length=block_length,
                )
                comp_ce = F.cross_entropy(
                    comp_masked_logits.float(),
                    targets[comp_mask_kept],
                    reduction="none",
                )
                loss_comp[comp_mask_kept] = comp_ce / comp_p_mask[comp_mask_kept]

            sample_loss = 0.5 * (loss_primary + loss_comp)
        else:
            sample_loss = loss_primary

        total_elbo = total_elbo - sample_loss.sum(dim=-1)

    return total_elbo / float(len(seeds))
