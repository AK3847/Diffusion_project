"""CPU unit tests for CMPO (Counterfactual Mask-Branching Policy Optimization)."""

import json
import os
import random

import pytest
import torch
import torch.nn as nn

from espo.cmpo import CMPOConfig, CMPOTrainer, cmpo_loss, select_counterfactual_mask
from espo.diffusion import forward_shared_masked_logits, generate, generate_counterfactual_branches
from espo.tasks import TaskSample


class _DummyOutput:
    def __init__(self, logits: torch.Tensor):
        self.logits = logits


class _DummyMDLM(nn.Module):
    def __init__(self, vocab_size: int = 24):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, 16)
        self.proj = nn.Linear(16, vocab_size)

    def forward(self, input_ids: torch.Tensor, attention_mask=None):
        return _DummyOutput(self.proj(self.emb(input_ids)))


def test_cmpo_loss_gibbs_weights_and_exact_kl():
    torch.manual_seed(0)
    num_prompts, group_size, prompt_len, comp_len, vocab = 2, 4, 3, 6, 16
    branches = torch.randint(0, vocab, (num_prompts * group_size, prompt_len + comp_len))
    mask_positions = [torch.tensor([1, 3, 5]), torch.tensor([0, 2, 4])]

    logits_ref = [torch.randn(3, vocab), torch.randn(3, vocab)]
    logits_theta_same = [l.clone().requires_grad_(True) for l in logits_ref]
    rewards = torch.tensor([[1.0, 0.2, 0.2, 0.2], [0.9, 0.1, 0.1, 0.1]])

    loss_same, m_same = cmpo_loss(
        logits_theta_same,
        logits_ref,
        branches,
        mask_positions,
        rewards,
        prompt_len=prompt_len,
        group_size=group_size,
        tau=0.5,
        beta=0.05,
    )
    assert m_same["kl"] == pytest.approx(0.0, abs=1e-6)
    assert m_same["margin"] == pytest.approx(0.0, abs=1e-6)
    assert m_same["ce_loss"] > 0.0
    loss_same.backward()
    assert all(l.grad is not None for l in logits_theta_same)

    # Non-constant logit perturbation must yield strictly positive analytical KL
    logits_theta_shifted = [(l * 1.8).detach().requires_grad_(True) for l in logits_ref]
    _, m_shifted = cmpo_loss(
        logits_theta_shifted,
        logits_ref,
        branches,
        mask_positions,
        rewards,
        prompt_len=prompt_len,
        group_size=group_size,
        tau=0.5,
        beta=0.05,
    )
    assert m_shifted["kl"] > 1e-3

    # Signed counterfactual gradients: winner token pushed UP, loser token pushed DOWN, shared token cancels
    pair_branches = torch.tensor(
        [
            [0, 0, 1, 5],  # winner at prompt_len=2: pos 0 -> 1, pos 1 -> 5
            [0, 0, 2, 5],  # loser at prompt_len=2: pos 0 -> 2, pos 1 -> 5 (shared)
        ],
        dtype=torch.long,
    )
    pair_logits = torch.zeros((2, 8), requires_grad=True)
    pair_loss, _ = cmpo_loss(
        [pair_logits],
        None,
        pair_branches,
        [torch.tensor([0, 1])],
        torch.tensor([[1.0, 0.0]]),
        prompt_len=2,
        group_size=2,
        tau=0.5,
        beta=0.0,
    )
    pair_loss.backward()
    assert pair_logits.grad[0, 1].item() < -0.1  # winner token logit pushed UP
    assert pair_logits.grad[0, 2].item() > 0.1   # loser token logit pushed DOWN
    assert torch.allclose(pair_logits.grad[1], torch.zeros(8), atol=1e-6)  # shared token cancels

    # Mode-seeking tie-break picks highest log-prob winner (no gradient on unchosen tied winner)
    tied_branches = torch.zeros((4, 6), dtype=torch.long)
    tied_branches[0, 3:] = 1
    tied_branches[1, 3:] = 2
    tied_logits = torch.zeros((3, 8))
    tied_logits[:, 2] = 5.0  # branch 1 has much higher log-prob than branch 0
    tied_logits.requires_grad_(True)
    tied_loss, _ = cmpo_loss(
        [tied_logits],
        [tied_logits.detach()],
        tied_branches,
        [torch.tensor([0, 1, 2])],
        torch.tensor([[1.0, 1.0, 0.0, 0.0]]),
        prompt_len=3,
        group_size=4,
        beta=0.0,
    )
    tied_loss.backward()
    assert tied_logits.grad[0, 2].item() < -0.1  # chosen winner token 2 pushed UP
    assert tied_logits.grad[0, 1].item() == pytest.approx(0.0, abs=1e-6)  # unchosen tied winner 1 untouched
    assert tied_logits.grad[0, 0].item() > 0.1   # loser token 0 pushed DOWN

    # Reward-gap weighting avoids /std blowup on low-spread all-wrong groups (9x ratio)
    logits_bad = [torch.zeros(3, vocab)]
    b6 = torch.zeros((6, 9), dtype=torch.long)
    for g in range(6):
        b6[g, 3] = g + 1  # distinct tokens at mask pos 0
    _, m_bad = cmpo_loss(
        logits_bad,
        logits_bad,
        b6,
        [torch.tensor([0, 1, 2])],
        torch.tensor([[0.1, 0.1, 0.1, 0.1, 0.1, 0.0]]),
        prompt_len=3,
        group_size=6,
        beta=0.0,
    )
    _, m_win = cmpo_loss(
        logits_bad,
        logits_bad,
        b6,
        [torch.tensor([0, 1, 2])],
        torch.tensor([[1.0, 0.1, 0.1, 0.1, 0.1, 0.1]]),
        prompt_len=3,
        group_size=6,
        beta=0.0,
    )
    assert m_win["ce_loss"] == pytest.approx(9.0 * m_bad["ce_loss"], rel=1e-5)

    # Margin saturation: once winner comfortably beats loser over ref, loss & grad shrink toward 0
    sat_ref = torch.zeros((2, 8))
    sat_theta = torch.zeros((2, 8))
    sat_theta[:, 1] = 10.0
    sat_theta[:, 2] = -10.0
    sat_theta.requires_grad_(True)
    sat_loss, m_sat = cmpo_loss(
        [sat_theta],
        [sat_ref],
        pair_branches,
        [torch.tensor([0, 1])],
        torch.tensor([[1.0, 0.0]]),
        prompt_len=2,
        group_size=2,
        tau=0.5,
        beta=0.0,
    )
    sat_loss.backward()
    assert m_sat["ce_loss"] < 1e-4
    assert sat_theta.grad.norm().item() < 1e-4

    # Identical masked tokens (even if unmasked downstream differs): safe zero loss without grad
    same_mask_branches = torch.zeros((4, 6), dtype=torch.long)
    same_mask_branches[0, 5] = 3  # differs only outside mask_positions [0, 1]
    zero_loss, m_zero = cmpo_loss(
        [torch.zeros((2, 8), requires_grad=True)],
        [torch.zeros((2, 8))],
        same_mask_branches,
        [torch.tensor([0, 1])],
        torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
        prompt_len=3,
        group_size=4,
        beta=0.05,
    )
    assert zero_loss.item() == 0.0
    assert not zero_loss.requires_grad
    assert m_zero == {"loss": 0.0, "ce_loss": 0.0, "kl": 0.0, "margin": 0.0}


def test_select_counterfactual_mask_block_and_full():
    base_seqs = torch.full((2, 12), 5, dtype=torch.long)  # prompt_len=4, gen_length=8
    base_seqs[0, 10] = 0  # stop token near end of block 1
    token_conf = torch.tensor(
        [
            [0.95, 0.99, 0.90, 0.92, 0.20, 0.98, 0.15, 0.95],  # lowest conf is block 1 (indices 4, 6)
            [0.10, 0.95, 0.20, 0.95, 0.90, 0.90, 0.90, 0.90],  # lowest conf is block 0 (indices 0, 2)
        ],
        dtype=torch.float32,
    )
    rng = random.Random(42)

    bmask, bblocks = select_counterfactual_mask(
        base_seqs=base_seqs,
        token_conf=token_conf,
        prompt_len=4,
        stop_ids=[0],
        block_diffusion=True,
        block_length=4,
        uncertainty_prob=1.0,
        min_mask_frac=0.5,
        max_mask_frac=0.5,
        rng=rng,
    )
    assert bblocks == [1, 0]
    assert bmask[0, 6].item() and bmask[0, 4].item()
    assert not bmask[0, :4].any()
    assert bmask[1, 0].item() and bmask[1, 2].item()
    assert not bmask[1, 4:].any()

    # Full-sequence selection respects active length and selects lowest confidence tokens
    fmask, fblocks = select_counterfactual_mask(
        base_seqs=base_seqs,
        token_conf=token_conf,
        prompt_len=4,
        stop_ids=[0],
        block_diffusion=False,
        block_length=4,
        uncertainty_prob=1.0,
        min_mask_frac=0.25,
        max_mask_frac=0.25,
        rng=rng,
    )
    assert fblocks is None
    assert not fmask[0, 7].item()  # beyond stop_id at index 6


def test_generate_counterfactual_branches_preserves_unmasked_context():
    torch.manual_seed(7)
    model = _DummyMDLM(vocab_size=24)
    mask_id = 23
    model.proj.bias.data[mask_id] = -100.0
    prompt_ids = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
    base_seqs, token_conf = generate(
        model,
        prompt_ids,
        attention_mask=torch.ones_like(prompt_ids),
        mask_id=mask_id,
        gen_length=8,
        steps=4,
        block_length=4,
        temperature=0.0,
        return_confidence=True,
    )
    assert base_seqs.shape == (2, 12)
    assert token_conf.shape == (2, 8)

    branch_mask = torch.zeros((2, 8), dtype=torch.bool)
    branch_mask[:, [1, 5]] = True
    branches = generate_counterfactual_branches(
        model=model,
        base_seqs=base_seqs,
        attention_mask=torch.ones_like(prompt_ids),
        prompt_len=4,
        mask_id=mask_id,
        branch_mask=branch_mask,
        group_size=3,
        steps=4,
        block_length=4,
        temperature=1.0,
    )
    assert branches.shape == (6, 12)
    assert not (branches[:, 4:] == mask_id).any()

    # Unmasked positions (~branch_mask) must stay bit-for-bit identical across all branches
    unmasked = ~branch_mask.repeat_interleave(3, dim=0)
    expected = base_seqs.repeat_interleave(3, dim=0)[:, 4:]
    assert torch.equal(branches[:, 4:][unmasked], expected[unmasked])

    # Shared forward pass runs on batch [P], NOT [P * G]
    logits_list, pos_list = forward_shared_masked_logits(
        model=model,
        base_seqs=base_seqs,
        prompt_len=4,
        mask_id=mask_id,
        branch_mask=branch_mask,
        attention_mask=torch.ones_like(prompt_ids),
    )
    assert len(logits_list) == 2
    assert logits_list[0].shape == (2, 24)
    assert torch.equal(pos_list[0], torch.tensor([1, 5]))


def test_cmpo_trainer_single_pass_per_prompt_and_eval(tmp_path, monkeypatch):
    import espo.cmpo as cmpo_mod

    forward_batch_sizes = []
    real_fwd = cmpo_mod.forward_shared_masked_logits

    def spy_fwd(model, base_seqs, *args, **kwargs):
        if torch.is_grad_enabled():
            forward_batch_sizes.append(base_seqs.shape[0])
        return real_fwd(model, base_seqs, *args, **kwargs)

    monkeypatch.setattr(cmpo_mod, "forward_shared_masked_logits", spy_fwd)

    class _Tok:
        eos_token_id = 0

        def apply_chat_template(self, msgs, add_generation_prompt=True, tokenize=False, **kwargs):
            return msgs[0]["content"]

        def __call__(self, texts, **kwargs):
            ids = torch.ones((len(texts), 4), dtype=torch.long)
            return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

        def batch_decode(self, ids, skip_special_tokens=True):
            return ["\\boxed{42}" if i % 2 == 0 else "\\boxed{0}" for i in range(ids.shape[0])]

        def save_pretrained(self, path):
            os.makedirs(path, exist_ok=True)

    class _Model(_DummyMDLM):
        def save_pretrained(self, path):
            os.makedirs(path, exist_ok=True)

    cfg = CMPOConfig(
        use_lora=False,
        gen_length=8,
        diffusion_steps=4,
        block_length=4,
        prompts_per_step=2,
        group_size=3,
        total_steps=2,
        save_every=1,
        keep_local_checkpoints=1,
        eval_every=2,
        output_dir=str(tmp_path),
    )
    samples = [TaskSample(prompt=[{"role": "user", "content": "q"}], metadata={"answer": "42"})]
    trainer = CMPOTrainer(model=_Model(vocab_size=24), tokenizer=_Tok(), mask_token_id=23, task_name="gsm8k", config=cfg)
    trainer.train(samples, val_dataset=samples)

    # Active batch size must be <= prompts_per_step (2), NEVER prompts_per_step * group_size (6)
    assert forward_batch_sizes == [2, 2]
    assert os.path.isfile(tmp_path / "base_eval.json")
    assert len([d for d in tmp_path.iterdir() if d.is_dir() and d.name.startswith("step_")]) == 1
    metrics = [json.loads(l) for l in (tmp_path / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(metrics) == 2
    assert {"time_base_gen_s", "time_branch_gen_s", "time_update_s", "any_solve_rate"} <= metrics[0].keys()


def test_solve_countdown_3_finds_valid_expression():
    import sys

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from espo.tasks import score_completion
    from sft_countdown import (
        format_countdown_reasoning,
        format_countdown_target,
        solve_countdown_3,
        solve_countdown_3_steps,
    )

    cases = [
        ([12, 5, 3], 57),
        ([8, 2, 4], 10),
        ([9, 3, 2], 5),
        ([10, 4, 2], 7),
        ([30, 100, 93], 23),
        ([83, 18, 75], 10),
    ]
    for nums, target in cases:
        sol = solve_countdown_3_steps(nums, target)
        assert sol is not None
        assert solve_countdown_3(nums, target) == sol["expr"]
        text = format_countdown_target(nums, target, sol["expr"])
        rew, ok = score_completion("countdown", text, {"nums": nums, "target": target})
        assert rew == pytest.approx(1.0) and ok is True

    # Exercise all 5 short varied reasoning styles and verify exact math & score == 1.0
    rng = random.Random(123)
    sol = solve_countdown_3_steps([83, 18, 75], 10)
    assert sol is not None
    styles_seen = set()
    for _ in range(30):
        trace = format_countdown_reasoning([83, 18, 75], 10, sol, rng)
        rew, ok = score_completion("countdown", trace, {"nums": [83, 18, 75], "target": 10})
        assert rew == pytest.approx(1.0) and ok is True
        assert "<reasoning>" in trace and "</reasoning>" in trace and "<answer>" in trace
        styles_seen.add(trace.splitlines()[1].split()[0])
    assert len(styles_seen) >= 4


def test_cmpo_loss_v1_mode():
    torch.manual_seed(1)
    logits_ref = [torch.randn(3, 12)]
    logits_theta = [(logits_ref[0] * 1.4).detach().requires_grad_(True)]
    branches = torch.randint(0, 12, (4, 6))
    rewards = torch.tensor([[1.0, 0.1, 0.1, 0.0]])
    loss, m = cmpo_loss(
        logits_theta,
        logits_ref,
        branches,
        [torch.tensor([0, 1, 2])],
        rewards,
        prompt_len=3,
        group_size=4,
        tau=0.5,
        beta=0.05,
        loss_mode="v1",
    )
    assert m["ce_loss"] > 0.0
    assert m["kl"] > 1e-3
    assert m["margin"] == 0.0
    loss.backward()
    assert logits_theta[0].grad is not None and logits_theta[0].grad.norm().item() > 0.0
