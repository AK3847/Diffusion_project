"""Unit tests for ESPO core math, masking, ELBO estimation, and task verifiers."""

import json
import os

import pytest
import torch
import torch.nn as nn

from espo.diffusion import (
    _build_4d_causal_pad_mask,
    _build_block_diffusion_elbo_mask,
    estimate_elbo,
    forward_process,
    generate,
)
from espo.loss import compute_kl, espo_loss
from espo.tasks import (
    generate_countdown_samples,
    generate_sudoku_samples,
    load_task,
    score_completion,
)


class _DummyOutput:
    def __init__(self, logits: torch.Tensor):
        self.logits = logits


class _DummyMDLM(nn.Module):
    """Tiny deterministic bidirectional token-to-logit model for testing."""

    def __init__(self, vocab_size: int = 32, hidden: int = 16):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, hidden)
        self.proj = nn.Linear(hidden, vocab_size)

    def forward(self, input_ids: torch.Tensor, attention_mask=None):
        h = torch.tanh(self.emb(input_ids))
        return _DummyOutput(self.proj(h))


def test_forward_process_determinism_and_prompt_preservation():
    seq = torch.arange(20).unsqueeze(0).repeat(4, 1)  # [4, 20]
    prompt_len = 6
    mask_id = 99

    noisy_a, ratio_a = forward_process(seq, prompt_len=prompt_len, mask_id=mask_id, seed=12345)
    noisy_b, ratio_b = forward_process(seq, prompt_len=prompt_len, mask_id=mask_id, seed=12345)
    noisy_c, _ = forward_process(seq, prompt_len=prompt_len, mask_id=mask_id, seed=99999)

    assert torch.equal(noisy_a, noisy_b)
    assert torch.equal(ratio_a, ratio_b)
    assert not torch.equal(noisy_a, noisy_c)
    assert torch.equal(noisy_a[:, :prompt_len], seq[:, :prompt_len])

    comp_len = seq.shape[1] - prompt_len
    actual_counts = (noisy_a[:, prompt_len:] == mask_id).sum(dim=1)
    expected_counts = torch.round(ratio_a.squeeze(1) * (comp_len + 1)).long()
    assert torch.equal(actual_counts, expected_counts)


def test_estimate_elbo_coupled_and_boundary_cases():
    torch.manual_seed(0)
    vocab_size, mask_id, prompt_len, comp_len = 32, 31, 4, 8
    model = _DummyMDLM(vocab_size=vocab_size)
    # Batch size == comp_len + 1 guarantees stratified forward_process hits both l=0 and l=L
    seq = torch.randint(0, vocab_size - 1, (comp_len + 1, prompt_len + comp_len))

    seeds = [0, 1]
    elbo_coupled = estimate_elbo(model, seq, prompt_len, mask_id, seeds=seeds, coupled=True)
    elbo_uncoupled = estimate_elbo(model, seq, prompt_len, mask_id, seeds=seeds, coupled=False)

    assert elbo_coupled.shape == (comp_len + 1,)
    assert elbo_uncoupled.shape == (comp_len + 1,)
    assert torch.isfinite(elbo_coupled).all()
    assert torch.isfinite(elbo_uncoupled).all()

    # Gradient flow check
    elbo_coupled.sum().backward()
    grad_norm = sum(p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None)
    assert grad_norm > 0.0


def test_estimate_elbo_batch_slice_invariance():
    torch.manual_seed(3)
    model = _DummyMDLM(vocab_size=24).eval()
    seq = torch.randint(0, 23, (6, 12))
    with torch.no_grad():
        full = estimate_elbo(model, seq, prompt_len=4, mask_id=23, seeds=[42, 99], coupled=True)
        part1 = estimate_elbo(
            model, seq[:2], prompt_len=4, mask_id=23, seeds=[42, 99], coupled=True, row_offset=0, total_batch=6
        )
        part2 = estimate_elbo(
            model, seq[2:], prompt_len=4, mask_id=23, seeds=[42, 99], coupled=True, row_offset=2, total_batch=6
        )
    assert torch.allclose(full, torch.cat([part1, part2], dim=0), atol=1e-5)


def test_estimate_elbo_shift_logits_path():
    torch.manual_seed(1)
    model = _DummyMDLM(vocab_size=24)
    seq = torch.randint(0, 23, (2, 10))
    elbo = estimate_elbo(model, seq, prompt_len=4, mask_id=23, seeds=[7, 11], coupled=True, shift_logits=True)
    assert elbo.shape == (2,)
    assert torch.isfinite(elbo).all()


def test_generate_smoke():
    torch.manual_seed(2)
    model = _DummyMDLM(vocab_size=24)
    prompt_ids = torch.randint(0, 20, (2, 5))
    attn = torch.ones_like(prompt_ids)
    out = generate(
        model,
        prompt_ids=prompt_ids,
        attention_mask=attn,
        mask_id=23,
        gen_length=8,
        steps=4,
        block_length=4,
        temperature=0.0,
    )
    assert out.shape == (2, 13)
    assert torch.equal(out[:, :5], prompt_ids)
    assert (out[:, 5:] != 23).all()


def test_generate_fast_dllm_threshold_parallel():
    torch.manual_seed(2)
    model = _DummyMDLM(vocab_size=24)
    prompt_ids = torch.randint(0, 20, (2, 5))
    attn = torch.ones_like(prompt_ids)
    out = generate(
        model,
        prompt_ids=prompt_ids,
        attention_mask=attn,
        mask_id=23,
        gen_length=8,
        steps=4,
        block_length=4,
        temperature=0.0,
        use_prefix_cache=True,
        confidence_threshold=0.05,
    )
    assert out.shape == (2, 13)
    assert torch.equal(out[:, :5], prompt_ids)
    assert (out[:, 5:] != 23).all()


def test_block_diffusion_mask_no_leakage_and_causal_structure():
    # prompt_len=4 (with 1 left pad token on row 0), comp_len=6, block_length=2 -> 3 blocks
    attn = torch.tensor([[0, 1, 1, 1], [1, 1, 1, 1]])
    mask = _build_block_diffusion_elbo_mask(
        attn_mask_2d=attn, prompt_len=4, comp_len=6, block_length=2, dtype=torch.float32, device=torch.device("cpu")
    )
    assert mask.shape == (2, 1, 16, 16)
    allowed = mask == 0.0

    # Row 0: left-padded kv=0 must never be attended to
    assert not allowed[0, 0, :, 0].any()
    assert allowed[1, 0, 10:, 0].all()

    # Noisy block 0 (queries 10, 11): attends to prompt [0..3], NOT clean blocks [4..9], YES noisy [10, 11]
    assert not allowed[1, 0, 10:12, 4:10].any()
    assert allowed[1, 0, 10:12, 10:12].all()
    assert not allowed[1, 0, 10:12, 12:16].any()

    # Noisy block 1 (queries 12, 13): attends to prompt + clean block 0 [4, 5], NOT clean block 1 [6, 7], YES noisy [12, 13]
    assert allowed[1, 0, 12:14, 4:6].all()
    assert not allowed[1, 0, 12:14, 6:10].any()
    assert allowed[1, 0, 12:14, 12:14].all()
    assert not allowed[1, 0, 12:14, 10:12].any()


def test_kl_estimators_and_espo_loss():
    elbo_theta = torch.tensor([-10.0, -20.0], requires_grad=True)
    elbo_ref = torch.tensor([-10.0, -22.0])
    elbo_old = torch.tensor([-10.0, -22.0])
    advantages = torch.tensor([1.0, -1.0])

    k2 = compute_kl(elbo_theta, elbo_ref, estimator="k2")
    k3 = compute_kl(elbo_theta, elbo_ref, estimator="k3")
    k1 = compute_kl(elbo_theta, elbo_ref, estimator="k1")

    assert torch.isclose(k2[0], torch.tensor(0.0))
    assert torch.isclose(k2[1], torch.tensor(2.0))
    assert torch.isclose(k3[1], torch.exp(torch.tensor(-2.0)) - 1.0 + 2.0)
    assert torch.isclose(k1[1], torch.tensor(2.0))

    with pytest.raises(ValueError):
        compute_kl(elbo_theta, elbo_ref, estimator="invalid")

    loss, metrics = espo_loss(
        elbo_theta=elbo_theta,
        elbo_old=elbo_old,
        advantages=advantages,
        seq_len=10,
        clip_eps=0.2,
        elbo_ref=elbo_ref,
        beta=0.01,
        kl_estimator="k2",
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert elbo_theta.grad is not None and torch.isfinite(elbo_theta.grad).all()
    assert metrics["kl"] >= 0.0

    # Clipping check for large positive/negative ratio shifts
    elbo_hi = torch.tensor([100.0, -100.0])
    elbo_base = torch.tensor([0.0, 0.0])
    adv = torch.tensor([1.0, -1.0])
    clip_loss, clip_metrics = espo_loss(
        elbo_theta=elbo_hi,
        elbo_old=elbo_base,
        advantages=adv,
        seq_len=10,
        clip_eps=0.2,
        beta=0.0,
    )
    assert clip_metrics["clip_frac"] == pytest.approx(1.0)
    # Clipped values: 1.2 * 1.0 = 1.2 and 0.8 * (-1.0) = -0.8 -> mean = 0.2 -> negated = -0.2
    assert torch.isclose(clip_loss, torch.tensor(-0.2))


def test_sudoku_generator_and_scorer():
    samples = generate_sudoku_samples(5, seed=42)
    assert len(samples) == 5
    s = samples[0]
    sol = s.metadata["solution"]
    assert len(sol) == 16 and set(sol) == {"1", "2", "3", "4"}

    rew_perfect, exact_perfect = score_completion("sudoku", f"<answer>\n{sol}\n</answer>", s.metadata)
    assert rew_perfect == pytest.approx(1.0)
    assert exact_perfect is True

    rew_bad, exact_bad = score_completion("sudoku", "no tags here", s.metadata)
    assert rew_bad == 0.0 and exact_bad is False

    # Echoing the unsolved puzzle with '0's gets 0.0 because empty cells ('0') never match solution ('1'-'4')
    meta = {"puzzle": "1002000423410023", "solution": "1432321423414123"}
    rew_echo, exact_echo = score_completion("sudoku", "<answer>\n1002000423410023\n</answer>", meta)
    assert rew_echo == 0.0 and exact_echo is False

    # Partial/truncated output receives proportional empty-cell credit (ESPO paper reward)
    rew_partial, exact_partial = score_completion("sudoku", "<answer>\n14323214\n</answer>", meta)
    assert rew_partial == pytest.approx(5.0 / 7.0) and exact_partial is False

    # Bundled unique-puzzle CSV loads disjoint train and test splits
    train_set = load_task("sudoku", split="train")
    test_set = load_task("sudoku", split="test")
    assert len(train_set) == 2000 and len(test_set) == 500
    assert {x.metadata["puzzle"] for x in train_set}.isdisjoint({x.metadata["puzzle"] for x in test_set})


def test_countdown_generator_and_scorer():
    samples = generate_countdown_samples(5, seed=7)
    assert len(samples) == 5
    nums = [12, 5, 3]
    meta = {"nums": nums, "target": 57}

    # ESPO reward: 1.0 correct, 0.1 any <answer> tag that is wrong/invalid, 0.0 no tag.
    rew_ok, ok = score_completion("countdown", "<answer>12 * 5 - 3</answer>", meta)
    assert rew_ok == 1.0 and ok is True

    rew_ok_nl, ok_nl = score_completion("countdown", "<reasoning>..</reasoning>\n<answer>\n(12*5)-3\n</answer>", meta)
    assert rew_ok_nl == 1.0 and ok_nl is True

    rew_fmt, ok_fmt = score_completion("countdown", "<answer>12 + 5 + 3</answer>", meta)
    assert rew_fmt == pytest.approx(0.1) and ok_fmt is False

    rew_cheat, ok_cheat = score_completion("countdown", "<answer>57</answer>", meta)
    assert rew_cheat == pytest.approx(0.1) and ok_cheat is False

    rew_unsafe, ok_unsafe = score_completion("countdown", "<answer>__import__('os')</answer>", meta)
    assert rew_unsafe == pytest.approx(0.1) and ok_unsafe is False

    rew_div0, ok_div0 = score_completion("countdown", "<answer>12 / (5 - 5) + 3</answer>", {"nums": [12, 5, 5, 3], "target": 1})
    assert rew_div0 == pytest.approx(0.1) and ok_div0 is False

    rew_no_tag, ok_no_tag = score_completion("countdown", "57", meta)
    assert rew_no_tag == 0.0 and ok_no_tag is False


def test_countdown_paper_test_set_and_prompt():
    test = load_task("countdown", split="test")
    assert len(test) == 256
    first = test[0]
    assert first.metadata == {"nums": [30, 100, 93], "target": 23}
    content = first.prompt[0]["content"]
    assert content.startswith("\nRespond in the following format:\n<reasoning>")
    assert "Using only the numbers [30, 100, 93], create an arithmetic expression that evaluates to exactly 23." in content
    assert len(load_task("countdown", split="test", num_samples=10)) == 10


def test_block_causal_prompt_mask():
    m = _build_4d_causal_pad_mask(None, seq_len=8, dtype=torch.float32, device=torch.device("cpu"), block_length=4)
    allowed = (m == 0.0)[0, 0]
    assert allowed[0, 3] and allowed[3, 0]          # bidirectional inside block 0
    assert not allowed[3, 4] and allowed[4, 3]      # block 1 sees block 0, not vice versa
    causal = _build_4d_causal_pad_mask(None, seq_len=4, dtype=torch.float32, device=torch.device("cpu"))
    assert torch.equal((causal == 0.0)[0, 0], torch.tril(torch.ones(4, 4, dtype=torch.bool)))


class _TinyBackbone(nn.Module):
    """Stand-in for a Qwen3 backbone: per-token embedding, ignores attention (KV cache unused)."""

    def __init__(self, vocab_size: int, hidden: int = 8):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, hidden)

    def forward(self, input_ids, attention_mask=None, position_ids=None, past_key_values=None, use_cache=False):
        class _Cache:
            def crop(self, n):
                pass

        class _Out:
            pass

        out = _Out()
        out.last_hidden_state = self.emb(input_ids)
        out.past_key_values = past_key_values if past_key_values is not None else _Cache()
        return out


class _TinyBlockLM(nn.Module):
    def __init__(self, vocab_size: int, stop_id: int):
        super().__init__()
        self.model = _TinyBackbone(vocab_size)
        self.lm_head = nn.Linear(8, vocab_size)
        with torch.no_grad():
            self.lm_head.weight.zero_()
            self.lm_head.bias.zero_()
            self.lm_head.bias[stop_id] = 10.0  # always predicts the stop token


def test_block_diffusion_per_row_stop_pads_remaining_blocks():
    vocab, mask_id, stop_id, pad_id = 24, 23, 5, 7
    model = _TinyBlockLM(vocab, stop_id)
    prompt_ids = torch.randint(10, 20, (2, 4))
    out = generate(
        model,
        prompt_ids=prompt_ids,
        attention_mask=torch.ones_like(prompt_ids),
        mask_id=mask_id,
        gen_length=12,
        steps=12,
        block_length=4,
        temperature=0.0,
        confidence_threshold=0.9,
        block_diffusion=True,
        eos_token_id=[pad_id, stop_id],
    )
    comp = out[:, 4:]
    assert (comp[:, :4] == stop_id).all()   # first block decoded
    assert (comp[:, 4:] == pad_id).all()    # later blocks padded, never decoded
    assert not (out == mask_id).any()


def test_gsm8k_scorer():
    meta = {"answer": "42"}
    assert score_completion("gsm8k", "Reasoning... \\boxed{42}", meta) == (1.0, True)
    assert score_completion("gsm8k", "Reasoning... \\boxed{1,000}", {"answer": "1000"}) == (1.0, True)
    assert score_completion("gsm8k", "Reasoning... \\boxed{41}", meta) == (0.0, False)


def test_trainer_runs_base_eval_and_periodic_val(tmp_path):
    from espo.config import ESPOConfig
    from espo.tasks import TaskSample
    from espo.trainer import ESPOTrainer

    class _MockTokenizer:
        eos_token_id = 0

        def apply_chat_template(self, msgs, add_generation_prompt=True, tokenize=False, **kwargs):
            return msgs[0]["content"]

        def __call__(self, texts, return_tensors="pt", padding=True, padding_side="left", add_special_tokens=False, **kwargs):
            ids = torch.ones((len(texts), 4), dtype=torch.long)
            return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

        def batch_decode(self, ids, skip_special_tokens=True):
            return ["\\boxed{42}" for _ in range(ids.shape[0])]

        def save_pretrained(self, path):
            pass

    class _MockModel(_DummyMDLM):
        def save_pretrained(self, path):
            pass

    model = _MockModel(vocab_size=24)
    tok = _MockTokenizer()
    cfg = ESPOConfig(
        use_lora=False,
        beta=0.0,
        gen_length=4,
        diffusion_steps=2,
        block_length=4,
        prompts_per_step=1,
        group_size=2,
        gen_batch_size=2,
        micro_batch_size=2,
        num_iterations=1,
        num_mc=1,
        total_steps=1,
        save_every=0,
        eval_every=1,
        eval_samples=None,
        eval_preview_count=1,
        output_dir=str(tmp_path),
    )
    train_samples = [TaskSample(prompt=[{"role": "user", "content": "q"}], metadata={"answer": "42"})]
    val_samples = [
        TaskSample(prompt=[{"role": "user", "content": f"v{i}"}], metadata={"answer": "42"})
        for i in range(3)
    ]

    trainer = ESPOTrainer(model=model, tokenizer=tok, mask_token_id=23, task_name="gsm8k", config=cfg)
    trainer.train(train_samples, val_dataset=val_samples)

    base_eval_file = tmp_path / "base_eval.json"
    history_file = tmp_path / "eval_history.jsonl"
    assert base_eval_file.is_file()
    assert history_file.is_file()

    base_data = json.loads(base_eval_file.read_text(encoding="utf-8"))
    assert base_data["step"] == 0
    assert base_data["num_samples"] == 3
    assert base_data["val_accuracy"] == pytest.approx(1.0)

    history = [json.loads(line) for line in history_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [row["step"] for row in history] == [0, 1]
    assert history[1]["val_accuracy_delta"] == pytest.approx(0.0)


def _run_trainer_counting_elbo(tmp_path, monkeypatch, **cfg_overrides):
    """Run one ESPO step with a mock model and record every estimate_elbo call."""
    import espo.trainer as trainer_mod
    from espo.config import ESPOConfig
    from espo.tasks import TaskSample
    from espo.trainer import ESPOTrainer

    calls = []
    real = trainer_mod.estimate_elbo

    def counting(model, *args, **kwargs):
        calls.append({"grad": torch.is_grad_enabled(), "seeds": tuple(kwargs["seeds"])})
        return real(model, *args, **kwargs)

    monkeypatch.setattr(trainer_mod, "estimate_elbo", counting)

    class _Tok:
        eos_token_id = 0

        def apply_chat_template(self, msgs, add_generation_prompt=True, tokenize=False, **kwargs):
            return msgs[0]["content"]

        def __call__(self, texts, **kwargs):
            ids = torch.ones((len(texts), 4), dtype=torch.long)
            return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

        def batch_decode(self, ids, skip_special_tokens=True):
            # Different rewards within the group so the update is not skipped.
            return ["\\boxed{42}" if i % 2 == 0 else "\\boxed{0}" for i in range(ids.shape[0])]

        def save_pretrained(self, path):
            pass

    class _Model(_DummyMDLM):
        def save_pretrained(self, path):
            pass

    base = dict(
        use_lora=False, beta=0.01, gen_length=4, diffusion_steps=2, block_length=4,
        prompts_per_step=1, group_size=2, gen_batch_size=2, micro_batch_size=2,
        num_iterations=4, num_mc=1, total_steps=1, save_every=0, eval_every=0,
        output_dir=str(tmp_path),
    )
    base.update(cfg_overrides)
    trainer = ESPOTrainer(model=_Model(vocab_size=24), tokenizer=_Tok(), mask_token_id=23, task_name="gsm8k", config=ESPOConfig(**base))
    trainer.train([TaskSample(prompt=[{"role": "user", "content": "q"}], metadata={"answer": "42"})])
    return calls


def test_share_masks_computes_old_and_ref_once(tmp_path, monkeypatch):
    # Fresh masks (paper): old ELBO for updates 1..3 + ref ELBO for 4 updates = 7 no-grad passes.
    fresh = _run_trainer_counting_elbo(tmp_path / "fresh", monkeypatch)
    assert sum(not c["grad"] for c in fresh) == 3 + 4
    assert len({c["seeds"] for c in fresh if c["grad"]}) == 4

    # L2: old ELBO free (reused from update 0), ref ELBO once; all updates share one mask set.
    shared = _run_trainer_counting_elbo(tmp_path / "shared", monkeypatch, share_masks=True)
    assert sum(not c["grad"] for c in shared) == 1
    assert len({c["seeds"] for c in shared}) == 1
    assert sum(c["grad"] for c in shared) == 4

    # Middle ground: refresh every 2 updates -> 2 mask groups: old for group 1, ref for both.
    mid = _run_trainer_counting_elbo(tmp_path / "mid", monkeypatch, mask_refresh_every=2)
    assert sum(not c["grad"] for c in mid) == 1 + 2
    assert len({c["seeds"] for c in mid if c["grad"]}) == 2

    metrics = [json.loads(l) for l in (tmp_path / "shared" / "metrics.jsonl").read_text().splitlines()]
    assert {"time_gen_s", "time_precompute_s", "time_update_s"} <= metrics[0].keys()


def test_keep_local_checkpoints_prunes_old_dirs(tmp_path):
    from espo.config import ESPOConfig
    from espo.trainer import ESPOTrainer

    class _Tok:
        eos_token_id = 0

        def save_pretrained(self, path):
            os.makedirs(path, exist_ok=True)

    class _Model(_DummyMDLM):
        def save_pretrained(self, path):
            os.makedirs(path, exist_ok=True)

    cfg = ESPOConfig(
        use_lora=False,
        output_dir=str(tmp_path),
        keep_local_checkpoints=2,
    )
    trainer = ESPOTrainer(model=_Model(vocab_size=24), tokenizer=_Tok(), mask_token_id=23, task_name="sudoku", config=cfg)
    for step in (50, 100, 150, 200):
        trainer._save_checkpoint(step)

    remaining = sorted(d.name for d in tmp_path.iterdir() if d.is_dir() and d.name.startswith("step_"))
    assert remaining == ["step_150", "step_200"]
