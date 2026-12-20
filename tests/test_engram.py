import math
from pathlib import Path

import pytest
import torch

from conftest import tiny_cfg
from lumen.config import ModelConfig
from lumen.generate import generate
from lumen.model import (
	LumenModel, build_model, count_active_params, count_params, count_pkm_params,
	flops_per_byte, lm_loss,
)
from lumen.modules.engram import (
	EngramMemory, compute_fixed_chunk_tokens, compute_patch_tokens,
	patch_token_from_bytes,
)
from lumen.modules.memory import StaticMemory
from lumen.optim import (
	SparseRowRMS, build_optimizers, is_sparse_static_param, split_params_detailed,
)
from lumen.train import load_checkpoint, save_checkpoint


def _engram_cfg(**kw) -> ModelConfig:
	base = dict(
		use_static_memory=True, static_memory_type="engram",
		engram_max_ngram_size=3, engram_heads=2, engram_head_dim=8,
		engram_vocab_size=64, engram_sparse=True,
	)
	base.update(kw)
	return tiny_cfg(**base)


def _run_chunks(model, x, chunk_sizes):
	cache = model.init_cache()
	outs = []
	pos = 0
	for sz in chunk_sizes:
		outs.append(model.forward_cached(x[:, pos : pos + sz], cache))
		pos += sz
	assert pos == x.shape[1]
	return torch.cat(outs, dim=1)


def test_engram_config_defaults_and_validation():
	# PKM remains the default static-memory backend.
	m_pkm = LumenModel(tiny_cfg(use_static_memory=True))
	assert isinstance(m_pkm.core.static_memory, StaticMemory)
	assert not hasattr(m_pkm.core.static_memory, "is_engram")

	m_eng = LumenModel(_engram_cfg())
	assert isinstance(m_eng.core.static_memory, EngramMemory)
	assert m_eng.core.static_memory.is_engram
	assert m_eng.core.static_memory.requires_tokens

	with pytest.raises(ValueError, match="Unknown static_memory_type"):
		LumenModel(tiny_cfg(use_static_memory=True, static_memory_type="bogus"))
	with pytest.raises(AssertionError):
		LumenModel(_engram_cfg(engram_max_ngram_size=1))


def test_engram_patch_token_hashing():
	torch.manual_seed(0)
	x = torch.randint(0, 256, (2, 12))
	# Fixed patches: full hashing matches chunked hashing and single-patch hashing.
	full = compute_fixed_chunk_tokens(x, 4, max_patch_size=4)
	parts = torch.cat([
		compute_fixed_chunk_tokens(x[:, :4], 4, max_patch_size=4),
		compute_fixed_chunk_tokens(x[:, 4:12], 4, max_patch_size=4),
	], dim=1)
	assert torch.equal(full, parts)
	assert full.shape == (2, 3)
	assert (full >= 1).all()

	pids = torch.arange(12, device=x.device).div(4, rounding_mode="floor").unsqueeze(0).expand(2, -1)
	full_var = compute_patch_tokens(x, pids, 3, max_patch_size=4, lowercase=False)
	assert torch.equal(full_var, torch.stack([
		patch_token_from_bytes(x[:, :4], 4, lowercase=False),
		patch_token_from_bytes(x[:, 4:8], 4, lowercase=False),
		patch_token_from_bytes(x[:, 8:12], 4, lowercase=False),
	], dim=1))

	# ASCII lowercase folding is deterministic and case-insensitive on letters only.
	upper = torch.tensor([[ord("A"), ord("B"), 33, 0] for _ in range(2)])
	lower = torch.tensor([[ord("a"), ord("b"), 33, 0] for _ in range(2)])
	assert torch.equal(
		patch_token_from_bytes(upper, 4, lowercase=True),
		patch_token_from_bytes(lower, 4, lowercase=True),
	)
	assert not torch.equal(
		patch_token_from_bytes(upper, 4, lowercase=False),
		patch_token_from_bytes(lower, 4, lowercase=False),
	)
	# Byte 0 stays a valid non-padding token.
	zero = torch.zeros((1, 4), dtype=torch.long)
	assert patch_token_from_bytes(zero, 4).item() > 0

	# Variable length patches hash only their own bytes, independent of trailing padding.
	a = torch.tensor([[10, 20, 30, 40]])
	pids_v = torch.tensor([[0, 0, 1, 1]])
	toks = compute_patch_tokens(a, pids_v, 2, max_patch_size=4)
	short = compute_patch_tokens(torch.tensor([[10, 20]]), torch.tensor([[0, 0]]), 1, max_patch_size=4)
	assert torch.equal(toks[0, :1], short[0, :1])


def test_engram_forward_shapes_and_stats():
	torch.manual_seed(0)
	m = build_model(_engram_cfg(patcher="space", max_patch_size=5, entropy_max_concepts=8))
	y = m(torch.randint(0, 256, (2, 32)))
	assert y.shape == (2, 32, 256)
	sm = m.core.static_memory
	st = sm.usage_stats()
	assert st["selections"] > 0
	assert st["hit_frac"] > 0 and st["gate_rms"] > 0
	assert 0.0 < st["alpha_mean"] < 1.0
	sm.reset_stats()
	assert sm.usage_stats()["selections"] == 0


def _strict_engram_cfg(patcher: str, **kw) -> ModelConfig:
	base = dict(
		patcher=patcher, max_patch_size=5, entropy_max_concepts=8,
		use_context_memory=True, context_chunk_size=3, context_intra_chunk=True,
		use_router=True, router_mode="ouro", router_threshold=0.5,
		dec_multi_slot_layer=1, dec_multi_slot_k=2,
		dec_fast_mem_layer=1, dec_fast_mem_heads=2, dec_fast_mem_chunk=3,
		dec_global_layer=1, dec_layers=2, enc_layers=1, core_layers=2,
		local_window=12, core_window=4, n_loops=3,
	)
	if patcher == "fixed":
		base.update(patch_size=4)
		base.pop("entropy_max_concepts")
	if patcher == "entropy":
		base.update(entropy_threshold=7.95, entropy_delta=0.05)
	base.update(kw)
	return _engram_cfg(**base)


@pytest.mark.parametrize("patcher,max_concepts", [
	("fixed", None),
	("space", None),
	("space", 4),
	("entropy", None),
	("entropy", 4),
])
def test_engram_strict_byte_causality(patcher, max_concepts):
	torch.manual_seed(1)
	kw = {}
	if max_concepts is not None:
		kw["entropy_max_concepts"] = max_concepts
	m = LumenModel(_strict_engram_cfg(patcher, **kw)).eval()
	T = 32 if patcher == "fixed" else 36
	x = torch.randint(0, 256, (1, T))
	with torch.no_grad():
		base = m(x)
		for t in (0, 3, 7, 15, T - 1):
			x2 = x.clone()
			x2[0, t] = (x2[0, t] + 1) % 256
			mut = m(x2)
			assert torch.allclose(mut[:, :t], base[:, :t], atol=1e-5), (patcher, max_concepts, t)
			assert not torch.allclose(mut[:, t:], base[:, t:]), (patcher, max_concepts, t)


@pytest.mark.parametrize("patcher,max_concepts", [
	("fixed", None),
	("space", None),
	("space", 4),
	("entropy", None),
	("entropy", 4),
])
def test_engram_cached_matches_parallel_across_patchers(patcher, max_concepts):
	torch.manual_seed(2)
	kw = {}
	if max_concepts is not None:
		kw["entropy_max_concepts"] = max_concepts
	m = LumenModel(_strict_engram_cfg(patcher, **kw)).eval()
	T = 32 if patcher == "fixed" else 36
	x = torch.randint(0, 256, (1, T))
	with torch.no_grad():
		full = m(x)
		by_one = _run_chunks(m, x, [1] * T)
		prefill = _run_chunks(m, x, [11] + [1] * (T - 11))
		mixed_chunks = [1, 2, 5, 4, 9, T - 21] if T == 32 else [2, 6, 13, 4, 11]
		mixed = _run_chunks(m, x, mixed_chunks)
	assert torch.allclose(by_one, full, atol=2e-4), (patcher, max_concepts, (by_one - full).abs().max().item())
	assert torch.allclose(prefill, full, atol=2e-4)
	assert torch.allclose(mixed, full, atol=2e-4)


def test_engram_snapshot_generation_and_speculative_decode():
	torch.manual_seed(3)
	m = LumenModel(_strict_engram_cfg(
		"space", entropy_max_concepts=8, mtp_steps=2, mtp_loss_weight=0.25, mtp_hidden_mult=1.0,
	)).eval()
	x = torch.randint(0, 256, (1, 36))
	wrong = torch.randint(0, 256, (1, 7))
	with torch.no_grad():
		full = m(x)
		cache = m.init_cache()
		y1 = m.forward_cached(x[:, :15], cache)
		snap = cache.snapshot()
		_ = m.forward_cached(wrong, cache)
		cache.restore(snap)
		y2 = m.forward_cached(x[:, 15:], cache)
		# Double restore yields identical continuation.
		cache.restore(snap)
		y2_again = m.forward_cached(x[:, 15:], cache)
	assert torch.allclose(torch.cat([y1, y2], dim=1), full, atol=2e-4)
	assert torch.equal(y2, y2_again)

	# Greedy cached decode equals uncached prefill decode.
	prompt = b"Hello Engram"
	cached = generate(m, prompt, max_new=24, temperature=0.0, stop_byte=None, use_cache=True)
	uncached = generate(m, prompt, max_new=24, temperature=0.0, stop_byte=None, use_cache=False)
	assert cached == uncached and len(cached) == 24

	# Lossless MTP speculative decoding equals plain autoregressive cached decode.
	ar = generate(m, prompt, max_new=30, temperature=0.0, stop_byte=None, use_cache=True, speculative=False)
	stats: dict = {}
	spec = generate(
		m, prompt, max_new=30, temperature=0.0, stop_byte=None, use_cache=True,
		speculative=True, stats=stats,
	)
	assert spec == ar
	assert stats["generated_bytes"] == 30


def test_engram_sparse_training_and_optimizer_grouping():
	torch.manual_seed(4)
	cfg = _engram_cfg(
		d_core=32, n_heads_core=2, n_loops=2, core_layers=1, enc_layers=1, dec_layers=1,
		patcher="fixed", patch_size=4, use_context_memory=False, use_router=False,
	)
	m = LumenModel(cfg).train()
	sm = m.core.static_memory
	muon, adamw_base, adamw_pkm, sparse = split_params_detailed(m)
	muon_names = {n for n, _ in muon}
	base_names = {n for n, _ in adamw_base}
	pkm_names = {n for n, _ in adamw_pkm}
	sparse_names = {n for n, _ in sparse}
	assert sparse_names == {"core.static_memory.embedding.weight"}
	assert "core.static_memory.embedding.weight" not in muon_names | base_names | pkm_names
	for name in (
		"core.static_memory.key_proj.weight", "core.static_memory.value_proj.weight",
		"core.static_memory.gated.gate", "core.static_memory.conv.weight",
	):
		assert name in pkm_names, name
	assert is_sparse_static_param(m, "core.static_memory.embedding.weight")
	assert not is_sparse_static_param(m, "core.static_memory.value_proj.weight")

	opts = build_optimizers(m, 3e-3, pkm_lr_mult=4.0, pkm_key_lr_mult=2.0)
	sparse_opt = next(o for o in opts if isinstance(o, SparseRowRMS))
	assert sparse_opt.param_groups[0]["lr"] == pytest.approx(0.012)
	adam = next(o for o in opts if isinstance(o, torch.optim.AdamW))
	lrs_by_param = {}
	for g in adam.param_groups:
		for p in g["params"]:
			lrs_by_param[id(p)] = g["lr"]
	assert lrs_by_param[id(sm.value_proj.weight)] == pytest.approx(0.006)
	assert lrs_by_param[id(sm.embedding.weight)] != pytest.approx(0.006) if id(sm.embedding.weight) in lrs_by_param else True

	x = torch.randint(0, 256, (2, 32))
	y = torch.roll(x, -1, dims=1)
	weight = sm.embedding.weight
	losses = []
	for _ in range(4):
		before = weight.detach().clone()
		logits = m(x)
		loss, _ = lm_loss(logits, y)
		loss.backward()
		assert weight.grad is not None and weight.grad.is_sparse
		g = weight.grad.coalesce()
		rows = g.indices()[0]
		touched = rows.unique()
		row_norms = g.values().float().norm(dim=-1)
		updated = rows[row_norms > 0].unique()
		assert sm.value_proj.weight.grad is not None and torch.isfinite(sm.value_proj.weight.grad).all()
		for o in opts:
			o.step()
		m.zero_grad(set_to_none=True)
		diff = (weight.detach() - before).abs().amax(dim=-1)
		assert (diff[updated] > 0).all(), "touched sparse rows were not updated"
		untouched = torch.ones(weight.shape[0], dtype=torch.bool)
		untouched[touched] = False
		assert diff[untouched].max().item() == 0.0, "untouched sparse rows changed"
		losses.append(loss.item())
	assert math.isfinite(losses[-1]) and losses[-1] < losses[0]

	# Dense Engram params also train; grad checkpointing matches plain forward.
	sm.value_proj.weight.grad = None
	logits = m(x)
	(lm_loss(logits, y)[0]).backward()
	assert sm.key_proj.weight.grad is not None and sm.value_proj.weight.grad.abs().sum() > 0
	assert sm.conv.weight.grad is not None and sm.conv.weight.grad.abs().sum() > 0
	m.zero_grad(set_to_none=True)
	m.eval()
	with torch.no_grad():
		a = m(x)
	m.train()
	m.set_grad_ckpt(True)
	b = m(x)
	assert torch.allclose(a, b, atol=1e-5)


def test_engram_freeze_counts_flops_and_checkpoint_resume(tmp_path: Path):
	torch.manual_seed(5)
	cfg = _engram_cfg(
		d_core=32, n_heads_core=2, n_loops=2, patch_size=4,
		use_context_memory=False, use_router=False,
	)
	m = LumenModel(cfg).train()
	sm = m.core.static_memory
	total = count_params(m, include_frozen=True)
	active = count_active_params(m)
	pkm = count_pkm_params(m)
	assert pkm == sum(p.numel() for p in sm.parameters())
	assert active == total - sm.embedding.weight.numel()
	assert math.isfinite(flops_per_byte(m)) and flops_per_byte(m) > 0
	assert not is_sparse_static_param(LumenModel(tiny_cfg(use_static_memory=False)), "x")

	# sft_freeze_pkm freezes sparse table + learned keys, keeps value/conv/gate trainable.
	m.apply_freeze_policy("sft_freeze_pkm")
	trainable = {n for n, p in m.named_parameters() if p.requires_grad}
	frozen = {n for n, p in m.named_parameters() if not p.requires_grad}
	for n in (
		"core.static_memory.embedding.weight",
		"core.static_memory.key_proj.weight",
		"core.static_memory.key_proj.bias",
		"core.static_memory.key_norm.weight",
	):
		assert n in frozen, n
	for n in (
		"core.static_memory.value_proj.weight",
		"core.static_memory.conv.weight",
		"core.static_memory.gated.gate",
		"decoder.lm_head.weight",
	):
		assert n in trainable, n
	opts_sft = build_optimizers(m, 3e-3)
	assert not any(isinstance(o, SparseRowRMS) for o in opts_sft)
	assert all(
		"static_memory.embedding.weight" not in {n for n, _ in split_params_detailed(m)[i]}
		for i in range(4)
	)

	# kfill_with_head trains only static memory + head/output norms; kfill trains only static memory.
	m.apply_freeze_policy("kfill_with_head")
	trainable_kfill = {n for n, p in m.named_parameters() if p.requires_grad}
	assert "core.static_memory.embedding.weight" in trainable_kfill
	assert "core.out_norm.weight" in trainable_kfill
	assert "decoder.lm_head.weight" in trainable_kfill
	assert "encoder.embed.weight" not in trainable_kfill
	assert m.kfill_no_grad_encoder and m.core.kfill_no_grad_before == m.core.active_loops
	m.apply_freeze_policy("kfill")
	trainable_k = {n for n, p in m.named_parameters() if p.requires_grad}
	assert all(n.startswith("core.static_memory.") for n in trainable_k)
	m.apply_freeze_policy("none")
	assert all(p.requires_grad for p in sm.parameters())

	# bypass_pkm freezes static memory and disables token/hash path even in cached mode.
	cfg_bypass = _engram_cfg(
		d_core=32, n_heads_core=2, n_loops=2, patch_size=4,
		use_context_memory=False, use_router=False, bypass_pkm=True,
	)
	m_bypass = LumenModel(cfg_bypass).train()
	m_bypass.apply_freeze_policy("none")
	assert not m_bypass.core.static_memory.embedding.weight.requires_grad
	assert not m_bypass._engram_active()
	x = torch.randint(0, 256, (1, 32))
	m_bypass.eval()
	with torch.no_grad():
		full_b = m_bypass(x)
		cache = m_bypass.init_cache()
		inc_b = torch.cat([m_bypass.forward_cached(x[:, i:i + 1], cache) for i in range(32)], dim=1)
	assert torch.allclose(full_b, inc_b, atol=1e-5)

	# Checkpoint save/load with sparse optimizer, EMA skipping sparse table, strict resume.
	m = LumenModel(cfg).train()
	m.apply_freeze_policy("none")
	opts = build_optimizers(m, 3e-3, pkm_lr_mult=4.0, pkm_key_lr_mult=2.0)
	ema = {
		n: p.detach().clone()
		for n, p in m.named_parameters()
		if p.requires_grad and not is_sparse_static_param(m, n)
	}
	assert "core.static_memory.embedding.weight" not in ema
	assert "core.static_memory.value_proj.weight" in ema
	y = torch.roll(x, -1, dims=1)
	for _ in range(2):
		loss, _ = lm_loss(m(x), y)
		loss.backward()
		for o in opts:
			o.step()
		m.zero_grad(set_to_none=True)
	out = tmp_path / "run"
	out.mkdir()
	save_checkpoint(out, m, opts, step=2, ema=ema, run_ce=1.25, elapsed=1.5)

	m2 = LumenModel(cfg)
	opts2 = build_optimizers(m2, 3e-3, pkm_lr_mult=4.0, pkm_key_lr_mult=2.0)
	next_step, loaded_ema, run_ce, elapsed = load_checkpoint(out, m2, opts2, "cpu")
	assert next_step == 3 and run_ce == pytest.approx(1.25) and elapsed == pytest.approx(1.5)
	assert torch.equal(loaded_ema["core.static_memory.value_proj.weight"], ema["core.static_memory.value_proj.weight"])
	assert "core.static_memory.embedding.weight" not in loaded_ema
	m.eval(); m2.eval()
	with torch.no_grad():
		assert torch.allclose(m(x), m2(x), atol=1e-6)

	# A resumed sparse optimizer step still updates touched rows only.
	m2.train()
	sm2 = m2.core.static_memory
	before = sm2.embedding.weight.detach().clone()
	loss, _ = lm_loss(m2(x), y)
	loss.backward()
	for o in opts2:
		o.step()
	m2.zero_grad(set_to_none=True)
	assert (sm2.embedding.weight.detach() - before).abs().sum().item() > 0


def test_engram_dense_fallback_uses_value_lr_group():
	torch.manual_seed(6)
	cfg = _engram_cfg(
		d_core=32, n_heads_core=2, n_loops=2, core_layers=1, enc_layers=1, dec_layers=1,
		patcher="fixed", patch_size=4, use_context_memory=False, use_router=False,
		engram_sparse=False,
	)
	m = LumenModel(cfg).train()
	sm = m.core.static_memory
	assert not sm.sparse
	assert not is_sparse_static_param(m, "core.static_memory.embedding.weight")
	muon, adamw_base, adamw_pkm, sparse = split_params_detailed(m)
	assert not sparse
	assert not any(n == "core.static_memory.embedding.weight" for n, _ in muon + adamw_base)
	assert "core.static_memory.embedding.weight" in {n for n, _ in adamw_pkm}

	opts = build_optimizers(m, 3e-3, pkm_lr_mult=4.0, pkm_key_lr_mult=2.0)
	adam = next(o for o in opts if isinstance(o, torch.optim.AdamW))
	lrs = {id(p): g["lr"] for g in adam.param_groups for p in g["params"]}
	assert lrs[id(sm.embedding.weight)] == pytest.approx(0.012)
	assert lrs[id(sm.value_proj.weight)] == pytest.approx(0.006)

	x = torch.randint(0, 256, (2, 32))
	y = torch.roll(x, -1, dims=1)
	loss, _ = lm_loss(m(x), y)
	loss.backward()
	assert sm.embedding.weight.grad is not None and not sm.embedding.weight.grad.is_sparse
	assert torch.isfinite(sm.embedding.weight.grad).all()


def test_ouro_hard_exit_mixed_concepts_cached_parity_with_engram():
	# Regression: exited concepts must freeze at their last-active-loop K/V in both
	# parallel full forward and incremental cached forward (mixed-depth concepts).
	torch.manual_seed(2)
	cfg = _strict_engram_cfg("space", entropy_max_concepts=4, n_loops=3, router_threshold=0.5)
	m = LumenModel(cfg).eval()
	x = torch.randint(0, 256, (1, 36))
	probs = []
	hook = m.core.router.register_forward_hook(lambda mod, inp, out: probs.append(out.detach()))
	with torch.no_grad():
		full = m(x)
	hook.remove()
	surv = probs[0] * probs[1]
	assert bool((surv >= 0.5).any()) and bool((surv < 0.5).any())
	with torch.no_grad():
		one = _run_chunks(m, x, [1] * 36)
		mixed = _run_chunks(m, x, [2, 6, 13, 4, 11])
	assert torch.allclose(one, full, atol=2e-4)
	assert torch.allclose(mixed, full, atol=2e-4)
