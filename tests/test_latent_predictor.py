import math

import pytest
import torch

from conftest import tiny_cfg
from lumen.generate import generate
from lumen.model import LumenModel, count_params, flops_per_byte, lm_loss
from lumen.optim import build_optimizers, split_params


def _run_chunks(model, x, chunk_sizes):
	cache = model.init_cache()
	outs = []
	pos = 0
	for sz in chunk_sizes:
		outs.append(model.forward_cached(x[:, pos : pos + sz], cache))
		pos += sz
	assert pos == x.shape[1]
	return torch.cat(outs, dim=1)


def _lp_cfg(patcher: str = "space", **kw):
	base = dict(
		patcher=patcher, max_patch_size=5, entropy_max_concepts=0,
		dec_multi_slot_layer=0, dec_multi_slot_k=2,
		dec_fast_mem_layer=0, dec_fast_mem_heads=2, dec_fast_mem_chunk=3,
		dec_global_layer=1, dec_layers=2, enc_layers=1, core_layers=2,
		local_window=12, core_window=4, n_loops=3, beta_init=0.5,
		core_loop_film=True,
		use_context_memory=True, context_chunk_size=3, context_heads=2, context_intra_chunk=True,
		use_router=True, router_mode="ouro", router_threshold=0.0,
		use_latent_predictor=True, lp_steps=3, lp_loss_weight=0.1,
		lp_hidden_mult=1.0, lp_hook_loop=0, lp_feedback=True, lp_temp=0.1, lp_decay=0.5,
	)
	if patcher == "fixed":
		base["patch_size"] = 4
	if patcher == "entropy":
		base.update(entropy_threshold=7.95, entropy_delta=0.05)
	base.update(kw)
	return tiny_cfg(**base)


@pytest.mark.parametrize("patcher", ["fixed", "space", "entropy"])
@pytest.mark.parametrize("lp_hook_loop", [0, 1, -1])
@pytest.mark.parametrize("lp_feedback", [False, True])
@pytest.mark.parametrize("router_mode,threshold", [("residual", 0.0), ("ouro", 0.0), ("ouro", 0.5)])
def test_latent_predictor_strict_byte_causality(patcher, lp_hook_loop, lp_feedback, router_mode, threshold):
	torch.manual_seed(0)
	cfg = _lp_cfg(
		patcher=patcher, lp_hook_loop=lp_hook_loop, lp_feedback=lp_feedback,
		router_mode=router_mode, router_threshold=threshold,
	)
	m = LumenModel(cfg).eval()
	T = 32 if patcher == "fixed" else 36
	x = torch.randint(0, 256, (1, T))
	with torch.no_grad():
		base = m(x)
		for t in (0, 3, 7, 15, T - 1):
			x2 = x.clone()
			x2[0, t] = (x2[0, t] + 1) % 256
			mut = m(x2)
			assert torch.allclose(mut[:, :t], base[:, :t], atol=1e-5), (patcher, lp_hook_loop, lp_feedback, router_mode, threshold, t)
			assert not torch.allclose(mut[:, t:], base[:, t:]), t


def test_latent_predictor_gradient_causality():
	torch.manual_seed(1)
	m = LumenModel(_lp_cfg(patcher="space", lp_hook_loop=1, lp_feedback=True)).eval()
	x = torch.randint(0, 256, (1, 36))
	captured = {}

	def hook(_, __, out):
		out.retain_grad()
		captured["e"] = out
		return out

	h = m.encoder.embed.register_forward_hook(hook)
	t = 19
	m(x)[0, t].sum().backward()
	h.remove()
	g = captured["e"].grad[0].abs().sum(-1)
	assert g[t + 1 :].max().item() == 0.0
	assert g[: t + 1].sum().item() > 0.0


def test_context_free_raw_targets_zero_left_context_leak():
	torch.manual_seed(2)
	# FixedPatcher: changing bytes in patch 0 leaves target of patches 1.. exactly identical (0.0 diff).
	m_fix = LumenModel(_lp_cfg(patcher="fixed")).eval()
	x1 = torch.randint(0, 256, (2, 32))
	x2 = x1.clone()
	x2[:, :4] = (x2[:, :4] + 13) % 256
	with torch.no_grad():
		p1, _ = m_fix.patcher.patch_ids_and_avail(x1)
		p2, _ = m_fix.patcher.patch_ids_and_avail(x2)
		t1, v1 = m_fix.encoder.pool_raw_targets(x1, m_fix.patcher, p1, min_horizon=3)
		t2, v2 = m_fix.encoder.pool_raw_targets(x2, m_fix.patcher, p2, min_horizon=3)
	assert torch.equal(v1, v2)
	assert (t1[:, 1:] - t2[:, 1:]).abs().max().item() == 0.0
	assert (t1[:, 0] - t2[:, 0]).abs().max().item() > 0.0

	# SpacePatcher: changing a letter inside word 0 (keeping trailing space intact) leaves word 1+ target 0.0 diff.
	m_sp = LumenModel(_lp_cfg(patcher="space", max_patch_size=12)).eval()
	s1 = torch.tensor([list(b"cat dog bird fish ")], dtype=torch.long)
	s2 = torch.tensor([list(b"bat dog bird fish ")], dtype=torch.long)
	with torch.no_grad():
		sp1, _ = m_sp.patcher.patch_ids_and_avail(s1)
		sp2, _ = m_sp.patcher.patch_ids_and_avail(s2)
		assert torch.equal(sp1, sp2)
		ts1, vs1 = m_sp.encoder.pool_raw_targets(s1, m_sp.patcher, sp1, min_horizon=3)
		ts2, vs2 = m_sp.encoder.pool_raw_targets(s2, m_sp.patcher, sp2, min_horizon=3)
	assert torch.equal(vs1, vs2)
	assert (ts1[:, 1:] - ts2[:, 1:]).abs().max().item() == 0.0
	assert (ts1[:, 0] - ts2[:, 0]).abs().max().item() > 0.0


@pytest.mark.parametrize("lp_hook_loop", [0, 1, -1])
@pytest.mark.parametrize("lp_feedback", [False, True])
def test_latent_predictor_cached_matches_parallel(lp_hook_loop, lp_feedback):
	torch.manual_seed(3)
	m = LumenModel(_lp_cfg(
		patcher="space", entropy_max_concepts=0,
		lp_hook_loop=lp_hook_loop, lp_feedback=lp_feedback,
		router_mode="ouro", router_threshold=0.0,
	)).eval()
	x = torch.randint(0, 256, (1, 36))
	with torch.no_grad():
		full = m(x)
		by_one = _run_chunks(m, x, [1] * 36)
		prefill_one = _run_chunks(m, x, [11] + [1] * 25)
		mixed = _run_chunks(m, x, [2, 6, 13, 4, 11])
	assert torch.allclose(by_one, full, atol=2e-4), (by_one - full).abs().max().item()
	assert torch.allclose(prefill_one, full, atol=2e-4), (prefill_one - full).abs().max().item()
	assert torch.allclose(mixed, full, atol=2e-4), (mixed - full).abs().max().item()


@pytest.mark.parametrize("lp_hook_loop", [0, 1, -1])
def test_latent_predictor_ouro_hard_exit_mixed_concepts_cached_parity(lp_hook_loop):
	torch.manual_seed(2)
	m = LumenModel(_lp_cfg(
		patcher="space", entropy_max_concepts=16, n_loops=3,
		lp_hook_loop=lp_hook_loop, lp_feedback=True,
		router_mode="ouro", router_threshold=0.72,
	)).eval()
	x = torch.randint(0, 256, (1, 36))
	probs = []
	hook = m.core.router.register_forward_hook(lambda _mod, _inp, out: probs.append(out.detach()))
	with torch.no_grad():
		full = m(x)
	hook.remove()
	surv = probs[0] * probs[1]
	assert bool((surv >= 0.72).any()) and bool((surv < 0.72).any())
	with torch.no_grad():
		by_one = _run_chunks(m, x, [1] * 36)
		prefill_one = _run_chunks(m, x, [11] + [1] * 25)
		mixed = _run_chunks(m, x, [2, 6, 13, 4, 11])
	assert torch.allclose(by_one, full, atol=2e-4), (by_one - full).abs().max().item()
	assert torch.allclose(prefill_one, full, atol=2e-4), (prefill_one - full).abs().max().item()
	assert torch.allclose(mixed, full, atol=2e-4), (mixed - full).abs().max().item()


@pytest.mark.parametrize("lp_feedback", [False, True])
def test_latent_predictor_snapshot_and_mtp_speculative_parity(lp_feedback):
	torch.manual_seed(4)
	m = LumenModel(_lp_cfg(
		patcher="space", entropy_max_concepts=16,
		lp_hook_loop=0, lp_feedback=lp_feedback,
		mtp_steps=3, mtp_loss_weight=0.25, mtp_hidden_mult=1.0,
		max_seq_len=64,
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
		cache.restore(snap)
		y2_again = m.forward_cached(x[:, 15:], cache)
	assert torch.allclose(torch.cat([y1, y2], dim=1), full, atol=2e-4)
	assert torch.equal(y2, y2_again)

	prompt = b"The little cat"
	g_unc = generate(m, prompt, max_new=36, temperature=0.0, stop_byte=None, use_cache=False)
	g_ar = generate(m, prompt, max_new=36, temperature=0.0, stop_byte=None, use_cache=True, speculative=False)
	stats: dict = {}
	g_spec = generate(
		m, prompt, max_new=36, temperature=0.0, stop_byte=None, use_cache=True,
		speculative=True, stats=stats,
	)
	assert g_unc == g_ar == g_spec
	assert stats["generated_bytes"] == 36 and stats["total_drafts"] > 0


def test_latent_predictor_optim_grouping_grads_ckpt_bypass_and_training():
	torch.manual_seed(5)
	cfg_fb = _lp_cfg(
		patcher="space", entropy_max_concepts=16,
		lp_hook_loop=0, lp_feedback=True, lp_loss_weight=0.5,
		use_static_memory=True, static_memory_type="engram",
		engram_max_ngram_size=2, engram_heads=2, engram_head_dim=8, engram_vocab_size=32,
	)
	m = LumenModel(cfg_fb).train()
	muon, adamw = split_params(m)
	muon_names = {n for n, _ in muon}
	adam_names = {n for n, _ in adamw}
	for mn in (
		"core.latent_predictor.ffn.w_in.weight",
		"core.latent_predictor.ffn.w_out.weight",
		"core.latent_predictor.pred_proj.weight",
		"core.latent_predictor.fold_proj.weight",
	):
		assert mn in muon_names, mn
	for an in (
		"core.latent_predictor.step_emb.weight",
		"core.latent_predictor.in_norm.weight",
		"core.latent_predictor.cell_norm.weight",
		"core.latent_predictor.pred_norm.weight",
		"core.latent_predictor.ctx_gate.weight",
		"core.latent_predictor.ctx_gate.bias",
		"core.latent_predictor.gated.gate",
		"core.latent_predictor.gated.norm.weight",
	):
		assert an in adam_names, an
	assert "core.latent_predictor.ctx_gate.weight" not in muon_names

	assert count_params(m) > 0 and math.isfinite(flops_per_byte(m))

	# lp_feedback=False must not create unused fold_proj / ctx_gate / gated parameters.
	m_aux = LumenModel(_lp_cfg(patcher="space", lp_feedback=False)).train()
	assert m_aux.core.latent_predictor.fold_proj is None
	assert m_aux.core.latent_predictor.ctx_gate is None
	assert m_aux.core.latent_predictor.gated is None

	# Verify grad_ckpt parity and full finite non-zero gradients on every LP param.
	x = torch.randint(0, 256, (2, 32))
	y = torch.roll(x, -1, dims=1)
	torch.manual_seed(99)
	a, aux_a = m(x, return_aux=True)
	m.set_grad_ckpt(True)
	torch.manual_seed(99)
	b, aux_b = m(x, return_aux=True)
	m.set_grad_ckpt(False)
	assert torch.allclose(a, b, atol=1e-5)
	assert torch.allclose(aux_a, aux_b, atol=1e-5)

	loss, _ = lm_loss(a, y)
	(loss + aux_a).backward()
	for name, p in m.core.latent_predictor.named_parameters():
		assert p.grad is not None and torch.isfinite(p.grad).all(), f"bad grad for lp.{name}"
		assert p.grad.abs().sum().item() > 0.0, f"zero grad for lp.{name}"
	m.zero_grad(set_to_none=True)

	# kfill_with_head freezes LatentPredictor completely.
	m.apply_freeze_policy("kfill_with_head")
	assert all(not p.requires_grad for p in m.core.latent_predictor.parameters())
	m.apply_freeze_policy("none")
	assert all(p.requires_grad for p in m.core.latent_predictor.parameters())

	# bypass_latent_predictor freezes LP params and matches eval cached parity.
	m_byp = LumenModel(_lp_cfg(patcher="space", lp_feedback=True, bypass_latent_predictor=True)).train()
	m_byp.apply_freeze_policy("none")
	assert all(not p.requires_grad for p in m_byp.core.latent_predictor.parameters())
	m_byp.eval()
	with torch.no_grad():
		x1 = x[:1]
		assert torch.allclose(m_byp(x1), _run_chunks(m_byp, x1, [1] * 32), atol=2e-4)

	# 6 optimizer steps reduce both LM CE and lp_loss.
	cfg_train = _lp_cfg(
		patcher="space", entropy_max_concepts=16, lp_hook_loop=0,
		lp_feedback=True, lp_detach_feedback=True, lp_loss_weight=0.5,
	)
	mt = LumenModel(cfg_train).train()
	opts = build_optimizers(mt, 5e-3)
	ces, lps = [], []
	for _ in range(6):
		logits, aux = mt(x, return_aux=True)
		loss, ce = lm_loss(logits, y)
		(loss + aux).backward()
		for o in opts:
			o.step()
		mt.zero_grad(set_to_none=True)
		ces.append(ce.item())
		lps.append(mt.core.latent_predictor.health_stats()["lp_loss"])
	assert math.isfinite(ces[-1]) and ces[-1] < ces[0], ces
	assert math.isfinite(lps[-1]) and lps[-1] < lps[0], lps


def test_latent_predictor_rng_isolation_preserves_backbone_weights():
	torch.manual_seed(42)
	m_base = LumenModel(_lp_cfg(use_latent_predictor=False)).eval()
	torch.manual_seed(42)
	m_aux = LumenModel(_lp_cfg(use_latent_predictor=True, lp_feedback=False)).eval()
	torch.manual_seed(42)
	m_fb = LumenModel(_lp_cfg(use_latent_predictor=True, lp_feedback=True)).eval()

	base_sd = m_base.state_dict()
	aux_sd = m_aux.state_dict()
	fb_sd = m_fb.state_dict()
	for name, p_base in base_sd.items():
		assert torch.equal(p_base, aux_sd[name]), f"RNG drift in aux param {name}"
		assert torch.equal(p_base, fb_sd[name]), f"RNG drift in fb param {name}"

	x = torch.randint(0, 256, (2, 32))
	with torch.no_grad():
		assert torch.equal(m_base(x), m_aux(x))


def test_false_negative_collision_masking():
	from lumen.modules.engram import compute_patch_tokens

	torch.manual_seed(7)
	m = LumenModel(_lp_cfg(patcher="space", max_patch_size=12, lp_mask_false_neg=True, lp_temp=0.1)).train()
	x = torch.tensor([list(b"dog cat dog cat dog cat ")], dtype=torch.long)
	with torch.no_grad():
		pids, _ = m.patcher.patch_ids_and_avail(x)
		targets, valid = m.encoder.pool_raw_targets(x, m.patcher, pids, min_horizon=3)
		C = targets.shape[1]
		toks = compute_patch_tokens(x, pids, C, m.cfg.max_patch_size, lowercase=False)
		# Construct perfect shifted predictions matching the exact next targets.
		preds = torch.zeros(1, C, 3, m.cfg.d_core)
		for k in range(3):
			sh = k + 1
			if C > sh:
				preds[:, : C - sh, k, :] = targets[:, sh:, :]

	lp = m.core.latent_predictor
	lp.mask_false_neg = False
	loss_unmasked = lp.compute_loss(preds, targets, valid, patch_tokens=None)
	lp.mask_false_neg = True
	loss_masked = lp.compute_loss(preds, targets, valid, patch_tokens=toks)
	st = lp.health_stats()

	assert torch.isfinite(loss_masked) and torch.isfinite(loss_unmasked)
	assert loss_masked.item() < loss_unmasked.item(), (loss_masked.item(), loss_unmasked.item())
	assert st["acc_m1"] == pytest.approx(1.0)

	# Verify finite gradients flow cleanly through masked InfoNCE.
	preds_g = preds.clone().detach().requires_grad_(True)
	loss_g = lp.compute_loss(preds_g, targets, valid, patch_tokens=toks)
	loss_g.backward()
	assert preds_g.grad is not None and torch.isfinite(preds_g.grad).all()
	assert preds_g.grad.abs().sum().item() > 0.0
