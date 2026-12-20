import pytest
import torch

from conftest import tiny_cfg
from lumen.generate import generate, next_byte_logits
from lumen.model import build_model


def _run_chunks(model, x, chunk_sizes):
	cache = model.init_cache()
	outs = []
	pos = 0
	for sz in chunk_sizes:
		outs.append(model.forward_cached(x[:, pos : pos + sz], cache))
		pos += sz
	assert pos == x.shape[1]
	return torch.cat(outs, dim=1)


@pytest.mark.parametrize("model_type", ["lumen", "baseline"])
def test_incremental_logits_match_parallel_forward(model_type):
	m = build_model(tiny_cfg(model_type=model_type)).eval()
	x = torch.randint(0, 256, (1, 32))
	with torch.no_grad():
		full = m(x)
	for L in [1, 2, 4, 5, 13, 32]:
		inc = next_byte_logits(m, x[:, :L])
		assert torch.allclose(inc, full[:, L - 1], atol=1e-5), L


@pytest.mark.parametrize("use_qk_norm", [False, True])
@pytest.mark.parametrize("batch_size", [1, 2])
def test_kv_cache_matches_parallel_baseline(use_qk_norm, batch_size):
	m = build_model(tiny_cfg(model_type="baseline", use_qk_norm=use_qk_norm)).eval()
	x = torch.randint(0, 256, (batch_size, 32))
	with torch.no_grad():
		full = m(x)
		by_one = _run_chunks(m, x, [1] * 32)
		prefill_then_one = _run_chunks(m, x, [9] + [1] * 23)
		mixed = _run_chunks(m, x, [1, 3, 7, 11, 10])
	assert torch.allclose(by_one, full, atol=1e-5)
	assert torch.allclose(prefill_then_one, full, atol=1e-5)
	assert torch.allclose(mixed, full, atol=1e-5)


@pytest.mark.parametrize("core_window", [0, 3])
def test_kv_cache_matches_parallel_lumen_fixed(core_window):
	cfg = tiny_cfg(
		use_qk_norm=True,
		local_window=12, core_window=core_window,
		enc_layers=2, dec_layers=2, core_layers=2, n_loops=3,
	)
	m = build_model(cfg).eval()
	x = torch.randint(0, 256, (2, 32))
	with torch.no_grad():
		full = m(x)
		by_one = _run_chunks(m, x, [1] * 32)
		prefill_unaligned = _run_chunks(m, x, [5] + [1] * 27)
		mixed = _run_chunks(m, x, [1, 2, 5, 4, 9, 11])
	assert torch.allclose(by_one, full, atol=1e-5)
	assert torch.allclose(prefill_unaligned, full, atol=1e-5)
	assert torch.allclose(mixed, full, atol=1e-5)


@pytest.mark.parametrize("router_threshold", [0.0, 0.5, 0.99])
def test_kv_cache_matches_parallel_lumen_all_stages(router_threshold):
	cfg = tiny_cfg(
		use_static_memory=True, pkm_heads=2, pkm_subkeys=8, pkm_topk=4, pkm_candidates=4,
		use_context_memory=True, context_chunk_size=3,
		use_router=True, router_threshold=router_threshold,
		local_window=12, core_window=4, core_layers=2, n_loops=4,
	)
	m = build_model(cfg).eval()
	x = torch.randint(0, 256, (2, 40))  # 10 concepts -> chunks [3, 3, 3, 1]
	with torch.no_grad():
		full = m(x)
		by_one = _run_chunks(m, x, [1] * 40)
		prefill_then_one = _run_chunks(m, x, [15] + [1] * 25)
		mixed = _run_chunks(m, x, [2, 6, 13, 4, 15])
	assert torch.allclose(by_one, full, atol=1e-5)
	assert torch.allclose(prefill_then_one, full, atol=1e-5)
	assert torch.allclose(mixed, full, atol=1e-5)


@pytest.mark.parametrize("delta", [0.0, 0.05])
@pytest.mark.parametrize("max_concepts", [0, 4])
def test_kv_cache_matches_parallel_lumen_entropy_full_stack(delta, max_concepts):
	cfg = tiny_cfg(
		patcher="entropy", entropy_threshold=7.95, entropy_delta=delta,
		max_patch_size=5, entropy_max_concepts=max_concepts,
		use_static_memory=True, pkm_heads=2, pkm_subkeys=8, pkm_topk=4, pkm_candidates=4,
		use_context_memory=True, context_chunk_size=3,
		use_router=True, router_threshold=0.5,
		local_window=12, core_window=4, enc_layers=2, dec_layers=2, core_layers=2, n_loops=3,
	)
	m = build_model(cfg).eval()
	x = torch.randint(0, 256, (1, 40))
	with torch.no_grad():
		full = m(x)
		by_one = _run_chunks(m, x, [1] * 40)
		prefill_then_one = _run_chunks(m, x, [11] + [1] * 29)
		mixed = _run_chunks(m, x, [1, 4, 7, 13, 15])
	assert torch.allclose(by_one, full, atol=1e-5)
	assert torch.allclose(prefill_then_one, full, atol=1e-5)
	assert torch.allclose(mixed, full, atol=1e-5)


@pytest.mark.parametrize("kind", ["baseline", "lumen_fixed", "lumen_entropy"])
def test_generate_cached_matches_uncached_greedy(kind):
	if kind == "baseline":
		cfg = tiny_cfg(model_type="baseline", use_qk_norm=True)
	elif kind == "lumen_fixed":
		cfg = tiny_cfg(use_context_memory=True, context_chunk_size=3, use_router=True, use_qk_norm=True)
	else:
		cfg = tiny_cfg(
			patcher="entropy", entropy_threshold=7.95, entropy_delta=0.05, max_patch_size=5,
			use_context_memory=True, context_chunk_size=3, use_router=True,
		)
	m = build_model(cfg).eval()
	a = generate(m, b"Hello world", max_new=30, temperature=0.0, stop_byte=None, use_cache=True)
	b = generate(m, b"Hello world", max_new=30, temperature=0.0, stop_byte=None, use_cache=False)
	assert a == b and len(a) == 30


@pytest.mark.parametrize("kind", ["baseline", "lumen_fixed", "lumen_entropy"])
def test_generate_runs_and_respects_length(kind):
	if kind == "baseline":
		cfg = tiny_cfg(model_type="baseline")
	elif kind == "lumen_fixed":
		cfg = tiny_cfg(use_context_memory=True, context_chunk_size=4, use_router=True)
	else:
		cfg = tiny_cfg(
			patcher="entropy", entropy_threshold=7.95, max_patch_size=5,
			use_context_memory=True, context_chunk_size=4, use_router=True,
		)
	m = build_model(cfg)
	out = generate(m, b"hi", max_new=70, stop_byte=None)  # exceeds max_seq_len=64
	assert isinstance(out, bytes) and len(out) == 70


@pytest.mark.parametrize("kind", ["baseline", "lumen_fixed", "lumen_entropy"])
def test_cache_reset_matches_fresh_forward(kind):
	if kind == "baseline":
		cfg = tiny_cfg(model_type="baseline")
	elif kind == "lumen_fixed":
		cfg = tiny_cfg(use_context_memory=True, context_chunk_size=3, use_router=True)
	else:
		cfg = tiny_cfg(
			patcher="entropy", entropy_threshold=7.95, max_patch_size=5,
			use_context_memory=True, context_chunk_size=3, use_router=True,
		)
	m = build_model(cfg).eval()
	x1 = torch.randint(0, 256, (1, 24))
	x2 = torch.randint(0, 256, (1, 28))
	with torch.no_grad():
		cache = m.init_cache()
		m.forward_cached(x1, cache)
		cache.reset()
		y_cached = torch.cat([m.forward_cached(x2[:, :7], cache), m.forward_cached(x2[:, 7:], cache)], dim=1)
		y_full = m(x2)
	assert torch.allclose(y_cached, y_full, atol=1e-5)


def test_deltanet_intra_chunk_exact_equivalence():
	"""Verify chunk-parallel WY/UT Gated DeltaNet matches exact sequential step-by-step recurrence + grads."""
	from lumen.modules.common import FastWeightCrossRead
	from lumen.modules.memory import ContextMemory

	torch.manual_seed(123)
	cfg = tiny_cfg(d_core=32, n_heads_core=4, context_heads=2, context_chunk_size=5, context_intra_chunk=True)
	cm = ContextMemory(cfg).eval()

	# Non-multiple of chunk_size (C=13, Lc=5 -> 3 chunks with pad=2)
	z = torch.randn(2, 13, 32, requires_grad=True)
	out_par, st_par = cm.forward_with_state(z)

	# Naive step-by-step recurrence
	st = cm.init_state(2, z.device)
	outs = []
	for t in range(13):
		o_t, st = cm.forward_with_state(z[:, t : t + 1], st)
		outs.append(o_t)
	out_seq = torch.cat(outs, dim=1)

	assert torch.allclose(out_par, out_seq, atol=1e-4), f"max diff={(out_par - out_seq).abs().max().item()}"
	assert torch.allclose(st_par, st, atol=1e-4), f"state diff={(st_par - st).abs().max().item()}"
	out_par.sum().backward()
	assert z.grad is not None and torch.isfinite(z.grad).all()

	# FastWeightCrossRead (both uniform and multiscale): 2D dynamic avail vs step-by-step reference
	for ms in (False, True):
		fm = FastWeightCrossRead(dim=32, n_heads=4, ctx_dim=40, chunk_size=5, multiscale=ms).eval()
		h = torch.randn(2, 37, 32, requires_grad=True)
		ctx = torch.randn(2, 13, 40, requires_grad=True)
		# Dynamic monotonic 2D avail in [0, 12]
		avail_2d = torch.tensor([
			[0, 0, 1, 1, 1, 2, 3, 3, 4, 4, 4, 5, 5, 5, 5, 6, 6, 7, 7, 7, 8, 8, 9, 9, 9, 9, 10, 10, 10, 11, 11, 11, 11, 12, 12, 12, 12],
			[0, 1, 1, 2, 2, 2, 2, 3, 3, 4, 5, 5, 6, 6, 6, 7, 7, 7, 7, 8, 8, 8, 9, 9, 10, 10, 10, 10, 11, 11, 12, 12, 12, 12, 12, 12, 12],
		], dtype=torch.long)

		out_fm = fm(h, ctx, avail_2d)
		if ms:
			st_fm = fm.health_stats()
			assert st_fm["alpha_long"] >= 0.985, f"long head decayed below floor: {st_fm}"

		# Step-by-step ground truth: build S_0..S_12 sequentially, read S_{avail[b, t]}
		states = []
		s = fm.init_state(2, h.device)
		for c in range(13):
			s = fm.write_steps(ctx[:, c : c + 1], s)
			states.append(s)
		ref = torch.zeros_like(h)
		for b in range(2):
			for t in range(37):
				a = int(avail_2d[b, t].item())
				ref[b : b + 1, t : t + 1] = fm.read_state(h[b : b + 1, t : t + 1], states[a][b : b + 1])

		assert torch.allclose(out_fm, ref, atol=1e-4), f"fm(ms={ms}) max diff={(out_fm - ref).abs().max().item()}"
		out_fm.sum().backward()
		assert h.grad is not None and torch.isfinite(h.grad).all()
		assert ctx.grad is not None and torch.isfinite(ctx.grad).all()


@pytest.mark.parametrize("patcher", ["fixed", "entropy"])
@pytest.mark.parametrize("multiscale", [False, True])
def test_kv_cache_and_causality_lumen_full(patcher, multiscale):
	"""Latest LUMEN: multihead pooling + MultiSlotLocalCross(K=4) + FastWeightCrossRead + ContextMemory + monotonic MoR."""
	from lumen.optim import split_params

	cfg = tiny_cfg(
		patcher=patcher, entropy_threshold=7.95, entropy_delta=0.05, max_patch_size=5,
		dec_multi_slot_layer=1, dec_multi_slot_k=4,
		dec_fast_mem_layer=2, dec_fast_mem_heads=2, dec_fast_mem_chunk=3,
		dec_fast_mem_multiscale=multiscale, dec_global_layer=1,
		beta_init=0.1,
		use_context_memory=True, context_chunk_size=3, context_heads=2,
		context_intra_chunk=(not multiscale),
		use_router=True,
		local_window=12, core_window=4, enc_layers=2, dec_layers=3, core_layers=2, n_loops=4,
	)
	m = build_model(cfg).eval()

	# Optimizer param grouping: 2D weights -> Muon; embeddings/queries/decay/strength/gate -> AdamW
	muon, adamw = split_params(m)
	muon_names = {n for n, _ in muon}
	adam_names = {n for n, _ in adamw}
	assert "encoder.in_patch_embed.weight" in adam_names
	assert "encoder.pool_query_mh" in adam_names
	assert "encoder.pool_v.weight" in muon_names
	assert "decoder.multi_slot.q.weight" in muon_names
	assert "decoder.multi_slot.kv_proj.weight" in muon_names
	assert "decoder.multi_slot.o.weight" in muon_names
	assert "decoder.multi_slot.gate" in adam_names
	assert "decoder.fast_mem.w_q.weight" in muon_names
	assert "decoder.fast_mem.w_k.weight" in muon_names
	assert "decoder.fast_mem.w_v.weight" in muon_names
	assert "decoder.fast_mem.w_o.weight" in muon_names
	assert "decoder.fast_mem.decay_proj.weight" in adam_names
	assert "decoder.fast_mem.strength_proj.weight" in adam_names
	assert "decoder.fast_mem.gated.gate" in adam_names

	B = 1 if patcher == "entropy" else 2
	x = torch.randint(0, 256, (B, 40))

	# 1. Strict byte-level causality
	for t in (0, 3, 4, 15, 29, 39):
		x2 = x.clone()
		x2[:, t] = (x2[:, t] + 1) % 256
		with torch.no_grad():
			a, b = m(x), m(x2)
		assert torch.allclose(a[:, :t], b[:, :t], atol=1e-4), f"future byte leaked at t={t}"
		assert not torch.allclose(a[:, t:], b[:, t:]), f"byte t={t} had no effect"

	# 2. Grad ckpt match
	m.train()
	y_no_ckpt = m(x)
	m.set_grad_ckpt(True)
	y_ckpt = m(x)
	assert torch.allclose(y_no_ckpt, y_ckpt, atol=1e-4)
	m.set_grad_ckpt(False)
	m.eval()

	# 3. KV-cache exact match (zero cross-KV-cache, O(1) fast-weight state)
	with torch.no_grad():
		full = m(x)
		by_one = _run_chunks(m, x, [1] * 40)
		prefill_one = _run_chunks(m, x, [11] + [1] * 29)
		mixed = _run_chunks(m, x, [1, 3, 6, 13, 17])
	assert torch.allclose(by_one, full, atol=1e-4), f"by_one diff={(by_one - full).abs().max().item()}"
	assert torch.allclose(prefill_one, full, atol=1e-4), f"prefill diff={(prefill_one - full).abs().max().item()}"
	assert torch.allclose(mixed, full, atol=1e-4), f"mixed diff={(mixed - full).abs().max().item()}"

	# 4. Greedy cached == uncached
	if B == 1:
		g_c = generate(m, b"Hello world", max_new=24, temperature=0.0, stop_byte=None, use_cache=True)
		g_u = generate(m, b"Hello world", max_new=24, temperature=0.0, stop_byte=None, use_cache=False)
		assert g_c == g_u and len(g_c) == 24


@pytest.mark.parametrize("patcher", ["fixed", "entropy"])
def test_cache_snapshot_and_restore_exact(patcher):
	"""Verify LumenCache.snapshot()/restore() rolls back cleanly with bit-exact logits."""
	cfg = tiny_cfg(
		patcher=patcher, entropy_threshold=7.95, entropy_delta=0.05, max_patch_size=5,
		dec_multi_slot_layer=0, dec_multi_slot_k=2,
		dec_fast_mem_layer=1, dec_fast_mem_heads=2, dec_fast_mem_chunk=3,
		dec_global_layer=2,
		use_context_memory=True, context_chunk_size=3, context_heads=2, context_intra_chunk=True,
		use_router=True, local_window=12, enc_layers=2, dec_layers=3, core_layers=2, n_loops=3,
	)
	m = build_model(cfg).eval()
	x = torch.randint(0, 256, (1, 36))
	wrong = torch.randint(0, 256, (1, 9))
	with torch.no_grad():
		full = m(x)
		cache = m.init_cache()
		y1 = m.forward_cached(x[:, :15], cache)
		snap = cache.snapshot()
		# Speculate wrong branch, then restore and run true continuation
		_ = m.forward_cached(wrong, cache)
		cache.restore(snap)
		y2 = m.forward_cached(x[:, 15:], cache)
		out = torch.cat([y1, y2], dim=1)
	assert torch.allclose(out, full, atol=1e-4), f"restore diff={(out - full).abs().max().item()}"


@pytest.mark.parametrize("patcher", ["fixed", "entropy"])
def test_mtp_training_and_lossless_speculative_decoding(patcher):
	"""Verify MTP aux loss, optimizer grouping, strict causality, and 100% bit-exact greedy speculative decode."""
	from lumen.model import lm_loss
	from lumen.optim import build_optimizers, split_params

	torch.manual_seed(42)
	cfg = tiny_cfg(
		patcher=patcher, entropy_threshold=7.95, entropy_delta=0.05, max_patch_size=5,
		dec_multi_slot_layer=0, dec_multi_slot_k=2,
		dec_fast_mem_layer=1, dec_fast_mem_heads=2, dec_fast_mem_chunk=3,
		dec_global_layer=2,
		mtp_steps=3, mtp_loss_weight=0.25, mtp_hidden_mult=1.0,
		use_context_memory=True, context_chunk_size=3, context_heads=2, context_intra_chunk=True,
		use_router=True, local_window=12, enc_layers=2, dec_layers=3, core_layers=2, n_loops=3,
		max_seq_len=64,
	)
	m = build_model(cfg).train()

	# 1. Optimizer parameter grouping
	muon, adamw = split_params(m)
	muon_names = {n for n, _ in muon}
	adam_names = {n for n, _ in adamw}
	assert "decoder.mtp.proj.weight" in muon_names
	assert "decoder.mtp.ffn.w_in.weight" in muon_names
	assert "decoder.mtp.ffn.w_out.weight" in muon_names
	assert "decoder.mtp.step_emb.weight" in adam_names
	assert "decoder.mtp.h_norm.weight" in adam_names

	# 2. MTP training step reduces loss and produces finite grads on MTP parameters
	opts = build_optimizers(m, 3e-3)
	x = torch.randint(0, 256, (2, 32))
	y = torch.roll(x, -1, dims=1)
	losses = []
	for _ in range(4):
		logits, aux = m(x, return_aux=True, mtp_targets=y)
		assert aux is not None and aux.item() > 0
		loss, _ = lm_loss(logits, y)
		(loss + aux).backward()
		assert m.decoder.mtp.proj.weight.grad is not None
		assert torch.isfinite(m.decoder.mtp.proj.weight.grad).all()
		for o in opts:
			o.step()
		m.zero_grad(set_to_none=True)
		losses.append((loss + aux).item())
	assert losses[-1] < losses[0]

	# 3. 100% bit-exact greedy parity: speculative == standard AR (including max_seq_len wraparound!)
	m.eval()
	stats: dict = {}
	prompt = b"The quick brown fox"
	g_ar = generate(m, prompt, max_new=55, temperature=0.0, stop_byte=None, use_cache=True, speculative=False)
	g_spec = generate(m, prompt, max_new=55, temperature=0.0, stop_byte=None, use_cache=True, speculative=True, stats=stats)
	assert g_spec == g_ar, f"speculative mismatch:\nAR  ={g_ar!r}\nSPEC={g_spec!r}"
	assert stats["generated_bytes"] == 55 and stats["total_drafts"] > 0

	# 4. Stochastic Leviathan rejection sampling runs cleanly and respects max_new
	torch.manual_seed(0)
	st_stoch: dict = {}
	g_s = generate(
		m, prompt, max_new=32, temperature=0.8, top_k=40, top_p=0.95,
		repetition_penalty=1.1, stop_byte=None, use_cache=True, speculative=True, stats=st_stoch,
	)
	assert isinstance(g_s, bytes) and len(g_s) == 32 and st_stoch["generated_bytes"] == 32
