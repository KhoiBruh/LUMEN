import pytest
import torch
import torch.nn.functional as F

from conftest import tiny_cfg
from lumen.model import LumenModel
from lumen.optim import build_optimizers, split_params


@pytest.mark.parametrize("threshold", [0.0, 0.5])
@pytest.mark.parametrize("t", [0, 3, 4, 15, 16, 37, 63])
def test_causality_with_router_and_context(threshold, t):
	cfg = tiny_cfg(
		use_context_memory=True, context_chunk_size=4,
		use_router=True, router_threshold=threshold,
	)
	m = LumenModel(cfg).eval()
	x = torch.randint(0, 256, (2, 64))
	x2 = x.clone()
	x2[:, t] = (x2[:, t] + 1) % 256
	with torch.no_grad():
		a, b = m(x), m(x2)
	assert torch.allclose(a[:, :t], b[:, :t], atol=1e-5), "future byte leaked via router"
	assert not torch.allclose(a[:, t:], b[:, t:]), "byte t has no effect"


def test_gradient_causality_with_router():
	cfg = tiny_cfg(use_context_memory=True, context_chunk_size=4, use_router=True)
	m = LumenModel(cfg).eval()
	x = torch.randint(0, 256, (1, 64))
	emb = m.encoder.embed
	captured = {}

	def hook(_, __, out):
		out.retain_grad()
		captured["e"] = out
		return out

	h = emb.register_forward_hook(hook)
	t = 29
	m(x)[0, t].sum().backward()
	h.remove()
	g = captured["e"].grad[0].abs().sum(-1)
	assert g[t + 1:].max().item() == 0.0
	assert g[: t + 1].sum().item() > 0


def test_router_param_grouping_and_grads():
	cfg = tiny_cfg(use_context_memory=True, context_chunk_size=4, use_router=True)
	m = LumenModel(cfg).train()
	muon, adamw = split_params(m)
	adam_names = {n for n, _ in adamw}
	assert "core.router.proj.weight" in adam_names
	assert "core.router.proj.bias" in adam_names
	assert "core.router.norm.weight" in adam_names

	x = torch.randint(0, 256, (2, 32))
	y, aux = m(x, return_aux=True)
	loss = F.cross_entropy(y.flatten(0, 1), x.flatten()) + aux
	loss.backward()
	for name, p in m.core.router.named_parameters():
		assert p.grad is not None and p.grad.abs().sum().item() > 0, f"no grad for router.{name}"


def test_hard_exit_freezes_concepts():
	cfg = tiny_cfg(use_router=True, router_threshold=0.99, n_loops=4)
	m = LumenModel(cfg).eval()
	x = torch.randint(0, 256, (2, 32))
	with torch.no_grad():
		m(x)
	st = m.core.router.health_stats()
	# Ouro: loop 0 always runs; initial p ~ 0.73 < 0.99 => concepts exit after loop 0, mean_depth ~ 1.0 (clamp eps 1e-7).
	assert st["mean_depth"] == pytest.approx(1.0, abs=1e-4)


def test_router_grad_ckpt_and_optimizer_step():
	cfg = tiny_cfg(use_context_memory=True, context_chunk_size=4, use_router=True)
	m = LumenModel(cfg).train()
	x = torch.randint(0, 256, (2, 32))
	torch.manual_seed(99)
	a, aux_a = m(x, return_aux=True)
	m.set_grad_ckpt(True)
	torch.manual_seed(99)
	b, aux_b = m(x, return_aux=True)
	assert torch.allclose(a, b, atol=1e-6)
	assert torch.allclose(aux_a, aux_b, atol=1e-6)

	opts = build_optimizers(m, 3e-3)
	losses = []
	for _ in range(5):
		y, aux = m(x, return_aux=True)
		loss = F.cross_entropy(y.flatten(0, 1), x.flatten()) + aux
		loss.backward()
		for o in opts:
			o.step()
		m.zero_grad()
		losses.append(loss.item())
	assert losses[-1] < losses[0]


@pytest.mark.parametrize("threshold", [0.0, 0.5, 0.99])
def test_ouro_router_and_loop_film_causality(threshold):
	cfg = tiny_cfg(
		use_context_memory=True, context_chunk_size=4,
		use_router=True, router_threshold=threshold,
		core_loop_film=True, n_loops=4,
	)
	m = LumenModel(cfg).eval()
	with torch.no_grad():
		m.core.loop_film.normal_(std=0.05)
		m.core.loop_film[:, :, 2, :].fill_(0.5)
		m.core.loop_film[:, :, 5, :].fill_(0.5)
	x = torch.randint(0, 256, (2, 48))
	t = 21
	x2 = x.clone()
	x2[:, t] = (x2[:, t] + 1) % 256
	with torch.no_grad():
		a, b = m(x), m(x2)
	assert torch.allclose(a[:, :t], b[:, :t], atol=1e-5)
	assert not torch.allclose(a[:, t:], b[:, t:])


def test_ouro_cached_equivalence_and_real_compute_skip():
	cfg = tiny_cfg(
		use_router=True, router_threshold=0.0,
		core_loop_film=True, n_loops=4,
	)
	m = LumenModel(cfg).eval()
	with torch.no_grad():
		m.core.loop_film.normal_(std=0.05)
		m.core.loop_film[:, :, 2, :].fill_(0.5)
		m.core.loop_film[:, :, 5, :].fill_(0.5)
	x = torch.randint(0, 256, (1, 32))
	with torch.no_grad():
		full = m(x)
		cache = m.init_cache()
		outs = [m.forward_cached(x[:, i:i + 1], cache) for i in range(x.shape[1])]
		inc = torch.cat(outs, dim=1)
	assert torch.allclose(full, inc, atol=1e-4)

	# Hard early-exit with high threshold must genuinely skip loops 1..3 in forward_cached
	m.core.router.threshold = 0.99
	cache2 = m.init_cache()
	with torch.no_grad():
		snap = None
		for i in range(x.shape[1]):
			if i == 16:
				snap = cache2.snapshot()
			_ = m.forward_cached(x[:, i:i + 1], cache2)
		assert m.core._last_cached_loops == 1
		# Verify all KV layers stayed length-synchronized and snapshot/restore works
		lens = [kv.length for loop_kv in cache2.core_cache.kv for kv in loop_kv]
		assert len(set(lens)) == 1 and lens[0] > 0
		cache2.restore(snap)
		y_after = m.forward_cached(x[:, 16:17], cache2)
		assert torch.isfinite(y_after).all()


def test_loop_film_optim_and_grad():
	cfg = tiny_cfg(use_router=True, core_loop_film=True, n_loops=4)
	m = LumenModel(cfg).train()
	muon, adamw = split_params(m)
	adam_names = {n for n, _ in adamw}
	muon_names = {n for n, _ in muon}
	assert "core.loop_film" in adam_names and "core.loop_film" not in muon_names

	x = torch.randint(0, 256, (2, 32))
	y, aux = m(x, return_aux=True)
	(F.cross_entropy(y.flatten(0, 1), x.flatten()) + aux).backward()
	assert m.core.loop_film.grad is not None and m.core.loop_film.grad.abs().sum().item() > 0


def test_ouro_router_train_eval_and_cached():
	cfg = tiny_cfg(
		use_router=True, core_loop_film=True,
		ouro_kl_weight=2e-2, ouro_aux_weight=0.25, n_loops=4, mtp_steps=2,
	)
	m = LumenModel(cfg).train()
	x = torch.randint(0, 256, (2, 32))
	y = torch.randint(0, 256, (2, 32))
	logits, aux = m(x, return_aux=True, mtp_targets=y)
	assert aux is not None and torch.isfinite(aux)
	(F.cross_entropy(logits.flatten(0, 1), y.flatten()) + aux).backward()
	assert m.core.router.proj.weight.grad is not None
	assert m.core.loop_film.grad is not None

	# Eval deterministic soft match with forward_cached + hard compute-skip
	m.eval()
	with torch.no_grad():
		x1 = x[:1]
		full = m(x1)
		cache = m.init_cache()
		inc = torch.cat([m.forward_cached(x1[:, i:i + 1], cache) for i in range(x1.shape[1])], dim=1)
		assert torch.allclose(full, inc, atol=1e-4)

		m.core.router.threshold = 0.99
		cache2 = m.init_cache()
		for i in range(x1.shape[1]):
			_ = m.forward_cached(x1[:, i:i + 1], cache2)
		assert m.core._last_cached_loops == 1
