import pytest
import torch
import torch.nn.functional as F

from conftest import tiny_cfg
from lumen.model import LumenModel
from lumen.modules.memory import ContextMemory
from lumen.optim import build_optimizers, split_params


@pytest.mark.parametrize("core_window", [0, 6])
def test_chunked_kv_cache_matches_unchunked_core(core_window):
	"""With context gate=0, chunked LoopedCore must match unchunked LoopedCore exactly."""
	cfg_base = tiny_cfg(use_context_memory=False, core_window=core_window)
	cfg_ctx = tiny_cfg(use_context_memory=True, context_chunk_size=4, core_window=core_window)
	m_base = LumenModel(cfg_base).eval()
	m_ctx = LumenModel(cfg_ctx).eval()

	# Copy all shared weights and zero out context memory gate.
	m_ctx.load_state_dict(m_base.state_dict(), strict=False)
	with torch.no_grad():
		m_ctx.core.context_memory.gated.gate.zero_()

	x = torch.randint(0, 256, (2, 64))
	with torch.no_grad():
		y_base = m_base(x)
		y_ctx = m_ctx(x)
	assert torch.allclose(y_base, y_ctx, atol=1e-5)


def test_context_memory_gradients_flow_through_writes():
	cfg = tiny_cfg(use_context_memory=True, context_chunk_size=4)
	m = LumenModel(cfg).train()
	x = torch.randint(0, 256, (2, 48))  # 12 concepts -> 3 chunks
	y = m(x)
	loss = F.cross_entropy(y.flatten(0, 1), x.flatten())
	loss.backward()

	cm = m.core.context_memory
	for name, p in cm.named_parameters():
		assert p.grad is not None, f"missing grad for {name}"
		assert p.grad.abs().sum().item() > 0, f"zero grad for {name}"


def test_context_memory_param_grouping():
	cfg = tiny_cfg(use_context_memory=True, context_chunk_size=4)
	m = LumenModel(cfg)
	muon, adamw = split_params(m)
	muon_names = {n for n, _ in muon}
	adam_names = {n for n, _ in adamw}

	for proj in ("w_q", "w_k", "w_v", "w_o"):
		assert f"core.context_memory.{proj}.weight" in muon_names
	for adam_p in (
		"decay_proj.weight", "decay_proj.bias",
		"strength_proj.weight", "strength_proj.bias",
		"gated.gate", "gated.norm.weight",
	):
		assert f"core.context_memory.{adam_p}" in adam_names


def test_context_memory_non_divisible_chunks_and_grad_ckpt():
	cfg = tiny_cfg(use_context_memory=True, context_chunk_size=4)
	m = LumenModel(cfg).train()
	x = torch.randint(0, 256, (2, 40))  # 10 concepts -> chunks [4, 4, 2]
	a = m(x)
	m.set_grad_ckpt(True)
	b = m(x)
	assert torch.allclose(a, b, atol=1e-6)
	b.sum().backward()


def test_context_memory_stability_over_many_chunks():
	cfg = tiny_cfg(use_context_memory=True, context_chunk_size=8)
	cm = ContextMemory(cfg).eval()
	state = cm.init_state(2, torch.device("cpu"))
	with torch.no_grad():
		for _ in range(32):
			h = torch.randn(2, 8, cfg.d_core)
			_, state = cm.forward_with_state(h, state)
			assert torch.isfinite(state).all()
	assert state.norm(dim=(-2, -1)).max().item() < 1e3


def test_context_memory_optimizer_step_reduces_loss():
	cfg = tiny_cfg(use_context_memory=True, context_chunk_size=4)
	m = LumenModel(cfg)
	opts = build_optimizers(m, 3e-3)
	x = torch.randint(0, 256, (2, 32))
	losses = []
	for _ in range(5):
		loss = F.cross_entropy(m(x).flatten(0, 1), x.flatten())
		loss.backward()
		for o in opts:
			o.step()
		m.zero_grad()
		losses.append(loss.item())
	assert losses[-1] < losses[0]
