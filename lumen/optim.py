"""Muon optimizer + hybrid Muon/AdamW parameter grouping."""
from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import Module
from torch.optim import Optimizer, AdamW
from torch.nn.utils import clip_grad_norm_

# Name fragments that always go to AdamW, even if 2D.
ADAMW_KEYWORDS = (
	"embed", "lm_head", "router", "gate", "pkm", "static_memory", "step_emb", "bos",
	"decay", "strength", "pool_query", "fast_init", "loop_film", "loop_scale"
)


_NS_DTYPE_CACHE: dict[torch.device, torch.dtype] = {}


def _ns_dtype(device: torch.device) -> torch.dtype:
	"""Choose fast, numerically safe Newton-Schulz dtype for this device.

	Ampere+ CUDA GPUs (SM >= 8.0) use native BF16 Tensor Cores; older GPUs (T4/V100)
	and CPUs fall back to FP32 to avoid slow BF16 emulation (FP16 overflows NS5).
	"""
	dt = _NS_DTYPE_CACHE.get(device)
	if dt is not None:
		return dt
	if device.type == "cuda":
		major, _ = torch.cuda.get_device_capability(device)
		dt = torch.bfloat16 if major >= 8 else torch.float32
	else:
		dt = torch.float32
	_NS_DTYPE_CACHE[device] = dt
	return dt


@torch.no_grad()
def zeropower_via_newtonschulz5(G: Tensor, steps: int = 5) -> Tensor:
	"""Orthogonalize G with a quintic Newton-Schulz iteration (Keller Jordan)."""
	assert G.ndim == 2
	a, b, c = 3.4445, -4.7750, 2.0315
	X = G.to(_ns_dtype(G.device))
	transposed = X.size(0) > X.size(1)
	if transposed:
		X = X.T

	X = X / (X.norm() + 1e-7)
	for _ in range(steps):
		A = X @ X.T
		B = b * A + c * A @ A
		X = a * X + B @ X

	if transposed:
		X = X.T

	return X.to(G.dtype)


@torch.no_grad()
def _zeropower_batched(Gs, steps: int = 5):
	"""Same NS5 as zeropower_via_newtonschulz5, batched over same-shape matrices (one bmm)."""
	a, b, c = 3.4445, -4.7750, 2.0315
	X = torch.stack(Gs).to(_ns_dtype(Gs[0].device))
	transposed = X.size(1) > X.size(2)
	if transposed:
		X = X.transpose(1, 2)

	X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
	for _ in range(steps):
		A = X @ X.transpose(1, 2)
		B = b * A + c * (A @ A)
		X = a * X + B @ X

	if transposed:
		X = X.transpose(1, 2)

	return X.to(Gs[0].dtype).unbind(0)


class Muon(Optimizer):
	def __init__(
		self,
		params,
		lr=3e-3,
		momentum=0.95,
		nesterov=True,
		ns_steps=5,
		weight_decay=0.0
	):
		super().__init__(
			params, dict(
				lr=lr, momentum=momentum, nesterov=nesterov,
				ns_steps=ns_steps, weight_decay=weight_decay
			)
		)

	@torch.no_grad()
	def step(self, closure=None):
		loss = closure() if closure is not None else None
		for group in self.param_groups:
			params, grads, bufs = [], [], []
			for p in group["params"]:
				if p.grad is None:
					continue

				state = self.state[p]
				if "buf" not in state:
					state["buf"] = torch.zeros_like(p.grad)

				params.append(p)
				grads.append(p.grad)
				bufs.append(state["buf"])

			if not params:
				continue

			torch._foreach_lerp_(bufs, grads, 1 - group["momentum"])
			eff = grads
			if group["nesterov"]:
				torch._foreach_lerp_(grads, bufs, group["momentum"])
			else:
				eff = bufs

			todo = list(zip(params, eff))

			# Batch Newton-Schulz by shape: dozens of tiny per-matrix launches -> one bmm per shape.
			groups = {}
			for p, g in todo:
				groups.setdefault(tuple(g.shape), []).append((p, g))

			for (rows, cols), items in groups.items():
				us = _zeropower_batched([g for _, g in items], group["ns_steps"])
				# RMS(u)=1/sqrt(max(rows,cols)); 0.5 matches AdamW's empirical update RMS (~0.5*lr).
				scale = 0.5 * max(rows, cols) ** 0.5
				ps = [p for p, _ in items]
				if group["weight_decay"]:
					f = 1 - group["lr"] * group["weight_decay"]
					torch._foreach_mul_(ps, [f] * len(ps))

				torch._foreach_add_(ps, list(us), alpha=-group["lr"] * scale)

		return loss


class SparseRowRMS(Optimizer):
	"""Lazy row-wise adaptive optimizer for massive sparse PKM tables (O(N) state = 8 bytes/slot).

	Only updates rows touched by the current sparse gradient, tracking per-slot hit count
	row_t[i] and EMA squared grad row_v[i] so rarely-visited slots learn fast without
	wasting VRAM or decaying untouched facts.
	"""

	def __init__(
		self,
		params,
		lr: float = 1e-2,
		beta2: float = 0.99,
		eps: float = 1e-12,
		max_row_norm: float = 1.0,
		weight_decay: float = 0.0,
	):
		super().__init__(
			params, dict(
				lr=lr, beta2=beta2, eps=eps,
				max_row_norm=max_row_norm, weight_decay=weight_decay
			)
		)

	@torch.no_grad()
	def step(self, closure=None):
		loss = closure() if closure is not None else None
		for group in self.param_groups:
			lr = group["lr"]
			beta2 = group["beta2"]
			eps = group["eps"]
			max_norm = group["max_row_norm"]
			wd = group["weight_decay"]

			for p in group["params"]:
				if p.grad is None:
					continue
				state = self.state[p]
				n_rows = p.shape[0]
				if "row_v" not in state:
					state["row_v"] = torch.zeros(n_rows, device=p.device, dtype=torch.float32)
					state["row_t"] = torch.zeros(n_rows, device=p.device, dtype=torch.float32)

				row_v = state["row_v"]
				row_t = state["row_t"]

				if p.grad.is_sparse:
					g = p.grad.coalesce()
					u_idx = g.indices()[0]
					if u_idx.numel() == 0:
						continue
					u_val = g.values().float()
					if max_norm > 0:
						norms = u_val.norm(dim=-1, keepdim=True).clamp_min(1e-12)
						scale = (max_norm / norms).clamp(max=1.0)
						u_val = u_val * scale
					g_sq = u_val.pow(2).mean(dim=-1)
					t_new = row_t.index_select(0, u_idx) + 1.0
					v_new = beta2 * row_v.index_select(0, u_idx) + (1.0 - beta2) * g_sq
					row_t.index_copy_(0, u_idx, t_new)
					row_v.index_copy_(0, u_idx, v_new)
					v_hat = v_new / (1.0 - beta2 ** t_new)
					delta = -lr * u_val / (v_hat.sqrt().unsqueeze(-1) + eps)
					if wd > 0:
						delta = delta - (lr * wd) * p.index_select(0, u_idx).float()
					p.index_add_(0, u_idx, delta.to(p.dtype))
				else:
					g_val = p.grad.float()
					if max_norm > 0:
						norms = g_val.norm(dim=-1, keepdim=True).clamp_min(1e-12)
						g_val = g_val * (max_norm / norms).clamp(max=1.0)
					g_sq = g_val.pow(2).mean(dim=-1)
					row_t.add_(1.0)
					row_v.mul_(beta2).add_(g_sq, alpha=1.0 - beta2)
					v_hat = row_v / (1.0 - beta2 ** row_t)
					if wd > 0:
						p.mul_(1.0 - lr * wd)
					p.add_((-lr * g_val / (v_hat.sqrt().unsqueeze(-1) + eps)).to(p.dtype))

		return loss


def is_sparse_static_param(model: Module, name: str) -> bool:
	"""True for the sparse slot table of either PKM or Engram static memory."""
	sm = getattr(getattr(model, "core", None), "static_memory", None)
	if sm is None or not getattr(sm, "sparse", False):
		return False
	if getattr(sm, "is_engram", False):
		return name.endswith("static_memory.embedding.weight")
	return name.endswith("static_memory.pkm_values.weight")


def split_params(model: Module):
	muon, adamw = [], []
	for name, p in model.named_parameters():
		if not p.requires_grad:
			continue

		if p.ndim == 2 and not any(k in name for k in ADAMW_KEYWORDS):
			muon.append((name, p))
		else:
			adamw.append((name, p))

	return muon, adamw


def split_params_detailed(model: Module):
	"""Partition trainable params into (muon, adamw_base, adamw_pkm, sparse_pkm)."""
	muon, adamw_base, adamw_pkm, sparse_pkm = [], [], [], []
	for name, p in model.named_parameters():
		if not p.requires_grad:
			continue
		if is_sparse_static_param(model, name):
			sparse_pkm.append((name, p))
		elif "static_memory." in name:
			adamw_pkm.append((name, p))
		elif p.ndim == 2 and not any(k in name for k in ADAMW_KEYWORDS):
			muon.append((name, p))
		else:
			adamw_base.append((name, p))
	return muon, adamw_base, adamw_pkm, sparse_pkm


def clip_dense_grad_norm_(model: Module, max_norm: float) -> Tensor:
	"""Clip grad norm over dense parameters only (sparse static rows clip per-row inside SparseRowRMS)."""
	dense_params = [p for p in model.parameters() if p.grad is not None and not p.grad.is_sparse]
	if not dense_params:
		return torch.tensor(0.0)
	return clip_grad_norm_(dense_params, max_norm)


def build_optimizers(
	model: Module,
	learn_rate: float,
	weight_decay: float = 0.0,
	pkm_lr_mult: float = 5.0,
	pkm_key_lr_mult: float = 2.0,
):
	muon, adamw_base, adamw_pkm, sparse_pkm = split_params_detailed(model)
	opts = []
	if muon:
		opts.append(
			Muon(
				[p for _, p in muon],
				learn_rate,
				weight_decay=weight_decay
			)
		)

	adamw_groups = []
	if adamw_base:
		adamw_groups.append({"params": [p for _, p in adamw_base], "lr": learn_rate})
	if adamw_pkm:
		# Dense static-memory value tables (non-sparse fallback) share the high value-LR group.
		is_value_table = lambda n: ("pkm_values" in n) or n.endswith("static_memory.embedding.weight")
		pkm_val_dense = [p for n, p in adamw_pkm if is_value_table(n)]
		pkm_key_dense = [p for n, p in adamw_pkm if not is_value_table(n)]
		if pkm_key_dense:
			adamw_groups.append({"params": pkm_key_dense, "lr": learn_rate * pkm_key_lr_mult})
		if pkm_val_dense:
			adamw_groups.append({"params": pkm_val_dense, "lr": learn_rate * pkm_lr_mult})

	if adamw_groups:
		all_adam_p = [p for g in adamw_groups for p in g["params"]]
		opts.append(
			AdamW(
				adamw_groups,
				lr=learn_rate,
				betas=(0.9, 0.95),
				weight_decay=0.0,
				fused=all(p.is_cuda for p in all_adam_p)
			)
		)

	if sparse_pkm:
		opts.append(
			SparseRowRMS(
				[p for _, p in sparse_pkm],
				lr=learn_rate * pkm_lr_mult,
			)
		)

	for o in opts:
		for g in o.param_groups:
			g["base_lr"] = g["lr"]

	return opts
