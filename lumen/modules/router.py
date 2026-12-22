from __future__ import annotations

import torch
from torch import compiler, Tensor
from torch.nn import init, Module, Linear

from .common import RMSNorm


class HaltingRouter(Module):
	"""Token-choice MoR halting router (stage 4).

	Per-concept causal score p_i^(r) = sigmoid(softcap(w^T RMSNorm(Z_i^(r)) + b)) in (0, 1).
	No cross-sequence pooling or top-k, preserving strict patch-level causality.
	"""

	def __init__(self, cfg):
		super().__init__()
		self.norm = RMSNorm(cfg.d_core)
		self.proj = Linear(cfg.d_core, 1, bias=True)
		init.constant_(self.proj.bias, 1.0)  # sigmoid(1) ~ 0.73 initial execution prob
		self.ponder_weight = cfg.router_ponder_weight
		self.balance_weight = cfg.router_balance_weight
		self.kl_weight = getattr(cfg, "ouro_kl_weight", 1e-2)
		self.target_depth = cfg.router_target_depth if cfg.router_target_depth > 0 else 0.75 * cfg.n_loops
		self.threshold = cfg.router_threshold
		self._last_stats: dict[str, float] = {}
		self.collect_stats: bool = True

	def forward(self, z: Tensor) -> Tensor:
		logits = self.proj(self.norm(z)).squeeze(-1).float()  # [B, C]
		logits = 4.0 * torch.tanh(logits / 4.0)  # prevent dead 0/1 saturation
		return torch.sigmoid(logits)

	def compute_aux_loss(self, ps: list[Tensor], valid_mask: Tensor | None = None) -> Tensor:
		p_stack = torch.stack(ps, dim=0)  # [R, B, C]
		depth = p_stack.sum(dim=0)  # [B, C]
		if valid_mask is not None:
			m = valid_mask.to(depth.dtype)
			denom = m.sum().clamp(min=1.0)
			mean_depth = (depth * m).sum() / denom
		else:
			mean_depth = depth.mean()
		ponder = self.ponder_weight * mean_depth
		balance = self.balance_weight * (mean_depth - self.target_depth).pow(2)
		aux = ponder + balance

		if self.collect_stats and not compiler.is_compiling():
			with torch.no_grad():
				if valid_mask is not None and bool(valid_mask.any()):
					d_valid = depth[valid_mask]
					std_d = float(d_valid.std()) if d_valid.numel() > 1 else 0.0
				else:
					std_d = float(depth.std())
				self._last_stats = dict(
					mean_depth=float(mean_depth),
					std_depth=std_d,
					min_p=float(p_stack.min()),
					max_p=float(p_stack.max()),
					aux_loss=float(aux),
				)

		return aux

	def compute_ponder_kl(
		self, q_list: list[Tensor], valid_mask: Tensor | None = None
	) -> Tensor:
		"""PonderNet/Ouro regularizer: KL(q || truncated Geometric(1/target_depth)) + ponder * E[depth]."""
		q = torch.stack(q_list, dim=0).clamp(min=1e-7)  # [R, B, C]
		q = q / q.sum(dim=0, keepdim=True)
		R = q.shape[0]
		lam = min(max(1.0 / max(self.target_depth, 1.0), 1e-3), 0.999)
		r_idx = torch.arange(R, device=q.device, dtype=q.dtype)
		prior = (1.0 - lam) ** r_idx * lam
		prior[-1] = (1.0 - lam) ** (R - 1)
		prior = prior.clamp(min=1e-7)
		prior = prior / prior.sum()

		kl = (q * (q.log() - prior[:, None, None].log())).sum(dim=0)  # [B, C]
		depth = (q * (r_idx + 1.0)[:, None, None]).sum(dim=0)  # [B, C]
		if valid_mask is not None:
			m = valid_mask.to(depth.dtype)
			denom = m.sum().clamp(min=1.0)
			mean_kl = (kl * m).sum() / denom
			mean_depth = (depth * m).sum() / denom
		else:
			mean_kl = kl.mean()
			mean_depth = depth.mean()

		aux = self.kl_weight * mean_kl + self.ponder_weight * mean_depth
		if self.collect_stats and not compiler.is_compiling():
			with torch.no_grad():
				if valid_mask is not None and bool(valid_mask.any()):
					d_valid = depth[valid_mask]
					std_d = float(d_valid.std()) if d_valid.numel() > 1 else 0.0
				else:
					std_d = float(depth.std())
				self._last_stats = dict(
					mean_depth=float(mean_depth),
					std_depth=std_d,
					min_p=float(q.min()),
					max_p=float(q.max()),
					aux_loss=float(aux),
				)
		return aux

	def health_stats(self) -> dict[str, float]:
		return dict(self._last_stats)
