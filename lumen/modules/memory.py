"""Stage 2 (StaticMemory/PKM), stage 3 (ContextMemory/Fast Weights), and stage 4 (HaltingRouter/MoR)."""
from __future__ import annotations

import torch
from torch import compiler
from torch import Tensor
from torch.nn import init, Parameter, Module, Linear, EmbeddingBag
from torch.nn.functional import logsigmoid, normalize, rms_norm, pad as padding

from .common import GatedResidual, RMSNorm


class StaticMemory(Module):
	"""Product-Key Memory (stage 2). forward(z [B,C,D]) -> z with gated residual.

	Per head: query RMSNormed (+ optional training jitter), split in two halves scored
	against two subkey sets of size pkm_subkeys; top-pkm_candidates per half are combined
	(candidates^2 combos) and the top-pkm_topk slots read via a single flattened
	EmbeddingBag (sparse=True by default for O(touched) gradient & optimizer cost).
	Slot-hit counts accumulate in a buffer for health monitoring.
	"""

	def __init__(self, cfg):
		super().__init__()
		d, h = cfg.d_core, cfg.pkm_heads
		assert d % h == 0 and (d // h) % 2 == 0
		self.h, self.dh, self.dsub = h, d // h, d // h // 2
		self.n, self.topk, self.cand = cfg.pkm_subkeys, cfg.pkm_topk, cfg.pkm_candidates
		assert self.cand * self.cand >= self.topk
		self.n_slots = self.n * self.n
		self.sparse = True
		self.query_noise = float(getattr(cfg, "pkm_query_noise", 0.0))
		self.balance_weight = float(getattr(cfg, "pkm_balance_weight", 0.0))
		self.q_norm = RMSNorm(self.dh)
		self.pkm_keys1 = Parameter(torch.randn(h, self.n, self.dsub) * 0.1)
		self.pkm_keys2 = Parameter(torch.randn(h, self.n, self.dsub) * 0.1)
		self.pkm_values = EmbeddingBag(h * self.n_slots, self.dh, mode="sum", sparse=True)
		init.normal_(self.pkm_values.weight, std=0.02)
		self.gated = GatedResidual(d, initial=cfg.memory_gate_init)
		self.register_buffer("slot_counts", torch.zeros(h * self.n_slots))
		self.collect_stats: bool = True

	@compiler.disable
	def _sparse_bag_lookup(self, global_slot: Tensor, w_flat: Tensor) -> Tensor:
		"""Run sparse EmbeddingBag outside Inductor so sparse COO grads bypass Inductor post-grad passes."""
		return self.pkm_values(global_slot, per_sample_weights=w_flat)

	def forward(self, z, return_aux: bool = False):
		B, C, D = z.shape
		q = self.q_norm(z.view(B, C, self.h, self.dh))
		if self.training and self.query_noise > 0.0:
			q = q + torch.randn_like(q) * self.query_noise
		qa, qb = q.chunk(2, dim=-1)
		s1 = torch.einsum("bchd,hnd->bchn", qa, self.pkm_keys1)
		s2 = torch.einsum("bchd,hnd->bchn", qb, self.pkm_keys2)
		va, ia = torch.topk(s1, self.cand, dim=-1)
		vb, ib = torch.topk(s2, self.cand, dim=-1)
		vals, idx = torch.topk((va.unsqueeze(-1) + vb.unsqueeze(-2)).reshape(B, C, self.h, -1), self.topk, dim=-1)
		slot = torch.gather(ia, -1, idx // self.cand) * self.n + torch.gather(ib, -1, idx % self.cand)
		w = torch.softmax(vals.float(), dim=-1)

		offs = (torch.arange(self.h, device=z.device) * self.n_slots).view(1, 1, self.h, 1)
		global_slot = (slot + offs).reshape(-1, self.topk)
		w_flat = w.reshape(-1, self.topk).to(self.pkm_values.weight.dtype)
		bag_out = self._sparse_bag_lookup(global_slot, w_flat)
		out = bag_out.view(B, C, D).to(z.dtype)

		if self.collect_stats and not compiler.is_compiling():
			with torch.no_grad():
				flat = global_slot.reshape(-1)
				self.slot_counts.index_add_(0, flat, torch.ones_like(flat, dtype=self.slot_counts.dtype))

		res = self.gated(z, out)
		if not return_aux:
			return res

		aux = None
		if self.training and self.balance_weight > 0.0:
			p1 = torch.softmax(s1.float(), dim=-1).mean(dim=(0, 1))  # [H, n]
			p2 = torch.softmax(s2.float(), dim=-1).mean(dim=(0, 1))  # [H, n]
			bal = 0.5 * self.n * (p1.pow(2).sum(dim=-1).mean() + p2.pow(2).sum(dim=-1).mean()) - 1.0
			aux = self.balance_weight * bal.clamp_min(0.0)
		return res, aux

	def usage_stats(self):
		"""Window since last reset: fraction of slots hit and KL(counts || uniform)."""
		c = self.slot_counts.float()
		total = c.sum().item()
		kl = 0.0
		if total > 0:
			p = c[c > 0] / total
			kl = float((p * (p * p.numel()).log()).sum())
		return dict(
			hit_frac=float((c > 0).float().mean()),
			kl=kl,
			selections=total,
			gate_rms=float(self.gated.gate.detach().float().pow(2).mean().sqrt()),
		)

	def reset_stats(self):
		self.slot_counts.zero_()


class ContextMemory(Module):
	"""Exact per-concept chunk-parallel Gated DeltaNet fast weights (zero blind spot).

	Maintains a per-head linear fast-weight matrix W_fast [B, H, dh, dh].
	Recurrence: S_t = alpha_t * (I - beta_t k_t^T k_t) S_{t-1} + beta_t k_t^T v_t
	Exclusive read: y_t = q_t @ S_{t-1} (concept t reads concepts 0..t-1).
	"""

	def __init__(self, cfg):
		super().__init__()
		d = cfg.d_core
		h = cfg.context_heads or cfg.n_heads_core
		assert d % h == 0
		self.h = h
		self.dh = d // h
		self.chunk_size = cfg.context_chunk_size
		assert self.chunk_size > 0

		# 2D projections -> Muon; decay/strength/gate -> AdamW (see lumen/optim.py).
		self.write_norm = RMSNorm(d)
		self.w_q = Linear(d, d, bias=False)
		self.w_k = Linear(d, d, bias=False)
		self.w_v = Linear(d, d, bias=False)
		self.w_o = Linear(d, d, bias=False)
		self.decay_proj = Linear(d, h, bias=True)
		self.strength_proj = Linear(d, h, bias=True)
		# Per-concept decay starts with high retention (~0.982/concept).
		init.constant_(self.decay_proj.bias, 4.0)
		init.constant_(self.strength_proj.bias, -1.0)  # sigmoid(-1) ~ 0.27 write strength
		self.gated = GatedResidual(d, initial=cfg.memory_gate_init)

		# Lightweight health stats (updated outside torch.compile when collect_stats=True).
		self._last_stats: dict[str, float] = {}
		self.collect_stats: bool = True

	def init_state(self, batch_size: int, device, dtype=torch.float32) -> Tensor:
		return torch.zeros(batch_size, self.h, self.dh, self.dh, device=device, dtype=dtype)

	def forward_with_state(self, z: Tensor, init_state: Tensor | None = None) -> tuple[Tensor, Tensor]:
		"""Exact per-concept Gated DeltaNet with intra-chunk + inter-chunk causality (zero blind spot).

		Recurrence: S_t = alpha_t * (I - beta_t k_t^T k_t) S_{t-1} + beta_t k_t^T v_t
		Exclusive read: y_t = q_t @ S_{t-1} (concept t reads concepts 0..t-1).
		Returns (z_out, final_state).
		"""
		B, C, D = z.shape
		state = self.init_state(B, z.device) if init_state is None else init_state.float()

		if C <= 4 and not self.training:
			q_all = normalize(self.w_q(z).view(B, C, self.h, self.dh).transpose(1, 2).float(), p=2, dim=-1, eps=1e-6)
			hn = self.write_norm(z)
			k_all = normalize(self.w_k(hn).view(B, C, self.h, self.dh).transpose(1, 2).float(), p=2, dim=-1, eps=1e-6)
			v_all = rms_norm(self.w_v(hn).view(B, C, self.h, self.dh).transpose(1, 2).float(), (self.dh,), eps=1e-6)
			alpha_all = torch.exp(logsigmoid(8.0 * torch.tanh(self.decay_proj(hn).float() / 8.0))).transpose(1, 2).unsqueeze(-1)
			beta_all = torch.sigmoid(4.0 * torch.tanh(self.strength_proj(hn).float() / 4.0)).transpose(1, 2).unsqueeze(-1)
			ys = []
			for i in range(C):
				qi = q_all[:, :, i : i + 1, :]
				ys.append(torch.matmul(qi, state))
				s0 = state * alpha_all[:, :, i : i + 1, :]
				ki = k_all[:, :, i : i + 1, :]
				vi = v_all[:, :, i : i + 1, :]
				u = beta_all[:, :, i : i + 1, :] * (vi - torch.matmul(ki, s0))
				state = s0 + torch.matmul(ki.transpose(-1, -2), u)
			y = ys[0] if C == 1 else torch.cat(ys, dim=2)
			return self.gated(z, self.w_o(y.transpose(1, 2).reshape(B, C, D).to(z.dtype))), state

		Lc = self.chunk_size if C >= self.chunk_size else C
		pad = (-C) % Lc
		C_pad = C + pad
		M = C_pad // Lc

		q_raw = normalize(self.w_q(z).view(B, C, self.h, self.dh).float(), p=2, dim=-1, eps=1e-6)
		hn = self.write_norm(z)
		k_raw = normalize(self.w_k(hn).view(B, C, self.h, self.dh).float(), p=2, dim=-1, eps=1e-6)
		v_raw = rms_norm(self.w_v(hn).view(B, C, self.h, self.dh).float(), (self.dh,), eps=1e-6)

		# Softcap 8.0 lets per-concept alpha reach sigmoid(8)=0.99966 (half-life ~2000 concepts / ~8k bytes).
		alpha_logits = 8.0 * torch.tanh(self.decay_proj(hn).float() / 8.0)  # [B, C, H]
		beta_logits = 4.0 * torch.tanh(self.strength_proj(hn).float() / 4.0)  # [B, C, H]
		log_alpha_raw = logsigmoid(alpha_logits)
		beta_raw = torch.sigmoid(beta_logits)

		if pad:
			q_raw = padding(q_raw, (0, 0, 0, 0, 0, pad))
			k_raw = padding(k_raw, (0, 0, 0, 0, 0, pad))
			v_raw = padding(v_raw, (0, 0, 0, 0, 0, pad))
			# Padded steps have log_alpha=0 (alpha=1), beta=0 -> exact identity state update!
			log_alpha_raw = padding(log_alpha_raw, (0, 0, 0, pad))
			beta_raw = padding(beta_raw, (0, 0, 0, pad))

		q = q_raw.view(B, M, Lc, self.h, self.dh).permute(0, 1, 3, 2, 4)  # [B, M, H, Lc, dh]
		k = k_raw.view(B, M, Lc, self.h, self.dh).permute(0, 1, 3, 2, 4)
		v = v_raw.view(B, M, Lc, self.h, self.dh).permute(0, 1, 3, 2, 4)
		log_alpha = log_alpha_raw.view(B, M, Lc, self.h).permute(0, 1, 3, 2)  # [B, M, H, Lc]
		beta = beta_raw.view(B, M, Lc, self.h).permute(0, 1, 3, 2)

		g = log_alpha.cumsum(dim=-1)  # [B, M, H, Lc] <= 0
		exp_g = torch.exp(g)
		exp_g_prev = padding(exp_g[..., :-1], (1, 0), value=1.0).unsqueeze(-1)  # [B, M, H, Lc, 1]

		idx = torch.arange(Lc, device=z.device)
		strict_lower = (idx[:, None] > idx[None, :]).to(torch.float32)  # m < i
		eye = torch.eye(Lc, device=z.device, dtype=torch.float32)

		# Exact WY/UT system for per-concept decay: M_tri [U_wy, W_wy] = [beta*V, beta*exp(g)*K]
		decay_wy = torch.exp((g.unsqueeze(-1) - g.unsqueeze(-2)).clamp(max=0.0)) * strict_lower
		kk = torch.matmul(k, k.transpose(-1, -2))
		M_tri = eye + (beta.unsqueeze(-1) * decay_wy) * kk
		rhs = torch.cat((beta.unsqueeze(-1) * v, (beta * exp_g).unsqueeze(-1) * k), dim=-1)
		wy = torch.linalg.solve_triangular(M_tri, rhs, upper=False, unitriangular=True)
		u_wy, w_wy = wy.chunk(2, dim=-1)

		# Exact identity: decay_read[i, m] = exp(g[i-1]-g[m]) for m<i == row i-1 of (decay_wy + I).
		decay_read = padding((decay_wy + eye)[..., :-1, :], (0, 0, 1, 0))
		g_last = g[..., -1:]
		exp_g_last = exp_g[..., -1:].unsqueeze(-1)  # [B, M, H, 1, 1]
		k_end = k * torch.exp((g_last - g).clamp(max=0.0)).unsqueeze(-1)  # [B, M, H, Lc, dh]

		# Keep recurrent state update strictly in FP32 for long-horizon stability;
		# batch all M chunk readouts outside the loop in z.dtype (BF16/FP16 on CUDA, FP32 on CPU).
		s_prevs = []
		u_effs = []
		for j in range(M):
			s_prevs.append(state)
			u_eff = u_wy[:, j] - torch.matmul(w_wy[:, j], state)
			u_effs.append(u_eff)
			state = state * exp_g_last[:, j] + torch.matmul(k_end[:, j].transpose(-1, -2), u_eff)

		if self.collect_stats and not compiler.is_compiling():
			with torch.no_grad():
				self._last_stats = dict(
					state_norm=float(state.norm(dim=(-2, -1)).mean()),
					alpha_mean=float(torch.exp(log_alpha_raw[:, :C]).mean()),
					beta_mean=float(beta_raw[:, :C].mean()),
					gate_rms=float(self.gated.gate.detach().float().pow(2).mean().sqrt()),
				)

		read_dtype = (
			torch.get_autocast_dtype(z.device.type)
			if torch.is_autocast_enabled(z.device.type)
			else z.dtype
		)
		q_c = q.to(read_dtype)
		k_c = k.to(read_dtype)
		s_prev = torch.stack(s_prevs, dim=1).to(read_dtype)
		u_eff_all = torch.stack(u_effs, dim=1).to(read_dtype)
		qk_decay = torch.matmul(q_c, k_c.transpose(-1, -2)) * decay_read.to(read_dtype)  # [B, M, H, Lc, Lc]
		y_inter = exp_g_prev.to(read_dtype) * torch.matmul(q_c, s_prev)
		y_intra = torch.matmul(qk_decay, u_eff_all)
		y = (y_inter + y_intra).permute(0, 1, 3, 2, 4).reshape(B, C_pad, D)[:, :C]
		return self.gated(z, self.w_o(y)), state

	def forward(self, z: Tensor) -> Tensor:
		"""Batched chunk-parallel exact per-concept Gated DeltaNet over [B, C, D]."""
		out, _ = self.forward_with_state(z)
		return out

	def health_stats(self) -> dict[str, float]:
		return dict(self._last_stats)
