"""LatentPredictor v2: RNG-isolated, collision-masked, context-gated multi-concept lookahead sub-core."""
from __future__ import annotations

import torch
from torch import compiler, cuda, random, Tensor
from torch.nn import init, Embedding, Module, Linear
from torch.nn.functional import normalize, rms_norm, cross_entropy
from torch.utils.checkpoint import checkpoint

from .common import GatedResidual, RMSNorm, SwiGLU

_INFONCE_CHUNK_Q = 1024
_INFONCE_CHUNK_THRESHOLD = 4_194_304


def _infonce_masked_logits(
	q_c: Tensor,
	k_all: Tensor,
	col_valid: Tensor,
	pos_idx_c: Tensor,
	temp: float,
	tok_all: Tensor | None,
	col_arange: Tensor | None,
) -> Tensor:
	logits_c = torch.matmul(q_c, k_all.T) / temp
	logits_c = logits_c.masked_fill(~col_valid.unsqueeze(0), -1e9)
	if tok_all is not None:
		pos_tok_c = tok_all.index_select(0, pos_idx_c)
		same_tok = (tok_all.unsqueeze(0) == pos_tok_c.unsqueeze(1)) & (pos_tok_c.unsqueeze(1) > 0)
		dup_neg = same_tok & (col_arange != pos_idx_c.unsqueeze(1))
		logits_c = logits_c.masked_fill(dup_neg, -1e9)
	return logits_c


def _infonce_chunk_ce_sum(
	q_c: Tensor,
	k_all: Tensor,
	col_valid: Tensor,
	pos_idx_c: Tensor,
	p_mask_c: Tensor,
	temp: float,
	tok_all: Tensor | None,
	col_arange: Tensor | None,
) -> Tensor:
	logits_c = _infonce_masked_logits(q_c, k_all, col_valid, pos_idx_c, temp, tok_all, col_arange)
	ce_c = cross_entropy(logits_c, pos_idx_c, reduction="none")
	return (ce_c * p_mask_c).sum()


class LatentPredictor(Module):
	"""Pointwise sequential concept-space rollout + decoupled context-gated foresight injection.

	Rolls forward M future concept predictions from a single core state h_i without cross-position
	attention (automatically strictly causal and 0-state across time for KV-cache / speculative decode).
	Supervised with static-shape, false-negative-masked InfoNCE against context-free lexical patch targets.
	Uses RNG-isolated initialization so enabling LatentPredictor never shifts backbone initial weights.
	"""

	def __init__(self, cfg):
		super().__init__()
		assert cfg.lp_steps >= 1 and cfg.lp_temp > 0.0
		d = cfg.d_core
		self.d_core = d
		self.n_heads = int(cfg.n_heads_core)
		assert d % self.n_heads == 0, f"d_core={d} must be divisible by n_heads_core={self.n_heads}"
		self.head_dim = d // self.n_heads
		self.steps = int(cfg.lp_steps)
		self.loss_weight = float(cfg.lp_loss_weight)
		self.feedback = bool(cfg.lp_feedback)
		self.detach_feedback = bool(getattr(cfg, "lp_detach_feedback", True))
		self.gate_init = float(getattr(cfg, "lp_gate_init", 0.05))
		self.mask_false_neg = bool(getattr(cfg, "lp_mask_false_neg", True))
		self.temp = float(cfg.lp_temp)
		self.decay = float(cfg.lp_decay)
		self.infonce_mode = str(getattr(cfg, "lp_infonce_mode", "batch"))
		if self.infonce_mode not in ("batch", "sample"):
			raise ValueError(f"Unknown lp_infonce_mode: {self.infonce_mode!r}")

		cpu_state = torch.get_rng_state()
		lp_seed = int.from_bytes(bytes(cpu_state[:8].tolist()), "little") ^ 0x9E3779B97F4A7C15
		devices = list(range(cuda.device_count())) if cuda.is_initialized() else []
		with random.fork_rng(devices=devices):
			torch.manual_seed(lp_seed)
			self.in_norm = RMSNorm(d)
			self.step_emb = Embedding(self.steps, d)
			self.cell_norm = RMSNorm(d)
			self.ffn = SwiGLU(d, cfg.lp_hidden_mult)
			self.pred_norm = RMSNorm(d)
			self.pred_proj = Linear(d, d, bias=False)

			if self.feedback:
				self.fold_proj = Linear(self.steps * d, d, bias=False)
				self.ctx_gate = Linear(2 * d, self.n_heads, bias=True)
				self.gated = GatedResidual(d, initial=self.gate_init)
			else:
				self.fold_proj = None
				self.ctx_gate = None
				self.gated = None

			for m in self.modules():
				if isinstance(m, Linear):
					init.normal_(m.weight, std=m.in_features ** -0.5)
					if m.bias is not None:
						init.zeros_(m.bias)
			init.normal_(self.step_emb.weight, std=d ** -0.5)
			if self.ctx_gate is not None:
				init.constant_(self.ctx_gate.bias, -1.5)  # sigmoid(-1.5) ~ 0.182 initial per-head gate

		for m in self.modules():
			m._lp_isolated_init = True

		self._last_stats: dict[str, float] = {}
		self._last_alpha_mean: float = 0.0
		self.collect_stats: bool = True

	def rollout(self, h: Tensor) -> Tensor:
		"""Roll forward M predicted future concepts pointwise: [B, L, D] -> [B, L, M, D]."""
		s = self.in_norm(h)
		preds = []
		for m in range(self.steps):
			u = s + self.step_emb.weight[m].to(s.dtype)
			s = s + self.ffn(self.cell_norm(u))
			preds.append(self.pred_proj(self.pred_norm(s)))
		return torch.stack(preds, dim=2)

	def inject(self, h: Tensor, preds: Tensor) -> Tensor:
		"""Fold predicted trajectory [B, L, M, D] back onto latent bus h [B, L, D] with per-head context gate."""
		if not self.feedback:
			return h
		B, L, M, D = preds.shape
		use_detach = self.detach_feedback and (self.loss_weight > 0.0)
		src = preds.detach() if use_detach else preds
		src_n = rms_norm(src, (D,), eps=1e-6)
		f_norm = self.gated.norm(self.fold_proj(src_n.reshape(B, L, M * D)))
		gate_in = torch.cat([rms_norm(h, (D,), eps=1e-6), f_norm], dim=-1)
		alpha_logits = 4.0 * torch.tanh(self.ctx_gate(gate_in).float() / 4.0)
		alpha = torch.sigmoid(alpha_logits)  # [B, L, H]
		if self.collect_stats and not compiler.is_compiling():
			with torch.no_grad():
				self._last_alpha_mean = float(alpha.mean())
		f_mod = (
			f_norm.view(B, L, self.n_heads, self.head_dim) * alpha.unsqueeze(-1).to(f_norm.dtype)
		).reshape(B, L, D)
		return h + self.gated.gate * f_mod

	def compute_loss(
		self,
		preds: Tensor,
		targets: Tensor,
		valid_mask: Tensor | None = None,
		patch_tokens: Tensor | None = None,
	) -> Tensor:
		"""Static-shape InfoNCE loss across horizons m=1..M with optional duplicate-token false-negative masking."""
		B, C, M, D = preds.shape
		device = preds.device
		if valid_mask is None:
			valid_mask = torch.ones((B, C), device=device, dtype=torch.bool)

		if self.infonce_mode == "sample":
			return self._compute_loss_sample(preds, targets, valid_mask, patch_tokens)

		k_all = normalize(targets.detach().float(), p=2, dim=-1, eps=1e-6).reshape(B * C, D)
		col_valid = valid_mask.reshape(B * C)
		b_off = (torch.arange(B, device=device) * C).unsqueeze(1)
		tok_all = patch_tokens.reshape(B * C) if (self.mask_false_neg and patch_tokens is not None) else None
		col_arange = torch.arange(B * C, device=device).unsqueeze(0) if tok_all is not None else None
		track_stats = self.collect_stats and (not compiler.is_compiling())

		weighted_sum = preds.new_zeros((), dtype=torch.float32)
		weight_tot = 0.0
		acc_m1_t = None
		cos_m1_t = None
		acc_mlast_t = None

		for m in range(M):
			shift = m + 1
			if C <= shift:
				break
			pair_valid = valid_mask[:, : C - shift] & valid_mask[:, shift:]
			q = normalize(preds[:, : C - shift, m, :].float(), p=2, dim=-1, eps=1e-6).reshape(-1, D)
			i_idx = torch.arange(C - shift, device=device).unsqueeze(0) + shift
			pos_idx = (b_off + i_idx).reshape(-1)
			p_mask = pair_valid.reshape(-1).float()
			denom = p_mask.sum().clamp_min(1.0)
			n_q = q.shape[0]
			n_k = k_all.shape[0]
			if n_q * n_k > _INFONCE_CHUNK_THRESHOLD and n_q > _INFONCE_CHUNK_Q:
				ce_sum = preds.new_zeros((), dtype=torch.float32)
				use_ckpt = torch.is_grad_enabled()
				acc_num = preds.new_zeros((), dtype=torch.float32) if track_stats else None
				cos_num = preds.new_zeros((), dtype=torch.float32) if (track_stats and m == 0) else None
				for s in range(0, n_q, _INFONCE_CHUNK_Q):
					e = min(s + _INFONCE_CHUNK_Q, n_q)
					q_c = q[s:e]
					pos_c = pos_idx[s:e]
					pm_c = p_mask[s:e]
					if use_ckpt:
						ce_sum = ce_sum + checkpoint(
							_infonce_chunk_ce_sum, q_c, k_all, col_valid, pos_c, pm_c,
							self.temp, tok_all, col_arange, use_reentrant=False,
						)
						if track_stats:
							with torch.no_grad():
								logits_c = _infonce_masked_logits(
									q_c, k_all, col_valid, pos_c, self.temp, tok_all, col_arange
								)
								acc_num = acc_num + ((logits_c.argmax(dim=-1) == pos_c).float() * pm_c).sum()
								if m == 0:
									k_pos_c = k_all.index_select(0, pos_c)
									cos_num = cos_num + ((q_c * k_pos_c).sum(dim=-1) * pm_c).sum()
					else:
						logits_c = _infonce_masked_logits(
							q_c, k_all, col_valid, pos_c, self.temp, tok_all, col_arange
						)
						ce_c = cross_entropy(logits_c, pos_c, reduction="none")
						ce_sum = ce_sum + (ce_c * pm_c).sum()
						if track_stats:
							with torch.no_grad():
								acc_num = acc_num + ((logits_c.argmax(dim=-1) == pos_c).float() * pm_c).sum()
								if m == 0:
									k_pos_c = k_all.index_select(0, pos_c)
									cos_num = cos_num + ((q_c * k_pos_c).sum(dim=-1) * pm_c).sum()
				loss_m = ce_sum / denom
				if track_stats:
					acc_m = acc_num / denom
					if m == 0:
						acc_m1_t = acc_m
						cos_m1_t = cos_num / denom
					acc_mlast_t = acc_m
			else:
				logits = _infonce_masked_logits(
					q, k_all, col_valid, pos_idx, self.temp, tok_all, col_arange
				)
				ce_q = cross_entropy(logits, pos_idx, reduction="none")
				loss_m = (ce_q * p_mask).sum() / denom
				if track_stats:
					with torch.no_grad():
						acc_m = ((logits.argmax(dim=-1) == pos_idx).float() * p_mask).sum() / denom
						if m == 0:
							acc_m1_t = acc_m
							k_pos = k_all.index_select(0, pos_idx)
							cos_m1_t = ((q * k_pos).sum(dim=-1) * p_mask).sum() / denom
						acc_mlast_t = acc_m
			w_m = self.decay ** m
			weighted_sum = weighted_sum + w_m * loss_m
			weight_tot += w_m

		if weight_tot == 0.0:
			return preds.new_zeros((), dtype=torch.float32)

		raw_loss = weighted_sum / weight_tot
		if track_stats:
			with torch.no_grad():
				gate_rms = (
					float(self.gated.gate.detach().float().pow(2).mean().sqrt())
					if self.gated is not None
					else 0.0
				)
				self._last_stats = dict(
					lp_loss=float(raw_loss),
					acc_m1=float(acc_m1_t) if acc_m1_t is not None else 0.0,
					acc_mlast=float(acc_mlast_t) if acc_mlast_t is not None else 0.0,
					cos_m1=float(cos_m1_t) if cos_m1_t is not None else 0.0,
					gate_rms=gate_rms,
					alpha_mean=self._last_alpha_mean if self.feedback else 0.0,
				)
		return self.loss_weight * raw_loss

	def _compute_loss_sample(
		self,
		preds: Tensor,
		targets: Tensor,
		valid_mask: Tensor,
		patch_tokens: Tensor | None = None,
	) -> Tensor:
		"""Per-sample InfoNCE ([B, C, C] via bmm): B× lower VRAM/FLOPs than full-batch [B*C, B*C]."""
		B, C, M, D = preds.shape
		device = preds.device
		k_all = normalize(targets.detach().float(), p=2, dim=-1, eps=1e-6)  # [B, C, D]
		tok_all = patch_tokens if (self.mask_false_neg and patch_tokens is not None) else None
		col_idx = torch.arange(C, device=device).view(1, 1, C) if tok_all is not None else None
		track_stats = self.collect_stats and (not compiler.is_compiling())

		weighted_sum = preds.new_zeros((), dtype=torch.float32)
		weight_tot = 0.0
		acc_m1_t = None
		cos_m1_t = None
		acc_mlast_t = None

		for m in range(M):
			shift = m + 1
			if C <= shift:
				break
			Q = C - shift
			pair_valid = valid_mask[:, :Q] & valid_mask[:, shift:]
			q = normalize(preds[:, :Q, m, :].float(), p=2, dim=-1, eps=1e-6)  # [B, Q, D]
			logits = torch.bmm(q, k_all.transpose(1, 2)) / self.temp  # [B, Q, C]
			logits = logits.masked_fill(~valid_mask.unsqueeze(1), -1e9)
			pos_idx = torch.arange(shift, C, device=device)
			if tok_all is not None:
				pos_tok = tok_all[:, shift:]
				same_tok = (tok_all.unsqueeze(1) == pos_tok.unsqueeze(2)) & (pos_tok.unsqueeze(2) > 0)
				dup_neg = same_tok & (col_idx != pos_idx.view(1, Q, 1))
				logits = logits.masked_fill(dup_neg, -1e9)
			pos_flat = pos_idx.unsqueeze(0).expand(B, Q).reshape(-1)
			logits_flat = logits.reshape(-1, C)
			ce_q = cross_entropy(logits_flat, pos_flat, reduction="none")
			p_mask = pair_valid.reshape(-1).float()
			denom = p_mask.sum().clamp_min(1.0)
			loss_m = (ce_q * p_mask).sum() / denom
			if track_stats:
				with torch.no_grad():
					acc_m = ((logits_flat.argmax(dim=-1) == pos_flat).float() * p_mask).sum() / denom
					if m == 0:
						acc_m1_t = acc_m
						cos_m1_t = ((q * k_all[:, shift:]).sum(dim=-1) * pair_valid.float()).sum() / denom
					acc_mlast_t = acc_m
			w_m = self.decay ** m
			weighted_sum = weighted_sum + w_m * loss_m
			weight_tot += w_m

		if weight_tot == 0.0:
			return preds.new_zeros((), dtype=torch.float32)

		raw_loss = weighted_sum / weight_tot
		if track_stats:
			with torch.no_grad():
				gate_rms = (
					float(self.gated.gate.detach().float().pow(2).mean().sqrt())
					if self.gated is not None
					else 0.0
				)
				self._last_stats = dict(
					lp_loss=float(raw_loss),
					acc_m1=float(acc_m1_t) if acc_m1_t is not None else 0.0,
					acc_mlast=float(acc_mlast_t) if acc_mlast_t is not None else 0.0,
					cos_m1=float(cos_m1_t) if cos_m1_t is not None else 0.0,
					gate_rms=gate_rms,
					alpha_mean=self._last_alpha_mean if self.feedback else 0.0,
				)
		return self.loss_weight * raw_loss

	def active_params_estimate(self) -> int:
		total = sum(p.numel() for p in self.parameters())
		cell = sum(p.numel() for p in self.ffn.parameters()) + self.pred_proj.weight.numel()
		once = total - cell
		return cell * self.steps + once

	def health_stats(self) -> dict[str, float]:
		return dict(self._last_stats)
