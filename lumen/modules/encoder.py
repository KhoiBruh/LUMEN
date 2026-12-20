"""Causal local byte encoder with multi-head intra-patch attention pooling."""
from __future__ import annotations

import torch

from torch import compiler, Tensor
from torch.nn import (
	init,
	Embedding,
	Parameter,
	ModuleList,
	Module,
	Linear
)
from torch.utils.checkpoint import checkpoint

from .common import (
	Block,
	KVCache,
	RMSNorm,
	RotaryEmbedding,
	chunk_causal_mask,
	sliding_block_mask,
	sliding_causal_mask
)


class ByteEncoder(Module):
	def __init__(self, cfg):
		super().__init__()
		self.cfg = cfg
		d = cfg.d_lang
		assert d % cfg.n_heads_lang == 0
		self.embed = Embedding(cfg.vocab_size, d)
		rope = RotaryEmbedding(d // cfg.n_heads_lang, cfg.max_seq_len, cfg.rope_base)
		self.layers = ModuleList(
			Block(d, cfg.n_heads_lang, rope, qk_norm=cfg.use_qk_norm)
			for _ in range(cfg.enc_layers)
		)
		self.norm = RMSNorm(d)
		self.raw_norm = RMSNorm(d)
		self.raw_gate = Parameter(torch.full((d,), 0.5))
		self.in_patch_embed = Embedding(cfg.max_patch_size, d)
		init.normal_(self.in_patch_embed.weight, std=d ** -0.5)
		self.pool_query_mh = Parameter(
			torch.randn(cfg.n_heads_lang, d // cfg.n_heads_lang) * (d // cfg.n_heads_lang) ** -0.5
		)
		self.pool_v = Linear(d, d, bias=False)
		self.to_core = Linear(d, cfg.d_core, False)
		self.out_norm = RMSNorm(cfg.d_core)
		self.grad_ckpt = False

	def encode_bytes(self, x: Tensor) -> Tensor:
		"""Run causal local byte encoder: x [B, T] -> byte states [B, T, d_lang]."""
		_, T = x.shape
		e = self.embed(x.long())
		h = e
		window = self.cfg.local_window
		if T <= window:
			mask, bm, is_causal = None, None, True
		elif self.cfg.use_flex_attention and x.is_cuda and T >= 128 and (T % 128 == 0 or compiler.is_compiling()):
			mask, bm, is_causal = None, sliding_block_mask(T, window, x.device), False
		else:
			mask, bm, is_causal = sliding_causal_mask(T, window, x.device), None, False
		for layer in self.layers:
			if self.grad_ckpt and self.training:
				h = checkpoint(layer, h, mask, is_causal, bm, use_reentrant=False)
			else:
				h = layer(h, mask=mask, is_causal=is_causal, block_mask=bm)
		return self.norm(h) + self.raw_gate * self.raw_norm(e)

	def pool_from_bytes(self, h: Tensor, patcher, patch_ids: Tensor) -> Tensor:
		"""Pool encoded byte states [B, T, d_lang] -> concepts [B, C, d_core]."""
		T = h.shape[1]
		if patch_ids.ndim == 1:
			C = patcher.num_patches(T)
			return self.pool_fixed_patches(h, T // C)
		if self.cfg.entropy_max_concepts > 0:
			C = min(T, self.cfg.entropy_max_concepts)
		else:
			C = int(patch_ids.max().item()) + 1
		return self.pool_variable_patches(h, patch_ids, C)

	@torch.no_grad()
	def pool_raw_targets(
		self, x: Tensor, patcher, patch_ids: Tensor, min_horizon: int = 1
	) -> tuple[Tensor, Tensor]:
		"""Context-free per-patch lexical targets [B, C, d_core] + valid concept mask [B, C].

		Pools raw_norm(embed(x)) within each patch only (zero cross-patch attention) so future
		concept targets never leak left-context features from patches <= i.
		"""
		B, _ = x.shape
		h_raw = self.raw_norm(self.embed(x.long()))
		targets = self.pool_from_bytes(h_raw, patcher, patch_ids)
		C = targets.shape[1]
		if patch_ids.ndim == 1:
			valid = torch.ones((B, C), device=x.device, dtype=torch.bool)
		else:
			last_pid = patch_ids[:, -1]
			eff_end = torch.where(last_pid >= min_horizon + 1, last_pid, last_pid + 1).clamp(max=C)
			c_idx = torch.arange(C, device=x.device).unsqueeze(0)
			valid = c_idx < eff_end.unsqueeze(1)
		return targets.detach(), valid

	def forward(self, x: Tensor, patcher, patch_ids: Tensor | None = None):
		"""x: [B, T] uint8/long -> (byte states [B,T,d_lang], concepts [B,C,d_core])."""
		if patch_ids is None:
			patch_ids = patcher.patch_ids(x)
		h = self.encode_bytes(x)
		return h, self.pool_from_bytes(h, patcher, patch_ids)

	def forward_bytes_cached(self, x: Tensor, kv_caches: list[KVCache], pos_offset: int) -> Tensor:
		"""Incremental byte encoder: x [B, L] -> byte states [B, L, d_lang]."""
		_, L = x.shape
		e = self.embed(x.long())
		h = e
		window = self.cfg.local_window
		mask = None
		if L > 1 and (pos_offset > 0 or (0 < window < L)):
			kv_start = max(0, pos_offset - window + 1) if window > 0 else 0
			mask = chunk_causal_mask(L, pos_offset + L - kv_start, pos_offset, kv_start, window, x.device)
		for layer, kv in zip(self.layers, kv_caches):
			h = layer.forward_cached(h, kv, pos_offset, window=window, mask=mask)
		return self.norm(h) + self.raw_gate * self.raw_norm(e)

	def pool_patch(self, hp: Tensor) -> Tensor:
		"""Pool a single completed patch hp [B, L_p, d_lang] -> concept [B, 1, d_core]."""
		B, P, D = hp.shape
		H = self.cfg.n_heads_lang
		dh = D // H
		in_pos = torch.arange(P, device=hp.device).clamp(max=self.cfg.max_patch_size - 1)
		hv = self.pool_v(hp + self.in_patch_embed(in_pos)[None, :, :]).view(B, P, H, dh)
		scores = torch.einsum("bphd,hd->bph", hv, self.pool_query_mh).float() * (dh ** -0.5)
		w = torch.softmax(scores, dim=1).to(hv.dtype)  # [B, P, H]
		pooled = (w.unsqueeze(-1) * hv).sum(dim=1).reshape(B, 1, D)
		return self.out_norm(self.to_core(pooled))

	def pool_fixed_patches(self, h: Tensor, patch_size: int) -> Tensor:
		"""Pool K fixed patches h [B, K*P, d_lang] -> concepts [B, K, d_core]."""
		B, T, D = h.shape
		K = T // patch_size
		H = self.cfg.n_heads_lang
		dh = D // H
		in_pos = (torch.arange(T, device=h.device) % patch_size).clamp(max=self.cfg.max_patch_size - 1)
		hv = self.pool_v(h + self.in_patch_embed(in_pos)[None, :, :]).view(B, K, patch_size, H, dh)
		scores = torch.einsum("bkphd,hd->bkph", hv, self.pool_query_mh).float() * (dh ** -0.5)
		w = torch.softmax(scores, dim=2).to(hv.dtype)
		pooled = (w.unsqueeze(-1) * hv).sum(dim=2).reshape(B, K, D)
		return self.out_norm(self.to_core(pooled))

	def pool_variable_patches(self, h: Tensor, patch_ids: Tensor, num_patches: int) -> Tensor:
		"""Segmented softmax pooling over h [B, L, d_lang] with 0-indexed patch_ids [B, L] in [0, num_patches)."""
		B, T, D = h.shape
		C = num_patches
		H = self.cfg.n_heads_lang
		dh = D // H
		flat_idx = (patch_ids + (torch.arange(B, device=h.device) * C)[:, None]).reshape(-1)
		is_start = torch.ones(B, T, device=h.device, dtype=torch.bool)
		if T > 1:
			is_start[:, 1:] = patch_ids[:, 1:] != patch_ids[:, :-1]
		idx = torch.arange(T, device=h.device)[None, :].expand(B, T)
		last_start = torch.where(is_start, idx, 0).cummax(dim=1).values
		in_pos = (idx - last_start).clamp(max=self.cfg.max_patch_size - 1)

		hv = self.pool_v(h + self.in_patch_embed(in_pos)).view(B, T, H, dh)
		scores = torch.einsum("bthd,hd->bth", hv, self.pool_query_mh).float() * (dh ** -0.5)
		flat_idx_h = flat_idx.unsqueeze(-1).expand(-1, H)
		max_s = torch.full((B * C, H), -1e9, device=h.device, dtype=torch.float32)
		max_s.scatter_reduce_(0, flat_idx_h, scores.reshape(-1, H), reduce="amax", include_self=True)
		exp_s = torch.exp(scores.reshape(-1, H) - max_s[flat_idx])
		sum_e = torch.zeros(B * C, H, device=h.device, dtype=torch.float32)
		sum_e.scatter_add_(0, flat_idx_h, exp_s)
		w = (exp_s / sum_e[flat_idx].clamp_min(1e-12)).to(hv.dtype)
		weighted = (hv.reshape(-1, H, dh) * w.unsqueeze(-1)).reshape(-1, D)
		pooled = torch.zeros(B * C, D, device=h.device, dtype=hv.dtype)
		pooled.index_add_(0, flat_idx, weighted)
		return self.out_norm(self.to_core(pooled.view(B, C, D)))
