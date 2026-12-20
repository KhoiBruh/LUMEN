"""Causal byte decoder: O(T) direct concept injection + MultiSlotLocalCross + O(1) FastWeightCrossRead."""
from __future__ import annotations

import torch
from torch import compiler
from torch import Tensor
from torch.nn import init, Embedding, Parameter, ModuleList, Module, Linear
from torch.nn.functional import cross_entropy
from torch.utils.checkpoint import checkpoint

from .common import (
	Block,
	FastWeightCrossRead,
	GatedResidual,
	KVCache,
	MultiSlotLocalCross,
	RMSNorm,
	RotaryEmbedding,
	SwiGLU,
	chunk_causal_mask,
	sliding_block_mask,
	sliding_causal_mask
)


class MultiByteHead(Module):
	"""DeepSeek-V3 style sequential Multi-Byte Prediction head (zero attention, O(1) draft step).

	Given decoder hidden state h_0 at position t (predicting x_{t+1}), step k in 0..K-1
	conditions on byte embedding e(x_{t+1+k}) to produce h_{k+1} predicting x_{t+2+k}:
	    u = proj([RMSNorm(h_k), RMSNorm(e)]) + step_emb[k]
	    h_{k+1} = h_k + SwiGLU(RMSNorm(u))
	Reuses the main model's byte embedding, final RMSNorm, and lm_head.
	"""

	def __init__(self, dim: int, mtp_steps: int, hidden_mult: float = 1.0):
		super().__init__()
		assert mtp_steps >= 1
		self.dim = dim
		self.mtp_steps = mtp_steps
		self.h_norm = RMSNorm(dim)
		self.e_norm = RMSNorm(dim)
		self.proj = Linear(2 * dim, dim, bias=False)
		self.step_emb = Embedding(mtp_steps, dim)
		init.normal_(self.step_emb.weight, std=dim ** -0.5)
		self.ffn_norm = RMSNorm(dim)
		self.ffn = SwiGLU(dim, hidden_mult)

	def step(self, h_prev: Tensor, next_embed: Tensor, k: int) -> Tensor:
		"""Advance hidden state by 1 byte conditioned on next_embed [..., D] at MTP step k."""
		u = self.proj(torch.cat([self.h_norm(h_prev), self.e_norm(next_embed)], dim=-1))
		u = u + self.step_emb.weight[k].to(u.dtype)
		return h_prev + self.ffn(self.ffn_norm(u))

	def compute_loss(
		self,
		h_main: Tensor,
		targets: Tensor,
		embed_fn,
		norm_fn,
		lm_head_fn,
		loss_mask: Tensor | None = None,
	) -> Tensor:
		"""Compute averaged sequential MTP cross-entropy loss across steps k=0..K-1.

		targets [B, T] holds y[:, t] = x[:, t+1]. Step k predicts targets[:, k+1:]
		conditioned on h_k[:, :-1] and embed(targets[:, k:-1]).
		"""
		_, T, _ = h_main.shape
		h_cur = h_main
		losses = []
		for k in range(self.mtp_steps):
			if T <= k + 1:
				break
			cond_bytes = targets[:, k: T - 1].long()
			tgt_bytes = targets[:, k + 1: T].long()
			h_cur = self.step(h_cur[:, :-1], embed_fn(cond_bytes), k)
			logits_k = lm_head_fn(norm_fn(h_cur)).float()
			if loss_mask is None:
				ce_k = cross_entropy(logits_k.reshape(-1, logits_k.shape[-1]), tgt_bytes.reshape(-1))
			else:
				m_k = loss_mask[:, k + 1: T].float().reshape(-1)
				denom = m_k.sum().clamp_min(1.0)
				ce_tok = cross_entropy(
					logits_k.reshape(-1, logits_k.shape[-1]), tgt_bytes.reshape(-1), reduction="none"
				)
				ce_k = (ce_tok * m_k).sum() / denom
			losses.append(ce_k)
		if not losses:
			return h_main.new_zeros((), dtype=torch.float32)
		return sum(losses) / len(losses)


class ByteDecoder(Module):
	def __init__(self, cfg):
		super().__init__()
		self.cfg = cfg
		self.multi_slot_layer = cfg.dec_multi_slot_layer
		self.fast_mem_layer = cfg.dec_fast_mem_layer
		self.global_layer = cfg.dec_global_layer
		if self.global_layer >= 0:
			assert self.global_layer < cfg.dec_layers
		self.bypass_fast_mem = bool(getattr(cfg, "bypass_fast_mem", False))
		d = cfg.d_lang
		rope = RotaryEmbedding(d // cfg.n_heads_lang, cfg.max_seq_len, cfg.rope_base)
		self.layers = ModuleList(
			Block(d, cfg.n_heads_lang, rope, qk_norm=cfg.use_qk_norm)
			for _ in range(cfg.dec_layers)
		)
		self.to_lang = Linear(cfg.d_core, d, bias=False)
		self.concept_gate = GatedResidual(d, initial=0.5)
		self.multi_slot = None
		self.fast_mem = None
		if self.multi_slot_layer >= 0:
			assert self.multi_slot_layer < cfg.dec_layers
			self.multi_slot = MultiSlotLocalCross(
				d, cfg.n_heads_lang, cfg.d_core,
				n_slots=cfg.dec_multi_slot_k, qk_norm=cfg.use_qk_norm
			)
		if self.fast_mem_layer >= 0:
			assert self.fast_mem_layer < cfg.dec_layers
			self.fast_mem = FastWeightCrossRead(
				d, cfg.dec_fast_mem_heads, cfg.d_core,
				chunk_size=cfg.dec_fast_mem_chunk, gate_init=cfg.memory_gate_init,
				multiscale=cfg.dec_fast_mem_multiscale
			)
		self.bos = Parameter(torch.zeros(1, 1, cfg.d_core))
		self.norm = RMSNorm(d)
		self.lm_head = Linear(d, cfg.vocab_size, False)
		self.mtp = MultiByteHead(d, cfg.mtp_steps, cfg.mtp_hidden_mult) if cfg.mtp_steps > 0 else None
		self.grad_ckpt = False

	def forward(self, h_bytes, concepts, avail, return_hidden: bool = False):
		"""h_bytes [B,T,d_lang], concepts [B,C,d_core], exact causal avail -> logits [B,T,256].

		ctx = [bos, c_0, ..., c_{C-1}], byte t uses avail=(t+1)//P or pid[t+1]
		(strictly causal: last byte of patch i sees c_i when predicting first byte of patch i+1).
		"""
		B, T, _ = h_bytes.shape
		ctx = torch.cat(
			[self.bos.expand(B, -1, -1).to(concepts.dtype), concepts],
			1
		)  # [B, C+1, d_core]

		window = self.cfg.local_window
		use_flex = self.cfg.use_flex_attention and h_bytes.is_cuda and T >= 128 and (
			T % 128 == 0 or compiler.is_compiling())
		if T <= window:
			mask, bm, is_causal = None, None, True
		elif use_flex:
			mask, bm, is_causal = None, sliding_block_mask(T, window, h_bytes.device), False
		else:
			mask, bm, is_causal = sliding_causal_mask(T, window, h_bytes.device), None, False

		if avail.ndim == 1:
			c_per_byte = ctx[:, avail]
		else:
			c_per_byte = torch.gather(ctx, 1, avail.unsqueeze(-1).expand(-1, -1, ctx.shape[-1]))
		h = self.concept_gate(h_bytes, self.to_lang(c_per_byte))
		for i, layer in enumerate(self.layers):
			if i == self.global_layer:
				l_mask, l_causal, l_bm = None, True, None
			else:
				l_mask, l_causal, l_bm = mask, is_causal, bm
			if self.grad_ckpt and self.training:
				h = checkpoint(layer, h, l_mask, l_causal, l_bm, use_reentrant=False)
			else:
				h = layer(h, mask=l_mask, is_causal=l_causal, block_mask=l_bm)
			if self.multi_slot is not None and i == self.multi_slot_layer:
				if self.grad_ckpt and self.training:
					h = checkpoint(self.multi_slot, h, ctx, avail, use_reentrant=False)
				else:
					h = self.multi_slot(h, ctx, avail)
			if self.fast_mem is not None and not self.bypass_fast_mem and i == self.fast_mem_layer:
				if self.grad_ckpt and self.training:
					h = checkpoint(self.fast_mem, h, ctx, avail, use_reentrant=False)
				else:
					h = self.fast_mem(h, ctx, avail)
		logits = self.lm_head(self.norm(h))
		if return_hidden:
			return logits, h
		return logits

	def forward_cached(
		self, h_bytes: Tensor, self_kv: list[KVCache],
		pos_offset: int, c_lang: Tensor,
		slot_kv: tuple[Tensor, Tensor] | None = None,
		fast_mem_info: tuple | None = None,
		return_hidden: bool = False
	):
		"""Incremental byte decoder: h_bytes [B, L, d_lang] -> logits [B, L, 256]."""
		_, L, _ = h_bytes.shape
		window = self.cfg.local_window
		mask = None
		if L > 1 and (pos_offset > 0 or (0 < window < L)):
			kv_start = max(0, pos_offset - window + 1) if window > 0 else 0
			mask = chunk_causal_mask(L, pos_offset + L - kv_start, pos_offset, kv_start, window, h_bytes.device)
		global_mask = (
			chunk_causal_mask(L, pos_offset + L, pos_offset, 0, 0, h_bytes.device)
			if (self.global_layer >= 0 and L > 1 and pos_offset > 0) else None
		)

		h = self.concept_gate(h_bytes, c_lang)
		for i, (layer, skv) in enumerate(zip(self.layers, self_kv)):
			if i == self.global_layer:
				h = layer.forward_cached(h, skv, pos_offset, window=0, mask=global_mask)
			else:
				h = layer.forward_cached(h, skv, pos_offset, window=window, mask=mask)
			if self.multi_slot is not None and i == self.multi_slot_layer:
				h = self.multi_slot.attend_slots(h, slot_kv[0], slot_kv[1])
			if self.fast_mem is not None and not self.bypass_fast_mem and i == self.fast_mem_layer:
				if fast_mem_info[0] == "state":
					h = self.fast_mem.read_state(h, fast_mem_info[1])
				else:
					h = self.fast_mem.forward_cached_chunk(
						h, fast_mem_info[1], fast_mem_info[2], fast_mem_info[3], fast_mem_info[4]
						)
		logits = self.lm_head(self.norm(h))
		if return_hidden:
			return logits, h
		return logits
