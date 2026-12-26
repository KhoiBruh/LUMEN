"""LUMEN model and dense baseline, both mapping bytes [B,T] -> logits [B,T,256]."""
from __future__ import annotations

import math

import torch
from torch import compiler
from torch import Tensor
from torch.nn.functional import cross_entropy
from torch.nn import init, Embedding, ModuleList, Module, Linear
from torch.utils.checkpoint import checkpoint

from .config import ModelConfig
from .modules.common import (
	Block,
	KVCache,
	RMSNorm,
	RotaryEmbedding,
	chunk_causal_mask,
	sliding_block_mask,
	sliding_causal_mask
)
from .modules.core import CoreCache, LoopedCore
from .modules.decoder import ByteDecoder
from .modules.encoder import ByteEncoder
from .modules.engram import (
	compute_fixed_chunk_tokens,
	compute_patch_tokens,
	patch_token_from_bytes
)
from .modules.patcher import build_patcher
from .modules.semantic import SemanticPredictor


def _init_weights(module: Module):
	for m in module.modules():
		if getattr(m, "_lp_isolated_init", False):
			continue
		if isinstance(m, Linear) and m.weight.requires_grad:
			init.normal_(m.weight, std=m.in_features ** -0.5)
		elif isinstance(m, Embedding) and m.weight.requires_grad and m.weight.shape[0] == 256:
			init.normal_(m.weight, std=m.weight.shape[1] ** -0.5)


class LumenCache:
	"""Incremental inference cache for LumenModel (encoder, core, decoder, patcher)."""

	def __init__(self, model: LumenModel):
		cfg = model.cfg
		self.enc_kv: list[KVCache] = [KVCache(cfg.max_seq_len) for _ in range(cfg.enc_layers)]
		self.core_cache: CoreCache = model.core.init_cache()
		self.dec_self_kv: list[KVCache] = [KVCache(cfg.max_seq_len) for _ in range(cfg.dec_layers)]
		self.cur_slot_kv: tuple[Tensor, Tensor] | None = None
		self.fast_mem_state: Tensor | None = None
		self.concept_lang_cap: int = model.core.rope_max + 1
		self.concept_lang: Tensor | None = None
		self.n_concepts: int = 0
		self.ent_cache = (
			model.patcher.init_cache() if hasattr(model.patcher, "init_cache") else None
		)
		self.bos_initialized: bool = False
		self.byte_pos: int = 0
		self.completed_patches: int = 0
		self.patch_buf: list[Tensor] = []
		self.patch_x_buf: list[Tensor] = []

	def reset(self):
		for c in self.enc_kv:
			c.reset()
		self.core_cache.reset()
		for c in self.dec_self_kv:
			c.reset()
		self.cur_slot_kv = None
		self.fast_mem_state = None
		if self.ent_cache is not None:
			self.ent_cache.reset()
		self.n_concepts = 0
		self.bos_initialized = False
		self.byte_pos = 0
		self.completed_patches = 0
		self.patch_buf.clear()
		self.patch_x_buf.clear()

	def snapshot(self) -> tuple:
		return (
			[c.length for c in self.enc_kv],
			[c.length for c in self.dec_self_kv],
			self.core_cache.snapshot(),
			self.ent_cache.snapshot() if self.ent_cache is not None else None,
			self.cur_slot_kv,
			self.fast_mem_state.clone() if self.fast_mem_state is not None else None,
			self.n_concepts,
			self.bos_initialized,
			self.byte_pos,
			self.completed_patches,
			list(self.patch_buf),
			list(self.patch_x_buf),
		)

	def restore(self, snap: tuple) -> None:
		(
			enc_lens, dec_lens, core_snap, ent_snap,
			cur_slot_kv, fast_mem_state, n_concepts,
			bos_initialized, byte_pos, completed_patches, patch_buf, patch_x_buf
		) = snap
		for c, ln in zip(self.enc_kv, enc_lens):
			c.length = ln
		for c, ln in zip(self.dec_self_kv, dec_lens):
			c.length = ln
		self.core_cache.restore(core_snap)
		if self.ent_cache is not None and ent_snap is not None:
			self.ent_cache.restore(ent_snap)
		self.cur_slot_kv = cur_slot_kv
		self.fast_mem_state = fast_mem_state
		self.n_concepts = n_concepts
		self.bos_initialized = bos_initialized
		self.byte_pos = byte_pos
		self.completed_patches = completed_patches
		self.patch_buf = list(patch_buf)
		self.patch_x_buf = list(patch_x_buf)


class LumenModel(Module):
	def __init__(self, cfg: ModelConfig):
		super().__init__()
		self.cfg = cfg
		self.patcher = build_patcher(cfg)
		self.encoder = ByteEncoder(cfg)
		self.core = LoopedCore(cfg)
		self.decoder = ByteDecoder(cfg)
		self.sem_predictor = SemanticPredictor(cfg) if getattr(cfg, "use_semantic_predictor", False) else None
		self.kfill_no_grad_encoder = False
		_init_weights(self)
		init.normal_(self.core.step_emb.weight, std=self.core.step_emb.weight.shape[1] ** -0.5)

	def set_grad_ckpt(self, on: bool):
		self.encoder.grad_ckpt = on
		self.core.grad_ckpt = on
		self.decoder.grad_ckpt = on

	def apply_freeze_policy(self, policy: str) -> None:
		"""Configure trainable parameters and no_grad fast paths for Pretrain / Knowledge-Fill / SFT."""
		self.kfill_no_grad_encoder = False
		self.core.kfill_no_grad_before = 0

		def _is_frozen_ent(name: str) -> bool:
			return name.startswith("patcher.ent_lm.")

		def _apply_bypasses():
			if self.core.bypass_static_memory and self.core.static_memory is not None:
				for p in self.core.static_memory.parameters():
					p.requires_grad_(False)
			if self.core.bypass_context_memory and self.core.context_memory is not None:
				for p in self.core.context_memory.parameters():
					p.requires_grad_(False)
			if self.core.bypass_router and self.core.router is not None:
				for p in self.core.router.parameters():
					p.requires_grad_(False)
			if self.decoder.bypass_fast_mem and self.decoder.fast_mem is not None:
				for p in self.decoder.fast_mem.parameters():
					p.requires_grad_(False)

		if policy in ("none", "pretrain"):
			for name, p in self.named_parameters():
				p.requires_grad_(not _is_frozen_ent(name))
			_apply_bypasses()
			return

		if policy in ("kfill", "kfill_with_head"):
			if self.core.static_memory is None:
				raise ValueError(f"freeze_policy={policy!r} requires use_static_memory=True")
			for _, p in self.named_parameters():
				p.requires_grad_(False)
			for _, p in self.core.static_memory.named_parameters():
				p.requires_grad_(True)
			if policy == "kfill_with_head":
				for mod in (self.core.out_norm, self.decoder.norm, self.decoder.lm_head):
					for _, p in mod.named_parameters():
						p.requires_grad_(True)
				if self.decoder.concept_gate is not None:
					for _, p in self.decoder.concept_gate.named_parameters():
						p.requires_grad_(True)
			# Encoder and all Core loops before post-core PKM are 100% frozen: skip their autograd graphs!
			self.kfill_no_grad_encoder = True
			self.core.kfill_no_grad_before = self.core.active_loops
			_apply_bypasses()
			return

		if policy == "sft_freeze_pkm":
			sm = self.core.static_memory

			def _is_static_slot_name(name: str) -> bool:
				if sm is None:
					return False
				if getattr(sm, "is_engram", False):
					# Freeze sparse table + learned key projection; keep gate/query/value/conv trainable.
					return (
						name.endswith("static_memory.embedding.weight")
						or "static_memory.key_proj." in name
						or "static_memory.key_norm." in name
					)
				return "static_memory.pkm_" in name

			for name, p in self.named_parameters():
				if _is_frozen_ent(name):
					p.requires_grad_(False)
				elif _is_static_slot_name(name):
					# Freeze static memory values/keys to prevent catastrophic forgetting; keep gates trainable!
					p.requires_grad_(False)
				else:
					p.requires_grad_(True)
			_apply_bypasses()
			return

		if policy == "jepa_core":
			if self.core.latent_predictor is None and self.sem_predictor is None:
				raise ValueError("freeze_policy='jepa_core' requires use_latent_predictor=True or use_semantic_predictor=True")
			for name, p in self.named_parameters():
				if _is_frozen_ent(name) or name.startswith("decoder."):
					p.requires_grad_(False)
				else:
					p.requires_grad_(True)
			_apply_bypasses()
			return

		raise ValueError(f"Unknown freeze_policy {policy!r}")

	def _engram_active(self) -> bool:
		sm = None if self.core.bypass_static_memory else self.core.static_memory
		return sm is not None and getattr(sm, "requires_tokens", False)

	def _compute_patch_tokens(self, x: Tensor, patch_ids: Tensor) -> Tensor | None:
		"""Hash each patch's raw bytes -> Engram pseudo-token IDs [B, C] (None unless Engram active)."""
		if not self._engram_active():
			return None
		sm = self.core.static_memory
		if patch_ids.ndim == 1:
			C = self.patcher.num_patches(x.shape[1])
		elif self.cfg.entropy_max_concepts > 0:
			C = min(x.shape[1], int(self.cfg.entropy_max_concepts))
		else:
			C = int(patch_ids.max().item()) + 1
		return compute_patch_tokens(
			x, patch_ids, C, sm.max_patch_size, lowercase=sm.lowercase
		)

	@torch.no_grad()
	def compute_ema_targets(self, x: Tensor, ema_encoder: Module) -> tuple[Tensor, Tensor]:
		"""JEPA stop-grad EMA target encoder concepts [B, C, d_core] + valid concept mask [B, C]."""
		patch_ids, _ = self.patcher.patch_ids_and_avail(x)
		_, targets = ema_encoder(x, self.patcher, patch_ids=patch_ids)
		B, C, _ = targets.shape
		if patch_ids.ndim == 1:
			valid = torch.ones((B, C), device=x.device, dtype=torch.bool)
		else:
			last_pid = patch_ids[:, -1]
			valid = torch.arange(C, device=x.device).unsqueeze(0) <= last_pid.unsqueeze(1)
		return targets.detach(), valid

	def forward(
		self, x: Tensor, return_aux: bool = False,
		mtp_targets: Tensor | None = None,
		mtp_loss_mask: Tensor | None = None,
		lp_targets_override: Tensor | None = None,
		lp_valid_override: Tensor | None = None,
		sem_targets: Tensor | None = None,
		jepa_only: bool = False,
	):
		"""x [B,T] -> logits [B,T,256] (or pure JEPA loss tensor when jepa_only=True)."""
		patch_ids, avail = self.patcher.patch_ids_and_avail(x)
		tokens = self._compute_patch_tokens(x, patch_ids)
		if self.kfill_no_grad_encoder and self.training:
			with torch.no_grad():
				h_bytes, h0 = self.encoder(x, self.patcher, patch_ids=patch_ids)
			h_bytes = h_bytes.detach()
			h0 = h0.detach()
		else:
			h_bytes, h0 = self.encoder(x, self.patcher, patch_ids=patch_ids)
		if jepa_only:
			lp = self.core.latent_predictor
			if lp is None or lp.loss_weight <= 0.0:
				raise ValueError("jepa_only=True requires use_latent_predictor=True and lp_loss_weight > 0")
			if lp_targets_override is not None and lp_valid_override is not None:
				lp_targets, lp_valid = lp_targets_override, lp_valid_override
			else:
				lp_targets, lp_valid = self.encoder.pool_raw_targets(x, self.patcher, patch_ids, lp.steps)
			if patch_ids.ndim == 1:
				lp_tokens = compute_fixed_chunk_tokens(
					x, self.cfg.patch_size, self.cfg.max_patch_size, lowercase=False
				)
			else:
				lp_tokens = compute_patch_tokens(
					x, patch_ids, lp_targets.shape[1], self.cfg.max_patch_size, lowercase=False
				)
			_, aux = self.core(
				h0, return_aux=True, tokens=tokens,
				lp_targets=lp_targets, lp_valid=lp_valid, lp_tokens=lp_tokens,
			)
			return aux
		want_mtp = (
			mtp_targets is not None
			and self.decoder.mtp is not None
			and getattr(self.cfg, "mtp_loss_weight", 0.0) > 0.0
		)
		want_ouro_aux = (
			self.training
			and mtp_targets is not None
			and getattr(self.cfg, "ouro_aux_weight", 0.0) > 0.0
			and self.core.router is not None
			and not self.core.bypass_router
			and not self.kfill_no_grad_encoder
			and self.core.kfill_no_grad_before < self.core.active_loops
		)
		want_sem = (
			sem_targets is not None
			and self.sem_predictor is not None
			and self.sem_predictor.loss_weight > 0.0
			and not self.kfill_no_grad_encoder
			and self.core.kfill_no_grad_before < self.core.active_loops
		)
		if return_aux or want_mtp or want_ouro_aux or want_sem:
			lp = self.core.latent_predictor
			lp_targets, lp_valid, lp_tokens = None, None, None
			if (
				return_aux
				and lp is not None
				and lp.loss_weight > 0.0
				and not self.kfill_no_grad_encoder
				and self.core.kfill_no_grad_before < self.core.active_loops
			):
				if lp_targets_override is not None and lp_valid_override is not None:
					lp_targets, lp_valid = lp_targets_override, lp_valid_override
				else:
					lp_targets, lp_valid = self.encoder.pool_raw_targets(x, self.patcher, patch_ids, lp.steps)
				if patch_ids.ndim == 1:
					lp_tokens = compute_fixed_chunk_tokens(
						x, self.cfg.patch_size, self.cfg.max_patch_size, lowercase=False
					)
				else:
					lp_tokens = compute_patch_tokens(
						x, patch_ids, lp_targets.shape[1], self.cfg.max_patch_size, lowercase=False
					)
			if want_ouro_aux:
				h, aux, h_rand = self.core(
					h0, return_aux=True, return_rand_state=True, tokens=tokens,
					lp_targets=lp_targets, lp_valid=lp_valid, lp_tokens=lp_tokens,
				)
			else:
				h, aux = self.core(
					h0, return_aux=True, tokens=tokens,
					lp_targets=lp_targets, lp_valid=lp_valid, lp_tokens=lp_tokens,
				)
				h_rand = None
			if want_sem:
				sem_term = self.sem_predictor.compute_loss(h, patch_ids, sem_targets)
				aux = sem_term if aux is None else (aux + sem_term)
			if want_ouro_aux and h_rand is not None:
				frac = float(getattr(self.cfg, "ouro_aux_batch_frac", 1.0))
				b_cur = h_bytes.shape[0]
				if 0.0 < frac < 1.0 and b_cur > 1:
					b_sub = max(1, int(round(b_cur * frac)))
					av_sub = avail if avail.ndim == 1 else avail[:b_sub]
					lm_sub = None if mtp_loss_mask is None else mtp_loss_mask[:b_sub]
					rand_logits = self.decoder(h_bytes[:b_sub], h_rand[:b_sub], av_sub)
					_, rand_ce = lm_loss(rand_logits, mtp_targets[:b_sub], loss_mask=lm_sub)
				else:
					rand_logits = self.decoder(h_bytes, h_rand, avail)
					_, rand_ce = lm_loss(rand_logits, mtp_targets, loss_mask=mtp_loss_mask)
				ouro_term = self.cfg.ouro_aux_weight * rand_ce
				aux = ouro_term if aux is None else (aux + ouro_term)
			if want_mtp:
				logits, h_dec = self.decoder(h_bytes, h, avail, return_hidden=True)
				mtp_ce = self.decoder.mtp.compute_loss(
					h_dec, mtp_targets, self.encoder.embed,
					self.decoder.norm, self.decoder.lm_head, loss_mask=mtp_loss_mask
				)
				mtp_term = self.cfg.mtp_loss_weight * mtp_ce
				aux = mtp_term if aux is None else (aux + mtp_term)
				return logits, aux
			return self.decoder(h_bytes, h, avail), aux
		h = self.core(h0, tokens=tokens)
		return self.decoder(h_bytes, h, avail)

	@torch.no_grad()
	def draft_mtp_step(self, h_prev: Tensor, byte_ids: Tensor, k: int) -> tuple[Tensor, Tensor]:
		"""Advance lightweight MTP head 1 step: (h_prev [B, 1, D], byte_ids [B, 1]) -> (logits [B, 256], h_next [B, 1, D])."""
		e = self.encoder.embed(byte_ids.long())
		h_next = self.decoder.mtp.step(h_prev, e, k)
		logits = self.decoder.lm_head(self.decoder.norm(h_next))[:, -1].float()
		return logits, h_next

	def compile_decode(self) -> None:
		"""Opt-in torch.compile acceleration for incremental decode (LoopedCore K=1 fast-path)."""
		self.core.compile_decode()

	def init_cache(self) -> LumenCache:
		return LumenCache(self)

	def _close_buffered_patch(self, cache: LumenCache, return_tokens: bool = False):
		patch_h = cache.patch_buf[0] if len(cache.patch_buf) == 1 else torch.cat(cache.patch_buf, dim=1)
		cache.patch_buf.clear()
		if return_tokens:
			sm = self.core.static_memory
			patch_x = cache.patch_x_buf[0] if len(cache.patch_x_buf) == 1 else torch.cat(cache.patch_x_buf, dim=1)
			cache.patch_x_buf.clear()
			h0 = self.encoder.pool_patch(patch_h)
			tok = patch_token_from_bytes(patch_x, sm.max_patch_size, sm.lowercase).unsqueeze(1)
			return h0, tok
		cache.patch_x_buf.clear()
		return self.encoder.pool_patch(patch_h)

	def _push_concepts_to_decoder(self, concepts: Tensor, cache: LumenCache) -> tuple[Tensor, Tensor] | None:
		start = cache.n_concepts
		new_slots = None
		c_lang = self.decoder.to_lang(concepts)
		B, K, D = c_lang.shape
		end = start + K
		if (
			cache.concept_lang is None
			or cache.concept_lang.shape[0] != B
			or cache.concept_lang.dtype != c_lang.dtype
			or cache.concept_lang.device != c_lang.device
		):
			cache.concept_lang = torch.empty((B, cache.concept_lang_cap, D), device=c_lang.device, dtype=c_lang.dtype)
		cache.concept_lang[:, start:end] = c_lang
		if self.decoder.multi_slot is not None:
			sk, sv = self.decoder.multi_slot.project_slots(concepts)
			cache.cur_slot_kv = (sk[:, -1:], sv[:, -1:])
			new_slots = (sk, sv)
		if self.decoder.fast_mem is not None and not self.decoder.bypass_fast_mem:
			if cache.fast_mem_state is None:
				cache.fast_mem_state = self.decoder.fast_mem.init_state(B, concepts.device)
			cache.fast_mem_state = self.decoder.fast_mem.write_steps(concepts, cache.fast_mem_state)
		cache.n_concepts = end
		return new_slots

	@staticmethod
	def _resolve_fast_mem(
		prev_fast_state: Tensor | None, new_concepts: Tensor | None,
		prev_idx: int, avail_t: Tensor | None, L: int, cache: LumenCache
	) -> tuple | None:
		if cache.fast_mem_state is None:
			return None
		if L == 1 or new_concepts is None:
			return "state", cache.fast_mem_state
		return "chunk", prev_fast_state, new_concepts, avail_t - prev_idx, cache.fast_mem_state

	@staticmethod
	def _resolve_slot_kv(
		prev_slot_kv: tuple[Tensor, Tensor] | None,
		new_slots: tuple[Tensor, Tensor] | None,
		prev_idx: int, avail_t: Tensor | None, L: int, cache: LumenCache
	) -> tuple[Tensor, Tensor] | None:
		if cache.cur_slot_kv is None:
			return None
		if L == 1 or new_slots is None:
			return cache.cur_slot_kv
		ck = torch.cat([prev_slot_kv[0], new_slots[0]], dim=1)
		cv = torch.cat([prev_slot_kv[1], new_slots[1]], dim=1)
		rel = avail_t - prev_idx
		return ck[:, rel], cv[:, rel]

	def _forward_cached_exact(
		self, x: Tensor, h_bytes: Tensor, cache: LumenCache, return_hidden: bool = False
	):
		"""Incremental forward for decoder_shift='exact' (zero boundary lag)."""
		_, L = x.shape
		pos = cache.byte_pos
		n_done = cache.completed_patches
		prev_idx = cache.n_concepts - 1
		prev_slot_kv = cache.cur_slot_kv
		prev_fast_state = cache.fast_mem_state
		new_slots = None
		new_concepts = None
		need_tokens = self._engram_active()
		sm = self.core.static_memory if need_tokens else None

		if cache.ent_cache is None:
			P = self.cfg.patch_size
			if L == 1:
				avail_0 = (pos + 1) // P
				cache.patch_buf.append(h_bytes)
				cache.patch_x_buf.append(x)
				if avail_0 > n_done:
					if need_tokens:
						h0, tok = self._close_buffered_patch(cache, return_tokens=True)
					else:
						h0, tok = self._close_buffered_patch(cache), None
					c = self.core.forward_cached(h0, cache.core_cache, tokens=tok)
					new_slots = self._push_concepts_to_decoder(c, cache)
					new_concepts = c
					cache.completed_patches = avail_0
				avail_t = None
				max_avail = avail_0
			else:
				a_end = (pos + L) // P
				if a_end == n_done:
					cache.patch_buf.append(h_bytes)
					cache.patch_x_buf.append(x)
				else:
					completed_h0s: list[Tensor] = []
					completed_tokens: list[Tensor] = []
					split_open = a_end * P - pos
					if cache.patch_buf:
						first_end = (n_done + 1) * P - pos
						patch_h = torch.cat(cache.patch_buf + [h_bytes[:, :first_end]], dim=1)
						cache.patch_buf.clear()
						completed_h0s.append(self.encoder.pool_patch(patch_h))
						if need_tokens:
							patch_x = torch.cat(cache.patch_x_buf + [x[:, :first_end]], dim=1)
							completed_tokens.append(
								patch_token_from_bytes(patch_x, sm.max_patch_size, sm.lowercase).unsqueeze(1)
							)
						cache.patch_x_buf.clear()
						n_done += 1
						rem_start = first_end
					else:
						rem_start = 0

					n_full = a_end - n_done
					if n_full > 0:
						completed_h0s.append(self.encoder.pool_fixed_patches(h_bytes[:, rem_start:split_open], P))
						if need_tokens:
							completed_tokens.append(
								compute_fixed_chunk_tokens(
									x[:, rem_start:split_open], P, sm.max_patch_size, lowercase=sm.lowercase
								)
							)

					if split_open < L:
						cache.patch_buf = [h_bytes[:, split_open:]]
						cache.patch_x_buf = [x[:, split_open:]]

					h0_new = completed_h0s[0] if len(completed_h0s) == 1 else torch.cat(completed_h0s, dim=1)
					tokens_new = (
						(completed_tokens[0] if len(completed_tokens) == 1 else torch.cat(completed_tokens, dim=1))
						if need_tokens else None
					)
					c_new = self.core.forward_cached(h0_new, cache.core_cache, tokens=tokens_new)
					new_slots = self._push_concepts_to_decoder(c_new, cache)
					new_concepts = c_new
					cache.completed_patches = a_end

				avail_t = torch.arange(pos + 1, pos + L + 1, device=x.device) // P
				max_avail = a_end
		else:
			pid_list, avail_list = self.patcher.patch_ids_and_avail_cached(x, cache.ent_cache)
			if L == 1:
				avail_0 = avail_list[0]
				cache.patch_buf.append(h_bytes)
				cache.patch_x_buf.append(x)
				if avail_0 > n_done:
					if need_tokens:
						h0, tok = self._close_buffered_patch(cache, return_tokens=True)
					else:
						h0, tok = self._close_buffered_patch(cache), None
					c = self.core.forward_cached(h0, cache.core_cache, tokens=tok)
					new_slots = self._push_concepts_to_decoder(c, cache)
					new_concepts = c
					cache.completed_patches = avail_0
				avail_t = None
				max_avail = avail_0
			else:
				a_end = avail_list[-1]
				if a_end == n_done:
					cache.patch_buf.append(h_bytes)
					cache.patch_x_buf.append(x)
				else:
					completed_h0s = []
					completed_tokens = []
					split_open = L
					while split_open > 0 and pid_list[split_open - 1] == a_end:
						split_open -= 1

					if cache.patch_buf:
						first_end = 0
						while first_end < split_open and pid_list[first_end] == n_done:
							first_end += 1
						patch_h = torch.cat(cache.patch_buf + [h_bytes[:, :first_end]], dim=1)
						cache.patch_buf.clear()
						completed_h0s.append(self.encoder.pool_patch(patch_h))
						if need_tokens:
							patch_x = torch.cat(cache.patch_x_buf + [x[:, :first_end]], dim=1)
							completed_tokens.append(
								patch_token_from_bytes(patch_x, sm.max_patch_size, sm.lowercase).unsqueeze(1)
							)
						cache.patch_x_buf.clear()
						n_done += 1
						rem_start = first_end
					else:
						rem_start = 0

					n_mid = a_end - n_done
					if n_mid > 0:
						rel_pids = torch.tensor(
							[p - n_done for p in pid_list[rem_start:split_open]],
							device=x.device, dtype=torch.long
						).unsqueeze(0)
						completed_h0s.append(
							self.encoder.pool_variable_patches(h_bytes[:, rem_start:split_open], rel_pids, n_mid)
						)
						if need_tokens:
							completed_tokens.append(
								compute_patch_tokens(
									x[:, rem_start:split_open], rel_pids, n_mid,
									sm.max_patch_size, lowercase=sm.lowercase
								)
							)

					if split_open < L:
						cache.patch_buf = [h_bytes[:, split_open:]]
						cache.patch_x_buf = [x[:, split_open:]]

					h0_new = completed_h0s[0] if len(completed_h0s) == 1 else torch.cat(completed_h0s, dim=1)
					tokens_new = (
						(completed_tokens[0] if len(completed_tokens) == 1 else torch.cat(completed_tokens, dim=1))
						if need_tokens else None
					)
					c_new = self.core.forward_cached(h0_new, cache.core_cache, tokens=tokens_new)
					new_slots = self._push_concepts_to_decoder(c_new, cache)
					new_concepts = c_new
					cache.completed_patches = a_end

				avail_t = torch.tensor(avail_list, device=x.device, dtype=torch.long)
				max_avail = a_end

		if L == 1:
			c_lang = cache.concept_lang[:, max_avail : max_avail + 1]
		else:
			c_lang = cache.concept_lang[:, avail_t]
		slot_kv = self._resolve_slot_kv(prev_slot_kv, new_slots, prev_idx, avail_t, L, cache)
		fast_mem_info = self._resolve_fast_mem(prev_fast_state, new_concepts, prev_idx, avail_t, L, cache)
		out = self.decoder.forward_cached(
			h_bytes, cache.dec_self_kv, pos,
			c_lang=c_lang, slot_kv=slot_kv, fast_mem_info=fast_mem_info,
			return_hidden=return_hidden
		)

		cache.byte_pos = pos + L
		return out

	def forward_cached(self, x: Tensor, cache: LumenCache, return_hidden: bool = False):
		"""Incremental forward: x [B, L] -> logits [B, L, 256] (or (logits, h_dec)), updating cache in place."""
		B, L = x.shape
		pos = cache.byte_pos
		h_bytes = self.encoder.forward_bytes_cached(x, cache.enc_kv, pos)

		if not cache.bos_initialized:
			bos = self.decoder.bos.expand(B, -1, -1).to(h_bytes.dtype)
			self._push_concepts_to_decoder(bos, cache)
			cache.bos_initialized = True

		return self._forward_cached_exact(x, h_bytes, cache, return_hidden=return_hidden)


class BaselineCache:
	"""Incremental KV-cache for BaselineModel."""

	def __init__(self, model: BaselineModel):
		cfg = model.cfg
		self.kv: list[KVCache] = [KVCache(cfg.max_seq_len) for _ in range(cfg.n_layers)]
		self.byte_pos: int = 0

	def reset(self):
		for c in self.kv:
			c.reset()
		self.byte_pos = 0

	def snapshot(self) -> tuple:
		return [c.length for c in self.kv], self.byte_pos

	def restore(self, snap: tuple) -> None:
		lens, byte_pos = snap
		for c, ln in zip(self.kv, lens):
			c.length = ln
		self.byte_pos = byte_pos


class BaselineModel(Module):
	"""Dense causal byte-level Transformer."""

	def __init__(self, cfg: ModelConfig):
		super().__init__()
		self.cfg = cfg
		d = cfg.d_model
		self.embed = Embedding(cfg.vocab_size, d)
		rope = RotaryEmbedding(d // cfg.n_heads, cfg.max_seq_len)
		self.layers = ModuleList(
			Block(d, cfg.n_heads, rope, cfg.ffn_mult, qk_norm=True)
			for _ in range(cfg.n_layers)
		)
		self.norm = RMSNorm(d)
		self.lm_head = Linear(d, cfg.vocab_size, bias=False)
		self.grad_ckpt = False
		_init_weights(self)

	def set_grad_ckpt(self, on: bool):
		self.grad_ckpt = on

	def forward(self, x):
		_, T = x.shape
		h = self.embed(x.long())
		window = self.cfg.baseline_window
		if window <= 0 or T <= window:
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

		return self.lm_head(self.norm(h))

	def init_cache(self) -> BaselineCache:
		return BaselineCache(self)

	def forward_cached(self, x: Tensor, cache: BaselineCache) -> Tensor:
		"""Incremental forward: x [B, L] -> logits [B, L, 256], updating cache in place."""
		_, L = x.shape
		pos = cache.byte_pos
		window = self.cfg.baseline_window
		mask = None
		if L > 1 and (pos > 0 or (0 < window < L)):
			kv_start = max(0, pos - window + 1) if window > 0 else 0
			mask = chunk_causal_mask(L, pos + L - kv_start, pos, kv_start, window, x.device)
		h = self.embed(x.long())
		for layer, kv in zip(self.layers, cache.kv):
			h = layer.forward_cached(h, kv, pos, window=window, mask=mask)
		cache.byte_pos = pos + L
		return self.lm_head(self.norm(h))


def build_model(cfg: ModelConfig) -> Module:
	if cfg.model_type == "lumen":
		return LumenModel(cfg)
	if cfg.model_type == "baseline":
		return BaselineModel(cfg)

	raise ValueError(f"unknown model_type {cfg.model_type}")


def lm_loss(
	logits,
	targets,
	z_loss: float = 0.0,
	loss_mask: Tensor | None = None,
	selective_bpb_floor: float = 0.0,
	selective_bpb_ceil: float = 0.0,
	selective_min_weight: float = 0.05,
):
	"""Returns (total_loss, raw_ce_nats). BPB = raw_ce / ln 2.

	- If loss_mask [B, T] (0/1 bool or float) is given, computes CE and z-loss only on masked positions.
	- If selective_bpb_floor > 0, applies a detached surprisal gate (RHO-1 / focal continual learning)
	  that damps gradients on already-mastered bytes (bpb < floor) down to selective_min_weight while
	  focusing full gradient on unmastered / misunderstood bytes, and still returns unweighted raw_ce
	  for comparable train_bpb logging.
	"""
	logits = logits.float()
	use_sel = selective_bpb_floor > 0.0 or selective_bpb_ceil > 0.0
	if loss_mask is None and not use_sel:
		ce = cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1).long())
		total = ce
		if z_loss:
			total = total + z_loss * torch.logsumexp(logits, -1).pow(2).mean()
		return total, ce

	ce_tok = cross_entropy(
		logits.reshape(-1, logits.shape[-1]), targets.reshape(-1).long(), reduction="none"
	)
	if loss_mask is None:
		base_mask = torch.ones_like(ce_tok)
		base_denom = float(ce_tok.numel())
	else:
		base_mask = loss_mask.float().reshape(-1)
		base_denom = base_mask.sum().clamp_min(1.0)

	raw_ce = (ce_tok * base_mask).sum() / base_denom

	if use_sel:
		bpb_tok = ce_tok.detach() / math.log(2.0)
		sel_w = torch.ones_like(bpb_tok)
		if selective_bpb_floor > 0.0:
			ramp = max(0.35, 0.5 * selective_bpb_floor)
			sel_w = ((bpb_tok - selective_bpb_floor) / ramp).clamp(min=selective_min_weight, max=1.0)
		if selective_bpb_ceil > 0.0:
			sel_w = torch.where(bpb_tok > selective_bpb_ceil, sel_w * 0.25, sel_w)
		eff_mask = base_mask * sel_w
		opt_ce = (ce_tok * eff_mask).sum() / base_denom
	else:
		eff_mask = base_mask
		opt_ce = raw_ce

	total = opt_ce
	if z_loss:
		zl_tok = torch.logsumexp(logits, -1).pow(2).reshape(-1)
		total = total + z_loss * ((zl_tok * eff_mask).sum() / base_denom)
	return total, raw_ce.detach() if use_sel else raw_ce


def bpb(ce_nats: float) -> float:
	return ce_nats / math.log(2)


def count_params(model: Module, include_frozen: bool = False) -> int:
	if include_frozen:
		return sum(
			p.numel() for n, p in model.named_parameters()
			if not n.startswith("patcher.ent_lm.")
		)
	return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_pkm_params(model: Module) -> int:
	"""Total static-memory (PKM or Engram) parameters."""
	sm = getattr(getattr(model, "core", None), "static_memory", None)
	if sm is None:
		return 0
	return sum(p.numel() for p in sm.parameters())


def count_active_params(model: Module) -> int:
	"""Total model params excluding sparse static-memory table (and frozen entropy LM)."""
	total = count_params(model, include_frozen=True)
	sm = getattr(getattr(model, "core", None), "static_memory", None)
	if sm is None:
		return total
	if getattr(sm, "is_engram", False):
		return total - sm.embedding.weight.numel()
	return total - sm.pkm_values.weight.numel()


def flops_per_byte(model: Module) -> float:
	"""Approximate training FLOPs per byte (6 * active params, loops counted R times).

	Excludes sparse static-memory tables (only touched slots are read per concept).
	Ignores attention-score FLOPs; good enough for matched-compute comparison.
	"""
	cfg = model.cfg
	if isinstance(model, LumenModel):
		enc = sum(p.numel() for p in model.encoder.parameters())
		dec = sum(p.numel() for p in model.decoder.parameters())
		sm = None if model.core.bypass_static_memory else model.core.static_memory
		lp = model.core.latent_predictor
		lp_params = sum(p.numel() for p in lp.parameters()) if lp is not None else 0
		lp_active = lp.active_params_estimate() if lp is not None else 0
		avg_p = max(cfg.patch_size, 1)
		sm_all = model.core.static_memory
		sm_all_params = sum(p.numel() for p in sm_all.parameters()) if sm_all is not None else 0
		if sm is not None and getattr(sm, "is_engram", False):
			sm_params = sum(p.numel() for p in sm.parameters())
			sparse_val = sm.embedding.weight.numel()
			static_dense = sm_params - sparse_val
			loop_core = sum(p.numel() for p in model.core.parameters()) - sm_all_params - lp_params
			engram_active = sm.active_params_estimate()
			core = (loop_core * model.core.active_loops + static_dense + engram_active + lp_active) / avg_p
			return 6 * (enc + dec + core)

		pkm_val = sm.pkm_values.weight.numel() if sm is not None else 0
		core_dense = sum(p.numel() for p in model.core.parameters()) - (pkm_val if sm is not None else sm_all_params) - lp_params
		# PKM compute per concept: 2 * n_subkeys * (dh/2) * h + topk * dh * h
		pkm_active = sm.h * (sm.n * sm.dh + sm.topk * sm.dh) if sm is not None else 0
		core = (core_dense * model.core.active_loops + pkm_active + lp_active) / avg_p
		return 6 * (enc + dec + core)

	return 6 * sum(p.numel() for p in model.parameters())
