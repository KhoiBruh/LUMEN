"""Residual looped latent reasoning core with loop-0 ContextMemory, monotonic MoR, and post-core static memory (PKM or Engram)."""
from __future__ import annotations

import torch
from torch.nn import init, Embedding, Parameter, Module, ModuleList
from torch.nn.functional import one_hot
from torch.utils.checkpoint import checkpoint

from .common import Block, KVCache, RMSNorm, RotaryEmbedding, chunk_causal_mask, sliding_causal_mask
from .engram import EngramMemory
from .predictor import LatentPredictor
from .memory import ContextMemory, StaticMemory
from .router import HaltingRouter


class CoreCache:
	"""Incremental inference cache for LoopedCore (per-loop KV + loop-0 ContextMemory state)."""

	def __init__(self, n_loops: int, n_layers: int, capacity: int):
		self.kv: list[list[KVCache]] = [
			[KVCache(capacity) for _ in range(n_layers)]
			for _ in range(n_loops)
		]
		self.concept_pos: int = 0
		self.ctx_state: torch.Tensor | None = None
		self.ctx_buf: torch.Tensor | None = None
		self.engram_hist: torch.Tensor | None = None
		self.engram_conv_buf: torch.Tensor | None = None

	def reset(self):
		self.concept_pos = 0
		for loop_kv in self.kv:
			for c in loop_kv:
				c.reset()
		self.ctx_state = None
		self.ctx_buf = None
		self.engram_hist = None
		self.engram_conv_buf = None

	def snapshot(self) -> tuple:
		return (
			[[c.length for c in loop_kv] for loop_kv in self.kv],
			self.concept_pos,
			self.ctx_state.clone() if self.ctx_state is not None else None,
			self.ctx_buf.clone() if self.ctx_buf is not None else None,
			self.engram_hist.clone() if self.engram_hist is not None else None,
			self.engram_conv_buf.clone() if self.engram_conv_buf is not None else None,
		)

	def restore(self, snap: tuple) -> None:
		kv_lens, concept_pos, ctx_state, ctx_buf, engram_hist, engram_conv_buf = snap
		for loop_kv, lens in zip(self.kv, kv_lens):
			for c, ln in zip(loop_kv, lens):
				c.length = ln
		self.concept_pos = concept_pos
		self.ctx_state = ctx_state
		self.ctx_buf = ctx_buf
		self.engram_hist = engram_hist
		self.engram_conv_buf = engram_conv_buf


class LoopedCore(Module):
	def __init__(self, cfg):
		super().__init__()
		self.cfg = cfg
		d = cfg.d_core
		rope_max = cfg.max_seq_len + 1 if cfg.patcher != "fixed" else cfg.max_seq_len // cfg.patch_size + 1
		self.rope_max = rope_max
		rope = RotaryEmbedding(d // cfg.n_heads_core, rope_max, cfg.rope_base)
		self.layers = ModuleList(
			Block(d, cfg.n_heads_core, rope, cfg.ffn_mult, qk_norm=cfg.use_qk_norm)
			for _ in range(cfg.core_layers)
		)
		self.step_emb = Embedding(cfg.n_loops, d)
		init.normal_(self.step_emb.weight, std=d ** -0.5)
		self.beta = Parameter(torch.tensor(cfg.beta_init))
		self.use_loop_film = bool(getattr(cfg, "core_loop_film", False))
		if self.use_loop_film:
			# Per-loop AdaRMSNorm + per-sublayer residual gates: [n_loops, core_layers, 6, d] -> (s1, b1, g1, s2, b2, g2).
			# Initialize g1=g2=1.0 across all loops (zero-init keeps deeper loops dead under Ouro early-exit).
			film_init = torch.zeros(cfg.n_loops, cfg.core_layers, 6, d)
			film_init[:, :, 2, :] = 1.0
			film_init[:, :, 5, :] = 1.0
			self.loop_film = Parameter(film_init)
		else:
			self.loop_film = None
		self.router_mode = str(getattr(cfg, "router_mode", "residual"))
		if self.router_mode not in ("residual", "ouro"):
			raise ValueError(f"Unknown router_mode: {self.router_mode!r}")
		self.in_norm = RMSNorm(d)
		self.out_norm = RMSNorm(d)
		self.static_memory = None
		if cfg.use_static_memory:
			sm_type = str(getattr(cfg, "static_memory_type", "pkm"))
			if sm_type == "pkm":
				self.static_memory = StaticMemory(cfg)
			elif sm_type == "engram":
				self.static_memory = EngramMemory(cfg)
			else:
				raise ValueError(f"Unknown static_memory_type: {sm_type!r}")
		self.context_memory = ContextMemory(cfg) if cfg.use_context_memory else None
		self.router = HaltingRouter(cfg) if cfg.use_router else None
		self.latent_predictor = LatentPredictor(cfg) if getattr(cfg, "use_latent_predictor", False) else None
		self.lp_hook_loop = int(getattr(cfg, "lp_hook_loop", 0))
		assert self.lp_hook_loop >= -1, f"lp_hook_loop={self.lp_hook_loop} must be >= -1"
		self.active_loops = cfg.active_loops if getattr(cfg, "active_loops", 0) > 0 else cfg.n_loops
		assert 1 <= self.active_loops <= cfg.n_loops, f"active_loops={self.active_loops} not in [1, {cfg.n_loops}]"
		self.bypass_pkm = bool(getattr(cfg, "bypass_pkm", False))
		self.bypass_context_memory = bool(getattr(cfg, "bypass_context_memory", False))
		self.bypass_router = bool(getattr(cfg, "bypass_router", False))
		self.bypass_latent_predictor = bool(getattr(cfg, "bypass_latent_predictor", False))
		self.core_window = cfg.core_window
		self.grad_ckpt = False
		self.kfill_no_grad_before = 0

	def _eff_lp_loop(self) -> int:
		if self.latent_predictor is None or self.bypass_latent_predictor:
			return -2
		if self.lp_hook_loop < 0:
			return -1
		return min(self.lp_hook_loop, self.active_loops - 1)

	def _block(self, z, mask=None, loop_idx: int = 0):
		films = self.loop_film[loop_idx] if self.loop_film is not None else None
		for li, layer in enumerate(self.layers):
			z = layer(z, mask=mask, is_causal=(mask is None), film=None if films is None else films[li])
		return z

	def _block_frozen_kv(
		self, z, mask, loop_idx: int, active_mask: torch.Tensor,
		kv_prev: list[tuple[torch.Tensor, torch.Tensor]] | None
	):
		"""Hard-exit block pass: exited concepts reuse last-active-loop K/V per layer."""
		films = self.loop_film[loop_idx] if self.loop_film is not None else None
		kv_new = []
		for li, layer in enumerate(self.layers):
			prev = None if kv_prev is None else kv_prev[li]
			z, kv = layer(
				z, mask=mask, is_causal=(mask is None),
				film=None if films is None else films[li],
				kv_frozen=prev, active_mask=active_mask, return_kv=True,
			)
			kv_new.append(kv)
		return z, kv_new

	def _loop_step(
		self, h, h0, step_e, mask, use_ctx: bool, use_router: bool,
		surv: torch.Tensor | None, is_first_loop: bool, loop_idx: int = 0
	):
		z = self.in_norm(h + self.beta * h0 + step_e)
		if use_ctx:
			z = self.context_memory(z)
		h_blk = self._block(z, mask, loop_idx=loop_idx)
		delta = h_blk - z
		if use_router:
			w = surv if is_first_loop else (surv * self.router(z))
			return h + w.unsqueeze(-1).to(h.dtype) * delta, w
		return h + delta

	def forward(
		self, h0: torch.Tensor, return_aux: bool = False, return_rand_state: bool = False,
		tokens: torch.Tensor | None = None,
		lp_targets: torch.Tensor | None = None,
		lp_valid: torch.Tensor | None = None,
		lp_tokens: torch.Tensor | None = None,
	):
		h = h0
		mask = (
			sliding_causal_mask(h0.shape[1], self.core_window, h0.device)
			if (0 < self.core_window < h0.shape[1]) else None
		)
		rt = None if self.bypass_router else self.router
		sm = None if self.bypass_pkm else self.static_memory
		cm = None if self.bypass_context_memory else self.context_memory
		lp = None if self.bypass_latent_predictor else self.latent_predictor
		eff_lp = self._eff_lp_loop()
		lp_preds = None

		ps = [] if rt is not None else None
		is_ouro = (rt is not None) and (self.router_mode == "ouro")
		no_grad_cut = self.kfill_no_grad_before if self.training else 0
		hard_exit = (rt is not None) and (not self.training) and (rt.threshold > 0.0)
		use_st_ouro = is_ouro and self.training and (not hard_exit) and (no_grad_cut == 0)
		q_list = [] if is_ouro else None
		h_states = [] if use_st_ouro else None
		pkm_aux = None
		is_act = is_ouro
		active = torch.ones(h0.shape[:2], device=h0.device, dtype=torch.bool) if hard_exit else None
		surv = torch.ones(h0.shape[:2], device=h0.device, dtype=torch.float32) if (rt is not None and (not hard_exit or is_act)) else None
		valid_mask = (h0.detach().abs().sum(dim=-1) > 0) if rt is not None else None
		h_acc = torch.zeros_like(h0, dtype=torch.float32) if (is_act and not hard_exit and not use_st_ouro) else None
		h_out = torch.zeros_like(h0) if (is_act and hard_exit) else None
		want_pkm_aux = return_aux and sm is not None and sm.balance_weight > 0.0
		use_res_router = (rt is not None) and (not is_act)
		kv_states = None

		for r in range(self.active_loops):
			use_ctx = cm is not None and (r == 0)
			is_first = (r == 0)
			is_last = (r == self.active_loops - 1)
			step_e = self.step_emb.weight[r]
			if r < no_grad_cut:
				with torch.no_grad():
					res = self._loop_step(h, h0, step_e, mask, use_ctx, use_res_router, surv, is_first, r)
					if use_res_router:
						h, w = res
						if r == eff_lp:
							lp_p = lp.rollout(h)
							if lp.feedback:
								h = h + w.unsqueeze(-1).to(h.dtype) * (lp.inject(h, lp_p) - h)
						surv = w
						ps.append(w)
					else:
						h = res
						if r == eff_lp:
							lp_p = lp.rollout(h)
							if lp.feedback:
								h = lp.inject(h, lp_p)
						if is_act:
							ps.append(surv)
							if is_last:
								h_acc = h_acc + surv.unsqueeze(-1) * h.float()
							else:
								next_surv = surv * rt(h)
								h_acc = h_acc + (surv - next_surv).unsqueeze(-1) * h.float()
								surv = next_surv
				continue
			if 0 < no_grad_cut == r:
				h = h.detach()
				h0 = h0.detach()
				if surv is not None:
					surv = surv.detach()
				if h_acc is not None:
					h_acc = h_acc.detach()

			if hard_exit:
				if r > 0 and not bool(active.any()):
					ps.append(active.float())
					continue
				z = self.in_norm(h + self.beta * h0 + step_e)
				if use_ctx:
					z = cm(z)
				if not is_act and not is_first:
					p = rt(z)
					active = active & (p >= rt.threshold)
				ps.append(active.float())
				if is_act:
					h_blk, kv_states = self._block_frozen_kv(z, mask, r, active, kv_states)
				else:
					h_blk = self._block(z, mask, loop_idx=r)
				delta = h_blk - z
				h = torch.where(active.unsqueeze(-1), h + delta, h)
				if r == eff_lp:
					lp_preds = lp.rollout(h)
					if lp.feedback:
						h = torch.where(active.unsqueeze(-1), lp.inject(h, lp_preds), h)
				if is_act:
					if is_last:
						h_out = torch.where(active.unsqueeze(-1), h, h_out)
					else:
						surv = surv * rt(h)
						next_active = active & (surv >= rt.threshold)
						exited_now = active & (~next_active)
						h_out = torch.where(exited_now.unsqueeze(-1), h, h_out)
						active = next_active
			else:
				if self.grad_ckpt and self.training:
					res = checkpoint(
						self._loop_step, h, h0, step_e, mask, use_ctx, use_res_router, surv, is_first, r,
						use_reentrant=False
					)
				else:
					res = self._loop_step(h, h0, step_e, mask, use_ctx, use_res_router, surv, is_first, r)
				if use_res_router:
					h, w = res
					if r == eff_lp:
						lp_preds = lp.rollout(h)
						if lp.feedback:
							h = h + w.unsqueeze(-1).to(h.dtype) * (lp.inject(h, lp_preds) - h)
					surv = w
					ps.append(w)
				else:
					h = res
					if r == eff_lp:
						lp_preds = lp.rollout(h)
						if lp.feedback:
							h = lp.inject(h, lp_preds)
					if is_act:
						ps.append(surv)
						if is_last:
							exit_w = surv
						else:
							next_surv = surv * rt(h)
							exit_w = surv - next_surv
							surv = next_surv
						if q_list is not None:
							q_list.append(exit_w)
						if h_states is not None:
							h_states.append(h)
						else:
							h_acc = h_acc + exit_w.unsqueeze(-1) * h.float()

		h_rand = None
		if is_act:
			if hard_exit:
				h = h_out
			elif h_states is not None:
				# PonderNet/Ouro Straight-Through Gumbel-Max discrete exit:
				# forward sees a pure standalone h_{r*}, backward flows cleanly through q.
				q_stack = torch.stack(q_list, dim=0)  # [R, B, C]
				h_stack = torch.stack(h_states, dim=0)  # [R, B, C, D]
				u = torch.rand_like(q_stack).clamp(1e-6, 1.0 - 1e-6)
				gumbel = -torch.log(-torch.log(u))
				r_star = (q_stack.clamp(min=1e-7).log() + gumbel).argmax(dim=0)  # [B, C]
				oh = one_hot(r_star, num_classes=q_stack.shape[0]).permute(2, 0, 1).to(q_stack.dtype)
				z_st = oh + (q_stack - q_stack.detach())
				h = (z_st.unsqueeze(-1) * h_stack.float()).sum(dim=0).to(h0.dtype)
				if return_rand_state:
					r_rand = torch.randint(0, h_stack.shape[0], (1,), device=h0.device)
					h_rand = self.out_norm(h_stack[r_rand].squeeze(0))
			else:
				h = h_acc.to(h0.dtype)

		if no_grad_cut >= self.active_loops:
			h = h.detach()
		out = self.out_norm(h)
		if sm is not None:
			if getattr(sm, "requires_tokens", False):
				out = sm(out, tokens)
			elif want_pkm_aux:
				out, pkm_aux = sm(out, return_aux=True)
			else:
				out = sm(out)
		if eff_lp == -1:
			if no_grad_cut >= self.active_loops:
				with torch.no_grad():
					lp_p = lp.rollout(out)
					if lp.feedback:
						out = lp.inject(out, lp_p)
			else:
				lp_preds = lp.rollout(out)
				if lp.feedback:
					out = lp.inject(out, lp_preds)
		if rt is not None and no_grad_cut < self.active_loops:
			if is_ouro and not hard_exit and q_list:
				aux = rt.compute_ponder_kl(q_list, valid_mask=valid_mask)
			else:
				aux = rt.compute_aux_loss(ps, valid_mask=valid_mask)
		else:
			aux = None
		if pkm_aux is not None:
			aux = pkm_aux if aux is None else (aux + pkm_aux)
		if (
			return_aux
			and lp is not None
			and lp_preds is not None
			and lp_targets is not None
			and no_grad_cut < self.active_loops
			and lp.loss_weight > 0.0
		):
			lp_aux = lp.compute_loss(lp_preds, lp_targets, lp_valid, patch_tokens=lp_tokens)
			aux = lp_aux if aux is None else (aux + lp_aux)
		if return_rand_state:
			return out, aux, h_rand
		if return_aux:
			return out, aux
		return out

	def init_cache(self) -> CoreCache:
		return CoreCache(self.cfg.n_loops, len(self.layers), self.rope_max)

	def _context_memory_cached(self, z: torch.Tensor, cache: CoreCache) -> torch.Tensor:
		cm = self.context_memory
		B, K, D = z.shape
		state = cache.ctx_state
		if state is None or state.shape[0] != B or state.device != z.device:
			state = cm.init_state(B, z.device)
			cache.ctx_state = state
		if cm.intra_chunk:
			out, new_state = cm.forward_with_state(z, state)
			cache.ctx_state = new_state
			return out

		Lc = cm.chunk_size
		buf = cache.ctx_buf
		if buf is None or buf.shape[0] != B or buf.dtype != z.dtype or buf.device != z.device:
			buf = torch.empty((B, Lc, D), device=z.device, dtype=z.dtype)
			cache.ctx_buf = buf

		buf_len = cache.concept_pos % Lc
		if K == 1:
			out = cm.read(z, state)
			buf[:, buf_len : buf_len + 1] = z
			if buf_len + 1 == Lc:
				cache.ctx_state = cm.write(buf, state)
			return out

		outs = []
		offset = 0
		while offset < K:
			take = min(Lc - buf_len, K - offset)
			z_slice = z[:, offset : offset + take]
			outs.append(cm.read(z_slice, state))
			buf[:, buf_len : buf_len + take] = z_slice
			buf_len += take
			offset += take
			if buf_len == Lc:
				state = cm.write(buf, state)
				buf_len = 0
		cache.ctx_state = state
		return outs[0] if len(outs) == 1 else torch.cat(outs, dim=1)

	def _block_cached(
		self, z: torch.Tensor, loop_kv: list[KVCache], pos_offset: int,
		window: int, mask: torch.Tensor | None, loop_idx: int = 0,
		active_mask: torch.Tensor | None = None,
		frozen_loop_kv: list[KVCache] | None = None
	) -> torch.Tensor:
		films = self.loop_film[loop_idx] if self.loop_film is not None else None
		L = z.shape[1]
		for li, (layer, kv) in enumerate(zip(self.layers, loop_kv)):
			kv_frozen = None
			if frozen_loop_kv is not None and active_mask is not None:
				fk, fv = frozen_loop_kv[li].view(pos_offset, pos_offset + L)
				kv_frozen = (fk, fv)
			z = layer.forward_cached(
				z, kv, pos_offset, window=window, mask=mask,
				film=None if films is None else films[li],
				kv_frozen=kv_frozen, active_mask=active_mask,
			)
		return z

	def forward_cached(
		self, h0: torch.Tensor, cache: CoreCache, tokens: torch.Tensor | None = None
	) -> torch.Tensor:
		"""Incremental reasoning core: h0 [B, K, d_core] -> concepts [B, K, d_core]."""
		_, K, _ = h0.shape
		pos = cache.concept_pos
		window = self.core_window
		mask = None
		if K > 1 and (pos > 0 or (0 < window < K)):
			kv_start = max(0, pos - window + 1) if window > 0 else 0
			mask = chunk_causal_mask(K, pos + K - kv_start, pos, kv_start, window, h0.device)

		h = h0
		rt = None if self.bypass_router else self.router
		sm = None if self.bypass_pkm else self.static_memory
		cm = None if self.bypass_context_memory else self.context_memory
		lp = None if self.bypass_latent_predictor else self.latent_predictor
		eff_lp = self._eff_lp_loop()
		hard_exit = (rt is not None) and (not self.training) and (rt.threshold > 0.0)
		is_act = (rt is not None) and (self.router_mode == "ouro")
		active = torch.ones(h0.shape[:2], device=h0.device, dtype=torch.bool) if hard_exit else None
		surv = torch.ones(h0.shape[:2], device=h0.device, dtype=torch.float32) if (rt is not None and (not hard_exit or is_act)) else None
		h_acc = torch.zeros_like(h0, dtype=torch.float32) if (is_act and not hard_exit) else None
		h_out = torch.zeros_like(h0) if (is_act and hard_exit) else None
		loops_executed = 0

		for r in range(self.active_loops):
			use_ctx = cm is not None and (r == 0)
			is_first = (r == 0)
			is_last = (r == self.active_loops - 1)

			if hard_exit and is_act and r > 0 and not bool(active.any()):
				# Real compute-skip (ACT early-exit): reuse previous loop's K,V slice for exited concepts
				for prev_kv, cur_kv in zip(cache.kv[r - 1], cache.kv[r]):
					k_prev, v_prev = prev_kv.view(pos, pos + K)
					cur_kv.update(k_prev, v_prev)
				continue

			z = self.in_norm(h + self.beta * h0 + self.step_emb.weight[r])
			if use_ctx:
				z = self._context_memory_cached(z, cache)

			if hard_exit and not is_act and not is_first:
				active = active & (rt(z) >= rt.threshold)

			loops_executed += 1
			frozen_loop_kv = None
			active_mask = None
			if hard_exit and is_act and r > 0:
				# Mixed active/exited chunks: exited concepts keep previous-loop K/V.
				active_mask = active
				frozen_loop_kv = cache.kv[r - 1]
			h_blk = self._block_cached(
				z, cache.kv[r], pos, window, mask, loop_idx=r,
				active_mask=active_mask, frozen_loop_kv=frozen_loop_kv,
			)
			delta = h_blk - z

			if hard_exit:
				h = torch.where(active.unsqueeze(-1), h + delta, h)
				if r == eff_lp:
					lp_p = lp.rollout(h)
					if lp.feedback:
						h = torch.where(active.unsqueeze(-1), lp.inject(h, lp_p), h)
				if is_act:
					if is_last:
						h_out = torch.where(active.unsqueeze(-1), h, h_out)
					else:
						surv = surv * rt(h)
						next_active = active & (surv >= rt.threshold)
						exited_now = active & (~next_active)
						h_out = torch.where(exited_now.unsqueeze(-1), h, h_out)
						active = next_active
			elif is_act:
				h = h + delta
				if r == eff_lp and lp.feedback:
					h = lp.inject(h, lp.rollout(h))
				if is_last:
					h_acc = h_acc + surv.unsqueeze(-1) * h.float()
				else:
					next_surv = surv * rt(h)
					h_acc = h_acc + (surv - next_surv).unsqueeze(-1) * h.float()
					surv = next_surv
			elif rt is not None:
				w = surv if is_first else (surv * rt(z))
				surv = w
				h = h + w.unsqueeze(-1).to(h.dtype) * delta
				if r == eff_lp and lp.feedback:
					h = h + w.unsqueeze(-1).to(h.dtype) * (lp.inject(h, lp.rollout(h)) - h)
			else:
				h = h + delta
				if r == eff_lp and lp.feedback:
					h = lp.inject(h, lp.rollout(h))

		self._last_cached_loops = loops_executed
		if is_act:
			h = h_out if hard_exit else h_acc.to(h0.dtype)

		out = self.out_norm(h)
		if sm is not None:
			if getattr(sm, "requires_tokens", False):
				out = sm.forward_cached(out, tokens, cache)
			else:
				out = sm(out)
		if eff_lp == -1 and lp.feedback:
			out = lp.inject(out, lp.rollout(out))

		cache.concept_pos = pos + K
		return out
