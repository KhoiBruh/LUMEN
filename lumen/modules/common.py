"""Shared building blocks: RMSNorm, SwiGLU, RoPE, attention, gated residual."""
from __future__ import annotations

import torch.nn.functional as F

import torch
from torch import Tensor

from torch.nn import init, Parameter, Module, Linear
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

_compiled_flex_fn = None


def _run_flex_attention(q: Tensor, k: Tensor, v: Tensor, block_mask) -> Tensor:
	"""Run fused Triton FlexAttention both inside torch.compile and in eager CUDA prefill/eval."""
	if torch.compiler.is_compiling():
		return flex_attention(q, k, v, block_mask=block_mask)

	global _compiled_flex_fn
	if _compiled_flex_fn is None:
		_compiled_flex_fn = torch.compile(flex_attention)
	return _compiled_flex_fn(q, k, v, block_mask=block_mask)


class RMSNorm(Module):
	def __init__(self, dim: int, eps: float = 1e-6):
		super().__init__()
		self.eps = eps
		self.weight = Parameter(torch.ones(dim))

	def forward(self, x):
		return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)


class SwiGLU(Module):
	def __init__(self, dim: int, mult: float = 8 / 3):
		super().__init__()
		hidden = int(dim * mult)
		hidden = (hidden + 63) // 64 * 64
		self.w_in = Linear(dim, 2 * hidden, bias=False)
		self.w_out = Linear(hidden, dim, bias=False)

	def forward(self, x):
		a, b = self.w_in(x).chunk(2, dim=-1)
		return self.w_out(F.silu(a) * b)


class RotaryEmbedding(Module):
	def __init__(self, head_dim: int, max_len: int, base: float = 10000.0):
		super().__init__()
		inv = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
		t = torch.arange(max_len).float()
		freqs = torch.outer(t, inv)
		self.register_buffer("cos", freqs.cos(), persistent=False)
		self.register_buffer("sin", freqs.sin(), persistent=False)

	def forward(self, x, offset: int = 0):  # x: [B, H, L, Dh]
		L = x.shape[-2]
		if offset + L > self.cos.shape[0]:
			raise ValueError(f"sequence length {offset + L} > rope max_len {self.cos.shape[0]}")

		cos = self.cos[offset : offset + L].to(x.dtype)
		sin = self.sin[offset : offset + L].to(x.dtype)
		x1, x2 = x[..., ::2], x[..., 1::2]
		out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
		return out.flatten(-2)


class KVCache:
	"""Pre-allocated [B, H, capacity, Dh] KV buffer with zero-copy slicing."""

	def __init__(self, capacity: int):
		self.capacity = capacity
		self.k: Tensor | None = None
		self.v: Tensor | None = None
		self.length: int = 0

	def reset(self):
		self.length = 0

	def update(self, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
		B, H, L, Dh = k.shape
		end = self.length + L
		if end > self.capacity:
			raise ValueError(f"KVCache overflow: {end} > capacity {self.capacity}")
		if self.k is None or self.k.shape[0] != B or self.k.dtype != k.dtype or self.k.device != k.device:
			self.k = torch.empty((B, H, self.capacity, Dh), device=k.device, dtype=k.dtype)
			self.v = torch.empty((B, H, self.capacity, Dh), device=v.device, dtype=v.dtype)
		self.k[:, :, self.length:end] = k
		self.v[:, :, self.length:end] = v
		self.length = end
		return self.k[:, :, :end], self.v[:, :, :end]

	def view(self, start: int = 0, end: int | None = None) -> tuple[Tensor, Tensor]:
		end = self.length if end is None else end
		return self.k[:, :, start:end], self.v[:, :, start:end]


class Attention(Module):
	"""Multi-head attention (self or cross) built on SDPA."""

	def __init__(
		self, dim: int, n_heads: int, ctx_dim: int | None = None,
		rope: RotaryEmbedding | None = None, qk_norm: bool = False
	):
		super().__init__()
		assert dim % n_heads == 0
		self.n_heads = n_heads
		self.head_dim = dim // n_heads
		ctx_dim = ctx_dim or dim
		self.q = Linear(dim, dim, bias=False)
		self.kv = Linear(ctx_dim, 2 * dim, bias=False)
		self.o = Linear(dim, dim, bias=False)
		self.rope = rope
		self.q_norm = RMSNorm(self.head_dim) if qk_norm else None
		self.k_norm = RMSNorm(self.head_dim) if qk_norm else None

	def _split(self, x):
		B, L, _ = x.shape
		return x.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)

	def forward(
		self, x, ctx=None, mask=None, is_causal=False, block_mask=None,
		kv_cache=None, pos_offset: int = 0, return_kv: bool = False,
		kv_frozen: tuple[Tensor, Tensor] | None = None,
		active_mask: Tensor | None = None
	):
		ctx = x if ctx is None else ctx
		q = self._split(self.q(x))
		k, v = self.kv(ctx).chunk(2, dim=-1)
		k, v = self._split(k), self._split(v)
		if self.q_norm is not None:
			q, k = self.q_norm(q), self.k_norm(k)
		if self.rope is not None:
			q = self.rope(q, offset=pos_offset)
			k = self.rope(k, offset=pos_offset)

		# Early-exit hard router: exited concepts keep the K/V computed on their
		# last active loop (matches incremental compute-skip), while still being
		# visible as keys/values to later active concepts.
		if kv_frozen is not None and active_mask is not None:
			fk, fv = kv_frozen
			m = active_mask.to(torch.bool)[:, None, :, None]
			k = torch.where(m, k, fk)
			v = torch.where(m, v, fv)

		if kv_cache is not None:
			k_prev, v_prev = kv_cache
			k = torch.cat((k_prev, k), dim=2)
			v = torch.cat((v_prev, v), dim=2)

		if block_mask is not None and q.is_cuda and q.shape[-1] in (16, 32, 64, 128):
			y = _run_flex_attention(q, k, v, block_mask)
		else:
			y = F.scaled_dot_product_attention(
				q, k, v, attn_mask=mask,
				is_causal=is_causal and mask is None
			)
		B, H, L, Dh = y.shape
		out = self.o(y.transpose(1, 2).reshape(B, L, H * Dh))
		if return_kv:
			return out, (k, v)
		return out

	def forward_cached(
		self, x: Tensor, cache: KVCache, pos_offset: int,
		window: int = 0, mask: Tensor | None = None,
		kv_frozen: tuple[Tensor, Tensor] | None = None,
		active_mask: Tensor | None = None
	) -> Tensor:
		B, L, _ = x.shape
		q = self._split(self.q(x))
		k, v = self.kv(x).chunk(2, dim=-1)
		k, v = self._split(k), self._split(v)
		if self.q_norm is not None:
			q, k = self.q_norm(q), self.k_norm(k)
		if self.rope is not None:
			q = self.rope(q, offset=pos_offset)
			k = self.rope(k, offset=pos_offset)

		if kv_frozen is not None and active_mask is not None:
			fk, fv = kv_frozen
			m = active_mask.to(torch.bool)[:, None, :, None]
			k = torch.where(m, k, fk)
			v = torch.where(m, v, fv)

		cache.update(k, v)
		end = cache.length
		kv_start = max(0, pos_offset - window + 1) if window > 0 else 0
		k_view, v_view = cache.view(kv_start, end)

		if mask is not None:
			is_causal = False
		elif L == 1:
			is_causal = False
		elif pos_offset == 0 and (window == 0 or L <= window):
			is_causal = True
		else:
			mask = chunk_causal_mask(L, end - kv_start, pos_offset, kv_start, window, x.device)
			is_causal = False

		y = F.scaled_dot_product_attention(q, k_view, v_view, attn_mask=mask, is_causal=is_causal)
		return self.o(y.transpose(1, 2).reshape(B, L, self.n_heads * self.head_dim))

	def append_kv(self, ctx: Tensor, cache: KVCache) -> None:
		k, v = self.kv(ctx).chunk(2, dim=-1)
		k, v = self._split(k), self._split(v)
		if self.k_norm is not None:
			k = self.k_norm(k)
		cache.update(k, v)

	def forward_cross_cached(
		self, x: Tensor, cache: KVCache, mask: Tensor | None = None
	) -> Tensor:
		B, L, _ = x.shape
		q = self._split(self.q(x))
		if self.q_norm is not None:
			q = self.q_norm(q)
		k_view, v_view = cache.view()
		y = F.scaled_dot_product_attention(q, k_view, v_view, attn_mask=mask, is_causal=False)
		return self.o(y.transpose(1, 2).reshape(B, L, self.n_heads * self.head_dim))


class Block(Module):
	"""Pre-norm transformer block."""

	def __init__(
		self,
		dim: int,
		n_heads: int,
		rope=None,
		ffn_mult: float = 8 / 3,
		qk_norm: bool = False
	):
		super().__init__()
		self.norm1 = RMSNorm(dim)
		self.attn = Attention(dim, n_heads, rope=rope, qk_norm=qk_norm)
		self.norm2 = RMSNorm(dim)
		self.ffn = SwiGLU(dim, ffn_mult)

	def forward(
		self, x, mask=None, is_causal=False, block_mask=None, film: Tensor | None = None,
		kv_frozen: tuple[Tensor, Tensor] | None = None,
		active_mask: Tensor | None = None, return_kv: bool = False
	):
		attn_kw = dict(
			mask=mask, is_causal=is_causal, block_mask=block_mask,
			kv_frozen=kv_frozen, active_mask=active_mask, return_kv=return_kv,
		)
		if film is not None:
			s1, b1, g1, s2, b2, g2 = film.to(x.dtype).unbind(0)
			a = self.attn(self.norm1(x) * (1.0 + s1) + b1, **attn_kw)
			if return_kv:
				a, kv = a
			x = x + g1 * a
			x = x + g2 * self.ffn(self.norm2(x) * (1.0 + s2) + b2)
			return (x, kv) if return_kv else x
		a = self.attn(self.norm1(x), **attn_kw)
		if return_kv:
			a, kv = a
		x = x + a
		x = x + self.ffn(self.norm2(x))
		return (x, kv) if return_kv else x

	def forward_cached(
		self, x: Tensor, self_cache: KVCache, pos_offset: int,
		window: int = 0, mask: Tensor | None = None, film: Tensor | None = None,
		kv_frozen: tuple[Tensor, Tensor] | None = None,
		active_mask: Tensor | None = None
	) -> Tensor:
		attn_kw = dict(
			window=window, mask=mask, kv_frozen=kv_frozen, active_mask=active_mask,
		)
		if film is not None:
			s1, b1, g1, s2, b2, g2 = film.to(x.dtype).unbind(0)
			x = x + g1 * self.attn.forward_cached(
				self.norm1(x) * (1.0 + s1) + b1, self_cache, pos_offset, **attn_kw
			)
			return x + g2 * self.ffn(self.norm2(x) * (1.0 + s2) + b2)
		x = x + self.attn.forward_cached(self.norm1(x), self_cache, pos_offset, **attn_kw)
		return x + self.ffn(self.norm2(x))


class GatedResidual(Module):
	"""h + g * RMSNorm(update), scalar-per-channel gate initialized small."""

	def __init__(self, dim: int, initial: float = 0.1):
		super().__init__()
		self.norm = RMSNorm(dim)
		self.gate = Parameter(torch.full((dim,), initial))

	def forward(self, h, update):
		return h + self.gate * self.norm(update)


class MultiSlotLocalCross(Module):
	"""O(T*K), O(1)-VRAM local concept unpacker: expands each concept into K slots; each byte attends to its K slots.

	Projects concepts ONCE at concept resolution [B, C_ctx, d_core] -> K (k, v) slots (4x fewer matmuls than byte-level),
	then gathers by avail[t] so each byte inside a patch selectively unpacks its own slot with ZERO cross-KV-cache growth.
	"""

	def __init__(
		self, dim: int, n_heads: int, ctx_dim: int, n_slots: int = 4,
		qk_norm: bool = True, gate_init: float = 0.5
	):
		super().__init__()
		assert dim % n_heads == 0
		self.n_heads = n_heads
		self.head_dim = dim // n_heads
		self.n_slots = n_slots
		self.norm_q = RMSNorm(dim)
		self.norm_c = RMSNorm(ctx_dim)
		self.q = Linear(dim, dim, bias=False)
		self.kv_proj = Linear(ctx_dim, 2 * n_slots * dim, bias=False)
		self.o = Linear(dim, dim, bias=False)
		self.q_norm = RMSNorm(self.head_dim) if qk_norm else None
		self.k_norm = RMSNorm(self.head_dim) if qk_norm else None
		self.gate = Parameter(torch.full((dim,), gate_init))

	def project_slots(self, concepts: Tensor) -> tuple[Tensor, Tensor]:
		"""concepts [B, C, d_core] -> (k_slots, v_slots) each [B, C, K, H, Dh]."""
		B, C, _ = concepts.shape
		D = self.n_heads * self.head_dim
		kv = self.kv_proj(self.norm_c(concepts)).view(B, C, 2, self.n_slots, self.n_heads, self.head_dim)
		k, v = kv[:, :, 0], kv[:, :, 1]
		if self.k_norm is not None:
			k = self.k_norm(k)
		return k, v

	def attend_slots(self, h: Tensor, k_t: Tensor, v_t: Tensor) -> Tensor:
		"""h [B, L, D], k_t/v_t [B, L or 1, K, H, Dh] -> h + gated local slot attention."""
		B, L, D = h.shape
		q = self.q(self.norm_q(h)).view(B, L, self.n_heads, self.head_dim)
		if self.q_norm is not None:
			q = self.q_norm(q)
		if k_t.shape[1] == 1 and L > 1:
			k_t = k_t.expand(B, L, -1, -1, -1)
			v_t = v_t.expand(B, L, -1, -1, -1)
		scores = torch.einsum("blhd,blkhd->blkh", q, k_t).float() * (self.head_dim ** -0.5)
		w = torch.softmax(scores, dim=2).to(h.dtype)
		y = torch.einsum("blkh,blkhd->blhd", w, v_t).reshape(B, L, D)
		return h + self.gate * self.o(y)

	def forward(self, h: Tensor, ctx: Tensor, avail: Tensor) -> Tensor:
		k_c, v_c = self.project_slots(ctx)  # [B, C_ctx, K, H, Dh]
		B, T, D = h.shape
		q = self.q(self.norm_q(h)).view(B, T, self.n_heads, self.head_dim)
		if self.q_norm is not None:
			q = self.q_norm(q)
		scale = self.head_dim ** -0.5

		# Chunk gather+attend along T so we never materialize full [B, T, K, H, Dh] tensors (saves ~118 MB prefill VRAM).
		chunk_t = 256
		if T <= chunk_t:
			if avail.ndim == 1:
				k_t, v_t = k_c[:, avail], v_c[:, avail]
			else:
				idx = avail[:, :, None, None, None].expand(B, T, self.n_slots, self.n_heads, self.head_dim)
				k_t = torch.gather(k_c, 1, idx)
				v_t = torch.gather(v_c, 1, idx)
			scores = torch.einsum("blhd,blkhd->blkh", q, k_t).float() * scale
			w = torch.softmax(scores, dim=2).to(h.dtype)
			y = torch.einsum("blkh,blkhd->blhd", w, v_t).reshape(B, T, D)
		else:
			ys = []
			for s in range(0, T, chunk_t):
				e = min(s + chunk_t, T)
				q_s = q[:, s:e]
				if avail.ndim == 1:
					a_s = avail[s:e]
					k_s, v_s = k_c[:, a_s], v_c[:, a_s]
				else:
					a_s = avail[:, s:e]
					idx = a_s[:, :, None, None, None].expand(B, e - s, self.n_slots, self.n_heads, self.head_dim)
					k_s = torch.gather(k_c, 1, idx)
					v_s = torch.gather(v_c, 1, idx)
				scores = torch.einsum("blhd,blkhd->blkh", q_s, k_s).float() * scale
				w = torch.softmax(scores, dim=2).to(h.dtype)
				ys.append(torch.einsum("blkh,blkhd->blhd", w, v_s).reshape(B, e - s, D))
			y = torch.cat(ys, dim=1)
		return h + self.gate * self.o(y)


class FastWeightCrossRead(Module):
	"""O(T), O(1)-VRAM Gated DeltaNet long-term memory cross-read for ByteDecoder (ZERO cross-KV-cache).

	Concepts write sequentially into a fixed-size per-head fast-weight matrix S [B, H, Dh, Dh]
	(e.g. H=4, Dh=128 -> 256 KB FP32) via exact per-concept Gated DeltaNet:
	    S_c = alpha_c * (I - beta_c k_c^T k_c) S_{c-1} + beta_c k_c^T v_c
	Each byte t queries S_{avail[t]} causally (zero blind spot: exact intra-chunk + inter-chunk WY/UT).
	"""

	def __init__(
		self, dim: int, n_heads: int, ctx_dim: int,
		chunk_size: int = 64, gate_init: float = 0.1, multiscale: bool = False
	):
		super().__init__()
		assert dim % n_heads == 0
		self.dim = dim
		self.h = n_heads
		self.dh = dim // n_heads
		self.chunk_size = chunk_size
		self.multiscale = multiscale

		# 2D projections -> Muon; decay/strength/gate -> AdamW (see lumen/optim.py).
		self.norm_q = RMSNorm(dim)
		self.norm_c = RMSNorm(ctx_dim)
		self.w_q = Linear(dim, dim, bias=False)
		self.w_k = Linear(ctx_dim, dim, bias=False)
		self.w_v = Linear(ctx_dim, dim, bias=False)
		self.w_o = Linear(dim, dim, bias=False)
		self.decay_proj = Linear(ctx_dim, n_heads, bias=True)
		self.strength_proj = Linear(ctx_dim, n_heads, bias=True)
		if multiscale:
			# Half unconstrained (short/mid-range), half log-spaced long-range floors (0.985..0.996/concept).
			n_short = n_heads // 2
			n_long = n_heads - n_short
			if n_long == 1:
				long_floors = [0.992]
			else:
				# Log-spaced (1 - alpha_min) from 0.015 down to 0.004 -> half-lives ~180B to ~700B+ at floor.
				r0, r1 = 0.015, 0.004
				long_floors = [1.0 - r0 * ((r1 / r0) ** (i / (n_long - 1))) for i in range(n_long)]
			floors = [0.0] * n_short + long_floors
			self.register_buffer("alpha_min", torch.tensor(floors, dtype=torch.float32), persistent=False)
			with torch.no_grad():
				for i, a_min in enumerate(floors):
					self.decay_proj.bias[i] = 0.0 if a_min > 0.0 else 2.0
		else:
			self.register_buffer("alpha_min", None, persistent=False)
			# Softcap 8.0 lets per-concept alpha reach 0.99966 (half-life ~2000 concepts / ~8k bytes).
			init.constant_(self.decay_proj.bias, 4.0)
		init.constant_(self.strength_proj.bias, -1.0)
		self.gated = GatedResidual(dim, initial=gate_init)
		self._last_stats: dict[str, float] = {}
		self.collect_stats: bool = True

	def _compute_log_alpha(self, alpha_logits: Tensor) -> Tensor:
		"""alpha_logits [B, C, H] (FP32, softcapped in [-8, 8]) -> log(alpha_t) [B, C, H] (FP32)."""
		if not self.multiscale:
			return F.logsigmoid(alpha_logits)
		a_min = self.alpha_min.view(1, 1, self.h)
		one_minus = 1.0 - a_min
		log_floored = torch.log1p(-one_minus * torch.sigmoid(-alpha_logits))
		return torch.where(a_min == 0.0, F.logsigmoid(alpha_logits), log_floored)

	def init_state(self, batch_size: int, device) -> Tensor:
		return torch.zeros(batch_size, self.h, self.dh, self.dh, device=device, dtype=torch.float32)

	def _prepare_chunks(
		self, concepts: Tensor, init_state: Tensor | None = None
	) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, int]:
		"""Project concepts [B, C, ctx_dim] and compute exact chunk-parallel WY/UT factors + boundary states."""
		B, C, _ = concepts.shape
		state = self.init_state(B, concepts.device) if init_state is None else init_state.float()

		Lc = self.chunk_size if C >= self.chunk_size else C
		pad = (-C) % Lc
		C_pad = C + pad
		M = C_pad // Lc

		cn = self.norm_c(concepts)
		k_raw = F.normalize(self.w_k(cn).view(B, C, self.h, self.dh).float(), p=2, dim=-1, eps=1e-6)
		v_raw = F.rms_norm(self.w_v(cn).view(B, C, self.h, self.dh).float(), (self.dh,), eps=1e-6)
		alpha_logits = 8.0 * torch.tanh(self.decay_proj(cn).float() / 8.0)  # [B, C, H]
		beta_logits = 4.0 * torch.tanh(self.strength_proj(cn).float() / 4.0)  # [B, C, H]
		log_alpha_raw = self._compute_log_alpha(alpha_logits)
		beta_raw = torch.sigmoid(beta_logits)

		if pad:
			k_raw = F.pad(k_raw, (0, 0, 0, 0, 0, pad))
			v_raw = F.pad(v_raw, (0, 0, 0, 0, 0, pad))
			# Padded steps: log_alpha=0 (alpha=1), beta=0 -> exact identity state update.
			log_alpha_raw = F.pad(log_alpha_raw, (0, 0, 0, pad))
			beta_raw = F.pad(beta_raw, (0, 0, 0, pad))

		k = k_raw.view(B, M, Lc, self.h, self.dh).permute(0, 1, 3, 2, 4)  # [B, M, H, Lc, dh]
		v = v_raw.view(B, M, Lc, self.h, self.dh).permute(0, 1, 3, 2, 4)
		log_alpha = log_alpha_raw.view(B, M, Lc, self.h).permute(0, 1, 3, 2)  # [B, M, H, Lc]
		beta = beta_raw.view(B, M, Lc, self.h).permute(0, 1, 3, 2)

		g = log_alpha.cumsum(dim=-1)  # [B, M, H, Lc] <= 0
		idx = torch.arange(Lc, device=concepts.device)
		strict_lower = (idx[:, None] > idx[None, :]).to(torch.float32)
		eye = torch.eye(Lc, device=concepts.device, dtype=torch.float32)

		decay_wy = torch.exp((g.unsqueeze(-1) - g.unsqueeze(-2)).clamp(max=0.0)) * strict_lower
		kk = torch.matmul(k, k.transpose(-1, -2))
		M_tri = eye + (beta.unsqueeze(-1) * decay_wy) * kk
		rhs = torch.cat((beta.unsqueeze(-1) * v, (beta * torch.exp(g)).unsqueeze(-1) * k), dim=-1)
		wy = torch.linalg.solve_triangular(M_tri, rhs, upper=False, unitriangular=True)
		u_wy, w_wy = wy.chunk(2, dim=-1)

		g_last = g[..., -1:]
		exp_g_last = torch.exp(g_last).unsqueeze(-1)  # [B, M, H, 1, 1]
		k_end = k * torch.exp((g_last - g).clamp(max=0.0)).unsqueeze(-1)

		s_prevs = []
		u_effs = []
		for j in range(M):
			s_prevs.append(state)
			u_eff = u_wy[:, j] - torch.matmul(w_wy[:, j], state)
			u_effs.append(u_eff)
			state = state * exp_g_last[:, j] + torch.matmul(k_end[:, j].transpose(-1, -2), u_eff)

		if self.collect_stats and not torch.compiler.is_compiling():
			with torch.no_grad():
				alpha_vals = torch.exp(log_alpha_raw[:, :C])
				stats = dict(
					state_norm=float(state.norm(dim=(-2, -1)).mean()),
					alpha_mean=float(alpha_vals.mean()),
					beta_mean=float(beta_raw[:, :C].mean()),
					gate_rms=float(self.gated.gate.float().pow(2).mean().sqrt()),
				)
				if self.multiscale:
					n_short = self.h // 2
					if n_short > 0:
						stats["alpha_short"] = float(alpha_vals[:, :, :n_short].mean())
					stats["alpha_long"] = float(alpha_vals[:, :, n_short:].mean())
				self._last_stats = stats

		return torch.stack(s_prevs, dim=1), k, torch.stack(u_effs, dim=1), g, state, Lc

	@torch.compiler.disable
	def _read_from_chunks_sliced(
		self, q_c: Tensor, sp_c: Tensor, kc_c: Tensor,
		ue_c: Tensor, g: Tensor, avail: Tensor, Lc: int,
		compute_dtype: torch.dtype
	) -> Tensor:
		"""Sliced chunk read for large M: computes active byte bounds in 1 sync to skip empty regions."""
		B, H, T, _ = q_c.shape
		M = sp_c.shape[1]
		chunk_id = avail // Lc
		local_i = avail % Lc
		m_idx = torch.arange(Lc, device=q_c.device)

		t_idx = torch.arange(T, device=q_c.device)
		j_idx = torch.arange(M, device=q_c.device)
		if avail.ndim == 1:
			has_j = (chunk_id[:, None] == j_idx[None, :])  # [T, M]
		else:
			has_j = (chunk_id[:, :, None] == j_idx[None, None, :]).any(dim=0)  # [T, M]
		any_j = has_j.any(dim=0)
		t0s = torch.where(has_j, t_idx[:, None], T).amin(dim=0)
		t1s = torch.where(has_j, t_idx[:, None], -1).amax(dim=0) + 1
		bounds = torch.stack([any_j.long(), t0s, t1s], dim=-1).tolist()

		y_out = torch.zeros_like(q_c)
		for j, (ok, t0, t1) in enumerate(bounds):
			if not ok:
				continue
			L_sub = t1 - t0
			q_sub = q_c[:, :, t0:t1, :]
			g_j = g[:, j]  # [B, H, Lc]

			if avail.ndim == 1:
				loc = local_i[t0:t1]  # [L_sub]
				g_loc = g_j[:, :, loc]  # [B, H, L_sub]
				mask_inc = (m_idx[None, :] <= loc[:, None])[None, None, :, :]
				m_sub = (chunk_id[t0:t1] == j)[None, None, :, None]
			else:
				loc = local_i[:, t0:t1]  # [B, L_sub]
				g_loc = torch.gather(g_j, 2, loc[:, None, :].expand(B, H, L_sub))
				mask_inc = (m_idx[None, None, :] <= loc[:, :, None]).unsqueeze(1)
				m_sub = (chunk_id[:, t0:t1] == j)[:, None, :, None]

			y_inter = torch.exp(g_loc).unsqueeze(-1).to(compute_dtype) * torch.matmul(q_sub, sp_c[:, j])
			decay_inc = (torch.exp((g_loc.unsqueeze(-1) - g_j.unsqueeze(-2)).clamp(max=0.0)) * mask_inc).to(compute_dtype)
			scores = torch.matmul(q_sub, kc_c[:, j].transpose(-1, -2)) * decay_inc
			y_intra = torch.matmul(scores, ue_c[:, j])
			y_out[:, :, t0:t1].add_(torch.where(m_sub, y_inter + y_intra, 0.0))

		return y_out

	def _read_from_chunks(
		self, q: Tensor, s_prev: Tensor, k_chunks: Tensor,
		u_eff: Tensor, g: Tensor, avail: Tensor, Lc: int,
		compute_dtype: torch.dtype
	) -> Tensor:
		"""Evaluate inclusive read y_t = q_t @ S_{avail[t]} over all T bytes.

		- M == 1: single compile-friendly pass (no sync, no loop, no chunk mask).
		- M > 1: bounds-sliced path to skip empty byte regions and bound peak VRAM.
		"""
		B, H, T, _ = q.shape
		M = s_prev.shape[1]
		q_c = q.to(compute_dtype)
		sp_c = s_prev.to(compute_dtype)
		kc_c = k_chunks.to(compute_dtype)
		ue_c = u_eff.to(compute_dtype)

		if M > 1:
			return self._read_from_chunks_sliced(q_c, sp_c, kc_c, ue_c, g, avail, Lc, compute_dtype)

		m_idx = torch.arange(Lc, device=q.device)
		g_0 = g[:, 0]  # [B, H, Lc]
		if avail.ndim == 1:
			g_loc = g_0[:, :, avail]
			mask_inc = (m_idx[None, :] <= avail[:, None])[None, None, :, :]
		else:
			g_loc = torch.gather(g_0, 2, avail[:, None, :].expand(B, H, T))
			mask_inc = (m_idx[None, None, :] <= avail[:, :, None]).unsqueeze(1)
		y_inter = torch.exp(g_loc).unsqueeze(-1).to(compute_dtype) * torch.matmul(q_c, sp_c[:, 0])
		decay_inc = (torch.exp((g_loc.unsqueeze(-1) - g_0.unsqueeze(-2)).clamp(max=0.0)) * mask_inc).to(compute_dtype)
		scores = torch.matmul(q_c, kc_c[:, 0].transpose(-1, -2)) * decay_inc
		return y_inter + torch.matmul(scores, ue_c[:, 0])

	def forward(self, h: Tensor, ctx: Tensor, avail: Tensor) -> Tensor:
		B, T, D = h.shape
		q = F.normalize(self.w_q(self.norm_q(h)).view(B, T, self.h, self.dh).transpose(1, 2).float(), p=2, dim=-1, eps=1e-6)
		s_prev, k_chunks, u_eff, g, _, Lc = self._prepare_chunks(ctx)
		y = self._read_from_chunks(q, s_prev, k_chunks, u_eff, g, avail, Lc, h.dtype)
		out = self.w_o(y.transpose(1, 2).reshape(B, T, D))
		return self.gated(h, out)

	def _write_one(self, cn_i: Tensor, state: Tensor) -> Tensor:
		B = cn_i.shape[0]
		k = F.normalize(self.w_k(cn_i).view(B, 1, self.h, self.dh).transpose(1, 2).float(), p=2, dim=-1, eps=1e-6)
		v = F.rms_norm(self.w_v(cn_i).view(B, 1, self.h, self.dh).transpose(1, 2).float(), (self.dh,), eps=1e-6)
		alpha_logits = 8.0 * torch.tanh(self.decay_proj(cn_i).float() / 8.0)
		beta_logits = 4.0 * torch.tanh(self.strength_proj(cn_i).float() / 4.0)
		alpha = torch.exp(self._compute_log_alpha(alpha_logits)).transpose(1, 2).unsqueeze(-1)
		beta = torch.sigmoid(beta_logits).transpose(1, 2).unsqueeze(-1)
		s0 = state * alpha
		u = beta * (v - torch.matmul(k, s0))
		return s0 + torch.matmul(k.transpose(-1, -2), u)

	def write_steps(self, concepts: Tensor, state: Tensor) -> Tensor:
		"""Advance state [B, H, Dh, Dh] by writing concepts [B, K, ctx_dim]."""
		B, K, _ = concepts.shape
		state = state.float()
		if K <= 4:
			cn = self.norm_c(concepts)
			for i in range(K):
				state = self._write_one(cn[:, i : i + 1], state)
			return state
		_, _, _, _, final_state, _ = self._prepare_chunks(concepts, state)
		return final_state

	def read_state(self, h: Tensor, state: Tensor) -> Tensor:
		"""O(1)-VRAM single/uniform-state read for cached decode: h [B, L, D] -> h + gated residual."""
		B, L, D = h.shape
		q = F.normalize(self.w_q(self.norm_q(h)).view(B, L, self.h, self.dh).transpose(1, 2).float(), p=2, dim=-1, eps=1e-6)
		y = torch.matmul(q, state.float()).transpose(1, 2).reshape(B, L, D).to(h.dtype)
		return self.gated(h, self.w_o(y))

	def forward_cached_chunk(
		self, h: Tensor, prev_state: Tensor, new_concepts: Tensor,
		rel_avail: Tensor, next_state: Tensor | None = None
	) -> Tensor:
		"""Exact chunked prefill read when K>=1 concepts completed inside this byte chunk.

		rel_avail[t] == 0 -> reads prev_state; rel_avail[t] == k >= 1 -> reads state after new_concepts[:, :k].
		"""
		B, L, D = h.shape
		K = new_concepts.shape[1]
		q = F.normalize(self.w_q(self.norm_q(h)).view(B, L, self.h, self.dh).transpose(1, 2).float(), p=2, dim=-1, eps=1e-6)
		if K == 1 and next_state is not None:
			y_prev = torch.matmul(q, prev_state.float())
			y_next = torch.matmul(q, next_state.float())
			is_prev = (rel_avail == 0)
			mask_prev = is_prev[None, None, :, None] if is_prev.ndim == 1 else is_prev[:, None, :, None]
			y = torch.where(mask_prev, y_prev, y_next).to(h.dtype)
			return self.gated(h, self.w_o(y.transpose(1, 2).reshape(B, L, D)))
		if K <= 4:
			st = prev_state.float()
			states = [st]
			cn = self.norm_c(new_concepts)
			for i in range(K):
				st = self._write_one(cn[:, i : i + 1], st)
				states.append(st)
			# states_all: [B, K+1, H, Dh, Dh]; compute all K+1 matmuls in one batched op then select by rel_avail.
			s_all = torch.stack(states, dim=1)  # [B, K+1, H, Dh, Dh]
			y_all = torch.einsum("bhld,bkhde->bkhle", q, s_all)  # [B, K+1, H, L, Dh]
			if rel_avail.ndim == 1:
				idx = rel_avail.view(1, 1, 1, L, 1).expand(B, 1, self.h, L, self.dh)
			else:
				idx = rel_avail.view(B, 1, 1, L, 1).expand(B, 1, self.h, L, self.dh)
			y = torch.gather(y_all, 1, idx).squeeze(1).to(h.dtype)
			return self.gated(h, self.w_o(y.transpose(1, 2).reshape(B, L, D)))

		s_prev, k_chunks, u_eff, g, _, Lc = self._prepare_chunks(new_concepts, prev_state)
		a_pos = (rel_avail - 1).clamp(min=0)
		y_pos = self._read_from_chunks(q, s_prev, k_chunks, u_eff, g, a_pos, Lc, h.dtype)
		is_prev = (rel_avail == 0)
		if is_prev.any():
			y_prev = torch.matmul(q.to(h.dtype), prev_state.to(h.dtype))
			mask_prev = is_prev[None, None, :, None] if is_prev.ndim == 1 else is_prev[:, None, :, None]
			y = torch.where(mask_prev, y_prev, y_pos)
		else:
			y = y_pos
		out = self.w_o(y.transpose(1, 2).reshape(B, L, D))
		return self.gated(h, out)

	def health_stats(self) -> dict[str, float]:
		return dict(self._last_stats)


_mask_cache = {}


def sliding_causal_mask(L: int, window: int, device) -> Tensor:
	"""Boolean mask [L, L]: True = may attend. Cached (bounded) — training reuses one shape per step."""
	key = (L, window, str(device))
	m = _mask_cache.get(key)
	if m is None:
		i = torch.arange(L, device=device)
		d = i[:, None] - i[None, :]
		m = (d >= 0) & (d < window)
		if len(_mask_cache) >= 16:
			_mask_cache.clear()
		_mask_cache[key] = m
	return m


def chunk_causal_mask(
	q_len: int, kv_len: int, q_offset: int, kv_offset: int, window: int, device
) -> Tensor:
	"""Boolean mask [q_len, kv_len] for chunked causal attention with optional sliding window."""
	key = ("chunk", q_len, kv_len, q_offset, kv_offset, window, str(device))
	m = _mask_cache.get(key)
	if m is None:
		q_pos = torch.arange(q_offset, q_offset + q_len, device=device)[:, None]
		kv_pos = torch.arange(kv_offset, kv_offset + kv_len, device=device)[None, :]
		d = q_pos - kv_pos
		m = (d >= 0) & (d < window) if window > 0 else (d >= 0)
		if len(_mask_cache) >= 64:
			_mask_cache.clear()
		_mask_cache[key] = m
	return m


_block_mask_cache = {}


def _cached_block_mask(key, make):
	bm = _block_mask_cache.get(key)
	if bm is None:
		bm = make()
		if len(_block_mask_cache) >= 16:
			_block_mask_cache.clear()
		_block_mask_cache[key] = bm
	return bm


def sliding_block_mask(L: int, window: int, device):
	"""Flex BlockMask for sliding causal attention (broadcasts across B and H)."""
	def make():
		def mask_mod(b, h, q, kv):
			d = q - kv
			return (d >= 0) & (d < window)

		return create_block_mask(mask_mod, None, None, L, L, device=device)

	return _cached_block_mask(("slide", L, window, str(device)), make)
