"""Engram static memory (DeepSeek-style hashed N-gram lookup) for the LUMEN core.

Adapted to LUMEN's tokenizer-free byte/patch bus:
  - Each patch is a discrete pseudo-token = polynomial hash of its raw bytes.
  - N-gram orders 2..max_ngram_size over consecutive patch tokens are hashed with
    per-order multiplicative-XOR mixing + unique prime tables per head.
  - Multi-head embedding lookup (sparse O(touched) gradients) -> context-aware
    sigmoid gate against the core hidden state -> causal depthwise short conv
    (SiLU) -> gated residual, mirroring the DeepSeek Engram module.
"""
from __future__ import annotations

import torch
from torch import compiler, Generator, Tensor
from torch.nn import init, Conv1d, Embedding, Module, Linear
from torch.nn.functional import silu, pad as padding

from .common import GatedResidual, RMSNorm

# Patch pseudo-token hash constants (deterministic, collision-safe 31-bit).
_PATCH_HASH_BASE = 1000003
_PATCH_HASH_MOD = 2147483647  # 2^31 - 1 (Mersenne prime)
_PATCH_WEIGHT_CACHE: dict[tuple[int, str], Tensor] = {}


def _patch_hash_weights(Lmax: int, device) -> Tensor:
	key = (Lmax, str(device))
	w = _PATCH_WEIGHT_CACHE.get(key)
	if w is None:
		vals = [pow(_PATCH_HASH_BASE, Lmax - 1 - j, _PATCH_HASH_MOD) for j in range(Lmax)]
		w = torch.tensor(vals, device=device, dtype=torch.long)
		if len(_PATCH_WEIGHT_CACHE) >= 16:
			_PATCH_WEIGHT_CACHE.clear()
		_PATCH_WEIGHT_CACHE[key] = w
	return w


def _is_prime(n: int) -> bool:
	if n < 2:
		return False
	if n % 2 == 0:
		return n == 2
	d = 3
	while d * d <= n:
		if n % d == 0:
			return False
		d += 2
	return True


def _next_prime(start: int, seen: set[int]) -> int:
	candidate = start + 1
	while True:
		if candidate not in seen and _is_prime(candidate):
			return candidate
		candidate += 1


def compute_patch_tokens(
	x: Tensor,
	patch_ids: Tensor,
	num_concepts: int,
	max_patch_size: int,
	lowercase: bool = True,
) -> Tensor:
	"""Hash raw bytes per patch -> deterministic pseudo-token IDs [B, C] (0 = padding).

	Strictly causal: token for patch i depends only on bytes belonging to patch i.
	Works for fixed (1D patch_ids) and variable (2D patch_ids) patchers.
	"""
	B, T = x.shape
	if patch_ids.ndim == 1:
		pids = patch_ids.to(device=x.device).unsqueeze(0).expand(B, -1)
	else:
		pids = patch_ids.to(device=x.device)
	C = int(num_concepts)
	device = x.device
	xb = x.long() & 255
	if lowercase:
		xb = torch.where((xb >= 65) & (xb <= 90), xb + 32, xb)
	Lmax = max(int(max_patch_size), 1)

	idx = torch.arange(T, device=device).unsqueeze(0).expand(B, -1)
	is_start = torch.ones((B, T), device=device, dtype=torch.bool)
	if T > 1:
		is_start[:, 1:] = pids[:, 1:] != pids[:, :-1]
	last_start = torch.where(is_start, idx, torch.zeros_like(idx)).cummax(dim=1).values
	dist = idx - last_start

	b_off = (torch.arange(B, device=device) * C).unsqueeze(1)
	flat = (pids + b_off).reshape(-1)
	h = torch.zeros(B * C, device=device, dtype=torch.long)
	weights = _patch_hash_weights(Lmax, device)
	in_range = dist < Lmax
	w = weights[dist.clamp(max=Lmax - 1)]
	contrib = torch.where(in_range, (xb + 1) * w, torch.zeros_like(xb))
	h.scatter_add_(0, flat, contrib.reshape(-1))
	counts = torch.zeros(B * C, device=device, dtype=torch.long)
	counts.scatter_add_(0, flat, torch.ones_like(flat))
	h = h.reshape(B, C) % _PATCH_HASH_MOD
	counts = counts.reshape(B, C)
	return torch.where(counts > 0, h + 1, torch.zeros_like(h))


def patch_token_from_bytes(x_bytes: Tensor, max_patch_size: int, lowercase: bool = True) -> Tensor:
	"""Token IDs [B] for a batch of single patches whose raw bytes are given [B, L_p]."""
	B, L = x_bytes.shape
	pids = torch.zeros((B, L), device=x_bytes.device, dtype=torch.long)
	return compute_patch_tokens(x_bytes, pids, 1, max_patch_size, lowercase)[:, 0]


def compute_fixed_chunk_tokens(
	x_bytes: Tensor, patch_size: int, max_patch_size: int, lowercase: bool = True
) -> Tensor:
	"""Tokens [B, K] for a contiguous segment of K fixed-size patches."""
	B, T = x_bytes.shape
	assert T % patch_size == 0
	K = T // patch_size
	pids = (torch.arange(T, device=x_bytes.device) // patch_size).long().unsqueeze(0).expand(B, -1)
	return compute_patch_tokens(x_bytes, pids, K, max_patch_size, lowercase)


class EngramMemory(Module):
	"""Static N-gram lookup memory with context-aware gating and causal short conv."""

	def __init__(self, cfg):
		super().__init__()
		self.is_engram = True
		self.requires_tokens = True
		d = cfg.d_core
		self.d_core = d
		self.max_order = int(cfg.engram_max_ngram_size)
		assert self.max_order >= 2, "engram_max_ngram_size must be >= 2"
		self.n_orders = self.max_order - 1
		self.n_heads = int(cfg.engram_heads)
		self.head_dim = int(cfg.engram_head_dim)
		assert self.n_heads >= 1 and self.head_dim >= 1
		self.embed_per_order = self.n_heads * self.head_dim
		self.embed_dim = self.n_orders * self.embed_per_order
		self.n_heads_total = self.n_orders * self.n_heads
		self.sparse = bool(getattr(cfg, "engram_sparse", True))
		self.balance_weight = 0.0  # no load-balance aux loss (deterministic hashing)
		self.query_noise = 0.0
		self.lowercase = bool(getattr(cfg, "engram_lowercase", True))
		self.max_patch_size = max(int(cfg.max_patch_size), int(getattr(cfg, "patch_size", 1)))

		# Per-order/per-head unique prime table sizes (DeepSeek Engram style).
		base_vocab = int(cfg.engram_vocab_size)
		assert base_vocab >= 2
		seen: set[int] = set()
		self._primes: list[list[int]] = []
		self._head_offsets: list[int] = []
		total_rows = 0
		for _ in range(self.n_orders):
			order_primes = []
			start = base_vocab - 1
			for _ in range(self.n_heads):
				p = _next_prime(start, seen)
				seen.add(p)
				order_primes.append(p)
				self._head_offsets.append(total_rows)
				total_rows += p
				start = p
			self._primes.append(order_primes)
		self.total_rows = total_rows

		# Odd multiplicative-XOR hash multipliers shared across orders.
		# Bound to 31 bits so token (<= 2^31-1) * multiplier stays inside int64 without overflow.
		seed = int(getattr(cfg, "engram_seed", 0))
		gen = Generator()
		gen.manual_seed(seed)
		mul = torch.randint(0, 1 << 30, (self.max_order,), generator=gen, dtype=torch.long) * 2 + 1
		self.register_buffer("multipliers", mul, persistent=False)

		self.embedding = Embedding(total_rows, self.head_dim, sparse=self.sparse)
		self.reset_embedding_()

		self.query_norm = RMSNorm(d)
		self.key_proj = Linear(self.embed_dim, d, bias=True)
		self.value_proj = Linear(self.embed_dim, d, bias=True)
		self.key_norm = RMSNorm(d)
		self.conv_norm = RMSNorm(d)
		self.conv_kernel = int(getattr(cfg, "engram_kernel_size", 4))
		assert self.conv_kernel >= 1
		dilation = int(getattr(cfg, "engram_dilation", 0))
		self.conv_dilation = dilation if dilation > 0 else self.max_order
		self.conv_buf_len = (self.conv_kernel - 1) * self.conv_dilation
		self.conv = Conv1d(
			d, d, kernel_size=self.conv_kernel, groups=d, bias=False, dilation=self.conv_dilation
		)
		init.normal_(self.conv.weight, std=0.02)
		self.gated = GatedResidual(d, initial=cfg.memory_gate_init)
		self.gate_scale = d ** -0.5

		self.register_buffer("slot_counts", torch.zeros(total_rows), persistent=False)
		self.register_buffer("_gate_sum", torch.zeros(()), persistent=False)
		self.register_buffer("_gate_count", torch.zeros(()), persistent=False)
		self.collect_stats: bool = True

	def reset_embedding_(self) -> None:
		init.normal_(self.embedding.weight, std=0.02)

	def _flat_hash_indices(self, tokens: Tensor, hist: Tensor) -> Tensor:
		"""tokens [B, L], hist [B, max_order-1] -> flat table row indices [B, L, H_total]."""
		B, L = tokens.shape
		h = self.max_order - 1
		seq = torch.cat([hist, tokens.long()], dim=1)
		mults = self.multipliers
		if mults.device != seq.device:
			mults = mults.to(seq.device)
		idxs = []
		for oi in range(self.n_orders):
			order = oi + 2
			cur = seq[:, h : h + L]
			mix = cur * mults[0]
			for k in range(1, order):
				tok_k = seq[:, h - k : h - k + L]
				mix = torch.bitwise_xor(mix, tok_k * mults[k])
			for j in range(self.n_heads):
				mod = self._primes[oi][j]
				off = self._head_offsets[oi * self.n_heads + j]
				idxs.append(torch.remainder(mix, mod) + off)
		return torch.stack(idxs, dim=-1)

	@compiler.disable
	def _embedding_lookup(self, flat_idx: Tensor) -> Tensor:
		return self.embedding(flat_idx)

	def _lookup(self, idx: Tensor) -> Tensor:
		B, L, _ = idx.shape
		flat = idx.reshape(-1)
		if self.sparse:
			emb = self._embedding_lookup(flat)
		else:
			emb = self.embedding(flat)
		if self.collect_stats and not compiler.is_compiling():
			with torch.no_grad():
				self.slot_counts.index_add_(0, flat, torch.ones_like(flat, dtype=self.slot_counts.dtype))
		return emb.reshape(B, L, self.n_heads_total * self.head_dim)

	def _fuse(self, z: Tensor, emb: Tensor, cache=None) -> Tensor:
		B, L, _ = z.shape
		emb = emb.to(z.dtype)
		value = self.value_proj(emb)
		key = self.key_proj(emb)
		q = self.query_norm(z)
		k = self.key_norm(key)
		gate_logits = (q * k).sum(dim=-1, keepdim=True) * self.gate_scale
		# DeepSeek Engram demo: signed-sqrt sharpening before sigmoid gate.
		gate_logits = gate_logits.abs().clamp_min(1e-6).sqrt() * gate_logits.sign()
		gate = torch.sigmoid(gate_logits)
		gated = gate.to(value.dtype) * value
		if self.collect_stats and not compiler.is_compiling():
			with torch.no_grad():
				self._gate_sum.add_(gate.detach().float().sum())
				self._gate_count.add_(gate.numel())

		pad = self.conv_buf_len
		xn = self.conv_norm(gated)
		if cache is not None:
			buf = cache.engram_conv_buf
			if buf is None or buf.shape[0] != B or buf.shape[1] != pad or buf.dtype != xn.dtype or buf.device != xn.device:
				buf = torch.zeros((B, pad, z.shape[-1]), device=z.device, dtype=xn.dtype)
			seq = torch.cat([buf, xn], dim=1) if pad > 0 else xn
			y_conv = self.conv(seq.transpose(1, 2)).transpose(1, 2)
			if pad > 0:
				cache.engram_conv_buf = seq[:, -pad:].detach()
		else:
			if pad > 0:
				xp = padding(xn.transpose(1, 2), (pad, 0))
				y_conv = self.conv(xp).transpose(1, 2)
			else:
				y_conv = self.conv(xn.transpose(1, 2)).transpose(1, 2)
		y = gated + silu(y_conv)
		return self.gated(z, y)

	def forward(self, z: Tensor, tokens: Tensor, return_aux: bool = False):
		"""z [B, C, D], tokens [B, C] patch pseudo-token IDs -> z with Engram residual."""
		if tokens is None:
			raise ValueError("EngramMemory requires per-patch tokens")
		B, L, _ = z.shape
		hist = torch.zeros((B, self.max_order - 1), device=tokens.device, dtype=torch.long)
		idx = self._flat_hash_indices(tokens, hist)
		emb = self._lookup(idx)
		out = self._fuse(z, emb)
		if return_aux:
			return out, None
		return out

	def forward_cached(self, z: Tensor, tokens: Tensor, cache) -> Tensor:
		"""Incremental Engram fusion updating n-gram history + conv state in CoreCache."""
		if tokens is None:
			raise ValueError("EngramMemory requires per-patch tokens")
		B, L, _ = z.shape
		hist_len = self.max_order - 1
		hist = cache.engram_hist
		if hist is None or hist.shape[0] != B or hist.shape[1] != hist_len or hist.device != tokens.device:
			hist = torch.zeros((B, hist_len), device=tokens.device, dtype=torch.long)
		idx = self._flat_hash_indices(tokens, hist)
		combined = torch.cat([hist, tokens.long()], dim=1)
		cache.engram_hist = combined[:, -hist_len:].detach()
		emb = self._lookup(idx)
		return self._fuse(z, emb, cache=cache)

	def active_params_estimate(self) -> int:
		# Per-concept active sparse read: one head_dim row per n-gram head touched.
		return self.n_heads_total * self.head_dim

	def usage_stats(self) -> dict[str, float]:
		c = self.slot_counts.float()
		total = float(c.sum().item())
		kl = 0.0
		if total > 0:
			p = c[c > 0] / total
			kl = float((p * (p * p.numel()).log()).sum())
		alpha = 0.0
		if float(self._gate_count.item()) > 0:
			alpha = float(self._gate_sum.float().item() / self._gate_count.float().item())
		return dict(
			hit_frac=float((c > 0).float().mean().item()),
			kl=kl,
			selections=total,
			gate_rms=float(self.gated.gate.detach().float().pow(2).mean().sqrt().item()),
			alpha_mean=alpha,
		)

	def reset_stats(self):
		self.slot_counts.zero_()
		self._gate_sum.zero_()
		self._gate_count.zero_()
