"""Byte -> patch segmentation (fixed and BLT-style causal entropy patching)."""
from __future__ import annotations

import math

import torch
from torch import compiler, Tensor
from torch.nn import Module
from torch.nn.functional import log_softmax


class FixedPatcher(Module):
	"""Fixed-size patches (stage 1-2). Trivially causal."""

	def __init__(self, patch_size: int):
		super().__init__()
		self.P = patch_size

	def num_patches(self, T: int) -> int:
		if T % self.P:
			raise ValueError(f"T={T} must be a multiple of patch_size={self.P}")
		return T // self.P

	def patch_ids(self, x: Tensor) -> Tensor:
		"""Patch index of every byte position, shape [T]."""
		T = x.shape[1]
		self.num_patches(T)
		return torch.arange(T, device=x.device) // self.P

	def patch_ids_and_avail(self, x: Tensor) -> tuple[Tensor, Tensor]:
		"""Returns (patch_ids [T], avail [T]) where avail[t] = (t + 1) // P (exact causal boundary)."""
		T = x.shape[1]
		self.num_patches(T)
		pids = torch.arange(T, device=x.device) // self.P
		avail = torch.arange(1, T + 1, device=x.device) // self.P
		return pids, avail


class EntropyPatcher(Module):
	"""BLT-style causal entropy boundary patcher (stage 5).

	Uses a frozen causal byte LM to compute predictive entropy H(x_t | x_<t) in bits.
	A new patch starts at byte t >= 1 when:
	  - H_t > entropy_threshold, OR
	  - entropy_delta > 0 and (H_t - H_{t-1}) > entropy_delta, OR
	  - current patch length reaches max_patch_size.
	Because H_t depends strictly on x_{<t}, patch_ids[:, :t+1] is invariant to x_{>=t}.
	"""

	def __init__(self, cfg):
		super().__init__()
		self.threshold = float(cfg.entropy_threshold)
		self.delta = float(cfg.entropy_delta)
		self.max_patch_size = int(cfg.max_patch_size)
		self.max_concepts = int(cfg.entropy_max_concepts)
		assert self.max_patch_size >= 1

		self.ent_lm = self._build_entropy_lm(cfg)
		for p in self.ent_lm.parameters():
			p.requires_grad_(False)
		self.ent_lm.eval()
		self._last_stats: dict[str, float] = {}
		self._stat_tensors: tuple[Tensor, Tensor, int] | None = None

	@staticmethod
	def _build_entropy_lm(cfg):
		from ..config import ModelConfig, load_config
		from ..model import BaselineModel

		if cfg.entropy_model_config:
			ent_cfg = load_config(cfg.entropy_model_config).model
			if ent_cfg.max_seq_len < cfg.max_seq_len:
				ent_cfg.max_seq_len = cfg.max_seq_len
		else:
			ent_cfg = ModelConfig(
				model_type="baseline",
				d_model=32, n_layers=1, n_heads=2,
				max_seq_len=cfg.max_seq_len,
			)
		ent_lm = BaselineModel(ent_cfg)
		if cfg.entropy_model_ckpt:
			from safetensors.torch import load_model
			load_model(ent_lm, cfg.entropy_model_ckpt, strict=True)
		return ent_lm

	def train(self, mode: bool = True):
		super().train(mode)
		self.ent_lm.eval()
		return self

	def compile_ent_lm(self):
		"""Compile the frozen entropy byte LM without registering a duplicate submodule."""
		self.__dict__["_compiled_ent_lm"] = torch.compile(self.ent_lm)

	@compiler.disable
	@torch.no_grad()
	def patch_ids_and_avail(self, x: Tensor) -> tuple[Tensor, Tensor]:
		"""Compute strictly causal (patch_ids [B, T], avail [B, T]).

		avail[b, t] = pid[b, t+1] (using H_{t+1} from ent_lm(x)[:, t], strictly causal in x[:, :t+1]).
		"""
		B, T = x.shape
		device = x.device
		compiled = self.__dict__.get("_compiled_ent_lm")
		ent_fn = compiled if compiled is not None else self.ent_lm
		logits = ent_fn(x).float()
		log_p = log_softmax(logits, dim=-1)  # [B, T, 256]: index s predicts byte s+1
		H_all = -(log_p.exp() * log_p).sum(dim=-1) / math.log(2.0)  # [B, T] -> H_1 .. H_T

		trig = H_all > self.threshold  # [B, T] for t = 1..T
		if self.delta > 0.0 and T > 1:
			jump = (H_all[:, 1:] - H_all[:, :-1]) > self.delta
			trig[:, 1:] = trig[:, 1:] | jump

		base_start = torch.zeros(B, T + 1, device=device, dtype=torch.bool)
		base_start[:, 0] = True
		base_start[:, 1:] = trig
		max_p = self.max_patch_size
		if max_p >= T + 1:
			is_start = base_start
		else:
			idx = torch.arange(T + 1, device=device)[None, :].expand(B, T + 1)
			last_trig = torch.where(base_start, idx, 0).cummax(dim=1).values
			dist = idx - last_trig
			is_start = base_start | ((dist > 0) & (dist % max_p == 0))

		pids_ext = is_start.long().cumsum(dim=1) - 1  # [B, T+1]
		if self.max_concepts > 0:
			pids_ext = pids_ext.clamp(max=self.max_concepts - 1)

		pids = pids_ext[:, :-1]
		avail = pids_ext[:, 1:]
		# Defer .item() GPU->CPU syncs until health_stats() is queried at eval time.
		h_slice = H_all[:, :-1] if T > 1 else H_all
		self._stat_tensors = (pids[:, -1].detach(), h_slice.detach(), T)
		return pids, avail

	@compiler.disable
	@torch.no_grad()
	def patch_ids(self, x: Tensor) -> Tensor:
		"""Compute strictly causal per-sample patch_ids of shape [B, T]."""
		if x.shape[1] == 1:
			return torch.zeros(x.shape[0], 1, device=x.device, dtype=torch.long)
		pids, _ = self.patch_ids_and_avail(x)
		return pids

	def health_stats(self) -> dict[str, float]:
		if self._stat_tensors is not None:
			last_pid, h_slice, T = self._stat_tensors
			self._last_stats = dict(
				avg_patch_len=float(T / (last_pid.float().mean().item() + 1.0)),
				max_concepts=float(last_pid.max().item() + 1),
				entropy_mean=float(h_slice.mean().item()),
			)
			self._stat_tensors = None
		return dict(self._last_stats)

	def init_cache(self) -> EntropyPatcherCache:
		return EntropyPatcherCache(self.ent_lm.init_cache())

	@torch.no_grad()
	def patch_ids_and_avail_cached(
		self, x: Tensor, cache: EntropyPatcherCache
	) -> tuple[list[int], list[int]]:
		"""Incrementally compute strictly causal (patch_ids, avail) lists for x [1, L]."""
		pids = self.patch_ids_cached(x, cache)
		# Peek pid for next byte t_next = cache.byte_pos without mutating cache.
		t_next = cache.byte_pos
		h_next = cache.pending_H
		trig_next = h_next > self.threshold
		if cache.prev_H is not None and 0.0 < self.delta < (h_next - cache.prev_H):
			trig_next = True
		if trig_next:
			is_start_next = True
		else:
			dist = t_next - cache.last_trig
			is_start_next = (dist > 0) and (dist % self.max_patch_size == 0)
		avail_last = cache.last_pid + (1 if is_start_next else 0)
		if 0 < self.max_concepts <= avail_last:
			avail_last = self.max_concepts - 1
		avail = pids[1:] + [avail_last]
		return pids, avail

	@torch.no_grad()
	def patch_ids_cached(self, x: Tensor, cache: EntropyPatcherCache) -> list[int]:
		"""Incrementally compute strictly causal patch IDs for x [1, L]."""
		B, L = x.shape
		if B != 1:
			raise ValueError(f"EntropyPatcher KV-cache requires batch_size=1, got {B}")

		ent_logits = self.ent_lm.forward_cached(x, cache.ent_cache).float()
		log_p = log_softmax(ent_logits, dim=-1)
		h_list = (-(log_p.exp() * log_p).sum(dim=-1) / math.log(2.0))[0].tolist()

		pids: list[int] = []
		pos = cache.byte_pos
		max_p = self.max_patch_size
		max_c = self.max_concepts
		thr = self.threshold
		delta = self.delta

		for s in range(L):
			t = pos + s
			if t == 0:
				cache.last_trig = 0
				cache.last_pid = 0
				cache.prev_H = None
				pids.append(0)
				continue

			h_t = cache.pending_H if s == 0 else h_list[s - 1]
			trig = h_t > thr
			if cache.prev_H is not None and 0.0 < delta < (h_t - cache.prev_H):
				trig = True

			if trig:
				cache.last_trig = t
				is_start = True
			else:
				dist = t - cache.last_trig
				is_start = (dist > 0) and (dist % max_p == 0)

			if is_start:
				nxt = cache.last_pid + 1
				if 0 < max_c <= nxt:
					nxt = max_c - 1
				cache.last_pid = nxt

			cache.prev_H = h_t
			pids.append(cache.last_pid)

		cache.pending_H = h_list[-1]
		cache.byte_pos = pos + L
		return pids


class EntropyPatcherCache:
	"""Incremental boundary-tracking cache for EntropyPatcher."""

	def __init__(self, ent_cache):
		self.ent_cache = ent_cache
		self.byte_pos: int = 0
		self.last_trig: int = 0
		self.last_pid: int = 0
		self.prev_H: float | None = None
		self.pending_H: float | None = None

	def reset(self):
		self.ent_cache.reset()
		self.byte_pos = 0
		self.last_trig = 0
		self.last_pid = 0
		self.prev_H = None
		self.pending_H = None

	def snapshot(self) -> tuple:
		return (
			self.ent_cache.snapshot(),
			self.byte_pos,
			self.last_trig,
			self.last_pid,
			self.prev_H,
			self.pending_H,
		)

	def restore(self, snap: tuple) -> None:
		ent_snap, byte_pos, last_trig, last_pid, prev_H, pending_H = snap
		self.ent_cache.restore(ent_snap)
		self.byte_pos = byte_pos
		self.last_trig = last_trig
		self.last_pid = last_pid
		self.prev_H = prev_H
		self.pending_H = pending_H


def _build_byte_class_table() -> list[int]:
	"""Map 0..255 -> 0 (whitespace/ctrl), 1 (letter/UTF-8 multibyte), 2 (digit), 3 (punct/symbol)."""
	tbl = [3] * 256
	for b in range(256):
		if b <= 32 or b == 127:
			tbl[b] = 0
		elif (65 <= b <= 90) or (97 <= b <= 122) or b >= 128 or b == 95:
			tbl[b] = 1
		elif 48 <= b <= 57:
			tbl[b] = 2
		else:
			tbl[b] = 3
	return tbl


def _boundaries_to_pids_avail(
	trig: Tensor, max_patch_size: int, max_concepts: int
) -> tuple[Tensor, Tensor]:
	"""Convert causal close-after triggers [B, T] (trig[:, s] = start new patch at s+1) -> (pids, avail)."""
	B, T = trig.shape
	device = trig.device
	base_start = torch.zeros(B, T + 1, device=device, dtype=torch.bool)
	base_start[:, 0] = True
	base_start[:, 1:] = trig
	if max_patch_size >= T + 1:
		is_start = base_start
	else:
		idx = torch.arange(T + 1, device=device)[None, :].expand(B, T + 1)
		last_trig = torch.where(base_start, idx, 0).cummax(dim=1).values
		dist = idx - last_trig
		is_start = base_start | ((dist > 0) & (dist % max_patch_size == 0))
	pids_ext = is_start.long().cumsum(dim=1) - 1  # [B, T+1]
	if max_concepts > 0:
		pids_ext = pids_ext.clamp(max=max_concepts - 1)
	return pids_ext[:, :-1], pids_ext[:, 1:]


class SpacePatcherCache:
	"""O(1) incremental state for SpacePatcher."""

	def __init__(self):
		self.byte_pos: int = 0
		self.last_trig: int = 0
		self.last_pid: int = 0
		self.prev_cls: int = -1
		self.pending_trig: bool = False

	def reset(self):
		self.byte_pos = 0
		self.last_trig = 0
		self.last_pid = 0
		self.prev_cls = -1
		self.pending_trig = False

	def snapshot(self) -> tuple:
		return self.byte_pos, self.last_trig, self.last_pid, self.prev_cls, self.pending_trig

	def restore(self, snap: tuple) -> None:
		self.byte_pos, self.last_trig, self.last_pid, self.prev_cls, self.pending_trig = snap


class SpacePatcher(Module):
	"""Strictly causal, 0-param, 100% symmetric lexical UTF-8 boundary patcher (SpaceByte-style).

	Closes the current patch right after byte s (starting a new patch at s+1) when:
	  - byte s is whitespace/control and byte s-1 was not (so words end cleanly after trailing space), OR
	  - byte s is punctuation/symbol, OR
	  - class transition between letters (1) and digits (2), OR
	  - patch length reaches max_patch_size.
	Depends strictly on x[:, :s+1] -> avail[:, s] never peeks at x[:, s+1].
	"""

	def __init__(self, cfg):
		super().__init__()
		self.max_patch_size = int(cfg.max_patch_size)
		self.max_concepts = int(cfg.entropy_max_concepts)
		tbl = _build_byte_class_table()
		self.register_buffer("_cls_table", torch.tensor(tbl, dtype=torch.long), persistent=False)
		self._cls_list = tbl
		self._last_stats: dict[str, float] = {}
		self._stat_tensors: tuple[Tensor, int] | None = None

	def patch_ids_and_avail(self, x: Tensor) -> tuple[Tensor, Tensor]:
		B, T = x.shape
		cls = self._cls_table[x.long()]  # [B, T]
		prev_cls = torch.full_like(cls, -1)
		if T > 1:
			prev_cls[:, 1:] = cls[:, :-1]
		is_space_end = (cls == 0) & (prev_cls != 0)
		is_punct = cls == 3
		is_alnum_switch = ((cls == 1) & (prev_cls == 2)) | ((cls == 2) & (prev_cls == 1))
		trig = is_space_end | is_punct | is_alnum_switch
		pids, avail = _boundaries_to_pids_avail(trig, self.max_patch_size, self.max_concepts)
		if not compiler.is_compiling():
			self._stat_tensors = (pids[:, -1].detach(), T)
		return pids, avail

	def patch_ids(self, x: Tensor) -> Tensor:
		pids, _ = self.patch_ids_and_avail(x)
		return pids

	def health_stats(self) -> dict[str, float]:
		if self._stat_tensors is not None:
			last_pid, T = self._stat_tensors
			self._last_stats = dict(
				avg_patch_len=float(T / (last_pid.float().mean().item() + 1.0)),
				max_concepts=float(last_pid.max().item() + 1),
				entropy_mean=0.0,
			)
			self._stat_tensors = None
		return dict(self._last_stats)

	def init_cache(self) -> SpacePatcherCache:
		return SpacePatcherCache()

	def patch_ids_and_avail_cached(
		self, x: Tensor, cache: SpacePatcherCache
	) -> tuple[list[int], list[int]]:
		B, L = x.shape
		if B != 1:
			raise ValueError(f"SpacePatcher cache requires batch_size=1, got {B}")
		bs = x[0].tolist()
		pids: list[int] = []
		pos = cache.byte_pos
		max_p = self.max_patch_size
		max_c = self.max_concepts
		cls_list = self._cls_list

		for s in range(L):
			t = pos + s
			if t == 0:
				cache.last_trig = 0
				cache.last_pid = 0
				pids.append(0)
			else:
				if cache.pending_trig:
					cache.last_trig = t
					is_start = True
				else:
					dist = t - cache.last_trig
					is_start = (dist > 0) and (dist % max_p == 0)
				if is_start:
					nxt = cache.last_pid + 1
					if 0 < max_c <= nxt:
						nxt = max_c - 1
					cache.last_pid = nxt
				pids.append(cache.last_pid)

			c = cls_list[bs[s]]
			p = cache.prev_cls
			cache.pending_trig = (
				(c == 0 and p != 0)
				or (c == 3)
				or ((c == 1 and p == 2) or (c == 2 and p == 1))
			)
			cache.prev_cls = c

		cache.byte_pos = pos + L
		t_next = cache.byte_pos
		if cache.pending_trig:
			is_start_next = True
		else:
			dist = t_next - cache.last_trig
			is_start_next = (dist > 0) and (dist % max_p == 0)
		avail_last = cache.last_pid + (1 if is_start_next else 0)
		if 0 < max_c <= avail_last:
			avail_last = max_c - 1
		return pids, pids[1:] + [avail_last]


def build_patcher(cfg):
	if cfg.patcher == "fixed":
		return FixedPatcher(cfg.patch_size)

	if cfg.patcher == "entropy":
		return EntropyPatcher(cfg)

	if cfg.patcher == "space":
		return SpacePatcher(cfg)

	raise ValueError(f"unknown patcher {cfg.patcher}")
