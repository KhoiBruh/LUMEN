"""Anchored Semantic-JEPA head: predicts precomputed sentence-level semantic embeddings (e.g. BGE)
for the next fixed byte span directly from LoopedCore concept states (0% inference overhead).

Precompute CLI:
    python -m lumen.modules.semantic data/fineweb-edu/train.bin data/fineweb-edu/train_bge_128.fp16 --max-mb 200
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, compiler
from torch.nn import Linear, Module
from torch.nn.functional import cross_entropy, normalize

from .common import RMSNorm, SwiGLU


class SemanticPredictor(Module):
	"""Strictly causal next-span semantic predictor attached to LoopedCore output.

	At the end of each fixed span k (byte span_bytes*(k+1)-1), gathers the active concept
	state from LoopedCore (which only depends on bytes <= span_bytes*(k+1)-1) and predicts
	the L2-normalized semantic vector of the next span k+1 via in-batch InfoNCE + Cosine loss.
	"""

	def __init__(self, cfg):
		super().__init__()
		d = int(cfg.d_core)
		self.d_core = d
		self.sem_dim = int(getattr(cfg, "sem_dim", 384))
		self.span_bytes = int(getattr(cfg, "sem_span_bytes", 128))
		self.loss_weight = float(getattr(cfg, "sem_loss_weight", 0.02))
		self.temp = float(getattr(cfg, "sem_temp", 0.07))
		hidden_mult = float(getattr(cfg, "sem_hidden_mult", 1.5))

		self.norm1 = RMSNorm(d)
		self.ffn = SwiGLU(d, mult=hidden_mult)
		self.norm2 = RMSNorm(d)
		self.proj = Linear(d, self.sem_dim, bias=False)

		self._last_stats: dict[str, float] = {}
		self.collect_stats: bool = True

	def forward(self, h: Tensor) -> Tensor:
		h = h + self.ffn(self.norm1(h))
		return self.proj(self.norm2(h))

	def compute_loss(
		self,
		h_core: Tensor,
		patch_ids: Tensor,
		sem_targets: Tensor,
	) -> Tensor:
		"""h_core [B, C, d_core], patch_ids [B, T] or [T], sem_targets [B, K, sem_dim] -> weighted loss."""
		B, K, D_s = sem_targets.shape
		if K < 2:
			return h_core.new_zeros((), dtype=torch.float32)

		device = h_core.device
		end_bytes = torch.arange(1, K, device=device) * self.span_bytes - 1  # [K-1]
		if patch_ids.ndim == 1:
			c_idx = patch_ids[end_bytes].unsqueeze(0).expand(B, -1)
		else:
			c_idx = patch_ids[:, end_bytes]
		c_idx = c_idx.clamp(max=h_core.shape[1] - 1)
		h_span = torch.gather(h_core, 1, c_idx.unsqueeze(-1).expand(-1, -1, h_core.shape[-1]))

		pred = normalize(self.forward(h_span).float(), dim=-1, eps=1e-6)  # [B, K-1, D_s]
		tgt = normalize(sem_targets[:, 1:, :].detach().float(), dim=-1, eps=1e-6)

		q = pred.reshape(-1, D_s)
		k = tgt.reshape(-1, D_s)
		N = q.shape[0]
		logits = torch.matmul(q, k.T) / self.temp
		labels = torch.arange(N, device=device)
		nce = cross_entropy(logits, labels)
		cos_sim = (q * k).sum(dim=-1).mean()
		raw_loss = nce + (1.0 - cos_sim)

		if self.collect_stats and not compiler.is_compiling():
			with torch.no_grad():
				self._last_stats = dict(
					sem_loss=float(raw_loss),
					sem_acc1=float((logits.argmax(dim=-1) == labels).float().mean()),
					sem_cos=float(cos_sim),
				)
		return self.loss_weight * raw_loss

	def health_stats(self) -> dict[str, float]:
		return dict(self._last_stats)


def precompute_semantic_targets(
	bin_path: str | Path,
	out_path: str | Path,
	model_name: str = "BAAI/bge-small-en-v1.5",
	span_bytes: int = 128,
	max_bytes: int | None = None,
	batch_size: int = 1024,
	device: str = "cuda",
) -> Path:
	"""Encode contiguous span_bytes chunks of a raw byte memmap into an fp16 semantic memmap."""
	from transformers import AutoModel, AutoTokenizer

	src = Path(bin_path)
	dst = Path(out_path)
	dst.parent.mkdir(parents=True, exist_ok=True)
	raw = np.memmap(src, dtype=np.uint8, mode="r")
	n_blocks = len(raw) // span_bytes
	if max_bytes is not None and max_bytes > 0:
		n_blocks = min(n_blocks, max_bytes // span_bytes)

	tok = AutoTokenizer.from_pretrained(model_name)
	enc = AutoModel.from_pretrained(model_name).to(device).eval()
	sem_dim = int(enc.config.hidden_size)
	if dst.exists() and dst.stat().st_size == n_blocks * sem_dim * 2:
		return dst

	tmp = dst.with_suffix(".tmp")
	mm = np.memmap(tmp, dtype=np.float16, mode="w+", shape=(n_blocks, sem_dim))
	t0 = time.time()
	use_amp = device.startswith("cuda")
	with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
		for s in range(0, n_blocks, batch_size):
			e = min(s + batch_size, n_blocks)
			chunk = np.asarray(raw[s * span_bytes : e * span_bytes]).reshape(e - s, span_bytes)
			texts = [row.tobytes().decode("utf-8", errors="ignore").replace("\x00", " ") for row in chunk]
			inp = tok(texts, padding=True, truncation=True, max_length=64, return_tensors="pt")
			inp = {k: v.to(device, non_blocking=use_amp) for k, v in inp.items()}
			cls = normalize(enc(**inp).last_hidden_state[:, 0].float(), dim=-1)
			mm[s:e] = cls.cpu().numpy().astype(np.float16)
			if (s // batch_size) % 100 == 0 or e == n_blocks:
				dt = max(time.time() - t0, 1e-6)
				print(f"[sem_precompute] {src.name} {e:,}/{n_blocks:,} ({e/dt:,.0f} spans/s, {dt:.1f}s)", flush=True)
	mm.flush()
	del mm
	os.replace(tmp, dst)
	return dst


def main():
	ap = argparse.ArgumentParser(description="Precompute fp16 sentence-level semantic targets for LUMEN")
	ap.add_argument("bin_path")
	ap.add_argument("out_path")
	ap.add_argument("--model", default="BAAI/bge-small-en-v1.5")
	ap.add_argument("--span-bytes", type=int, default=128)
	ap.add_argument("--max-mb", type=int, default=0)
	ap.add_argument("--batch-size", type=int, default=1024)
	a = ap.parse_args()
	dev = "cuda" if torch.cuda.is_available() else "cpu"
	max_b = a.max_mb * 1_000_000 if a.max_mb > 0 else None
	precompute_semantic_targets(a.bin_path, a.out_path, a.model, a.span_bytes, max_b, a.batch_size, dev)


if __name__ == "__main__":
	main()
