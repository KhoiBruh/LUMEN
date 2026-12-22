"""Byte-level datasets: pretraining memmaps, weighted multi-source mixing, and packed SFT."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch

from .chat_format import encode_conversation

DOC_SEP = b"\x00"


def _to_device(arr: np.ndarray, device, dtype: torch.dtype) -> torch.Tensor:
	t = torch.from_numpy(arr)
	if torch.device(device).type == "cuda":
		t = t.pin_memory()
	return t.to(device, non_blocking=True).to(dtype)

DATASETS = {
	"tinystories": dict(path="roneneldan/TinyStories", name=None, field="text"),
	"fineweb-edu": dict(path="HuggingFaceFW/fineweb-edu", name="sample-10BT", field="text"),
	"python-code": dict(path="Nan-Do/code-search-net-python", name=None, field="code"),
	"wikipedia": dict(path="wikimedia/wikipedia", name="20231101.en", field="text"),
	"cosmopedia": dict(path="HuggingFaceTB/cosmopedia-100k", name=None, field="text"),
}

SFT_DATASETS = {
	"smoltalk": dict(
		path="HuggingFaceTB/smoltalk", name="all",
		split="train", val_split="test", messages_field="messages",
	),
	"smoltalk-everyday": dict(
		path="HuggingFaceTB/smoltalk", name="everyday-conversations",
		split="train", val_split="test", messages_field="messages",
	),
	"ultrachat": dict(
		path="HuggingFaceH4/ultrachat_200k", name=None,
		split="train_sft", val_split="test_sft", messages_field="messages",
	),
}


def parse_dataset_spec(dataset: str) -> list[tuple[str, float]]:
	"""Parse single dataset name or weighted mix like 'wikipedia:0.5,fineweb-edu:0.5'."""
	parts = [p.strip() for p in dataset.split(",") if p.strip()]
	if not parts:
		raise ValueError("Empty dataset specification")
	parsed: list[tuple[str, float]] = []
	for p in parts:
		# Avoid splitting Windows/scheme prefixes like 'jsonl:/abs/path' on the first colon.
		if p.startswith("jsonl:"):
			rest = p[len("jsonl:"):]
			if ":" in rest and rest.rsplit(":", 1)[1].replace(".", "", 1).isdigit():
				name_part, w_str = rest.rsplit(":", 1)
				parsed.append(("jsonl:" + name_part.strip(), float(w_str)))
			else:
				parsed.append((p, 1.0))
		elif ":" in p:
			name_part, w_str = p.rsplit(":", 1)
			parsed.append((name_part.strip(), float(w_str)))
		else:
			parsed.append((p, 1.0))
	tot = sum(w for _, w in parsed)
	if tot <= 0:
		raise ValueError(f"Dataset weights must sum to > 0, got {dataset!r}")
	return [(name, w / tot) for name, w in parsed]


def prepare(dataset: str, data_dir: str, train_bytes: int, val_bytes: int) -> tuple[Path, Path]:
	"""Stream a pretraining dataset and write val.bin and optionally train.bin. Idempotent."""
	out = Path(data_dir) / dataset
	train_p, val_p = out / "train.bin", out / "val.bin"
	need_val = val_bytes > 0 and not val_p.exists()
	need_train = train_bytes > 0 and not train_p.exists()
	if not need_val and not need_train:
		return train_p, val_p

	from datasets import load_dataset

	if dataset not in DATASETS:
		raise KeyError(f"Unknown pretraining dataset {dataset!r}. Available: {sorted(DATASETS)}")
	spec = DATASETS[dataset]
	out.mkdir(parents=True, exist_ok=True)
	ds = load_dataset(spec["path"], spec["name"], split="train", streaming=True)
	targets = []
	if need_val:
		targets.append((val_p, val_bytes))
	if need_train:
		targets.append((train_p, train_bytes))
	it = iter(ds)

	for path, budget in targets:
		tmp = path.with_suffix(".tmp")
		written = 0

		with open(tmp, "wb") as f:
			buf = []
			for ex in it:
				text = ex[spec["field"]]
				if not text:
					continue
				b = text.encode("utf-8") + DOC_SEP
				buf.append(b)
				written += len(b)
				if len(buf) >= 4096:
					f.write(b"".join(buf))
					buf.clear()
				if written >= budget:
					break
			f.write(b"".join(buf))

		os.replace(tmp, path)
		print(f"wrote {path} ({written / 1e6:.1f} MB)")

	return train_p, val_p


def _iter_jsonl_messages(path: Path):
	with open(path, "r", encoding="utf-8") as f:
		for line in f:
			line = line.strip()
			if not line:
				continue
			obj = json.loads(line)
			msgs = obj.get("messages") or obj.get("conversations")
			if msgs:
				yield msgs


def prepare_sft(
	dataset: str, data_dir: str, train_bytes: int, val_bytes: int
) -> tuple[Path, Path, Path, Path]:
	"""Prepare packed SFT byte streams + assistant-only loss masks.

	Returns (train_bin, train_mask, val_bin, val_mask). Idempotent.
	Supports HuggingFace SFT_DATASETS keys or 'jsonl:/path/to/data.jsonl'.
	"""
	is_jsonl = dataset.startswith("jsonl:") or dataset.endswith(".jsonl")
	if is_jsonl:
		src_path = Path(dataset[len("jsonl:"):] if dataset.startswith("jsonl:") else dataset)
		out = Path(data_dir) / f"sft_{src_path.stem}"
	else:
		if dataset not in SFT_DATASETS:
			raise KeyError(f"Unknown SFT dataset {dataset!r}. Available: {sorted(SFT_DATASETS)} or 'jsonl:<path>'")
		out = Path(data_dir) / f"sft_{dataset}"

	train_bin, train_mask = out / "train.bin", out / "train.mask"
	val_bin, val_mask = out / "val.bin", out / "val.mask"
	need_val = val_bytes > 0 and (not val_bin.exists() or not val_mask.exists())
	need_train = train_bytes > 0 and (not train_bin.exists() or not train_mask.exists())
	if not need_val and not need_train:
		return train_bin, train_mask, val_bin, val_mask

	out.mkdir(parents=True, exist_ok=True)

	def _write_packed(msg_iter, bin_p: Path, mask_p: Path, budget: int):
		tmp_b = bin_p.with_suffix(".bin.tmp")
		tmp_m = mask_p.with_suffix(".mask.tmp")
		written = 0
		n_convs = 0
		with open(tmp_b, "wb") as fb, open(tmp_m, "wb") as fm:
			b_buf, m_buf = [], []
			for msgs in msg_iter:
				data_b, mask_b = encode_conversation(msgs, add_doc_sep=True)
				if not data_b or b"\x01" not in mask_b:
					continue
				b_buf.append(data_b)
				m_buf.append(mask_b)
				written += len(data_b)
				n_convs += 1
				if len(b_buf) >= 1024:
					fb.write(b"".join(b_buf))
					fm.write(b"".join(m_buf))
					b_buf.clear()
					m_buf.clear()
				if 0 < budget <= written:
					break
			if b_buf:
				fb.write(b"".join(b_buf))
				fm.write(b"".join(m_buf))
		os.replace(tmp_b, bin_p)
		os.replace(tmp_m, mask_p)
		print(f"wrote {bin_p} ({written / 1e6:.2f} MB, {n_convs} convs)")

	if is_jsonl:
		it = iter(_iter_jsonl_messages(src_path))
		if need_val:
			_write_packed(it, val_bin, val_mask, val_bytes)
		if need_train:
			_write_packed(it, train_bin, train_mask, train_bytes)
		return train_bin, train_mask, val_bin, val_mask

	from datasets import load_dataset

	spec = SFT_DATASETS[dataset]
	field = spec["messages_field"]
	if need_val:
		try:
			ds_v = load_dataset(spec["path"], spec["name"], split=spec["val_split"], streaming=True)
			_write_packed((ex[field] for ex in ds_v), val_bin, val_mask, val_bytes)
		except Exception:
			ds_t = load_dataset(spec["path"], spec["name"], split=spec["split"], streaming=True)
			it = (ex[field] for ex in ds_t)
			_write_packed(it, val_bin, val_mask, val_bytes)
			if need_train:
				_write_packed(it, train_bin, train_mask, train_bytes)
				need_train = False

	if need_train:
		ds_t = load_dataset(spec["path"], spec["name"], split=spec["split"], streaming=True)
		_write_packed((ex[field] for ex in ds_t), train_bin, train_mask, train_bytes)

	return train_bin, train_mask, val_bin, val_mask


class ByteSampler:
	"""Random contiguous windows of seq_len+1 bytes (input + shifted target)."""

	def __init__(self, path: Path, seq_len: int, batch_size: int, seed: int = 0):
		self.data = np.memmap(path, np.uint8, "r")
		self.seq_len, self.batch_size = seq_len, batch_size
		self.rng = np.random.default_rng(seed)

		if len(self.data) <= seq_len + 1:
			raise ValueError(f"{path} too small ({len(self.data)} B) for seq_len={seq_len}")

	def sample_one(self) -> np.ndarray:
		L = self.seq_len + 1
		i = int(self.rng.integers(0, len(self.data) - L))
		return self.data[i : i + L]

	def batch(self, device) -> tuple[torch.Tensor, torch.Tensor]:
		L = self.seq_len + 1
		idx = self.rng.integers(0, len(self.data) - L, size=self.batch_size)
		arr = np.stack([self.data[i : i + L] for i in idx])
		t = _to_device(arr, device, torch.long)
		return t[:, :-1], t[:, 1:]


class MixedByteSampler:
	"""Weighted mixture over multiple ByteSamplers (e.g. Wikipedia + FineWeb-Edu)."""

	def __init__(self, samplers: list[ByteSampler], weights: list[float], batch_size: int, seed: int = 0):
		assert len(samplers) == len(weights) and len(samplers) > 0
		self.samplers = samplers
		w = np.asarray(weights, dtype=np.float64)
		self.probs = w / w.sum()
		self.batch_size = batch_size
		self.rng = np.random.default_rng(seed)

	def batch(self, device) -> tuple[torch.Tensor, torch.Tensor]:
		choices = self.rng.choice(len(self.samplers), size=self.batch_size, p=self.probs)
		arr = np.stack([self.samplers[c].sample_one() for c in choices])
		t = _to_device(arr, device, torch.long)
		return t[:, :-1], t[:, 1:]


class SFTByteSampler:
	"""Random packed windows of seq_len+1 bytes + aligned assistant-only loss masks."""

	def __init__(self, bin_path: Path, mask_path: Path, seq_len: int, batch_size: int, seed: int = 0):
		self.data = np.memmap(bin_path, np.uint8, "r")
		self.mask = np.memmap(mask_path, np.uint8, "r")
		if len(self.data) != len(self.mask):
			raise ValueError(f"Mismatched SFT bin ({len(self.data)}) and mask ({len(self.mask)}) lengths")
		self.seq_len, self.batch_size = seq_len, batch_size
		self.rng = np.random.default_rng(seed)

		if len(self.data) <= seq_len + 1:
			raise ValueError(f"{bin_path} too small ({len(self.data)} B) for seq_len={seq_len}")

	def sample_one(self) -> tuple[np.ndarray, np.ndarray]:
		L = self.seq_len + 1
		max_start = len(self.data) - L
		for _ in range(8):
			i = int(self.rng.integers(0, max_start))
			m = self.mask[i : i + L]
			if m[1:].any():
				return self.data[i : i + L], m
		i = int(self.rng.integers(0, max_start))
		return self.data[i : i + L], self.mask[i : i + L]

	def batch(self, device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
		xs, ms = [], []
		for _ in range(self.batch_size):
			d_arr, m_arr = self.sample_one()
			xs.append(d_arr)
			ms.append(m_arr)
		arr = np.stack(xs)
		m_arr = np.stack(ms)
		t = _to_device(arr, device, torch.long)
		m = _to_device(m_arr, device, torch.bool)
		return t[:, :-1], t[:, 1:], m[:, 1:]


class MixedSFTByteSampler:
	"""Weighted mixture over multiple SFTByteSamplers (e.g. SmolTalk + UltraChat)."""

	def __init__(self, samplers: list[SFTByteSampler], weights: list[float], batch_size: int, seed: int = 0):
		assert len(samplers) == len(weights) and len(samplers) > 0
		self.samplers = samplers
		w = np.asarray(weights, dtype=np.float64)
		self.probs = w / w.sum()
		self.batch_size = batch_size
		self.rng = np.random.default_rng(seed)

	def batch(self, device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
		choices = self.rng.choice(len(self.samplers), size=self.batch_size, p=self.probs)
		xs, ms = [], []
		for c in choices:
			d_arr, m_arr = self.samplers[c].sample_one()
			xs.append(d_arr)
			ms.append(m_arr)
		arr = np.stack(xs)
		m_arr = np.stack(ms)
		t = _to_device(arr, device, torch.long)
		m = _to_device(m_arr, device, torch.bool)
		return t[:, :-1], t[:, 1:], m[:, 1:]


def build_samplers(
	train_mode: str,
	dataset: str,
	data_dir: str,
	train_bytes: int,
	val_bytes: int,
	seq_len: int,
	batch_size: int,
	seed: int = 0,
):
	"""Prepare dataset(s) and return (train_sampler, val_sampler) for pretrain, knowledge_fill, or sft."""
	specs = parse_dataset_spec(dataset)

	if train_mode == "sft":
		if len(specs) == 1:
			name, _ = specs[0]
			tb, tm, vb, vm = prepare_sft(name, data_dir, train_bytes, val_bytes)
			return (
				SFTByteSampler(tb, tm, seq_len, batch_size, seed),
				SFTByteSampler(vb, vm, seq_len, batch_size, seed + 1),
			)
		train_samplers, val_samplers, weights = [], [], []
		for idx, (name, w) in enumerate(specs):
			t_b = max(seq_len * 4, int(round(train_bytes * w)))
			v_b = max(seq_len * 4, int(round(val_bytes * w)))
			tb, tm, vb, vm = prepare_sft(name, data_dir, t_b, v_b)
			train_samplers.append(SFTByteSampler(tb, tm, seq_len, batch_size, seed + idx * 17))
			val_samplers.append(SFTByteSampler(vb, vm, seq_len, batch_size, seed + 1 + idx * 17))
			weights.append(w)
		return (
			MixedSFTByteSampler(train_samplers, weights, batch_size, seed),
			MixedSFTByteSampler(val_samplers, weights, batch_size, seed + 1),
		)

	if len(specs) == 1:
		name, _ = specs[0]
		tp, vp = prepare(name, data_dir, train_bytes, val_bytes)
		return (
			ByteSampler(tp, seq_len, batch_size, seed),
			ByteSampler(vp, seq_len, batch_size, seed + 1),
		)

	train_samplers, val_samplers, weights = [], [], []
	for idx, (name, w) in enumerate(specs):
		t_b = max(seq_len * 4, int(round(train_bytes * w)))
		v_b = max(seq_len * 4, int(round(val_bytes * w)))
		tp, vp = prepare(name, data_dir, t_b, v_b)
		train_samplers.append(ByteSampler(tp, seq_len, batch_size, seed + idx * 17))
		val_samplers.append(ByteSampler(vp, seq_len, batch_size, seed + 1 + idx * 17))
		weights.append(w)
	return (
		MixedByteSampler(train_samplers, weights, batch_size, seed),
		MixedByteSampler(val_samplers, weights, batch_size, seed + 1),
	)
