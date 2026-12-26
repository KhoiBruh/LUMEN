"""Autoregressive & lossless MTP self-speculative byte generation with incremental KV-cache and streaming."""
from __future__ import annotations

import codecs
from typing import Iterator

import torch
from torch import Tensor


@torch.no_grad()
def next_byte_logits(model, ctx: Tensor) -> Tensor:
	"""ctx [B, L] -> logits for byte L, shape [B, 256]."""
	cfg = model.cfg
	P = cfg.patch_size if (cfg.model_type == "lumen" and cfg.patcher == "fixed") else 1
	max_len = cfg.max_seq_len
	if ctx.shape[1] > max_len:
		ctx = ctx[:, -max_len:]

	L = ctx.shape[1]
	pad = (-L) % P

	if pad:  # right padding is invisible to position L-1 (causality)
		ctx = torch.cat([ctx, ctx.new_zeros(ctx.shape[0], pad)], 1)
		if ctx.shape[1] > max_len:
			ctx = ctx[:, P:]
			L -= P
	return model(ctx)[:, L - 1].float()


def _normalize_digits(seq: list[int]) -> list[int]:
	"""Map ASCII digits '0'..'9' (48..57) to '#' (35) to catch structural counting loops."""
	return [35 if 48 <= b <= 57 else b for b in seq]


def _apply_ngram_repetition_penalty(
	logits: Tensor,
	history: list[int],
	penalty: float,
	ngram: int = 8,
	window: int = 512,
) -> Tensor:
	"""Penalize next bytes that would repeat exact or digit-normalized n-grams in recent output.

	Uses multi-scale exact matching (ngram and short_ngram=5) plus digit-normalized structural
	matching (catching counting loops like '1 + 1 = 1\\n2 + 1 = 1\\n3 + 1 = 1'), with progressive
	multiplicative + additive damping proportional to repeat frequency.
	"""
	if penalty <= 1.0 or len(history) < 5:
		return logits
	recent = history[-window:] if len(history) > window else history
	if len(recent) <= 5:
		return logits

	counts: dict[int, float] = {}

	# 1. Exact long n-gram match (default 8 bytes)
	if len(recent) > ngram:
		suffix = recent[-ngram:]
		limit = len(recent) - ngram
		for i in range(limit):
			if recent[i : i + ngram] == suffix:
				b = recent[i + ngram]
				counts[b] = counts.get(b, 0.0) + 1.0

	# 2. Exact short n-gram match (5 bytes) — triggers once a short motif has already appeared >= 2 times
	short_n = min(5, ngram)
	if len(recent) > short_n * 2:
		s_suf = recent[-short_n:]
		s_hits: dict[int, int] = {}
		limit = len(recent) - short_n
		for i in range(limit):
			if recent[i : i + short_n] == s_suf:
				b = recent[i + short_n]
				s_hits[b] = s_hits.get(b, 0) + 1
		for b, c in s_hits.items():
			if c >= 2:
				counts[b] = counts.get(b, 0.0) + 0.75 * c

	# 3. Digit-normalized structural loop match (catches '1 + 1 = 1\n2 + 1 = 1\n...' & '1. X\n2. X\n...')
	struct_n = 7
	if len(recent) > struct_n * 2:
		norm = _normalize_digits(recent)
		n_suf = norm[-struct_n:]
		n_hits: dict[int, int] = {}
		limit = len(norm) - struct_n
		for i in range(limit):
			if norm[i : i + struct_n] == n_suf:
				b_raw = recent[i + struct_n]
				n_hits[b_raw] = n_hits.get(b_raw, 0) + 1
		for b, c in n_hits.items():
			if c >= 2:
				counts[b] = counts.get(b, 0.0) + 1.0 * c

	if not counts:
		return logits

	logits = logits.clone()
	base_delta = max(penalty - 1.0, 0.0)
	for b, c in counts.items():
		eff_pen = penalty * (1.0 + 0.25 * min(c - 1.0, 6.0))
		add_pen = base_delta * min(c, 8.0) * 1.5
		val = logits[:, b]
		scaled = torch.where(val > 0, val / eff_pen, val * eff_pen)
		logits[:, b] = scaled - add_pen
	return logits


def _filtered_probs(
	logits: Tensor,
	temperature: float = 0.8,
	top_k: int = 50,
	top_p: float = 1.0,
	min_p: float = 0.0,
	repetition_penalty: float = 1.0,
	history: list[int] | None = None,
) -> Tensor:
	"""Apply repetition penalty, temperature, top-k, min-p, top-p and return normalized probs [B, 256]."""
	if repetition_penalty > 1.0 and history:
		logits = _apply_ngram_repetition_penalty(logits, history, repetition_penalty)

	logits = logits / temperature

	if top_k and 0 < top_k < logits.shape[-1]:
		v, _ = logits.topk(top_k, dim=-1)
		logits = logits.masked_fill(logits < v[:, -1:], -float("inf"))

	if min_p > 0.0:
		probs = torch.softmax(logits, dim=-1)
		p_max = probs.max(dim=-1, keepdim=True).values
		logits = logits.masked_fill(probs < (p_max * min_p), -float("inf"))

	if 0.0 < top_p < 1.0:
		sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
		sorted_probs = torch.softmax(sorted_logits, dim=-1)
		cum_probs = sorted_probs.cumsum(dim=-1)
		remove = cum_probs > top_p
		remove[..., 1:] = remove[..., :-1].clone()
		remove[..., 0] = False
		sorted_logits = sorted_logits.masked_fill(remove, -float("inf"))
		logits = torch.full_like(logits, -float("inf")).scatter(-1, sorted_idx, sorted_logits)

	return torch.softmax(logits, -1)


def sample_byte(
	logits: Tensor,
	temperature: float = 0.8,
	top_k: int = 50,
	top_p: float = 1.0,
	min_p: float = 0.0,
	repetition_penalty: float = 1.0,
	history: list[int] | None = None,
) -> Tensor:
	"""Sample next byte [B, 1] with temperature, top-k, top-p, min-p, and n-gram rep penalty."""
	if temperature <= 0:
		if repetition_penalty > 1.0 and history:
			logits = _apply_ngram_repetition_penalty(logits, history, repetition_penalty)
		return logits.argmax(-1, keepdim=True)

	probs = _filtered_probs(
		logits, temperature=temperature, top_k=top_k, top_p=top_p,
		min_p=min_p, repetition_penalty=repetition_penalty, history=history,
	)
	return torch.multinomial(probs, 1)


def _has_mtp(model) -> bool:
	dec = getattr(model, "decoder", None)
	return getattr(dec, "mtp", None) is not None and hasattr(model, "draft_mtp_step")


@torch.no_grad()
def _stream_generate_speculative(
	model,
	init_bytes: list[int],
	max_new: int,
	temperature: float,
	top_k: int,
	top_p: float,
	min_p: float,
	repetition_penalty: float,
	device: str,
	stop_byte: int | None,
	stats: dict | None = None,
) -> Iterator[int]:
	"""Lossless MTP self-speculative byte decoding (exact greedy & exact Leviathan rejection sampling).

	Uses zero-copy KV-cache snapshot/rollback with deferred commit so rejected steps do not
	waste an extra forward pass. Produces 100% identical outputs to standard AR in greedy mode
	and exact target distribution in stochastic mode.
	"""
	mtp_steps = model.decoder.mtp.mtp_steps
	max_len = model.cfg.max_seq_len
	keep = max(1, max_len // 2)
	if len(init_bytes) > max_len:
		init_bytes = init_bytes[-max_len:]

	generated: list[int] = []
	history = list(init_bytes)
	cache = model.init_cache()
	ctx0 = torch.tensor([init_bytes], dtype=torch.long, device=device)
	logits, h_out = model.forward_cached(ctx0, cache, return_hidden=True)

	if stats is not None:
		stats["forward_calls"] = 1
		stats["accepted_drafts"] = 0
		stats["total_drafts"] = 0
		stats["generated_bytes"] = 0

	b0 = int(sample_byte(
		logits[:, -1].float(), temperature=temperature, top_k=top_k, top_p=top_p,
		min_p=min_p, repetition_penalty=repetition_penalty, history=generated,
	).item())
	if stop_byte is not None and b0 == stop_byte:
		return
	generated.append(b0)
	history.append(b0)
	if stats is not None:
		stats["generated_bytes"] = len(generated)
	yield b0
	if len(generated) >= max_new:
		return

	pending: list[int] = [b0]
	h_anchor: Tensor = h_out[:, -1:]  # hidden state right before pending[-1]
	byte_buf = torch.empty((1, 1), dtype=torch.long, device=device)

	while len(generated) < max_new:
		rem = max_new - len(generated)
		room = max_len - cache.byte_pos - len(pending)

		if room <= 0:
			# Match exact standard-AR wraparound at max_seq_len.
			if cache.byte_pos < max_len:
				take = max_len - cache.byte_pos
				if take < len(pending):
					commit = torch.tensor([pending[:take]], dtype=torch.long, device=device)
					model.forward_cached(commit, cache)
				else:
					commit = torch.tensor([pending], dtype=torch.long, device=device)
					logits, h_out = model.forward_cached(commit, cache, return_hidden=True)
					if stats is not None:
						stats["forward_calls"] += 1
					b_next = int(sample_byte(
						logits[:, -1].float(), temperature=temperature, top_k=top_k, top_p=top_p,
						min_p=min_p, repetition_penalty=repetition_penalty, history=generated,
					).item())
					if stop_byte is not None and b_next == stop_byte:
						return
					generated.append(b_next)
					history.append(b_next)
					if stats is not None:
						stats["generated_bytes"] = len(generated)
					yield b_next
					if len(generated) >= max_new:
						return
			cache.reset()
			win = torch.tensor([history[-keep:]], dtype=torch.long, device=device)
			logits, h_out = model.forward_cached(win, cache, return_hidden=True)
			if stats is not None:
				stats["forward_calls"] += 1
			b_next = int(sample_byte(
				logits[:, -1].float(), temperature=temperature, top_k=top_k, top_p=top_p,
				min_p=min_p, repetition_penalty=repetition_penalty, history=generated,
			).item())
			if stop_byte is not None and b_next == stop_byte:
				return
			generated.append(b_next)
			history.append(b_next)
			if stats is not None:
				stats["generated_bytes"] = len(generated)
			yield b_next
			if len(generated) >= max_new:
				return
			pending = [b_next]
			h_anchor = h_out[:, -1:]
			continue

		K = min(mtp_steps, rem, room)

		# 1. Draft K candidate bytes with ultra-light MTP head (zero attention).
		draft_bytes: list[int] = []
		draft_probs: list[Tensor | None] = []
		h_cur = h_anchor
		cond_b = pending[-1]
		sim_hist = list(generated) if repetition_penalty > 1.0 else None

		for k in range(K):
			byte_buf[0, 0] = cond_b
			d_logits, h_cur = model.draft_mtp_step(h_cur, byte_buf, k)
			if temperature <= 0:
				if repetition_penalty > 1.0 and sim_hist:
					d_logits = _apply_ngram_repetition_penalty(d_logits, sim_hist, repetition_penalty)
				d_b = int(d_logits.argmax(-1).item())
				q_k = None
			else:
				q_k = _filtered_probs(
					d_logits, temperature=temperature, top_k=top_k, top_p=top_p,
					min_p=min_p, repetition_penalty=repetition_penalty, history=sim_hist,
				)
				d_b = int(torch.multinomial(q_k, 1).item())
			draft_bytes.append(d_b)
			draft_probs.append(q_k)
			if sim_hist is not None:
				sim_hist.append(d_b)
			cond_b = d_b

		# 2. Verify all K drafts in ONE parallel forward_cached call.
		snap = cache.snapshot()
		P = len(pending)
		inp = torch.tensor([pending + draft_bytes], dtype=torch.long, device=device)
		v_logits, v_hidden = model.forward_cached(inp, cache, return_hidden=True)
		if stats is not None:
			stats["forward_calls"] += 1
			stats["total_drafts"] += K

		# 3. Exact lossless verification (greedy or Leviathan rejection sampling).
		rejected = False
		for j in range(K):
			t_logits = v_logits[:, P - 1 + j].float()
			d_b = draft_bytes[j]
			if temperature <= 0:
				if repetition_penalty > 1.0 and generated:
					t_logits = _apply_ngram_repetition_penalty(t_logits, generated, repetition_penalty)
				t_b = int(t_logits.argmax(-1).item())
				ok = (d_b == t_b)
				corr_b = t_b
			else:
				p_j = _filtered_probs(
					t_logits, temperature=temperature, top_k=top_k, top_p=top_p,
					min_p=min_p, repetition_penalty=repetition_penalty, history=generated,
				)
				q_j = draft_probs[j]
				ratio = p_j[0, d_b] / q_j[0, d_b].clamp_min(1e-12)
				ok = bool((torch.rand((), device=device) < ratio.clamp_max(1.0)).item())
				if not ok:
					res = (p_j - q_j).clamp_min(0.0)
					res_sum = res.sum()
					dist = (res / res_sum) if res_sum.item() > 1e-12 else p_j
					corr_b = int(torch.multinomial(dist, 1).item())

			if ok:
				if stats is not None:
					stats["accepted_drafts"] += 1
				if stop_byte is not None and d_b == stop_byte:
					return
				generated.append(d_b)
				history.append(d_b)
				if stats is not None:
					stats["generated_bytes"] = len(generated)
				yield d_b
				if len(generated) >= max_new:
					return
			else:
				rejected = True
				cache.restore(snap)
				if stop_byte is not None and corr_b == stop_byte:
					return
				generated.append(corr_b)
				history.append(corr_b)
				if stats is not None:
					stats["generated_bytes"] = len(generated)
				yield corr_b
				if len(generated) >= max_new:
					return
				h_anchor = v_hidden[:, P - 1 + j : P + j]
				pending = pending + draft_bytes[:j] + [corr_b]
				# Keep deferred uncommitted prefix bounded so verify chunk stays small.
				if len(pending) >= 16:
					commit_t = torch.tensor([pending[:-1]], dtype=torch.long, device=device)
					model.forward_cached(commit_t, cache)
					pending = [pending[-1]]
				break

		if not rejected:
			# All K drafts accepted! Cache is already committed through pending + draft_bytes.
			b_bonus = int(sample_byte(
				v_logits[:, -1].float(), temperature=temperature, top_k=top_k, top_p=top_p,
				min_p=min_p, repetition_penalty=repetition_penalty, history=generated,
			).item())
			if stop_byte is not None and b_bonus == stop_byte:
				return
			generated.append(b_bonus)
			history.append(b_bonus)
			if stats is not None:
				stats["generated_bytes"] = len(generated)
			yield b_bonus
			if len(generated) >= max_new:
				return
			h_anchor = v_hidden[:, -1:]
			pending = [b_bonus]


@torch.no_grad()
def stream_generate_bytes(
	model,
	prompt: bytes,
	max_new: int = 200,
	temperature: float = 0.8,
	top_k: int = 50,
	top_p: float = 1.0,
	min_p: float = 0.0,
	repetition_penalty: float = 1.0,
	device: str = "cpu",
	stop_byte: int | None = 0,
	use_cache: bool = True,
	speculative: bool = True,
	stats: dict | None = None,
) -> Iterator[int]:
	"""Yield generated byte values (0..255) one by one."""
	if max_new <= 0:
		return

	was_training = model.training
	model.eval()
	try:
		init_bytes = list(prompt) or [0]
		if use_cache and speculative and _has_mtp(model):
			yield from _stream_generate_speculative(
				model, init_bytes, max_new=max_new, temperature=temperature,
				top_k=top_k, top_p=top_p, min_p=min_p,
				repetition_penalty=repetition_penalty, device=device,
				stop_byte=stop_byte, stats=stats,
			)
			return

		generated: list[int] = []
		if not use_cache:
			ctx = torch.tensor([init_bytes], dtype=torch.long, device=device)
			for _ in range(max_new):
				logits = next_byte_logits(model, ctx)
				nxt = sample_byte(
					logits, temperature=temperature, top_k=top_k, top_p=top_p,
					min_p=min_p, repetition_penalty=repetition_penalty, history=generated,
				)
				b = int(nxt.item())
				if stop_byte is not None and b == stop_byte:
					break
				generated.append(b)
				yield b
				ctx = torch.cat([ctx, nxt], 1)
			return

		max_len = model.cfg.max_seq_len
		keep = max(1, max_len // 2)
		if len(init_bytes) > max_len:
			init_bytes = init_bytes[-max_len:]

		history = list(init_bytes)
		cache = model.init_cache()
		ctx0 = torch.tensor([init_bytes], dtype=torch.long, device=device)
		logits = model.forward_cached(ctx0, cache)[:, -1].float()

		for step in range(max_new):
			nxt = sample_byte(
				logits, temperature=temperature, top_k=top_k, top_p=top_p,
				min_p=min_p, repetition_penalty=repetition_penalty, history=generated,
			)
			b = int(nxt.item())
			if stop_byte is not None and b == stop_byte:
				break
			generated.append(b)
			history.append(b)
			yield b
			if step + 1 == max_new:
				break
			if cache.byte_pos >= max_len:
				cache.reset()
				win = torch.tensor([history[-keep:]], dtype=torch.long, device=device)
				logits = model.forward_cached(win, cache)[:, -1].float()
			else:
				logits = model.forward_cached(nxt, cache)[:, -1].float()
	finally:
		model.train(was_training)


def stream_decode_utf8(byte_iter: Iterator[int]) -> Iterator[str]:
	"""Incrementally decode a stream of raw bytes into valid UTF-8 text chunks."""
	decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
	for b in byte_iter:
		chunk = decoder.decode(bytes([b]), final=False)
		if chunk:
			yield chunk
	tail = decoder.decode(b"", final=True)
	if tail:
		yield tail


@torch.no_grad()
def generate(
	model,
	prompt: bytes,
	max_new: int = 200,
	temperature: float = 0.8,
	top_k: int = 50,
	device: str = "cpu",
	stop_byte: int | None = 0,
	use_cache: bool = True,
	top_p: float = 1.0,
	min_p: float = 0.0,
	repetition_penalty: float = 1.0,
	speculative: bool = True,
	stats: dict | None = None,
) -> bytes:
	return bytes(
		stream_generate_bytes(
			model, prompt, max_new=max_new, temperature=temperature,
			top_k=top_k, top_p=top_p, min_p=min_p,
			repetition_penalty=repetition_penalty, device=device,
			stop_byte=stop_byte, use_cache=use_cache,
			speculative=speculative, stats=stats,
		)
	)


if __name__ == "__main__":
	import argparse
	import time
	from safetensors.torch import load_model
	from .config import load_config
	from .model import build_model

	ap = argparse.ArgumentParser()
	ap.add_argument("config")
	ap.add_argument("checkpoint")
	ap.add_argument("--prompt", default="Once upon a time")
	ap.add_argument("--max_new", type=int, default=300)
	ap.add_argument("--temperature", type=float, default=0.8)
	ap.add_argument("--top_p", type=float, default=1.0)
	ap.add_argument("--min_p", type=float, default=0.0)
	ap.add_argument("--rep_penalty", type=float, default=1.0)
	ap.add_argument("--no-cache", action="store_true")
	ap.add_argument("--no-spec", action="store_true")
	a = ap.parse_args()
	dev = "cuda" if torch.cuda.is_available() else "cpu"
	m = build_model(load_config(a.config).model).to(dev)
	load_model(m, a.checkpoint)
	stats: dict = {}
	t0 = time.perf_counter()
	with torch.autocast(device_type=dev, dtype=torch.bfloat16, enabled=(dev == "cuda")):
		txt = generate(
			m, a.prompt.encode(), a.max_new, a.temperature,
			device=dev, use_cache=not a.no_cache, speculative=not a.no_spec,
			top_p=a.top_p, min_p=a.min_p, repetition_penalty=a.rep_penalty,
			stats=stats,
		)
	dt = time.perf_counter() - t0
	print(a.prompt + txt.decode("utf-8", errors="replace"))
	extra = ""
	if stats.get("forward_calls"):
		bps = stats["generated_bytes"] / max(stats["forward_calls"], 1)
		acc = 100.0 * stats["accepted_drafts"] / max(stats["total_drafts"], 1)
		extra = f" | MTP spec: {bps:.2f} B/step, draft_acc={acc:.1f}%"
	print(f"\n[{len(txt)} bytes in {dt:.3f}s = {len(txt) / max(dt, 1e-9):.1f} B/s{extra}]")
