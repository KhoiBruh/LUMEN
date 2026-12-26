"""Interactive multi-turn Chat CLI & reusable ChatSession with persistent KV-cache, Fast Weights,
lossless MTP self-speculative decoding, and Hybrid Reasoning (Ouro latent loops + <think> CoT) controls.

Usage:
    python -m lumen.chat configs/lumen_50m_hybrid_3_sft.toml runs/lumen_50m_hybrid_3_sft/model.safetensors
"""
from __future__ import annotations

import codecs
import contextlib
import sys
import time
from typing import Iterator

import torch
from torch.nn import Module
from torch import Tensor

from .chat_format import (
	DOC_SEP_BYTE,
	EOT_BYTE,
	encode_turn,
	format_incremental_user_turn,
)
from .generate import (
	_apply_ngram_repetition_penalty,
	_filtered_probs,
	_has_mtp,
	sample_byte,
)


class _ThinkStreamFilter:
	"""Incremental streaming filter that optionally hides <think>...</think> blocks."""

	OPEN = "<think>"
	CLOSE = "</think>"

	def __init__(self, hide: bool = False):
		self.hide = hide
		self.in_think = False
		self.buf = ""
		self.saw_think = False

	def feed(self, text: str) -> str:
		if not text:
			return ""
		if not self.hide:
			if self.OPEN in text:
				self.saw_think = True
			return text
		self.buf += text
		out: list[str] = []
		while self.buf:
			if not self.in_think:
				idx = self.buf.find(self.OPEN)
				if idx != -1:
					if idx > 0:
						out.append(self.buf[:idx])
					self.buf = self.buf[idx + len(self.OPEN) :]
					self.in_think = True
					self.saw_think = True
				else:
					# Keep tail in case it is a partial "<think>" prefix
					keep = 0
					for k in range(1, min(len(self.OPEN), len(self.buf)) + 1):
						if self.OPEN.startswith(self.buf[-k:]):
							keep = k
					if keep == 0:
						out.append(self.buf)
						self.buf = ""
					else:
						if len(self.buf) > keep:
							out.append(self.buf[:-keep])
							self.buf = self.buf[-keep:]
						break
			else:
				idx = self.buf.find(self.CLOSE)
				if idx != -1:
					self.buf = self.buf[idx + len(self.CLOSE) :].lstrip("\n")
					self.in_think = False
				else:
					keep = min(len(self.CLOSE) - 1, len(self.buf))
					self.buf = self.buf[-keep:] if keep > 0 else ""
					break
		return "".join(out)

	def flush(self) -> str:
		if not self.hide or self.in_think:
			self.buf = ""
			return ""
		rem, self.buf = self.buf, ""
		return rem


class ChatSession:
	"""Stateful multi-turn chat engine preserving KV-cache and Fast-Weight states across turns."""

	def __init__(
		self,
		model: Module,
		device: str = "cpu",
		dtype: torch.dtype = torch.float32,
		system_prompt: str = "You are LUMEN, a helpful and concise AI assistant.",
		temperature: float = 0.7,
		top_k: int = 50,
		top_p: float = 0.9,
		min_p: float = 0.05,
		repetition_penalty: float = 1.15,
		max_new: int = 512,
		speculative: bool = True,
		router_threshold: float | None = None,
		hide_think: bool = False,
	):
		self.model = model
		self.device = device
		self.dtype = dtype
		self.system_prompt = system_prompt
		self.temperature = temperature
		self.top_k = top_k
		self.top_p = top_p
		self.min_p = min_p
		self.repetition_penalty = repetition_penalty
		self.max_new = max_new
		self.speculative = speculative
		self.hide_think = hide_think

		# Lift compile-time entropy_max_concepts cap during interactive multi-turn inference.
		pt = getattr(model, "patcher", None)
		if pt is not None and hasattr(pt, "max_concepts"):
			pt.max_concepts = 0
		if hasattr(model, "cfg") and hasattr(model.cfg, "entropy_max_concepts"):
			model.cfg.entropy_max_concepts = 0
		if router_threshold is not None:
			self.set_router_threshold(router_threshold)

		self.cache = model.init_cache()
		self.messages: list[dict[str, str]] = []
		self.history_bytes: list[int] = []
		self.prev_ended_with_eot: bool = True
		self.last_stats: dict[str, float | int | bool] = {}

	def set_router_threshold(self, threshold: float) -> None:
		"""Control Ouro latent early-exit threshold (0.0 = full deep loops; >0 = adaptive early-exit)."""
		rt = getattr(getattr(self.model, "core", None), "router", None)
		if rt is not None and hasattr(rt, "threshold"):
			rt.threshold = float(threshold)
		if hasattr(self.model, "cfg") and hasattr(self.model.cfg, "router_threshold"):
			self.model.cfg.router_threshold = float(threshold)

	def _amp_ctx(self):
		if self.device.startswith("cuda") and self.dtype != torch.float32:
			return torch.autocast(device_type="cuda", dtype=self.dtype)
		return contextlib.nullcontext()

	def reset(self, system_prompt: str | None = None) -> None:
		if system_prompt is not None:
			self.system_prompt = system_prompt
		self.cache.reset()
		self.messages.clear()
		self.history_bytes.clear()
		self.prev_ended_with_eot = True
		self.last_stats.clear()

	def _rebuild_rolled_window(self, incoming: bytes, return_hidden: bool = False):
		"""When context approaches max_seq_len, roll window keeping system prompt + recent bytes."""
		max_len = self.model.cfg.max_seq_len
		sys_prefix = bytes([DOC_SEP_BYTE]) + (encode_turn("system", self.system_prompt) if self.system_prompt else b"")
		budget = max(1, max_len - len(sys_prefix) - len(incoming) - 64)
		tail = bytes(self.history_bytes[-budget:]) if budget > 0 else b""
		rebuilt = (sys_prefix + tail + incoming)[-max_len:]
		self.cache.reset()
		self.history_bytes = list(rebuilt)
		ctx = torch.tensor([self.history_bytes], dtype=torch.long, device=self.device)
		with self._amp_ctx():
			if return_hidden:
				logits, h_out = self.model.forward_cached(ctx, self.cache, return_hidden=True)
				return logits[:, -1].float(), h_out[:, -1:]
			return self.model.forward_cached(ctx, self.cache)[:, -1].float()

	def _commit_bytes(self, seq: list[int]) -> None:
		"""Commit deferred bytes into self.cache up to max_seq_len."""
		if not seq:
			return
		room = self.model.cfg.max_seq_len - self.cache.byte_pos
		if room <= 0:
			return
		take = seq[:room]
		t = torch.tensor([take], dtype=torch.long, device=self.device)
		with self._amp_ctx():
			self.model.forward_cached(t, self.cache)

	def _stream_speculative_turn(
		self,
		init_logits: Tensor,
		h_anchor: Tensor,
		limit: int,
		out_bytes: list[int],
		spec_stats: dict[str, int],
	) -> Iterator[tuple[int, bool]]:
		"""Lossless MTP self-speculative byte iterator preserving exact persistent KV-cache."""
		mtp_steps = self.model.decoder.mtp.mtp_steps
		max_len = self.model.cfg.max_seq_len
		keep = max(1, max_len // 2)
		byte_buf = torch.empty((1, 1), dtype=torch.long, device=self.device)

		b0 = int(sample_byte(
			init_logits,
			temperature=self.temperature, top_k=self.top_k, top_p=self.top_p,
			min_p=self.min_p, repetition_penalty=self.repetition_penalty, history=out_bytes,
		).item())
		if b0 == EOT_BYTE or b0 == DOC_SEP_BYTE:
			if self.cache.byte_pos < max_len:
				self.history_bytes.append(EOT_BYTE)
				self._commit_bytes([EOT_BYTE])
			yield b0, True
			return

		out_bytes.append(b0)
		self.history_bytes.append(b0)
		yield b0, False
		if len(out_bytes) >= limit:
			self._commit_bytes([b0])
			return

		pending: list[int] = [b0]

		while len(out_bytes) < limit:
			rem = limit - len(out_bytes)
			room = max_len - self.cache.byte_pos - len(pending)

			if room <= 0:
				# Commit prefix up to max_len, roll window identically to standard AR.
				if self.cache.byte_pos < max_len:
					take = max_len - self.cache.byte_pos
					if take < len(pending):
						self._commit_bytes(pending[:take])
					else:
						t_c = torch.tensor([pending], dtype=torch.long, device=self.device)
						with self._amp_ctx():
							v_l, _ = self.model.forward_cached(t_c, self.cache, return_hidden=True)
						spec_stats["forward_calls"] += 1
						b_next = int(sample_byte(
							v_l[:, -1].float(),
							temperature=self.temperature, top_k=self.top_k, top_p=self.top_p,
							min_p=self.min_p, repetition_penalty=self.repetition_penalty, history=out_bytes,
						).item())
						if b_next == EOT_BYTE or b_next == DOC_SEP_BYTE:
							yield b_next, True
							return
						out_bytes.append(b_next)
						self.history_bytes.append(b_next)
						yield b_next, False
						if len(out_bytes) >= limit:
							return
				self.cache.reset()
				win = torch.tensor([self.history_bytes[-keep:]], dtype=torch.long, device=self.device)
				with self._amp_ctx():
					v_l, v_h = self.model.forward_cached(win, self.cache, return_hidden=True)
				spec_stats["forward_calls"] += 1
				b_next = int(sample_byte(
					v_l[:, -1].float(),
					temperature=self.temperature, top_k=self.top_k, top_p=self.top_p,
					min_p=self.min_p, repetition_penalty=self.repetition_penalty, history=out_bytes,
				).item())
				if b_next == EOT_BYTE or b_next == DOC_SEP_BYTE:
					if self.cache.byte_pos < max_len:
						self.history_bytes.append(EOT_BYTE)
						self._commit_bytes([EOT_BYTE])
					yield b_next, True
					return
				out_bytes.append(b_next)
				self.history_bytes.append(b_next)
				yield b_next, False
				if len(out_bytes) >= limit:
					self._commit_bytes([b_next])
					return
				pending = [b_next]
				h_anchor = v_h[:, -1:]
				continue

			K = min(mtp_steps, rem, room)

			# 1. Draft K bytes with lightweight MTP transition head.
			draft_bytes: list[int] = []
			draft_probs: list[Tensor | None] = []
			h_cur = h_anchor
			cond_b = pending[-1]
			sim_hist = list(out_bytes) if self.repetition_penalty > 1.0 else None

			for k in range(K):
				byte_buf[0, 0] = cond_b
				with self._amp_ctx():
					d_logits, h_cur = self.model.draft_mtp_step(h_cur, byte_buf, k)
				d_logits = d_logits.float()
				if self.temperature <= 0:
					if self.repetition_penalty > 1.0 and sim_hist:
						d_logits = _apply_ngram_repetition_penalty(d_logits, sim_hist, self.repetition_penalty)
					d_b = int(d_logits.argmax(-1).item())
					q_k = None
				else:
					q_k = _filtered_probs(
						d_logits, temperature=self.temperature, top_k=self.top_k,
						top_p=self.top_p, min_p=self.min_p,
						repetition_penalty=self.repetition_penalty, history=sim_hist,
					)
					d_b = int(torch.multinomial(q_k, 1).item())
				draft_bytes.append(d_b)
				draft_probs.append(q_k)
				if sim_hist is not None:
					sim_hist.append(d_b)
				cond_b = d_b

			# 2. Verify all K drafts in ONE parallel forward_cached pass.
			snap = self.cache.snapshot()
			P = len(pending)
			inp = torch.tensor([pending + draft_bytes], dtype=torch.long, device=self.device)
			with self._amp_ctx():
				v_logits, v_hidden = self.model.forward_cached(inp, self.cache, return_hidden=True)
			spec_stats["forward_calls"] += 1
			spec_stats["total_drafts"] += K

			# 3. Exact lossless verification.
			rejected = False
			for j in range(K):
				t_logits = v_logits[:, P - 1 + j].float()
				d_b = draft_bytes[j]
				if self.temperature <= 0:
					if self.repetition_penalty > 1.0 and out_bytes:
						t_logits = _apply_ngram_repetition_penalty(t_logits, out_bytes, self.repetition_penalty)
					t_b = int(t_logits.argmax(-1).item())
					ok = (d_b == t_b)
					corr_b = t_b
				else:
					p_j = _filtered_probs(
						t_logits, temperature=self.temperature, top_k=self.top_k,
						top_p=self.top_p, min_p=self.min_p,
						repetition_penalty=self.repetition_penalty, history=out_bytes,
					)
					q_j = draft_probs[j]
					ratio = p_j[0, d_b] / q_j[0, d_b].clamp_min(1e-12)
					ok = bool((torch.rand((), device=self.device) < ratio.clamp_max(1.0)).item())
					if not ok:
						res = (p_j - q_j).clamp_min(0.0)
						res_sum = res.sum()
						dist = (res / res_sum) if res_sum.item() > 1e-12 else p_j
						corr_b = int(torch.multinomial(dist, 1).item())

				if ok:
					spec_stats["accepted_drafts"] += 1
					if d_b == EOT_BYTE or d_b == DOC_SEP_BYTE:
						# Roll back any speculated bytes past j and commit exact prefix + EOT.
						if j < K - 1 or d_b == DOC_SEP_BYTE:
							self.cache.restore(snap)
							self._commit_bytes(pending + draft_bytes[:j] + [EOT_BYTE])
						if self.cache.byte_pos <= max_len:
							self.history_bytes.append(EOT_BYTE)
						yield d_b, True
						return
					out_bytes.append(d_b)
					self.history_bytes.append(d_b)
					yield d_b, False
					if len(out_bytes) >= limit:
						if j < K - 1:
							self.cache.restore(snap)
							self._commit_bytes(pending + draft_bytes[: j + 1])
						return
				else:
					rejected = True
					self.cache.restore(snap)
					if corr_b == EOT_BYTE or corr_b == DOC_SEP_BYTE:
						self._commit_bytes(pending + draft_bytes[:j] + [EOT_BYTE])
						if self.cache.byte_pos <= max_len:
							self.history_bytes.append(EOT_BYTE)
						yield corr_b, True
						return
					out_bytes.append(corr_b)
					self.history_bytes.append(corr_b)
					yield corr_b, False
					if len(out_bytes) >= limit:
						self._commit_bytes(pending + draft_bytes[:j] + [corr_b])
						return
					h_anchor = v_hidden[:, P - 1 + j : P + j]
					pending = pending + draft_bytes[:j] + [corr_b]
					if len(pending) >= 16:
						self._commit_bytes(pending[:-1])
						pending = [pending[-1]]
					break

			if not rejected:
				b_bonus = int(sample_byte(
					v_logits[:, -1].float(),
					temperature=self.temperature, top_k=self.top_k, top_p=self.top_p,
					min_p=self.min_p, repetition_penalty=self.repetition_penalty, history=out_bytes,
				).item())
				if b_bonus == EOT_BYTE or b_bonus == DOC_SEP_BYTE:
					if self.cache.byte_pos < max_len:
						self.history_bytes.append(EOT_BYTE)
						self._commit_bytes([EOT_BYTE])
					yield b_bonus, True
					return
				out_bytes.append(b_bonus)
				self.history_bytes.append(b_bonus)
				yield b_bonus, False
				if len(out_bytes) >= limit:
					self._commit_bytes([b_bonus])
					return
				h_anchor = v_hidden[:, -1:]
				pending = [b_bonus]

	@torch.no_grad()
	def stream_reply(self, user_text: str, max_new: int | None = None) -> Iterator[str]:
		"""Send a user message and yield decoded UTF-8 assistant response chunks incrementally."""
		was_training = self.model.training
		self.model.eval()
		limit = self.max_new if max_new is None else max_new
		t0 = time.perf_counter()

		# Track Ouro latent loop depth executed during this turn.
		loops_log: list[int] = []
		core = getattr(self.model, "core", None)
		orig_core_fc = None
		if core is not None and hasattr(core, "forward_cached"):
			orig_core_fc = core.forward_cached
			def _tracked_fc(*a, **kw):
				res = orig_core_fc(*a, **kw)
				if hasattr(core, "_last_cached_loops"):
					loops_log.append(int(core._last_cached_loops))
				return res
			core.forward_cached = _tracked_fc

		try:
			is_first = (len(self.history_bytes) == 0)
			delta = format_incremental_user_turn(
				user_text,
				system_prompt=self.system_prompt,
				is_first_turn=is_first,
				prev_ended_with_eot=self.prev_ended_with_eot,
			)
			max_len = self.model.cfg.max_seq_len
			use_spec = self.speculative and _has_mtp(self.model)

			if self.cache.byte_pos + len(delta) >= max_len:
				if use_spec:
					logits, h_anchor = self._rebuild_rolled_window(delta, return_hidden=True)
				else:
					logits = self._rebuild_rolled_window(delta, return_hidden=False)
					h_anchor = None
			else:
				self.history_bytes.extend(delta)
				ctx = torch.tensor([list(delta)], dtype=torch.long, device=self.device)
				with self._amp_ctx():
					if use_spec:
						l_all, h_all = self.model.forward_cached(ctx, self.cache, return_hidden=True)
						logits, h_anchor = l_all[:, -1].float(), h_all[:, -1:]
					else:
						logits = self.model.forward_cached(ctx, self.cache)[:, -1].float()
						h_anchor = None

			decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
			think_filter = _ThinkStreamFilter(hide=self.hide_think)
			out_bytes: list[int] = []
			hit_eot = False
			spec_stats = {"forward_calls": 1, "accepted_drafts": 0, "total_drafts": 0}

			if use_spec and h_anchor is not None:
				for b, is_stop in self._stream_speculative_turn(logits, h_anchor, limit, out_bytes, spec_stats):
					if is_stop:
						hit_eot = True
						break
					chunk = decoder.decode(bytes([b]), final=False)
					if chunk:
						vis = think_filter.feed(chunk)
						if vis:
							yield vis
			else:
				for step in range(limit):
					nxt = sample_byte(
						logits,
						temperature=self.temperature,
						top_k=self.top_k,
						top_p=self.top_p,
						min_p=self.min_p,
						repetition_penalty=self.repetition_penalty,
						history=out_bytes,
					)
					b = int(nxt.item())

					# Feed byte (including EOT) into cache so subsequent turns stay byte-exact!
					if b == EOT_BYTE or b == DOC_SEP_BYTE:
						hit_eot = True
						if self.cache.byte_pos < max_len:
							self.history_bytes.append(EOT_BYTE)
							eot_t = torch.tensor([[EOT_BYTE]], dtype=torch.long, device=self.device)
							with self._amp_ctx():
								self.model.forward_cached(eot_t, self.cache)
						break

					out_bytes.append(b)
					self.history_bytes.append(b)
					chunk = decoder.decode(bytes([b]), final=False)
					if chunk:
						vis = think_filter.feed(chunk)
						if vis:
							yield vis

					if step + 1 == limit:
						if self.cache.byte_pos < max_len:
							with self._amp_ctx():
								self.model.forward_cached(nxt, self.cache)
						break
					if self.cache.byte_pos >= max_len:
						keep = max(1, max_len // 2)
						self.cache.reset()
						win = torch.tensor([self.history_bytes[-keep:]], dtype=torch.long, device=self.device)
						with self._amp_ctx():
							logits = self.model.forward_cached(win, self.cache)[:, -1].float()
					else:
						with self._amp_ctx():
							logits = self.model.forward_cached(nxt, self.cache)[:, -1].float()

			tail = decoder.decode(b"", final=True)
			if tail:
				vis = think_filter.feed(tail)
				if vis:
					yield vis
			rem = think_filter.flush()
			if rem:
				yield rem

			self.prev_ended_with_eot = hit_eot
			reply_str = bytes(out_bytes).decode("utf-8", errors="replace")
			self.messages.append({"role": "user", "content": user_text})
			self.messages.append({"role": "assistant", "content": reply_str})
			dt = max(time.perf_counter() - t0, 1e-9)
			avg_loops = (sum(loops_log) / len(loops_log)) if loops_log else 0.0
			self.last_stats = {
				"bytes_generated": len(out_bytes),
				"elapsed_s": dt,
				"bytes_per_s": len(out_bytes) / dt,
				"ctx_bytes": self.cache.byte_pos,
				"max_seq_len": max_len,
				"turns": len(self.messages) // 2,
				"hit_eot": hit_eot,
				"avg_loops": avg_loops,
				"saw_think": think_filter.saw_think or ("<think>" in reply_str),
				"speculative": use_spec,
				"spec_bytes_per_step": (len(out_bytes) / max(spec_stats["forward_calls"], 1)) if use_spec else 1.0,
				"spec_draft_acc": (spec_stats["accepted_drafts"] / max(spec_stats["total_drafts"], 1)) if use_spec else 0.0,
			}
		finally:
			if orig_core_fc is not None:
				core.forward_cached = orig_core_fc
			self.model.train(was_training)

	def chat(self, user_text: str, max_new: int | None = None) -> str:
		"""Non-streaming convenience wrapper returning the full assistant reply string."""
		return "".join(self.stream_reply(user_text, max_new=max_new))


def main():
	import argparse
	from safetensors.torch import load_model
	from .config import load_config
	from .model import build_model, count_active_params, count_pkm_params

	ap = argparse.ArgumentParser(description="Interactive multi-turn LUMEN Chatbot CLI")
	ap.add_argument("config", help="TOML config path")
	ap.add_argument("checkpoint", help="safetensors model checkpoint path")
	ap.add_argument("--system", default="You are LUMEN, a helpful and concise AI assistant.")
	ap.add_argument("--temperature", type=float, default=0.7)
	ap.add_argument("--top-k", type=int, default=50)
	ap.add_argument("--top-p", type=float, default=0.9)
	ap.add_argument("--min-p", type=float, default=0.05)
	ap.add_argument("--rep-penalty", type=float, default=1.15)
	ap.add_argument("--max-new", type=int, default=512)
	ap.add_argument("--no-spec", action="store_true", help="Disable lossless MTP self-speculative decoding")
	ap.add_argument("--router-threshold", type=float, default=None, help="Ouro latent halting threshold (0=full depth)")
	ap.add_argument("--hide-think", action="store_true", help="Hide <think>...</think> scratchpad in displayed output")
	ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
	ap.add_argument("--oneshot", type=str, default=None, help="Run a single prompt non-interactively and exit")
	args = ap.parse_args()

	device = "cuda" if torch.cuda.is_available() else "cpu"
	dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
	if device == "cpu" and dtype != torch.float32:
		dtype = torch.float32

	cfg = load_config(args.config).model
	model = build_model(cfg).to(device).eval()
	load_model(model, args.checkpoint, strict=True)

	session = ChatSession(
		model, device=device, dtype=dtype,
		system_prompt=args.system,
		temperature=args.temperature, top_k=args.top_k,
		top_p=args.top_p, min_p=args.min_p,
		repetition_penalty=args.rep_penalty,
		max_new=args.max_new,
		speculative=not args.no_spec,
		router_threshold=args.router_threshold,
		hide_think=args.hide_think,
	)

	def _fmt_stats(st: dict) -> str:
		extra = ""
		if st.get("speculative"):
			extra += f" | spec {st['spec_bytes_per_step']:.2f} B/step"
		if st.get("avg_loops", 0.0) > 0:
			extra += f" | loops {st['avg_loops']:.1f}"
		return (
			f"[{st['bytes_generated']} B | {st['bytes_per_s']:.1f} B/s"
			f"{extra} | ctx {st['ctx_bytes']}/{st['max_seq_len']} B | eot={st['hit_eot']}]"
		)

	if args.oneshot is not None:
		for chunk in session.stream_reply(args.oneshot):
			sys.stdout.write(chunk)
			sys.stdout.flush()
		print()
		print(_fmt_stats(session.last_stats))
		return

	has_lp = getattr(getattr(model, "core", None), "latent_predictor", None) is not None
	print(
		f"LUMEN Chat ready on {device} "
		f"(active={count_active_params(model)/1e6:.1f}M, static={count_pkm_params(model)/1e6:.1f}M, "
		f"max_ctx={cfg.max_seq_len} B, spec={not args.no_spec and _has_mtp(model)}, latent_pred={has_lp})"
	)
	print("Commands: /reset, /system <prompt>, /depth <thr>, /think on|off, /stats, /help, /quit\n")

	while True:
		try:
			user_in = input("You> ").strip()
		except (EOFError, KeyboardInterrupt):
			print()
			break
		if not user_in:
			continue
		if user_in in ("/quit", "/exit"):
			break
		if user_in == "/help":
			print("Commands: /reset | /system <prompt> | /depth <0.0..0.9> | /think show|hide | /stats | /quit")
			continue
		if user_in == "/reset":
			session.reset()
			print("[session reset]")
			continue
		if user_in.startswith("/system "):
			session.reset(system_prompt=user_in[len("/system "):].strip())
			print("[system prompt updated & session reset]")
			continue
		if user_in.startswith("/depth "):
			try:
				thr = float(user_in[len("/depth "):].strip())
				session.set_router_threshold(thr)
				print(f"[router_threshold set to {thr:.2f}]")
			except ValueError:
				print("[usage: /depth 0.0 (full depth) or 0.5 (early exit)]")
			continue
		if user_in.startswith("/think "):
			mode = user_in[len("/think "):].strip().lower()
			if mode in ("show", "on"):
				session.hide_think = False
				print("[<think> blocks visible]")
			elif mode in ("hide", "off"):
				session.hide_think = True
				print("[<think> blocks hidden]")
			else:
				print("[usage: /think show | hide]")
			continue
		if user_in == "/stats":
			print(f"[stats] {session.last_stats or 'no turns yet'}")
			continue

		sys.stdout.write("LUMEN> ")
		sys.stdout.flush()
		for chunk in session.stream_reply(user_in):
			sys.stdout.write(chunk)
			sys.stdout.flush()
		print()
		print("  " + _fmt_stats(session.last_stats))


if __name__ == "__main__":
	main()
