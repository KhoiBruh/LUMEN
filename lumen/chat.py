"""Interactive multi-turn Chat CLI & reusable ChatSession with persistent KV-cache + Fast Weights.

Usage:
    python -m lumen.chat configs/lumen_40m_ouro_sft_think.toml runs/lumen_40m_ouro_sft_think/model.safetensors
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
	format_incremental_user_turn
)
from .generate import sample_byte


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

		# Lift compile-time entropy_max_concepts cap during interactive multi-turn inference.
		pt = getattr(model, "patcher", None)
		if pt is not None and hasattr(pt, "max_concepts"):
			pt.max_concepts = 0
		if hasattr(model, "cfg") and hasattr(model.cfg, "entropy_max_concepts"):
			model.cfg.entropy_max_concepts = 0

		self.cache = model.init_cache()
		self.messages: list[dict[str, str]] = []
		self.history_bytes: list[int] = []
		self.prev_ended_with_eot: bool = True
		self.last_stats: dict[str, float | int | bool] = {}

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

	def _rebuild_rolled_window(self, incoming: bytes) -> Tensor:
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
			return self.model.forward_cached(ctx, self.cache)[:, -1].float()

	@torch.no_grad()
	def stream_reply(self, user_text: str, max_new: int | None = None) -> Iterator[str]:
		"""Send a user message and yield decoded UTF-8 assistant response chunks incrementally."""
		was_training = self.model.training
		self.model.eval()
		limit = self.max_new if max_new is None else max_new
		t0 = time.perf_counter()

		try:
			is_first = (len(self.history_bytes) == 0)
			delta = format_incremental_user_turn(
				user_text,
				system_prompt=self.system_prompt,
				is_first_turn=is_first,
				prev_ended_with_eot=self.prev_ended_with_eot,
			)
			max_len = self.model.cfg.max_seq_len
			if self.cache.byte_pos + len(delta) >= max_len:
				logits = self._rebuild_rolled_window(delta)
			else:
				self.history_bytes.extend(delta)
				ctx = torch.tensor([list(delta)], dtype=torch.long, device=self.device)
				with self._amp_ctx():
					logits = self.model.forward_cached(ctx, self.cache)[:, -1].float()

			decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
			out_bytes: list[int] = []
			hit_eot = False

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
					yield chunk

				if step + 1 == limit:
					break
				if self.cache.byte_pos >= max_len:
					# Roll mid-generation if context hits max_seq_len.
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
				yield tail

			self.prev_ended_with_eot = hit_eot
			reply_str = bytes(out_bytes).decode("utf-8", errors="replace")
			self.messages.append({"role": "user", "content": user_text})
			self.messages.append({"role": "assistant", "content": reply_str})
			dt = max(time.perf_counter() - t0, 1e-9)
			self.last_stats = {
				"bytes_generated": len(out_bytes),
				"elapsed_s": dt,
				"bytes_per_s": len(out_bytes) / dt,
				"ctx_bytes": self.cache.byte_pos,
				"max_seq_len": max_len,
				"turns": len(self.messages) // 2,
				"hit_eot": hit_eot,
			}
		finally:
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
	)

	if args.oneshot is not None:
		for chunk in session.stream_reply(args.oneshot):
			sys.stdout.write(chunk)
			sys.stdout.flush()
		print()
		st = session.last_stats
		print(f"[{st['bytes_generated']} B in {st['elapsed_s']:.2f}s = {st['bytes_per_s']:.1f} B/s | ctx {st['ctx_bytes']}/{st['max_seq_len']} B | eot={st['hit_eot']}]")
		return

	print(
		f"LUMEN Chat ready on {device} "
		f"(active={count_active_params(model)/1e6:.1f}M, static={count_pkm_params(model)/1e6:.1f}M, max_ctx={cfg.max_seq_len} B)"
	)
	print("Commands: /reset, /system <prompt>, /stats, /help, /quit\n")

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
			print("Commands: /reset | /system <new system prompt> | /stats | /quit")
			continue
		if user_in == "/reset":
			session.reset()
			print("[session reset]")
			continue
		if user_in.startswith("/system "):
			session.reset(system_prompt=user_in[len("/system "):].strip())
			print("[system prompt updated & session reset]")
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
		st = session.last_stats
		print(f"  [{st['bytes_generated']} B | {st['bytes_per_s']:.1f} B/s | ctx {st['ctx_bytes']}/{st['max_seq_len']} B | eot={st['hit_eot']}]")


if __name__ == "__main__":
	main()
