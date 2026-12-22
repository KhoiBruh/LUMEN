"""Automated Chatbot Evaluation Suite:
  1. Factual Knowledge Probe (raw completion + chat format -> compares Pretrain vs Knowledge-Fill vs SFT)
  2. Multi-Turn Conversational Memory Probe (measures memory_gain_bpb across chat turns)
  3. Live Multi-Turn Chat Sanity & Speed (EOT stop rate, decode B/s, qualitative transcripts)

Usage:
    python -m lumen.chat_eval \
        --models base:configs/lumen_40m_ouro.toml:runs/lumen_40m_ouro/model.safetensors \
                 sft:configs/lumen_40m_ouro_sft_think.toml:runs/lumen_40m_ouro_sft_think/model.safetensors \
        --out runs/chat_eval
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_model

from .benchmark import _parse_model_spec, _score_batch_continuations, unlock_concepts_for_eval
from .chat import ChatSession
from .chat_format import format_prompt
from .config import load_config
from .model import bpb, build_model, count_active_params, count_pkm_params

# (question, raw_completion_prefix, expected_answer)
FACTUAL_PROBES: list[tuple[str, str, str]] = [
	("What is the capital of France?", "The capital of France is ", "Paris"),
	("What is the capital of Japan?", "The capital of Japan is ", "Tokyo"),
	("What is the capital of Germany?", "The capital of Germany is ", "Berlin"),
	("What is the capital of Italy?", "The capital of Italy is ", "Rome"),
	("What is the chemical symbol for water?", "The chemical formula for water is ", "H2O"),
	("What is the chemical symbol for gold?", "The chemical symbol for gold is ", "Au"),
	("What planet is known as the Red Planet?", "The planet known as the Red Planet is ", "Mars"),
	("What is the largest planet in our solar system?", "The largest planet in the solar system is ", "Jupiter"),
	("Who wrote Romeo and Juliet?", "Romeo and Juliet was written by William ", "Shakespeare"),
	("Who developed the theory of relativity?", "The theory of relativity was developed by Albert ", "Einstein"),
	("What gas do plants absorb during photosynthesis?", "During photosynthesis, plants absorb carbon ", "dioxide"),
	("How many continents are there on Earth?", "The number of continents on Earth is ", "seven"),
	("What is the boiling point of water in Celsius?", "Water boils at a temperature of ", "100"),
	("What organ pumps blood through the human body?", "The organ that pumps blood through the human body is the ", "heart"),
	("What is the largest ocean on Earth?", "The largest ocean on Earth is the ", "Pacific"),
	("Who painted the Mona Lisa?", "The Mona Lisa was painted by Leonardo da ", "Vinci"),
	("In what year did humans first land on the Moon?", "Humans first landed on the Moon in ", "1969"),
	("What programming language uses indentation for code blocks and is named after Monty Python?", "The programming language named after Monty Python is ", "Python"),
	("What force keeps planets in orbit around the Sun?", "The force that keeps planets in orbit around the Sun is ", "gravity"),
	("What is the smallest prime number?", "The smallest prime number is ", "2"),
]

# Multi-turn memory probes: (fact_turn_1, filler_turns, recall_question, answer_prefix, expected_answer)
MEMORY_PROBES: list[tuple[str, list[tuple[str, str]], str, str, str]] = [
	(
		"Hi! My name is Elena and I live in Seattle.",
		[
			("What is 2 + 2?", "2 + 2 equals 4."),
			("Name a primary color.", "Blue is a primary color."),
		],
		"Can you remind me what city I live in?",
		"You live in ",
		"Seattle",
	),
	(
		"Remember that my project codename is Falcon.",
		[
			("Tell me one fact about trees.", "Trees produce oxygen through photosynthesis."),
			("How many days are in a week?", "There are seven days in a week."),
		],
		"What was my project codename?",
		"Your project codename is ",
		"Falcon",
	),
	(
		"My favorite fruit is mango and I have a cat named Milo.",
		[
			("What season comes after winter?", "Spring comes after winter."),
			("What color is the sky on a clear day?", "The sky is blue on a clear day."),
		],
		"What is the name of my cat?",
		"Your cat is named ",
		"Milo",
	),
	(
		"For this session, my verification code is 7394.",
		[
			("What is the opposite of hot?", "The opposite of hot is cold."),
			("Name an ocean.", "The Atlantic Ocean is a major ocean."),
		],
		"Please repeat my verification code.",
		"Your verification code is ",
		"7394",
	),
	(
		"I work as a marine biologist studying coral reefs.",
		[
			("How many hours are in a day?", "There are 24 hours in a day."),
			("Name a musical instrument.", "The piano is a musical instrument."),
		],
		"What is my profession?",
		"You work as a ",
		"marine biologist",
	),
	(
		"My birthday is on October 14.",
		[
			("What is the capital of Spain?", "The capital of Spain is Madrid."),
			("Name a planet.", "Saturn is a planet with rings."),
		],
		"When is my birthday?",
		"Your birthday is on ",
		"October 14",
	),
]

LIVE_CHAT_SCRIPTS: list[tuple[str, list[str]]] = [
	("greeting_and_followup", [
		"Hello! Introduce yourself in one short sentence.",
		"Can you give me 3 simple study tips?",
	]),
	("memory_chat", [
		"Hi, my name is Alex and I am learning Python.",
		"What is my name and what am I learning?",
	]),
]


@torch.no_grad()
def eval_factual_probe(model, device: str, amp_ctx) -> dict:
	"""Measure factual knowledge recall in both raw completion and chat-template formats."""
	raw_pairs = [(b"\x00" + pref.encode("utf-8"), ans.encode("utf-8")) for _, pref, ans in FACTUAL_PROBES]
	chat_pairs = [
		(
			format_prompt([{"role": "user", "content": q}], add_generation_prompt=True) + pref.encode("utf-8"),
			ans.encode("utf-8"),
		)
		for q, pref, ans in FACTUAL_PROBES
	]

	with unlock_concepts_for_eval(model):
		raw_sc = _score_batch_continuations(model, raw_pairs, device, amp_ctx, batch_size=8)
		chat_sc = _score_batch_continuations(model, chat_pairs, device, amp_ctx, batch_size=8)

	def _agg(scores):
		tot_nats = sum(s[0] for s in scores)
		tot_bytes = sum(s[1] for s in scores)
		return {
			"bpb": bpb(tot_nats / max(tot_bytes, 1)),
			"first_byte_acc": sum(1 for s in scores if s[2]) / max(len(scores), 1),
			"exact_acc": sum(1 for s in scores if s[3]) / max(len(scores), 1),
			"n": len(scores),
		}

	return {"raw_completion": _agg(raw_sc), "chat_format": _agg(chat_sc)}


@torch.no_grad()
def eval_multiturn_memory_probe(model, device: str, amp_ctx) -> dict:
	"""Compare answer BPB WITH vs WITHOUT the Turn-1 fact across multi-turn chat."""
	with_pairs = []
	ctrl_pairs = []
	for fact_msg, fillers, recall_q, ans_pref, ans in MEMORY_PROBES:
		msgs_with = [{"role": "user", "content": fact_msg}, {"role": "assistant", "content": "Got it, I will remember that."}]
		msgs_ctrl = [{"role": "user", "content": "Hello!"}, {"role": "assistant", "content": "Hello! How can I help?"}]
		for u, a in fillers:
			msgs_with.extend([{"role": "user", "content": u}, {"role": "assistant", "content": a}])
			msgs_ctrl.extend([{"role": "user", "content": u}, {"role": "assistant", "content": a}])
		msgs_with.append({"role": "user", "content": recall_q})
		msgs_ctrl.append({"role": "user", "content": recall_q})

		p_with = format_prompt(msgs_with, add_generation_prompt=True) + ans_pref.encode("utf-8")
		p_ctrl = format_prompt(msgs_ctrl, add_generation_prompt=True) + ans_pref.encode("utf-8")
		with_pairs.append((p_with, ans.encode("utf-8")))
		ctrl_pairs.append((p_ctrl, ans.encode("utf-8")))

	with unlock_concepts_for_eval(model):
		sc_w = _score_batch_continuations(model, with_pairs, device, amp_ctx, batch_size=4)
		sc_c = _score_batch_continuations(model, ctrl_pairs, device, amp_ctx, batch_size=4)

	w_bpb = bpb(sum(s[0] for s in sc_w) / max(sum(s[1] for s in sc_w), 1))
	c_bpb = bpb(sum(s[0] for s in sc_c) / max(sum(s[1] for s in sc_c), 1))
	return {
		"with_fact_bpb": w_bpb,
		"control_bpb": c_bpb,
		"memory_gain_bpb": c_bpb - w_bpb,
		"first_byte_acc": sum(1 for s in sc_w if s[2]) / max(len(sc_w), 1),
		"exact_acc": sum(1 for s in sc_w if s[3]) / max(len(sc_w), 1),
		"n": len(sc_w),
	}


@torch.no_grad()
def eval_live_chat(model, device: str, dtype: torch.dtype, max_new: int = 128) -> dict:
	"""Run live multi-turn ChatSession scripts and collect transcripts, EOT rate, and decode speed."""
	transcripts = {}
	eot_hits = 0
	total_turns = 0
	total_bytes = 0
	total_sec = 0.0

	for name, turns in LIVE_CHAT_SCRIPTS:
		session = ChatSession(
			model, device=device, dtype=dtype,
			temperature=0.7, top_p=0.9, min_p=0.05, repetition_penalty=1.15, max_new=max_new,
		)
		torch.manual_seed(42)
		log = []
		for u in turns:
			reply = session.chat(u, max_new=max_new)
			st = session.last_stats
			log.append({"user": u, "assistant": reply, "hit_eot": st["hit_eot"], "bytes": st["bytes_generated"]})
			total_turns += 1
			eot_hits += int(bool(st["hit_eot"]))
			total_bytes += int(st["bytes_generated"])
			total_sec += float(st["elapsed_s"])
		transcripts[name] = log

	return {
		"eot_rate": eot_hits / max(total_turns, 1),
		"avg_decode_B_s": total_bytes / max(total_sec, 1e-9),
		"transcripts": transcripts,
	}


def render_chat_report(results: list[dict]) -> str:
	lines = ["# LUMEN Chatbot Evaluation Report\n"]
	lines.append("## 1. Factual Knowledge (PKM) & Multi-Turn Memory Summary\n")
	lines.append(
		"| Model | Active / PKM | Raw Fact BPB ↓ | Raw Exact ↑ | Chat Fact BPB ↓ | "
		"Chat Mem BPB ↓ (Gain ↑) | Mem Exact ↑ | Live EOT Rate | Decode B/s |"
	)
	lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
	for r in results:
		f_raw = r["factual"]["raw_completion"]
		f_chat = r["factual"]["chat_format"]
		mem = r["multiturn_memory"]
		live = r["live_chat"]
		lines.append(
			f"| **{r['name']}** | {r['active_params']/1e6:.1f}M / {r['pkm_params']/1e6:.1f}M "
			f"| {f_raw['bpb']:.3f} | {f_raw['exact_acc']*100:.1f}% | {f_chat['bpb']:.3f} "
			f"| {mem['with_fact_bpb']:.3f} ({mem['memory_gain_bpb']:+.3f}) | {mem['exact_acc']*100:.1f}% "
			f"| {live['eot_rate']*100:.0f}% | {live['avg_decode_B_s']:.1f} |"
		)

	lines.append("\n## 2. Live Multi-Turn Chat Transcripts\n")
	for r in results:
		lines.append(f"### {r['name']}\n")
		for script_name, turns in r["live_chat"]["transcripts"].items():
			lines.append(f"**Script `{script_name}`:**")
			lines.append("```text")
			for t in turns:
				lines.append(f"User: {t['user']}")
				lines.append(f"LUMEN: {t['assistant']}  [eot={t['hit_eot']}, {t['bytes']} B]")
			lines.append("```\n")
	return "\n".join(lines) + "\n"


def main():
	ap = argparse.ArgumentParser(description="Automated LUMEN Chatbot Evaluation Suite")
	ap.add_argument("--models", nargs="+", required=True, help="List of name:config[:ckpt]")
	ap.add_argument("--out", default="runs/chat_eval")
	ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
	ap.add_argument("--max-new", type=int, default=128)
	args = ap.parse_args()

	device = "cuda" if torch.cuda.is_available() else "cpu"
	dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
	if device == "cpu" and dtype != torch.float32:
		dtype = torch.float32

	def amp_ctx():
		return torch.autocast(device_type=device, dtype=dtype, enabled=dtype != torch.float32)

	out_dir = Path(args.out)
	out_dir.mkdir(parents=True, exist_ok=True)

	all_results = []
	for spec in args.models:
		name, cfg_p, ckpt_p, _ = _parse_model_spec(spec)
		print(f"\n=== Chat Eval: {name} ({cfg_p}) ===")
		cfg = load_config(cfg_p).model
		if ckpt_p is None and cfg.patcher == "entropy" and cfg.entropy_model_ckpt and not Path(cfg.entropy_model_ckpt).exists():
			cfg.entropy_model_ckpt = ""
		model = build_model(cfg).to(device).eval()
		if ckpt_p is not None:
			load_model(model, str(ckpt_p), strict=True)
			print(f"  loaded checkpoint: {ckpt_p}")

		res = {
			"name": name,
			"config": str(cfg_p),
			"checkpoint": str(ckpt_p) if ckpt_p else None,
			"active_params": count_active_params(model),
			"pkm_params": count_pkm_params(model),
			"factual": eval_factual_probe(model, device, amp_ctx),
			"multiturn_memory": eval_multiturn_memory_probe(model, device, amp_ctx),
			"live_chat": eval_live_chat(model, device, dtype, max_new=args.max_new),
		}
		print(
			f"  factual raw_bpb={res['factual']['raw_completion']['bpb']:.3f} "
			f"chat_bpb={res['factual']['chat_format']['bpb']:.3f} | "
			f"mem_gain={res['multiturn_memory']['memory_gain_bpb']:+.3f} | "
			f"live_eot={res['live_chat']['eot_rate']*100:.0f}% ({res['live_chat']['avg_decode_B_s']:.1f} B/s)"
		)
		all_results.append(res)

	(out_dir / "results.json").write_text(json.dumps(all_results, indent=2))
	md = render_chat_report(all_results)
	(out_dir / "report.md").write_text(md)
	print(f"\nSaved chat eval report -> {out_dir / 'report.md'}")


if __name__ == "__main__":
	main()
