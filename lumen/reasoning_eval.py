"""Synthetic multi-step reasoning dataset generator & exact-match evaluator for <think>...</think> SFT.

Usage:
    # 1. Generate train_think.jsonl, train_nothink.jsonl, and held-out test.jsonl
    python -m lumen.reasoning_eval generate --out-dir data/reasoning_sft --n-train 30000 --n-test 250

    # 2. Evaluate a trained checkpoint on held-out test.jsonl
    python -m lumen.reasoning_eval eval \
        --config configs/lumen_40m_ouro_sft_think.toml \
        --ckpt runs/lumen_40m_ouro_sft_think/model.safetensors \
        --test data/reasoning_sft/test.jsonl \
        --threshold 0.50 --speculative
"""
from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import torch
from torch import cuda
from safetensors.torch import load_model

from .chat_format import EOT_BYTE, format_prompt
from .config import load_config
from .generate import generate
from .model import build_model

NAMES = [
	"Maya", "Liam", "Noah", "Emma", "Sophia", "Lucas", "Mia", "Ethan",
	"Ava", "Oliver", "Chloe", "Leo", "Zoe", "Owen", "Nora", "Eli",
]
ITEMS = ["apples", "books", "marbles", "stickers", "pencils", "coins", "cards", "pears"]


def _gen_arith(rng: random.Random) -> tuple[str, str, str]:
	a, b = rng.randint(10, 89), rng.randint(10, 89)
	c = rng.randint(2, 9)
	d = rng.randint(10, 79)
	op1 = rng.choice(["+", "-"])
	if op1 == "-" and a < b:
		a, b = b, a
	s1 = a + b if op1 == "+" else a - b
	s2 = s1 * c
	op3 = rng.choice(["+", "-"])
	if op3 == "-" and s2 < d:
		op3 = "+"
	ans = s2 + d if op3 == "+" else s2 - d
	q = f"Compute: ({a} {op1} {b}) * {c} {op3} {d}"
	think = (
		f"Step 1: {a} {op1} {b} = {s1}\n"
		f"Step 2: {s1} * {c} = {s2}\n"
		f"Step 3: {s2} {op3} {d} = {ans}"
	)
	return q, think, str(ans)


def _gen_word(rng: random.Random) -> tuple[str, str, str]:
	name = rng.choice(NAMES)
	item = rng.choice(ITEMS)
	init = rng.randint(12, 60)
	boxes = rng.randint(2, 7)
	per_box = rng.randint(4, 15)
	bought = boxes * per_box
	after_buy = init + bought
	give = rng.randint(5, min(40, after_buy - 1))
	ans = after_buy - give
	q = (
		f"{name} has {init} {item}. {name} buys {boxes} boxes with {per_box} {item} each, "
		f"then gives away {give} {item}. How many {item} does {name} have left?"
	)
	think = (
		f"Start: {init}\n"
		f"Bought: {boxes} * {per_box} = {bought}\n"
		f"Total: {init} + {bought} = {after_buy}\n"
		f"Left: {after_buy} - {give} = {ans}"
	)
	return q, think, str(ans)


def _gen_vars(rng: random.Random) -> tuple[str, str, str]:
	a0, b0 = rng.randint(5, 40), rng.randint(5, 40)
	k1 = rng.randint(2, 15)
	k2 = rng.randint(2, 5)
	a1 = a0 + b0
	b1 = a1 - k1
	a2 = b1 * k2
	q = f"Start with a = {a0}, b = {b0}. Set a = a + b. Set b = a - {k1}. Set a = b * {k2}. What is a?"
	think = (
		f"Initial: a = {a0}, b = {b0}\n"
		f"a = {a0} + {b0} = {a1}\n"
		f"b = {a1} - {k1} = {b1}\n"
		f"a = {b1} * {k2} = {a2}"
	)
	return q, think, str(a2)


def _gen_logic(rng: random.Random) -> tuple[str, str, str]:
	p = rng.sample(NAMES, 4)  # order p[0] > p[1] > p[2] > p[3]
	attr_hi, attr_lo = rng.choice([
		("taller", "shorter"), ("older", "younger"), ("faster", "slower"), ("heavier", "lighter"),
	])
	facts = [
		(f"{p[1]} is {attr_hi} than {p[2]}.", f"{p[1]} > {p[2]}"),
		(f"{p[0]} is {attr_hi} than {p[1]}.", f"{p[0]} > {p[1]}"),
		(f"{p[3]} is {attr_lo} than {p[2]}.", f"{p[2]} > {p[3]}"),
	]
	rng.shuffle(facts)
	ask_top = rng.choice([True, False])
	superlative = f"{attr_hi[:-2]}est" if attr_hi.endswith("er") else attr_hi
	if attr_hi == "heavier":
		superlative_hi, superlative_lo = "heaviest", "lightest"
	else:
		superlative_hi = attr_hi[:-2] + "est"
		superlative_lo = attr_lo[:-2] + "est"
	target_word = superlative_hi if ask_top else superlative_lo
	ans = p[0] if ask_top else p[3]
	q = " ".join(f[0] for f in facts) + f" Who is the {target_word}?"
	think = (
		f"Relations: {facts[0][1]}; {facts[1][1]}; {facts[2][1]}\n"
		f"Order: {p[0]} > {p[1]} > {p[2]} > {p[3]}\n"
		f"{target_word.capitalize()}: {ans}"
	)
	return q, think, ans


def _gen_add3(rng: random.Random) -> tuple[str, str, str]:
	a = rng.randint(100, 899)
	b = rng.randint(100, 899)
	a0, a1, a2 = a % 10, (a // 10) % 10, a // 100
	b0, b1, b2 = b % 10, (b // 10) % 10, b // 100
	s0 = a0 + b0
	d0, c0 = s0 % 10, s0 // 10
	s1 = a1 + b1 + c0
	d1, c1 = s1 % 10, s1 // 10
	s2 = a2 + b2 + c1
	ans = a + b
	q = f"Add {a} + {b}"
	think = (
		f"Ones: {a0} + {b0} = {s0} (digit {d0}, carry {c0})\n"
		f"Tens: {a1} + {b1} + {c0} = {s1} (digit {d1}, carry {c1})\n"
		f"Hundreds: {a2} + {b2} + {c1} = {s2}\n"
		f"Result: {ans}"
	)
	return q, think, str(ans)


TASKS = [
	("arith", _gen_arith),
	("word", _gen_word),
	("vars", _gen_vars),
	("logic", _gen_logic),
	("add3", _gen_add3),
]


def generate_datasets(out_dir: str | Path, n_train: int = 30000, n_test: int = 250, seed: int = 42):
	out = Path(out_dir)
	out.mkdir(parents=True, exist_ok=True)
	rng_tr = random.Random(seed)
	rng_te = random.Random(seed + 10_000_000)

	seen_test: set[str] = set()
	test_rows = []
	for i in range(n_test):
		tname, fn = TASKS[i % len(TASKS)]
		for _ in range(20):
			q, think, ans = fn(rng_te)
			if q not in seen_test:
				seen_test.add(q)
				break
		test_rows.append({"task": tname, "question": q, "think": think, "answer": ans})

	with open(out / "test.jsonl", "w", encoding="utf-8") as f:
		for r in test_rows:
			f.write(json.dumps(r) + "\n")

	with open(out / "train_think.jsonl", "w", encoding="utf-8") as ft, \
		open(out / "train_nothink.jsonl", "w", encoding="utf-8") as fn_out:
		for i in range(n_train):
			tname, fn = TASKS[i % len(TASKS)]
			for _ in range(20):
				q, think, ans = fn(rng_tr)
				if q not in seen_test:
					break
			msg_think = [
				{"role": "user", "content": q},
				{"role": "assistant", "content": f"<think>\n{think}\n</think>\n{ans}"},
			]
			msg_nothink = [
				{"role": "user", "content": q},
				{"role": "assistant", "content": ans},
			]
			ft.write(json.dumps({"messages": msg_think}) + "\n")
			fn_out.write(json.dumps({"messages": msg_nothink}) + "\n")

	print(f"Generated {n_train} train (think & nothink) + {n_test} held-out test -> {out}")


def extract_answer(text: str) -> str:
	if "</think>" in text:
		tail = text.split("</think>", 1)[1].strip()
	else:
		tail = text.strip()
	if not tail:
		return ""
	first_line = tail.splitlines()[0].strip()
	return first_line.rstrip(".")


@torch.no_grad()
def evaluate_checkpoint(
	config_path: str,
	ckpt_path: str,
	test_path: str,
	threshold: float = 0.0,
	speculative: bool = True,
	max_new: int = 220,
	limit: int = 0,
):
	device = "cuda" if cuda.is_available() else "cpu"
	cfg = load_config(config_path)
	cfg.model.entropy_max_concepts = 0
	if threshold > 0.0:
		cfg.model.router_threshold = threshold
	model = build_model(cfg.model).to(device).eval()
	load_model(model, ckpt_path, strict=True)

	rows = [json.loads(line) for line in open(test_path, "r", encoding="utf-8") if line.strip()]
	if limit > 0:
		rows = rows[:limit]

	correct_by_task = defaultdict(int)
	total_by_task = defaultdict(int)
	total_bytes = 0
	total_time = 0.0
	loops_log: list[int] = []
	samples: list[tuple[str, str, str, str, bool]] = []

	has_core = hasattr(model, "core") and hasattr(model.core, "forward_cached")
	if has_core:
		orig_fc = model.core.forward_cached
		def wrapped_fc(*a, **kw):
			out = orig_fc(*a, **kw)
			if hasattr(model.core, "_last_cached_loops"):
				loops_log.append(model.core._last_cached_loops)
			return out
		model.core.forward_cached = wrapped_fc

	# Warmup
	_ = generate(
		model, format_prompt([{"role": "user", "content": rows[0]["question"]}]),
		32, temperature=0.0, device=device, stop_byte=EOT_BYTE, speculative=speculative,
	)
	loops_log.clear()
	if cuda.is_available():
		cuda.synchronize()

	for i, row in enumerate(rows):
		prompt = format_prompt([{"role": "user", "content": row["question"]}])
		t0 = time.perf_counter()
		gen_bytes = generate(
			model, prompt, max_new, temperature=0.0, device=device,
			stop_byte=EOT_BYTE, speculative=speculative,
		)
		if cuda.is_available():
			cuda.synchronize()
		dt = time.perf_counter() - t0
		total_time += dt
		total_bytes += len(gen_bytes)

		text = gen_bytes.rstrip(bytes([EOT_BYTE])).decode("utf-8", errors="replace")
		pred = extract_answer(text)
		ok = pred.lower() == row["answer"].strip().lower()
		total_by_task[row["task"]] += 1
		if ok:
			correct_by_task[row["task"]] += 1
		if len(samples) < 5 and (i % max(1, len(rows) // 5) == 0):
			samples.append((row["task"], row["question"], row["answer"], text, ok))

	if has_core:
		model.core.forward_cached = orig_fc

	tot_c = sum(correct_by_task.values())
	tot_n = sum(total_by_task.values())
	bps = total_bytes / max(total_time, 1e-6)
	avg_loops = sum(loops_log) / max(1, len(loops_log)) if loops_log else 0.0

	print(f"=== Eval: {ckpt_path} (thr={threshold}, spec={speculative}) ===")
	print(f"Overall Exact-Match: {tot_c}/{tot_n} ({100.0 * tot_c / tot_n:.1f}%) | {bps:.1f} B/s | avg_bytes={total_bytes/tot_n:.1f} | avg_loops={avg_loops:.2f}")
	for tname, _ in TASKS:
		c, n = correct_by_task[tname], total_by_task[tname]
		print(f"  {tname:8s}: {c:3d}/{n:3d} ({100.0 * c / max(1, n):5.1f}%)")
	print("--- Sample transcripts ---")
	for tname, q, ans, text, ok in samples[:3]:
		mark = "OK" if ok else "FAIL"
		print(f"[{tname} | {mark} | gold={ans}] Q: {q}\n  OUT: {text!r}")


def main():
	ap = argparse.ArgumentParser()
	sub = ap.add_subparsers(dest="cmd", required=True)
	g = sub.add_parser("generate")
	g.add_argument("--out-dir", default="data/reasoning_sft")
	g.add_argument("--n-train", type=int, default=30000)
	g.add_argument("--n-test", type=int, default=250)
	g.add_argument("--seed", type=int, default=42)

	e = sub.add_parser("eval")
	e.add_argument("--config", required=True)
	e.add_argument("--ckpt", required=True)
	e.add_argument("--test", default="data/reasoning_sft/test.jsonl")
	e.add_argument("--threshold", type=float, default=0.0)
	e.add_argument("--speculative", action="store_true")
	e.add_argument("--max-new", type=int, default=220)
	e.add_argument("--limit", type=int, default=0)

	args = ap.parse_args()
	if args.cmd == "generate":
		generate_datasets(args.out_dir, args.n_train, args.n_test, args.seed)
	else:
		evaluate_checkpoint(
			args.config, args.ckpt, args.test,
			threshold=args.threshold, speculative=args.speculative,
			max_new=args.max_new, limit=args.limit,
		)


if __name__ == "__main__":
	main()
