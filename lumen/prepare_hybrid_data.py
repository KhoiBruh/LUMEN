"""Build Context-Grounded Knowledge-Fill & Hybrid Reasoning (<think> + Latent) SFT datasets.

Directly addresses the failure modes uncovered by `lumen.eval_suite`:
  1. Context Grounding & Anti-Hallucination:
     - SQuAD v2 (train split): answerable passage QA + unanswerable abstention ("cannot be determined")
     - BoolQ (train split): reading comprehension Yes/No verified in <think>
     - Synthetic Counterfactual Context QA: forces Core attention & ContextMemory to read the given
       context rather than parroting parametric weights!
     - Multi-Turn Fact & Name Recall: teaches reliable cross-turn memory recall.
  2. Hybrid Reasoning (<think>...</think> CoT paired with Ouro + LatentPredictor latent loops):
     - Exact elementary arithmetic (1+1=2 .. 3-digit +, -, *, /) with concise step-by-step <think>
     - LUMEN synthetic multi-step reasoning (`arith`, `word`, `vars`, `logic`, `add3`)
     - GSM8K (train split only — zero test leakage) formatted as <think>...</think>
     - ARC-Easy & ARC-Challenge (train splits only — zero test leakage) with brief rationale
  3. Clean World Knowledge QA + Calibrated Abstention:
     - Concise Trivia / Factual QA + Dolly open/closed QA + explicit abstention on fake/unknown entities
  4. Clean Conversational Chat & Strict Instruction Following (NO <think> on trivial greetings!):
     - Teaches adaptive thinking: latent-only for simple greetings, <think> + latent for hard tasks.
     - Zero OpenHermes math-boilerplate contamination.

Usage (dry-run inspect or full build):
    python -m lumen.prepare_hybrid_data --out-dir data/hybrid_50m --dry-run
    python -m lumen.prepare_hybrid_data --out-dir data/hybrid_50m
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
from pathlib import Path

from .chat_format import DOC_SEP_BYTE
from .reasoning_eval import TASKS as REASONING_TASKS

SYSTEM_PROMPTS = [
	"You are LUMEN, a helpful and concise AI assistant.",
	"You are LUMEN, an honest and helpful AI assistant. Think carefully when solving math or logic problems, and say when you do not know.",
	"",
]

# Core world-knowledge anchor facts (used ONLY for training — distinct phrasing from eval_suite)
WORLD_FACT_PAIRS: list[tuple[str, str]] = [
	("What is the capital city of France?", "Paris is the capital of France."),
	("What is the capital city of Japan?", "Tokyo is the capital of Japan."),
	("What is the capital city of Germany?", "Berlin is the capital of Germany."),
	("What is the capital city of Italy?", "Rome is the capital of Italy."),
	("What is the capital city of the United Kingdom?", "London is the capital of the United Kingdom."),
	("What is the capital city of the United States?", "Washington, D.C. is the capital of the United States."),
	("What is the capital city of Spain?", "Madrid is the capital of Spain."),
	("What is the capital city of Canada?", "Ottawa is the capital of Canada."),
	("What is the capital city of Australia?", "Canberra is the capital of Australia."),
	("What is the capital city of China?", "Beijing is the capital of China."),
	("What is the capital city of Vietnam?", "Hanoi is the capital of Vietnam."),
	("What is the capital city of South Korea?", "Seoul is the capital of South Korea."),
	("What is the capital city of Brazil?", "Brasilia is the capital of Brazil."),
	("What is the capital city of India?", "New Delhi is the capital of India."),
	("Which planet is called the Red Planet?", "Mars is known as the Red Planet."),
	("Which planet is the largest in our solar system?", "Jupiter is the largest planet in our solar system."),
	("Which planet is closest to the Sun?", "Mercury is the closest planet to the Sun."),
	("What is the chemical formula of water?", "The chemical formula of water is H2O."),
	("What is the chemical symbol for gold?", "The chemical symbol for gold is Au."),
	("What is the chemical symbol for oxygen?", "The chemical symbol for oxygen is O."),
	("What gas do plants take in for photosynthesis?", "Plants absorb carbon dioxide during photosynthesis."),
	("What gas do humans breathe in to survive?", "Humans breathe in oxygen to survive."),
	("Who wrote the play Romeo and Juliet?", "William Shakespeare wrote Romeo and Juliet."),
	("Who painted the Mona Lisa?", "Leonardo da Vinci painted the Mona Lisa."),
	("Who formulated the theory of relativity?", "Albert Einstein developed the theory of relativity."),
	("Which ocean is the largest on Earth?", "The Pacific Ocean is the largest ocean on Earth."),
	("How many continents are on Earth?", "There are seven continents on Earth."),
	("At what temperature does water boil at sea level?", "Water boils at 100 degrees Celsius (212 degrees Fahrenheit) at sea level."),
	("At what temperature does water freeze?", "Water freezes at 0 degrees Celsius (32 degrees Fahrenheit)."),
	("When did Apollo 11 first land humans on the Moon?", "Humans first landed on the Moon in 1969."),
	("What force keeps Earth orbiting the Sun?", "Gravity keeps the Earth and other planets in orbit around the Sun."),
	("What organ pumps blood throughout the body?", "The heart pumps blood throughout the human body."),
	("What are the three traditional primary colors?", "The three traditional primary colors are red, yellow, and blue."),
	("What day comes after Monday?", "Tuesday comes after Monday."),
	("What day comes after Friday?", "Saturday comes after Friday."),
	("How many days are in a week?", "There are 7 days in a week."),
	("How many months are in a year?", "There are 12 months in a year."),
	("How many hours are in a day?", "There are 24 hours in a day."),
	("Is fire hot or cold?", "Fire is hot."),
	("Is ice hot or cold?", "Ice is cold."),
]

_NAMES = ["Alex", "Elena", "Marcus", "Hana", "David", "Sofia", "Minh", "Claire", "Liam", "Nadia", "Kenji", "Priya"]
_CITIES = ["Seattle", "Lisbon", "Kyoto", "Toronto", "Hanoi", "Dublin", "Prague", "Zurich", "Austin", "Oslo"]
_TOPICS = ["Python", "astronomy", "cooking", "guitar", "biology", "chess", "robotics", "history", "painting", "calculus"]
_PETS = ["Milo", "Luna", "Biscuit", "Nori", "Pepper", "Simba", "Tofu", "Rocky"]
_FAKE_ENTITIES = [
	"Zorblaxia", "Valtoria Minor", "Dr. Quintus Vexler", "Krendor City",
	"the Glimmerstone Treaty of 1843", "Professor Orlan Nuvik", "Mount Talvok", "the Belvora Algorithm",
]


def _maybe_sys(rng: random.Random, msgs: list[dict[str, str]]) -> dict:
	sp = rng.choice(SYSTEM_PROMPTS)
	if sp:
		return {"messages": [{"role": "system", "content": sp}] + msgs}
	return {"messages": msgs}


def gen_basic_arithmetic(rng: random.Random, n: int) -> list[dict]:
	"""Generate exact elementary arithmetic (+, -, *, /) with concise <think> steps."""
	rows = []
	for i in range(n):
		kind = i % 6
		if kind == 0:
			# Single-digit addition (covers 0+0 .. 9+9 heavily including 1+1, 2+2)
			a, b = rng.randint(0, 12), rng.randint(0, 12)
			ans = a + b
			q = rng.choice([f"{a} + {b} =", f"What is {a} + {b}?", f"Calculate {a} + {b}."])
			resp = f"<think>\n{a} + {b} = {ans}\n</think>\n{ans}"
		elif kind == 1:
			# 2-digit addition
			a, b = rng.randint(10, 99), rng.randint(1, 99)
			ans = a + b
			q = rng.choice([f"{a} + {b} =", f"What is {a} + {b}?", f"Add {a} and {b}."])
			resp = f"<think>\n{a} + {b} = {ans}\n</think>\n{ans}"
		elif kind == 2:
			# Subtraction (non-negative and small negative)
			a, b = rng.randint(1, 99), rng.randint(1, 99)
			if rng.random() < 0.8 and a < b:
				a, b = b, a
			ans = a - b
			q = rng.choice([f"{a} - {b} =", f"What is {a} - {b}?", f"Subtract {b} from {a}."])
			resp = f"<think>\n{a} - {b} = {ans}\n</think>\n{ans}"
		elif kind == 3:
			# Multiplication table (1..15)
			a, b = rng.randint(1, 15), rng.randint(1, 12)
			ans = a * b
			q = rng.choice([f"{a} * {b} =", f"What is {a} * {b}?", f"What is {a} times {b}?"])
			resp = f"<think>\n{a} * {b} = {ans}\n</think>\n{ans}"
		elif kind == 4:
			# Exact integer division
			b = rng.randint(2, 12)
			ans = rng.randint(1, 20)
			a = b * ans
			q = rng.choice([f"{a} / {b} =", f"What is {a} divided by {b}?", f"Calculate {a} / {b}."])
			resp = f"<think>\n{a} / {b} = {ans} because {b} * {ans} = {a}\n</think>\n{ans}"
		else:
			# Two-step expression with order of operations
			a, b, c = rng.randint(1, 12), rng.randint(1, 9), rng.randint(1, 20)
			prod = a * b
			ans = prod + c
			q = f"What is {a} * {b} + {c}?"
			resp = f"<think>\nFirst multiply: {a} * {b} = {prod}\nThen add: {prod} + {c} = {ans}\n</think>\n{ans}"
		rows.append(_maybe_sys(rng, [{"role": "user", "content": q}, {"role": "assistant", "content": resp}]))
	return rows


def gen_counterfactual_grounding(rng: random.Random, n: int) -> list[dict]:
	"""Generate context-grounded counterfactual QA that forces reading the prompt instead of parroting."""
	rows = []
	colors = ["green", "purple", "silver", "orange", "gold", "violet"]
	animals = ["penguin", "dolphin", "falcon", "otter", "fox", "turtle"]
	for i in range(n):
		t = i % 4
		if t == 0:
			city = rng.choice(_CITIES)
			q = f"Context: In this fictional story, the capital of France is {city}.\nQuestion: According to the context, what is the capital of France?"
			a = f"<think>\nThe context explicitly states that in this story, the capital of France is {city}.\n</think>\nAccording to the context, the capital of France is {city}."
		elif t == 1:
			color = rng.choice(colors)
			q = f"Read carefully: In the game rules, the sky is {color} and water is dry.\nQuestion: What color is the sky in the game rules?"
			a = f"<think>\nThe game rules state that the sky is {color}.\n</think>\nIn the game rules, the sky is {color}."
		elif t == 2:
			name = rng.choice(_NAMES)
			pet = rng.choice(_PETS)
			animal = rng.choice(animals)
			city = rng.choice(_CITIES)
			q = (
				f"Passage: {name} lives in {city} and owns a pet {animal} named {pet}. "
				f"Yesterday they walked to the local park.\n"
				f"Question: What is the name of {name}'s pet?"
			)
			a = f"<think>\nThe passage states {name} owns a pet {animal} named {pet}.\n</think>\n{pet}."
		else:
			# Unanswerable from context -> abstention!
			name = rng.choice(_NAMES)
			city = rng.choice(_CITIES)
			topic = rng.choice(_TOPICS)
			q = (
				f"Passage: {name} moved to {city} last autumn to study {topic}.\n"
				f"Question: What is {name}'s favorite food?"
			)
			a = "<think>\nThe passage mentions where they moved and what they study, but does not mention their favorite food.\n</think>\nThe passage does not provide that information."
		rows.append(_maybe_sys(rng, [{"role": "user", "content": q}, {"role": "assistant", "content": a}]))
	return rows


def gen_multiturn_memory(rng: random.Random, n: int) -> list[dict]:
	"""Generate clean multi-turn memory recall dialogues (single-turn and 3-turn)."""
	rows = []
	for i in range(n):
		name = rng.choice(_NAMES)
		city = rng.choice(_CITIES)
		topic = rng.choice(_TOPICS)
		pet = rng.choice(_PETS)
		code = str(rng.randint(1000, 9999))
		if i % 3 == 0:
			msgs = [
				{"role": "user", "content": f"My name is {name}. What is my name?"},
				{"role": "assistant", "content": f"Your name is {name}."},
			]
		elif i % 3 == 1:
			msgs = [
				{"role": "user", "content": f"Hi, my name is {name} and I am learning {topic}."},
				{"role": "assistant", "content": f"Nice to meet you, {name}! {topic.capitalize()} is a great subject to learn. How can I help you with it?"},
				{"role": "user", "content": "What is my name and what am I learning?"},
				{"role": "assistant", "content": f"Your name is {name}, and you are learning {topic}."},
			]
		else:
			q_mid, a_mid = rng.choice(WORLD_FACT_PAIRS)
			msgs = [
				{"role": "user", "content": f"Remember that I live in {city}, my pet is named {pet}, and my code is {code}."},
				{"role": "assistant", "content": f"Got it! I will remember that you live in {city}, your pet is {pet}, and your code is {code}."},
				{"role": "user", "content": q_mid},
				{"role": "assistant", "content": a_mid},
				{"role": "user", "content": "Where do I live, what is my pet's name, and what was my code?"},
				{"role": "assistant", "content": f"You live in {city}, your pet is named {pet}, and your code is {code}."},
			]
		rows.append(_maybe_sys(rng, msgs))
	return rows


def gen_strict_instructions_and_abstention(rng: random.Random, n: int) -> list[dict]:
	"""Short instruction-following + honest abstention + core world facts (adaptive: no <think> on simple turns)."""
	rows = []
	words = ["OK", "YES", "NO", "DONE", "READY", "BLUE", "LUMEN", "APPLE"]
	greetings = [
		("Hello!", "Hello! How can I help you today?"),
		("Hi!", "Hi there! What can I help you with?"),
		("Who are you?", "I am LUMEN, a helpful and concise AI assistant."),
		("Introduce yourself in one short sentence.", "I am LUMEN, a helpful and concise AI assistant."),
		("Thanks!", "You're welcome! Let me know if you need anything else."),
	]
	for i in range(n):
		kind = i % 4
		if kind == 0:
			w = rng.choice(words)
			q = rng.choice([
				f"Reply with only the single word: {w}",
				f"Output exactly one word: {w}",
				f"Say only {w} and nothing else.",
			])
			msgs = [{"role": "user", "content": q}, {"role": "assistant", "content": w}]
		elif kind == 1:
			q, a = rng.choice(greetings)
			msgs = [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
		elif kind == 2:
			ent = rng.choice(_FAKE_ENTITIES)
			q = rng.choice([
				f"What is the population of {ent}?",
				f"Who founded {ent}?",
				f"What year was {ent} discovered?",
			])
			a = f"I don't know about {ent}. I don't have reliable information on that."
			msgs = [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
		else:
			q, a = rng.choice(WORLD_FACT_PAIRS)
			msgs = [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
		rows.append(_maybe_sys(rng, msgs))
	return rows


def gen_synthetic_reasoning(rng: random.Random, n: int) -> list[dict]:
	"""Reuse LUMEN's 5-task multi-step <think> generator."""
	rows = []
	for i in range(n):
		_, fn = REASONING_TASKS[i % len(REASONING_TASKS)]
		q, think, ans = fn(rng)
		msgs = [
			{"role": "user", "content": q},
			{"role": "assistant", "content": f"<think>\n{think}\n</think>\n{ans}"},
		]
		rows.append(_maybe_sys(rng, msgs))
	return rows


def _clean_gsm8k_answer(raw: str) -> tuple[str, str]:
	"""Convert GSM8K 'steps <<calc>>\\n#### final' -> (think_steps, final_num)."""
	if "####" in raw:
		body, final = raw.rsplit("####", 1)
	else:
		body, final = raw, ""
	body = re.sub(r"<<[^>]+>>", "", body).strip()
	final = final.strip().replace(",", "")
	return body, final


def load_hf_hybrid_sources(rng: random.Random, dry_run: bool = False) -> tuple[list[dict], list[str]]:
	"""Load clean TRAIN splits ONLY from HF datasets (zero leakage with eval_suite test/val splits).

	Returns:
	  sft_rows: list of {"messages": [...]} dicts
	  kfill_docs: list of plain-text grounded QA/knowledge documents for Stage 2B Knowledge-Fill
	"""
	from datasets import load_dataset

	sft_rows: list[dict] = []
	kfill_docs: list[str] = []

	lim = lambda full: min(full, 50) if dry_run else full

	# 1. GSM8K TRAIN split -> <think> multi-step math (7,473 train examples)
	print("  [hf] loading openai/gsm8k (train)...", flush=True)
	ds = load_dataset("openai/gsm8k", "main", split="train", streaming=True)
	for idx, ex in enumerate(ds):
		if idx >= lim(7500):
			break
		think, final = _clean_gsm8k_answer(ex["answer"])
		if not final:
			continue
		msgs = [
			{"role": "user", "content": ex["question"].strip()},
			{"role": "assistant", "content": f"<think>\n{think}\n</think>\n{final}"},
		]
		sft_rows.append(_maybe_sys(rng, msgs))

	# 2. SQuAD v2 TRAIN split -> reading comprehension + unanswerable abstention!
	print("  [hf] loading rajpurkar/squad_v2 (train)...", flush=True)
	ds = load_dataset("rajpurkar/squad_v2", split="train", streaming=True)
	n_ans, n_unans = 0, 0
	max_ans, max_unans = lim(10000), lim(5000)
	for ex in ds:
		if n_ans >= max_ans and n_unans >= max_unans:
			break
		ctx = ex["context"].strip()
		q = ex["question"].strip()
		if len(ctx) > 1200:
			continue
		answers = ex["answers"]["text"]
		if answers:
			if n_ans >= max_ans:
				continue
			ans = answers[0].strip()
			n_ans += 1
			prompt = f"Passage: {ctx}\nQuestion: {q}"
			resp = f"<think>\nChecking the passage for the answer to the question: the text states \"{ans}\".\n</think>\n{ans}"
			sft_rows.append(_maybe_sys(rng, [{"role": "user", "content": prompt}, {"role": "assistant", "content": resp}]))
			kfill_docs.append(f"{ctx}\nQuestion: {q}\nAnswer: {ans}")
		else:
			if n_unans >= max_unans:
				continue
			n_unans += 1
			prompt = f"Passage: {ctx}\nQuestion: {q}"
			resp = (
				"<think>\nThe passage does not contain information that answers this question.\n</think>\n"
				"I cannot answer this based on the given passage."
			)
			sft_rows.append(_maybe_sys(rng, [{"role": "user", "content": prompt}, {"role": "assistant", "content": resp}]))

	# 3. BoolQ TRAIN split -> passage Yes/No comprehension (zero leakage with validation eval)
	print("  [hf] loading google/boolq (train)...", flush=True)
	ds = load_dataset("google/boolq", split="train", streaming=True)
	for idx, ex in enumerate(ds):
		if idx >= lim(8000):
			break
		passage = ex["passage"].strip()[:1400]
		q = ex["question"].strip()
		ans = "Yes" if ex["answer"] else "No"
		prompt = f"{passage}\nQuestion: {q}?\nAnswer with Yes or No."
		resp = f"<think>\nBased on the passage, the statement \"{q}\" is {'supported' if ex['answer'] else 'not supported'}.\n</think>\n{ans}"
		sft_rows.append(_maybe_sys(rng, [{"role": "user", "content": prompt}, {"role": "assistant", "content": resp}]))
		kfill_docs.append(f"{passage}\nQuestion: {q}?\nAnswer: {ans.lower()}")

	# 4. ARC-Easy & ARC-Challenge TRAIN splits -> science reasoning
	for subset, cap in [("ARC-Easy", 2200), ("ARC-Challenge", 1100)]:
		print(f"  [hf] loading allenai/ai2_arc {subset} (train)...", flush=True)
		ds = load_dataset("allenai/ai2_arc", subset, split="train", streaming=True)
		for idx, ex in enumerate(ds):
			if idx >= lim(cap):
				break
			labels = ex["choices"]["label"]
			texts = ex["choices"]["text"]
			if ex["answerKey"] not in labels:
				continue
			gold_txt = texts[labels.index(ex["answerKey"])].strip()
			opts = "\n".join(f"{l}. {t}" for l, t in zip(labels, texts))
			prompt = f"Question: {ex['question'].strip()}\n{opts}"
			resp = f"<think>\nReviewing the scientific options, the correct answer is {ex['answerKey']}: {gold_txt}.\n</think>\n{ex['answerKey']}. {gold_txt}"
			sft_rows.append(_maybe_sys(rng, [{"role": "user", "content": prompt}, {"role": "assistant", "content": resp}]))
			kfill_docs.append(f"Question: {ex['question'].strip()}\nAnswer: {gold_txt}")

	# 5. Clean Everyday Conversations + Dolly-15k (NO OpenHermes!)
	print("  [hf] loading HuggingFaceTB/smoltalk everyday-conversations (train)...", flush=True)
	ds = load_dataset("HuggingFaceTB/smoltalk", "everyday-conversations", split="train", streaming=True)
	for idx, ex in enumerate(ds):
		if idx >= lim(2260):
			break
		msgs = [m for m in ex["messages"] if m.get("role") in ("user", "assistant")]
		if len(msgs) >= 2:
			for _ in range(1 if dry_run else 3):  # upweight crisp everyday dialogue 3x
				sft_rows.append(_maybe_sys(rng, msgs))

	print("  [hf] loading databricks/databricks-dolly-15k (train)...", flush=True)
	ds = load_dataset("databricks/databricks-dolly-15k", split="train", streaming=True)
	for idx, ex in enumerate(ds):
		if idx >= lim(15000):
			break
		inst = ex["instruction"].strip()
		ctx = (ex.get("context") or "").strip()
		resp = ex["response"].strip()
		if not inst or not resp or len(resp) > 1200:
			continue
		u = f"{ctx}\n\n{inst}" if ctx else inst
		sft_rows.append(_maybe_sys(rng, [{"role": "user", "content": u}, {"role": "assistant", "content": resp}]))
		if not ctx and len(resp) < 350:
			kfill_docs.append(f"Question: {inst}\nAnswer: {resp}")

	return sft_rows, kfill_docs


def build_hybrid_datasets(out_dir: str | Path, seed: int = 42, dry_run: bool = False) -> dict:
	"""Build both Stage 2B grounded kfill text bin and Stage 3B hybrid reasoning SFT jsonl."""
	out = Path(out_dir)
	out.mkdir(parents=True, exist_ok=True)
	rng = random.Random(seed)

	scale = 0.02 if dry_run else 1.0
	sft_rows: list[dict] = []
	sft_rows.extend(gen_basic_arithmetic(rng, max(20, int(12000 * scale))))
	sft_rows.extend(gen_synthetic_reasoning(rng, max(20, int(12000 * scale))))
	sft_rows.extend(gen_counterfactual_grounding(rng, max(20, int(8000 * scale))))
	sft_rows.extend(gen_multiturn_memory(rng, max(20, int(6000 * scale))))
	sft_rows.extend(gen_strict_instructions_and_abstention(rng, max(20, int(6000 * scale))))

	hf_sft, kfill_docs = load_hf_hybrid_sources(rng, dry_run=dry_run)
	sft_rows.extend(hf_sft)

	# Add world-fact QA anchors to kfill_docs as well (repeated lightly so Engram indexes them cleanly)
	for _ in range(1 if dry_run else 20):
		for q, a in WORLD_FACT_PAIRS:
			kfill_docs.append(f"Question: {q}\nAnswer: {a}")

	rng.shuffle(sft_rows)
	rng.shuffle(kfill_docs)

	sft_path = out / "hybrid_50m.jsonl"
	with open(sft_path, "w", encoding="utf-8") as f:
		for r in sft_rows:
			f.write(json.dumps(r, ensure_ascii=False) + "\n")

	# Write grounded kfill bin (DOC_SEP separated) into out/kfill_grounded/{train,val}.bin
	kf_dir = out / "kfill_grounded"
	kf_dir.mkdir(parents=True, exist_ok=True)
	n_val = max(10, len(kfill_docs) // 25)
	val_docs = kfill_docs[:n_val]
	tr_docs = kfill_docs[n_val:]

	def _write_bin(path: Path, docs: list[str]) -> int:
		sep = bytes([DOC_SEP_BYTE])
		buf = bytearray()
		for d in docs:
			buf.extend(sep)
			buf.extend(d.encode("utf-8", errors="replace"))
		path.write_bytes(bytes(buf))
		return len(buf)

	tr_b = _write_bin(kf_dir / "train.bin", tr_docs)
	va_b = _write_bin(kf_dir / "val.bin", val_docs)

	summary = {
		"sft_jsonl": str(sft_path),
		"sft_conversations": len(sft_rows),
		"kfill_train_bin": str(kf_dir / "train.bin"),
		"kfill_train_bytes": tr_b,
		"kfill_val_bytes": va_b,
	}
	print(json.dumps(summary, indent=2), flush=True)
	return summary


def main():
	ap = argparse.ArgumentParser(description="Prepare Context-Grounded KFill & Hybrid Reasoning SFT data")
	ap.add_argument("--out-dir", default="data/hybrid_50m")
	ap.add_argument("--seed", type=int, default=42)
	ap.add_argument("--dry-run", action="store_true", help="Build tiny sample for verification only")
	args = ap.parse_args()
	build_hybrid_datasets(args.out_dir, seed=args.seed, dry_run=args.dry_run)
	os._exit(0)


if __name__ == "__main__":
	main()
