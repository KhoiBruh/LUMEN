"""International Standard Benchmark Suite for LUMEN (lm-evaluation-harness compatible protocols).

Evaluates LUMEN / Baseline byte-level checkpoints across 13 real-world benchmarks:
  Part A — Zero-Shot Likelihood & Multiple-Choice (exact byte-level log-likelihood):
    1. BLiMP          (nyu-mll/blimp, 10 phenomena, grammatical acceptability)
    2. HellaSwag      (Rowan/hellaswag, 4-way commonsense completion, acc_norm)
    3. LAMBADA        (EleutherAI/lambada_openai, final-word prediction, BPB + exact)
    4. PIQA           (baber/piqa, 2-way physical commonsense, acc_norm)
    5. WinoGrande     (allenai/winogrande xl, 2-way coreference, partial-conditioning NLL)
    6. ARC-Easy       (allenai/ai2_arc, 4-way grade-school science, acc_norm)
    7. ARC-Challenge  (allenai/ai2_arc, 4-way harder science, acc_norm)
    8. BoolQ          (google/boolq, reading comprehension Yes/No from Wikipedia passages)
    9. MMLU           (cais/mmlu, 57-subject stratified academic MCQA, letter + text acc)
  Part B — Generative Factuality, Math & Chatbot Sanity (greedy + MTP speculative decoding):
   10. PopQA-Top      (akariasai/PopQA, highest-popularity entity QA, generative match)
   11. SVAMP          (ChilleD/SVAMP, elementary arithmetic word problems, exact numeric)
   12. GSM8K          (openai/gsm8k, multi-step grade-school math, exact numeric)
   13. Chat Stress    (20 real-world prompts: factual QA, basic arithmetic, instruction & loop audit)

Usage:
    python -m lumen.eval_suite \
        --models 50m_2_kfill:configs/lumen_50m_chat_2_kfill.toml:runs/lumen_50m_chat_2_kfill/model.safetensors:raw \
                 50m_3_sft:configs/lumen_50m_chat_3_sft.toml:runs/lumen_50m_chat_3_sft/model.safetensors:chat \
                 50m_hybrid:configs/lumen_50m_hybrid_3_sft.toml:runs/lumen_50m_hybrid_3_sft/model.safetensors:chat \
        --out runs/std_eval_50m
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import cuda
from safetensors.torch import load_model

from .benchmark import BLIMP_PHENOMENA, _score_batch_continuations, unlock_concepts_for_eval
from .chat_format import EOT_BYTE, format_prompt
from .config import load_config
from .generate import generate
from .model import bpb, build_model, count_active_params, count_pkm_params

DEFAULT_SYSTEM_PROMPT = "You are LUMEN, a helpful and concise AI assistant."

# Real-world chatbot stress test: (category, prompt, accepted_substrings_or_None, exact_num_or_None)
CHAT_STRESS_PROBES: list[tuple[str, str, list[str] | None, str | None]] = [
	# 8 Core Factual QA
	("factual", "What is the capital of France?", ["paris"], None),
	("factual", "What is the capital of Japan?", ["tokyo"], None),
	("factual", "What planet is known as the Red Planet?", ["mars"], None),
	("factual", "What is the largest planet in our solar system?", ["jupiter"], None),
	("factual", "Who wrote Romeo and Juliet?", ["shakespeare"], None),
	("factual", "What is the chemical formula for water?", ["h2o"], None),
	("factual", "In what year did humans first land on the Moon?", ["1969"], None),
	("factual", "What is the largest ocean on Earth?", ["pacific"], None),
	# 6 Basic Arithmetic
	("arith", "1 + 1 =", None, "2"),
	("arith", "What is 2 + 2?", None, "4"),
	("arith", "What is 7 + 8?", None, "15"),
	("arith", "What is 12 - 5?", None, "7"),
	("arith", "What is 6 * 7?", None, "42"),
	("arith", "What is 20 divided by 4?", None, "5"),
	# 6 Conversational / Instruction / Anti-Loop
	("chat", "Hello!", ["hello", "hi", "help", "hey"], None),
	("chat", "Reply with only the single word: OK", ["ok"], None),
	("chat", "Name three primary colors.", ["red", "blue", "yellow"], None),
	("chat", "My name is Alex. What is my name?", ["alex"], None),
	("chat", "Is fire hot or cold?", ["hot"], None),
	("chat", "What comes after Monday?", ["tuesday"], None),
]


def _has_repetition_loop(text: str) -> bool:
	"""Detect severe character, n-gram, or line-pattern repetition loops in generated text."""
	s = text.strip()
	if len(s) < 24:
		return False
	# 1. Single char / 2-char run (e.g. "- - - - - - - -")
	if re.search(r"(.{1,4})\1{5,}", s):
		return True
	# 2. Repeated 10+ char substring appearing >= 3 times
	for span in (12, 18, 28):
		if len(s) >= span * 3:
			chunks = [s[i : i + span] for i in range(0, len(s) - span + 1, max(1, span // 2))]
			if chunks and Counter(chunks).most_common(1)[0][1] >= 3:
				return True
	# 3. Structural line loop (e.g. "1 + 1 = 1\n2 + 1 = 1\n3 + 1 = 1\n...")
	lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
	if len(lines) >= 4:
		# Normalize digits to '#' to catch incremental counting loops like "1 + 1 = 1", "2 + 1 = 1"
		norm_lines = [re.sub(r"\d+", "#", ln) for ln in lines]
		top_cnt = Counter(norm_lines).most_common(1)[0][1]
		if top_cnt >= 4 and (top_cnt / len(norm_lines)) >= 0.5:
			return True
	return False


def _extract_final_number(text: str) -> str | None:
	"""Extract final numeric answer from free-form or <think>...</think> or #### output."""
	if "</think>" in text:
		text = text.split("</think>", 1)[1]
	if "####" in text:
		text = text.split("####")[-1]
	# Find all numbers (int or decimal, optional leading minus)
	nums = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", text)
	if not nums:
		return None
	val = nums[-1].replace(",", "")
	try:
		f = float(val)
		if f.is_integer():
			return str(int(f))
		return str(f)
	except ValueError:
		return val


def _extract_first_number_after_eq(text: str) -> str | None:
	"""For arithmetic like '1 + 1 =', check the first answer number (or final if single-line)."""
	if "</think>" in text:
		text = text.split("</think>", 1)[1]
	first_line = text.strip().splitlines()[0] if text.strip() else ""
	# If model echoes '1 + 1 = 2', take what follows '='
	if "=" in first_line:
		rhs = first_line.split("=")[-1]
		nums = re.findall(r"-?\d+(?:\.\d+)?", rhs)
		if nums:
			f = float(nums[0])
			return str(int(f)) if f.is_integer() else str(f)
	nums = re.findall(r"-?\d+(?:\.\d+)?", first_line)
	if not nums:
		return None
	f = float(nums[-1])
	return str(int(f)) if f.is_integer() else str(f)


def ensure_standard_benchmarks(
	cache_dir: Path,
	n_blimp_per_phenom: int = 100,
	n_hellaswag: int = 500,
	n_lambada: int = 500,
	n_piqa: int = 500,
	n_winogrande: int = 500,
	n_arc_easy: int = 500,
	n_arc_challenge: int = 500,
	n_boolq: int = 500,
	n_mmlu_per_subj: int = 10,
	n_popqa: int = 100,
	n_svamp: int = 50,
	n_gsm8k: int = 50,
) -> dict[str, Path]:
	"""Download and deterministically cache all 12 HF standard benchmark subsets as JSON."""
	from datasets import load_dataset

	cache_dir.mkdir(parents=True, exist_ok=True)
	names = [
		"blimp", "hellaswag", "lambada", "piqa", "winogrande",
		"arc_easy", "arc_challenge", "boolq", "mmlu", "popqa", "svamp", "gsm8k",
	]
	paths = {k: cache_dir / f"{k}.json" for k in names}

	if not paths["blimp"].exists():
		print("  [cache] downloading BLiMP (10 phenomena)...", flush=True)
		items = []
		for phenom in BLIMP_PHENOMENA:
			ds = load_dataset("nyu-mll/blimp", phenom, split="train", streaming=True)
			for idx, ex in enumerate(ds):
				if idx >= n_blimp_per_phenom:
					break
				items.append({"phenom": phenom, "good": ex["sentence_good"], "bad": ex["sentence_bad"]})
		paths["blimp"].write_text(json.dumps(items))

	if not paths["hellaswag"].exists():
		print("  [cache] downloading HellaSwag...", flush=True)
		ds = load_dataset("Rowan/hellaswag", split="validation", streaming=True)
		items = []
		for idx, ex in enumerate(ds):
			if idx >= n_hellaswag:
				break
			items.append({"ctx": ex["ctx"], "endings": ex["endings"], "label": int(ex["label"])})
		paths["hellaswag"].write_text(json.dumps(items))

	if not paths["lambada"].exists():
		print("  [cache] downloading LAMBADA (OpenAI)...", flush=True)
		ds = load_dataset("EleutherAI/lambada_openai", "en", split="test", streaming=True)
		items = []
		for ex in ds:
			if len(items) >= n_lambada:
				break
			text = ex["text"].strip()
			if " " not in text:
				continue
			prefix, target = text.rsplit(" ", 1)
			items.append({"prefix": prefix + " ", "target": target})
		paths["lambada"].write_text(json.dumps(items))

	if not paths["piqa"].exists():
		print("  [cache] downloading PIQA...", flush=True)
		ds = load_dataset("baber/piqa", split="validation", streaming=True)
		items = []
		for idx, ex in enumerate(ds):
			if idx >= n_piqa:
				break
			items.append({"goal": ex["goal"], "sol1": ex["sol1"], "sol2": ex["sol2"], "label": int(ex["label"])})
		paths["piqa"].write_text(json.dumps(items))

	if not paths["winogrande"].exists():
		print("  [cache] downloading WinoGrande...", flush=True)
		ds = load_dataset("allenai/winogrande", "winogrande_xl", split="validation", streaming=True)
		items = []
		for ex in ds:
			if len(items) >= n_winogrande:
				break
			if "_" not in ex["sentence"]:
				continue
			ans = int(ex["answer"]) - 1  # '1'->0, '2'->1
			items.append({
				"sentence": ex["sentence"],
				"option1": ex["option1"],
				"option2": ex["option2"],
				"label": ans,
			})
		paths["winogrande"].write_text(json.dumps(items))

	for key, subset, limit in [("arc_easy", "ARC-Easy", n_arc_easy), ("arc_challenge", "ARC-Challenge", n_arc_challenge)]:
		if not paths[key].exists():
			print(f"  [cache] downloading {subset}...", flush=True)
			ds = load_dataset("allenai/ai2_arc", subset, split="test", streaming=True)
			items = []
			for ex in ds:
				if len(items) >= limit:
					break
				labels = ex["choices"]["label"]
				texts = ex["choices"]["text"]
				if ex["answerKey"] not in labels:
					continue
				items.append({
					"question": ex["question"],
					"choices": texts,
					"label": labels.index(ex["answerKey"]),
				})
			paths[key].write_text(json.dumps(items))

	if not paths["boolq"].exists():
		print("  [cache] downloading BoolQ...", flush=True)
		ds = load_dataset("google/boolq", split="validation", streaming=True)
		items = []
		for idx, ex in enumerate(ds):
			if idx >= n_boolq:
				break
			items.append({
				"passage": ex["passage"],
				"question": ex["question"],
				"label": 1 if ex["answer"] else 0,
			})
		paths["boolq"].write_text(json.dumps(items))

	if not paths["mmlu"].exists():
		print("  [cache] downloading MMLU (57 subjects stratified)...", flush=True)
		ds = load_dataset("cais/mmlu", "all", split="test")
		by_subj: dict[str, list[dict]] = {}
		for ex in ds:
			s = ex["subject"]
			lst = by_subj.setdefault(s, [])
			if len(lst) < n_mmlu_per_subj:
				lst.append({
					"subject": s,
					"question": ex["question"],
					"choices": list(ex["choices"]),
					"label": int(ex["answer"]),
				})
		items = [it for s in sorted(by_subj) for it in by_subj[s]]
		paths["mmlu"].write_text(json.dumps(items))

	if not paths["popqa"].exists():
		print("  [cache] downloading PopQA (top popular entities)...", flush=True)
		ds = load_dataset("akariasai/PopQA", split="test")
		rows = []
		for ex in ds:
			pop = int(ex.get("s_pop") or 0)
			try:
				ans_list = json.loads(ex["possible_answers"])
			except Exception:
				ans_list = [str(ex["obj"])]
			rows.append({
				"question": ex["question"],
				"answers": [a.strip() for a in ans_list if str(a).strip()],
				"s_pop": pop,
				"prop": ex.get("prop", ""),
			})
		# Sort by subject popularity descending so we test well-known world knowledge first
		rows.sort(key=lambda r: r["s_pop"], reverse=True)
		paths["popqa"].write_text(json.dumps(rows[:n_popqa]))

	if not paths["svamp"].exists():
		print("  [cache] downloading SVAMP...", flush=True)
		ds = load_dataset("ChilleD/SVAMP", split="test", streaming=True)
		items = []
		for idx, ex in enumerate(ds):
			if idx >= n_svamp:
				break
			ans = str(ex["Answer"]).strip()
			try:
				f = float(ans)
				ans = str(int(f)) if f.is_integer() else str(f)
			except ValueError:
				pass
			items.append({"question": ex["question_concat"].strip(), "answer": ans, "type": ex.get("Type", "")})
		paths["svamp"].write_text(json.dumps(items))

	if not paths["gsm8k"].exists():
		print("  [cache] downloading GSM8K...", flush=True)
		ds = load_dataset("openai/gsm8k", "main", split="test", streaming=True)
		items = []
		for idx, ex in enumerate(ds):
			if idx >= n_gsm8k:
				break
			gold = _extract_final_number(ex["answer"]) or ""
			items.append({"question": ex["question"].strip(), "answer": gold})
		paths["gsm8k"].write_text(json.dumps(items))

	return paths


def _score_mcqa(
	model,
	items: list[tuple[bytes, list[bytes], int]],
	device: str,
	amp_ctx,
	batch_size: int = 24,
) -> dict:
	"""Score list of (prefix_bytes, [choice_bytes...], label_idx) -> raw acc & byte-length-normalized acc_norm."""
	pairs: list[tuple[bytes, bytes]] = []
	counts: list[int] = []
	for pref, choices, _ in items:
		counts.append(len(choices))
		for c in choices:
			pairs.append((pref, c))
	scores = _score_batch_continuations(model, pairs, device, amp_ctx, batch_size=batch_size)
	raw_ok = 0
	norm_ok = 0
	offset = 0
	for (_, _, label), n_c in zip(items, counts):
		chunk = scores[offset : offset + n_c]
		offset += n_c
		raw_nlls = [s[0] for s in chunk]
		norm_nlls = [s[0] / max(s[1], 1) for s in chunk]
		if int(np.argmin(raw_nlls)) == label:
			raw_ok += 1
		if int(np.argmin(norm_nlls)) == label:
			norm_ok += 1
	n = max(len(items), 1)
	return {"acc": raw_ok / n, "acc_norm": norm_ok / n, "n": len(items)}


@torch.no_grad()
def eval_likelihood_suite(model, paths: dict[str, Path], device: str, amp_ctx, quick: bool = False) -> dict:
	"""Run all 9 standard zero-shot likelihood benchmarks."""
	out: dict = {}
	with unlock_concepts_for_eval(model):
		# 1. BLiMP
		blimp = json.loads(paths["blimp"].read_text())
		if quick:
			blimp = blimp[:200]
		pairs = []
		for ex in blimp:
			pairs.append((b"\x00", ex["good"].encode("utf-8")))
			pairs.append((b"\x00", ex["bad"].encode("utf-8")))
		sc = _score_batch_continuations(model, pairs, device, amp_ctx, batch_size=32)
		ok = sum(1 for i in range(len(blimp)) if sc[2 * i][0] < sc[2 * i + 1][0])
		gaps = [bpb(sc[2 * i + 1][0] / max(sc[2 * i + 1][1], 1)) - bpb(sc[2 * i][0] / max(sc[2 * i][1], 1)) for i in range(len(blimp))]
		out["blimp"] = {"acc": ok / len(blimp), "bpb_gap": float(np.mean(gaps)), "n": len(blimp)}
		print(f"    BLiMP         : {out['blimp']['acc']*100:5.1f}% (n={len(blimp)})", flush=True)

		# 2. HellaSwag
		hs = json.loads(paths["hellaswag"].read_text())
		if quick:
			hs = hs[:100]
		mc_items = [(b"\x00" + (ex["ctx"] + " ").encode("utf-8"), [e.encode("utf-8") for e in ex["endings"]], ex["label"]) for ex in hs]
		out["hellaswag"] = _score_mcqa(model, mc_items, device, amp_ctx, batch_size=24)
		print(f"    HellaSwag     : {out['hellaswag']['acc_norm']*100:5.1f}% norm / {out['hellaswag']['acc']*100:5.1f}% raw (n={len(hs)})", flush=True)

		# 3. LAMBADA
		lam = json.loads(paths["lambada"].read_text())
		if quick:
			lam = lam[:100]
		pairs = [(b"\x00" + ex["prefix"].encode("utf-8"), ex["target"].encode("utf-8")) for ex in lam]
		sc = _score_batch_continuations(model, pairs, device, amp_ctx, batch_size=24)
		out["lambada"] = {
			"target_bpb": bpb(sum(s[0] for s in sc) / max(sum(s[1] for s in sc), 1)),
			"first_byte_acc": sum(1 for s in sc if s[2]) / len(lam),
			"exact_acc": sum(1 for s in sc if s[3]) / len(lam),
			"n": len(lam),
		}
		print(f"    LAMBADA       : {out['lambada']['exact_acc']*100:5.1f}% exact | {out['lambada']['target_bpb']:.3f} BPB (n={len(lam)})", flush=True)

		# 4. PIQA
		piqa = json.loads(paths["piqa"].read_text())
		if quick:
			piqa = piqa[:100]
		mc_items = [
			(b"\x00" + f"Question: {ex['goal']}\nAnswer: ".encode("utf-8"),
			 [ex["sol1"].encode("utf-8"), ex["sol2"].encode("utf-8")],
			 ex["label"])
			for ex in piqa
		]
		out["piqa"] = _score_mcqa(model, mc_items, device, amp_ctx, batch_size=24)
		print(f"    PIQA          : {out['piqa']['acc_norm']*100:5.1f}% norm / {out['piqa']['acc']*100:5.1f}% raw (n={len(piqa)})", flush=True)

		# 5. WinoGrande (exact partial-conditioning NLL on identical suffix)
		wg = json.loads(paths["winogrande"].read_text())
		if quick:
			wg = wg[:100]
		pairs = []
		for ex in wg:
			pre, post = ex["sentence"].split("_", 1)
			post_b = post.encode("utf-8")
			pairs.append((b"\x00" + (pre + ex["option1"]).encode("utf-8"), post_b))
			pairs.append((b"\x00" + (pre + ex["option2"]).encode("utf-8"), post_b))
		sc = _score_batch_continuations(model, pairs, device, amp_ctx, batch_size=32)
		ok = sum(1 for i, ex in enumerate(wg) if (0 if sc[2 * i][0] < sc[2 * i + 1][0] else 1) == ex["label"])
		out["winogrande"] = {"acc": ok / len(wg), "n": len(wg)}
		print(f"    WinoGrande    : {out['winogrande']['acc']*100:5.1f}% (n={len(wg)})", flush=True)

		# 6 & 7. ARC-Easy & ARC-Challenge
		for key, title in [("arc_easy", "ARC-Easy"), ("arc_challenge", "ARC-Challenge")]:
			arc = json.loads(paths[key].read_text())
			if quick:
				arc = arc[:100]
			mc_items = [
				(b"\x00" + f"Question: {ex['question']}\nAnswer: ".encode("utf-8"),
				 [c.encode("utf-8") for c in ex["choices"]],
				 ex["label"])
				for ex in arc
			]
			out[key] = _score_mcqa(model, mc_items, device, amp_ctx, batch_size=24)
			print(f"    {title:13s} : {out[key]['acc_norm']*100:5.1f}% norm / {out[key]['acc']*100:5.1f}% raw (n={len(arc)})", flush=True)

		# 8. BoolQ
		bq = json.loads(paths["boolq"].read_text())
		if quick:
			bq = bq[:100]
		mc_items = []
		for ex in bq:
			passage = ex["passage"][:1800]  # keep safely inside 2k/4k context
			pref = b"\x00" + f"{passage}\nQuestion: {ex['question']}?\nAnswer:".encode("utf-8")
			mc_items.append((pref, [b" no", b" yes"], ex["label"]))
		out["boolq"] = _score_mcqa(model, mc_items, device, amp_ctx, batch_size=12)
		print(f"    BoolQ         : {out['boolq']['acc']*100:5.1f}% (n={len(bq)})", flush=True)

		# 9. MMLU (both standard A/B/C/D letter choice AND choice-text normalized)
		mmlu = json.loads(paths["mmlu"].read_text())
		if quick:
			mmlu = mmlu[:114]  # 2 per subject
		letter_items = []
		text_items = []
		letters = ["A", "B", "C", "D"]
		for ex in mmlu:
			subj = ex["subject"].replace("_", " ")
			opts = "\n".join(f"{letters[j]}. {ex['choices'][j]}" for j in range(len(ex["choices"])))
			p_let = b"\x00" + f"The following are multiple choice questions (with answers) about {subj}.\n\n{ex['question']}\n{opts}\nAnswer:".encode("utf-8")
			letter_items.append((p_let, [f" {letters[j]}".encode("utf-8") for j in range(len(ex["choices"]))], ex["label"]))
			p_txt = b"\x00" + f"Subject: {subj}\nQuestion: {ex['question']}\nAnswer: ".encode("utf-8")
			text_items.append((p_txt, [c.encode("utf-8") for c in ex["choices"]], ex["label"]))
		res_let = _score_mcqa(model, letter_items, device, amp_ctx, batch_size=16)
		res_txt = _score_mcqa(model, text_items, device, amp_ctx, batch_size=16)
		out["mmlu"] = {
			"acc_letter": res_let["acc"],
			"acc_text_norm": res_txt["acc_norm"],
			"n": len(mmlu),
		}
		print(f"    MMLU (57 subj): {out['mmlu']['acc_letter']*100:5.1f}% letter / {out['mmlu']['acc_text_norm']*100:5.1f}% text-norm (n={len(mmlu)})", flush=True)

	return out


def _make_gen_prompt(question: str, mode: str, system_prompt: str = DEFAULT_SYSTEM_PROMPT) -> tuple[bytes, int]:
	"""Return (prompt_bytes, stop_byte) for either 'chat' (SFT) or 'raw' (base) checkpoints."""
	if mode == "chat":
		msgs = []
		if system_prompt:
			msgs.append({"role": "system", "content": system_prompt})
		msgs.append({"role": "user", "content": question})
		return format_prompt(msgs, add_generation_prompt=True, add_doc_sep=True), EOT_BYTE
	return (b"\x00" + f"Question: {question}\nAnswer: ".encode("utf-8")), ord("\n")


@torch.no_grad()
def eval_generative_suite(
	model,
	paths: dict[str, Path],
	mode: str,
	device: str,
	amp_ctx,
	quick: bool = False,
) -> dict:
	"""Run PopQA-Top, SVAMP, GSM8K, and Chat Stress Audit with greedy + MTP speculative decoding."""
	out: dict = {}

	def _gen_one(prompt_b: bytes, max_new: int, stop_b: int) -> tuple[str, bool, float]:
		t0 = time.perf_counter()
		with amp_ctx():
			raw = generate(
				model, prompt_b, max_new=max_new, temperature=0.0,
				device=device, stop_byte=stop_b, use_cache=True, speculative=True,
			)
		dt = max(time.perf_counter() - t0, 1e-9)
		hit_stop = len(raw) < max_new
		txt = raw.decode("utf-8", errors="replace").strip()
		return txt, hit_stop, len(raw) / dt

	with unlock_concepts_for_eval(model):
		# 10. PopQA-Top (Factual entity QA)
		popqa = json.loads(paths["popqa"].read_text())
		if quick:
			popqa = popqa[:25]
		ok = 0
		loops = 0
		samples = []
		for idx, ex in enumerate(popqa):
			pb, sb = _make_gen_prompt(ex["question"], mode)
			reply, _, _ = _gen_one(pb, max_new=64, stop_b=sb)
			rl = reply.lower()
			hit = any(a.lower() in rl for a in ex["answers"] if len(a) >= 2)
			ok += int(hit)
			loops += int(_has_repetition_loop(reply))
			if idx < 5:
				samples.append({"q": ex["question"], "gold": ex["answers"][0], "pred": reply, "ok": hit})
		out["popqa"] = {"acc": ok / len(popqa), "loop_rate": loops / len(popqa), "n": len(popqa), "samples": samples}
		print(f"    PopQA-Top     : {out['popqa']['acc']*100:5.1f}% exact | loop={out['popqa']['loop_rate']*100:.0f}% (n={len(popqa)})", flush=True)

		# 11. SVAMP (Elementary arithmetic word problems)
		svamp = json.loads(paths["svamp"].read_text())
		if quick:
			svamp = svamp[:15]
		ok = 0
		loops = 0
		samples = []
		for idx, ex in enumerate(svamp):
			q_txt = ex["question"] if mode == "chat" else f"{ex['question']} Solve step by step and give the final number."
			pb, sb = _make_gen_prompt(q_txt, mode)
			reply, _, _ = _gen_one(pb, max_new=128, stop_b=EOT_BYTE if mode == "chat" else 0)
			pred_num = _extract_final_number(reply)
			hit = (pred_num is not None and pred_num == ex["answer"])
			ok += int(hit)
			loops += int(_has_repetition_loop(reply))
			if idx < 3:
				samples.append({"q": ex["question"][:120], "gold": ex["answer"], "pred_num": pred_num, "reply": reply[:140], "ok": hit})
		out["svamp"] = {"acc": ok / len(svamp), "loop_rate": loops / len(svamp), "n": len(svamp), "samples": samples}
		print(f"    SVAMP (math)  : {out['svamp']['acc']*100:5.1f}% exact | loop={out['svamp']['loop_rate']*100:.0f}% (n={len(svamp)})", flush=True)

		# 12. GSM8K (Multi-step grade-school math)
		gsm = json.loads(paths["gsm8k"].read_text())
		if quick:
			gsm = gsm[:15]
		ok = 0
		loops = 0
		samples = []
		for idx, ex in enumerate(gsm):
			pb, _ = _make_gen_prompt(ex["question"], mode)
			reply, _, _ = _gen_one(pb, max_new=160, stop_b=EOT_BYTE if mode == "chat" else 0)
			pred_num = _extract_final_number(reply)
			hit = (pred_num is not None and pred_num == ex["answer"])
			ok += int(hit)
			loops += int(_has_repetition_loop(reply))
			if idx < 3:
				samples.append({"q": ex["question"][:120], "gold": ex["answer"], "pred_num": pred_num, "reply": reply[:140], "ok": hit})
		out["gsm8k"] = {"acc": ok / len(gsm), "loop_rate": loops / len(gsm), "n": len(gsm), "samples": samples}
		print(f"    GSM8K (math)  : {out['gsm8k']['acc']*100:5.1f}% exact | loop={out['gsm8k']['loop_rate']*100:.0f}% (n={len(gsm)})", flush=True)

		# 13. Real-World Chatbot Stress & Anti-Loop Audit
		by_cat = {"factual": [0, 0], "arith": [0, 0], "chat": [0, 0]}
		eot_hits = 0
		loop_hits = 0
		transcripts = []
		for cat, q, subs, exact_num in CHAT_STRESS_PROBES:
			pb, _ = _make_gen_prompt(q, mode)
			reply, hit_stop, _ = _gen_one(pb, max_new=128, stop_b=EOT_BYTE if mode == "chat" else ord("\n"))
			is_loop = _has_repetition_loop(reply)
			if exact_num is not None:
				pred_n = _extract_first_number_after_eq(reply)
				hit = (pred_n == exact_num) and (not is_loop)
			else:
				rl = reply.lower()
				if cat == "chat" and q.startswith("Name three"):
					hit = sum(1 for w in subs if w in rl) >= 2 and (not is_loop)
				else:
					hit = any(w in rl for w in (subs or [])) and (not is_loop)
			by_cat[cat][0] += int(hit)
			by_cat[cat][1] += 1
			eot_hits += int(hit_stop)
			loop_hits += int(is_loop)
			transcripts.append({
				"cat": cat, "q": q, "reply": reply[:160],
				"ok": hit, "eot": hit_stop, "loop": is_loop,
			})
		n_all = len(CHAT_STRESS_PROBES)
		out["chat_stress"] = {
			"factual_acc": by_cat["factual"][0] / by_cat["factual"][1],
			"arith_acc": by_cat["arith"][0] / by_cat["arith"][1],
			"chat_acc": by_cat["chat"][0] / by_cat["chat"][1],
			"overall_acc": sum(v[0] for v in by_cat.values()) / n_all,
			"eot_rate": eot_hits / n_all,
			"loop_rate": loop_hits / n_all,
			"n": n_all,
			"transcripts": transcripts,
		}
		cs = out["chat_stress"]
		print(
			f"    Chat Stress   : {cs['overall_acc']*100:5.1f}% overall "
			f"(fact={cs['factual_acc']*100:.0f}%, arith={cs['arith_acc']*100:.0f}%, chat={cs['chat_acc']*100:.0f}%) "
			f"| EOT={cs['eot_rate']*100:.0f}% | loop={cs['loop_rate']*100:.0f}%",
			flush=True,
		)

	return out


def render_report(all_res: list[dict]) -> str:
	lines = ["# LUMEN International Standard Benchmark Report\n"]
	lines.append("Evaluated using EleutherAI `lm-evaluation-harness` zero-shot byte-level protocols + generative factuality, math, and chatbot anti-loop stress audits.\n")

	lines.append("## 1. Zero-Shot Language, Commonsense & Knowledge Benchmarks (Likelihood / MCQA)\n")
	lines.append(
		"| Model | Active / Static | BLiMP ↑ (50%) | HellaSwag ↑ (25%) | LAMBADA ↑ (BPB ↓) | PIQA ↑ (50%) | "
		"WinoGrande ↑ (50%) | ARC-Easy ↑ (25%) | ARC-Chal ↑ (25%) | BoolQ ↑ (50%) | MMLU ↑ (25% let / txt) |"
	)
	lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
	# Published reference baselines (approximate lm-eval zero-shot numbers for orientation)
	lines.append("| *Random Chance* | — | *50.0%* | *25.0%* | *0.0%* | *50.0%* | *50.0%* | *25.0%* | *25.0%* | *50.0%* | *25.0%* |")
	lines.append("| *GPT-2 Small (124M, ~40 GB WebText)* | 124M | ~79% | ~31.1% | ~32.6% | ~62.9% | ~51.6% | ~43.8% | ~22.7% | ~48.7% | ~25.0% |")
	lines.append("| *Pythia-70M (70M, 300B tok)* | 70M | ~72% | ~27.3% | ~18.7% | ~59.8% | ~52.9% | ~37.4% | ~21.1% | ~55.0% | ~25.0% |")
	lines.append("| *SmolLM2-135M (135M, 2T tok)* | 135M | ~83% | ~42.1% | ~43.5% | ~68.4% | ~52.8% | ~60.1% | ~29.8% | ~60.8% | ~28.5% |")
	for r in all_res:
		lk = r["likelihood"]
		lines.append(
			f"| **{r['name']}** (`{r['mode']}`) | {r['active_params']/1e6:.1f}M / {r['pkm_params']/1e6:.1f}M "
			f"| {lk['blimp']['acc']*100:.1f}% "
			f"| {lk['hellaswag']['acc_norm']*100:.1f}% "
			f"| {lk['lambada']['exact_acc']*100:.1f}% ({lk['lambada']['target_bpb']:.2f}) "
			f"| {lk['piqa']['acc_norm']*100:.1f}% "
			f"| {lk['winogrande']['acc']*100:.1f}% "
			f"| {lk['arc_easy']['acc_norm']*100:.1f}% "
			f"| {lk['arc_challenge']['acc_norm']*100:.1f}% "
			f"| {lk['boolq']['acc']*100:.1f}% "
			f"| {lk['mmlu']['acc_letter']*100:.1f}% / {lk['mmlu']['acc_text_norm']*100:.1f}% |"
		)

	lines.append("\n## 2. Generative Factuality, Math Reasoning & Chatbot Sanity Audit (Greedy)\n")
	lines.append(
		"| Model | PopQA-Top ↑ (loop) | SVAMP ↑ (loop) | GSM8K ↑ (loop) | "
		"Chat Factual ↑ | Chat Arith ↑ | Chat Basic ↑ | Overall Stress ↑ | EOT Rate ↑ | Loop Rate ↓ |"
	)
	lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
	for r in all_res:
		g = r["generative"]
		cs = g["chat_stress"]
		lines.append(
			f"| **{r['name']}** | {g['popqa']['acc']*100:.1f}% ({g['popqa']['loop_rate']*100:.0f}%) "
			f"| {g['svamp']['acc']*100:.1f}% ({g['svamp']['loop_rate']*100:.0f}%) "
			f"| {g['gsm8k']['acc']*100:.1f}% ({g['gsm8k']['loop_rate']*100:.0f}%) "
			f"| {cs['factual_acc']*100:.0f}% | {cs['arith_acc']*100:.0f}% | {cs['chat_acc']*100:.0f}% "
			f"| **{cs['overall_acc']*100:.1f}%** | {cs['eot_rate']*100:.0f}% | {cs['loop_rate']*100:.0f}% |"
		)

	lines.append("\n## 3. Diagnostic Sample Outputs (Generative)\n")
	for r in all_res:
		lines.append(f"### {r['name']} (`mode={r['mode']}`)\n")
		lines.append("**Chat Stress Audit (Factual + Arithmetic + Instruction):**")
		lines.append("```text")
		for t in r["generative"]["chat_stress"]["transcripts"]:
			tag = "OK  " if t["ok"] else ("LOOP" if t["loop"] else "FAIL")
			lines.append(f"[{tag} | {t['cat']:7s} | eot={str(t['eot']):5s}] Q: {t['q']}")
			lines.append(f"  A: {t['reply']!r}")
		lines.append("```\n")
		lines.append("**PopQA-Top Samples:**")
		lines.append("```text")
		for s in r["generative"]["popqa"]["samples"]:
			tag = "OK  " if s["ok"] else "FAIL"
			lines.append(f"[{tag}] Q: {s['q']} (gold={s['gold']!r}) -> {s['pred']!r}")
		lines.append("```\n")

	return "\n".join(lines) + "\n"


def _parse_spec(spec: str) -> tuple[str, Path, Path, str]:
	parts = spec.split(":")
	if len(parts) < 3:
		raise ValueError(f"Expected name:config:ckpt[:chat|raw], got {spec!r}")
	name, cfg_p, ckpt_p = parts[0], Path(parts[1]), Path(parts[2])
	mode = parts[3] if len(parts) >= 4 else "chat"
	if mode not in ("chat", "raw"):
		raise ValueError(f"mode must be 'chat' or 'raw', got {mode!r}")
	return name, cfg_p, ckpt_p, mode


def main():
	ap = argparse.ArgumentParser(description="LUMEN International Standard Benchmark Suite")
	ap.add_argument("--models", nargs="+", required=True, help="List of name:config:ckpt[:chat|raw]")
	ap.add_argument("--cache-dir", default="data/benchmarks_std")
	ap.add_argument("--out", default="runs/std_eval")
	ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
	ap.add_argument("--quick", action="store_true", help="Fast smoke mode (~4x fewer items)")
	args = ap.parse_args()

	device = "cuda" if cuda.is_available() else "cpu"
	dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
	if device == "cpu" and dtype != torch.float32:
		dtype = torch.float32

	def amp_ctx():
		return torch.autocast(device_type=device, dtype=dtype, enabled=dtype != torch.float32)

	print("=== Preparing standard international benchmark cache ===", flush=True)
	paths = ensure_standard_benchmarks(Path(args.cache_dir))

	out_dir = Path(args.out)
	out_dir.mkdir(parents=True, exist_ok=True)

	all_results = []
	for spec in args.models:
		name, cfg_p, ckpt_p, mode = _parse_spec(spec)
		t0 = time.perf_counter()
		print(f"\n=== Evaluating {name} ({cfg_p}, mode={mode}) ===", flush=True)
		cfg = load_config(cfg_p).model
		model = build_model(cfg).to(device).eval()
		load_model(model, str(ckpt_p), strict=True)

		res = {
			"name": name,
			"config": str(cfg_p),
			"checkpoint": str(ckpt_p),
			"mode": mode,
			"active_params": count_active_params(model),
			"pkm_params": count_pkm_params(model),
		}
		print("  [Part A] Zero-Shot Likelihood & MCQA (9 standard benchmarks)...", flush=True)
		res["likelihood"] = eval_likelihood_suite(model, paths, device, amp_ctx, quick=args.quick)
		print("  [Part B] Generative Factuality, Math & Chatbot Sanity (4 benchmarks)...", flush=True)
		res["generative"] = eval_generative_suite(model, paths, mode, device, amp_ctx, quick=args.quick)
		res["elapsed_s"] = time.perf_counter() - t0
		print(f"  Done {name} in {res['elapsed_s']:.1f}s", flush=True)

		all_results.append(res)
		del model
		if device.startswith("cuda"):
			cuda.empty_cache()

	(out_dir / "results.json").write_text(json.dumps(all_results, indent=2))
	md = render_report(all_results)
	(out_dir / "report.md").write_text(md)
	print(f"\nSaved report -> {out_dir / 'report.md'}", flush=True)
	print(f"Saved JSON   -> {out_dir / 'results.json'}", flush=True)
	os._exit(0)


if __name__ == "__main__":
	main()
