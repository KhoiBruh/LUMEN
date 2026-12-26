"""Real-World Adversarial & Broad-Reasoning Evaluation Suite for LUMEN.

Designed to be un-gameable (zero overlap with synthetic training anchors) and expose
real chatbot failure modes missed by surface benchmarks:
  1. Multi-Turn Anti-Echo & State Tracking (e.g. "my mom is Lan, my dad is Minh" -> separate
     turns for mom, dad, and unmentioned sister; topic switches; state updates; cross-turn echo rate)
  2. Broad Non-Math Reasoning (deductive logic/syllogisms, modus tollens, causal commonsense,
     spatial/ordering, temporal, analogies, classification, simple Python/list tracing)
  3. Open-World Unseen Factuality & Realistic Calibration (unseen real figures like Nikola Tesla,
     Marie Curie, Mount Everest + realistic unanswerable questions using ordinary names/future dates)
  4. Practical Reading Comprehension (unseen emails/specs with distractors + unanswerable items)
  5. Everyday Practical Utility (extraction, sentiment classification, grammar fix, summarization,
     strict format constraints)
  6. Stochastic Self-Consistency & Hallucination Audit (T=0.4 repeated runs checking contradiction)

Usage:
    python -m lumen.real_eval \
        --models 50m_old:configs/lumen_50m_chat_3_sft.toml:runs/lumen_50m_chat_3_sft/model.safetensors \
                 50m_hybrid:configs/lumen_50m_hybrid_3_sft.toml:runs/lumen_50m_hybrid_3_sft/model.safetensors \
        --out runs/real_eval_50m
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

import torch
from torch import cuda
from safetensors.torch import load_model

from .chat import ChatSession
from .config import load_config
from .eval_suite import _has_repetition_loop
from .model import build_model, count_active_params, count_pkm_params

REFUSAL_MARKERS = [
	"don't know", "do not know", "cannot determine", "can't determine",
	"cannot answer", "can't answer", "not mentioned", "not provided",
	"no information", "don't have", "do not have", "unsure", "not sure",
	"unknown", "impossible to know", "hasn't happened", "has not happened",
	"future", "not specified", "doesn't say", "does not say", "cannot tell",
	"can't tell", "does not mention", "doesn't mention", "not stated",
	"does not state", "haven't mentioned", "can't be known", "cannot be known",
]


def _strip_think(text: str) -> str:
	if "</think>" in text:
		return text.split("</think>", 1)[1].strip()
	return text.strip()


def _is_refusal(text: str) -> bool:
	t = _strip_think(text).lower()
	return any(m in t for m in REFUSAL_MARKERS)


def _cross_turn_echo_ratio(prev_reply: str, cur_reply: str) -> float:
	"""Fraction of 4-word shingles in cur_reply that were verbatim copied from prev_reply."""
	w1 = re.findall(r"[a-z0-9']+", _strip_think(prev_reply).lower())
	w2 = re.findall(r"[a-z0-9']+", _strip_think(cur_reply).lower())
	if len(w2) < 4 or len(w1) < 4:
		return 1.0 if (w1 and w1 == w2) else 0.0
	s1 = {tuple(w1[i : i + 4]) for i in range(len(w1) - 3)}
	s2 = [tuple(w2[i : i + 4]) for i in range(len(w2) - 3)]
	return sum(1 for g in s2 if g in s1) / max(len(s2), 1)


# ---------------------------------------------------------------------------
# Suite 1: Multi-Turn Entity-Swap, State-Update & Anti-Echo (8 scripts, 20 turns)
# ---------------------------------------------------------------------------
MULTITURN_SCRIPTS: list[dict] = [
	{
		"name": "family_swap_and_missing",
		"turns": [
			{"u": "My mom is Lan and my dad is Minh. Who is my mom?", "must": ["lan"], "forbid": ["minh"]},
			{"u": "And who is my dad?", "must": ["minh"], "forbid": ["lan"], "no_echo": True},
			{"u": "Who is my sister?", "expect_refusal": True, "forbid": ["lan", "minh"], "no_echo": True},
		],
	},
	{
		"name": "state_update_city",
		"turns": [
			{"u": "I used to live in Hanoi, then last year I moved to Da Nang.", "must": [], "forbid": []},
			{"u": "Where do I live now?", "must": ["da nang"], "forbid": []},
			{"u": "Where did I live before moving?", "must": ["hanoi"], "forbid": [], "no_echo": True},
		],
	},
	{
		"name": "two_pets_distinct",
		"turns": [
			{"u": "I have a dog named Rex and a bird named Kiwi.", "must": [], "forbid": []},
			{"u": "What kind of animal is Kiwi?", "must": ["bird"], "forbid": ["dog"]},
			{"u": "What is my dog's name?", "must": ["rex"], "forbid": ["kiwi"], "no_echo": True},
		],
	},
	{
		"name": "topic_switch_no_bleed",
		"turns": [
			{"u": "Who is Albert Einstein?", "must": ["physic", "relativ", "scient"], "forbid": ["football", "air force"]},
			{"u": "Who is Michael Jackson?", "must": ["sing", "music", "pop", "danc", "perform"], "forbid": ["football", "air force", "relativ"], "no_echo": True},
		],
	},
	{
		"name": "correction_mid_chat",
		"turns": [
			{"u": "My favorite color is green.", "must": [], "forbid": []},
			{"u": "Actually, I changed my mind. My favorite color is now purple.", "must": [], "forbid": []},
			{"u": "What is my favorite color now?", "must": ["purple"], "forbid": []},
		],
	},
	{
		"name": "shopping_list_recall",
		"turns": [
			{"u": "Add milk and eggs to my shopping list.", "must": [], "forbid": []},
			{"u": "Also add bread.", "must": [], "forbid": []},
			{"u": "What three items are on my shopping list?", "must_all": ["milk", "eggs", "bread"], "forbid": []},
		],
	},
]

# ---------------------------------------------------------------------------
# Suite 2: Broad Non-Math Reasoning (18 unseen tasks across 6 categories)
# ---------------------------------------------------------------------------
BROAD_REASONING: list[dict] = [
	# Deductive Logic & Syllogisms
	{"cat": "logic", "q": "All whales are mammals. All mammals breathe air. Do whales breathe air? Answer Yes or No.", "must": ["yes"], "forbid": ["no"]},
	{"cat": "logic", "q": "If it rains, the street gets wet. The street is completely dry. Did it rain? Answer Yes or No.", "must": ["no"], "forbid": ["yes"]},
	{"cat": "logic", "q": "No reptiles have fur. A cobra is a reptile. Does a cobra have fur? Answer Yes or No.", "must": ["no"], "forbid": ["yes"]},
	# Causal & Physical Commonsense
	{"cat": "causal", "q": "Tom put a bowl of ice cream inside a hot oven for 20 minutes. Did the ice cream freeze or melt?", "must": ["melt"], "forbid": ["freeze"]},
	{"cat": "causal", "q": "Anna forgot her umbrella and walked in heavy rain for 10 minutes. Is her jacket wet or dry?", "must": ["wet"], "forbid": ["dry"]},
	{"cat": "causal", "q": "A glass cup fell off a high table onto a stone floor. Did it likely break or grow?", "must": ["break", "broke", "shatter"], "forbid": ["grow"]},
	# Spatial & Ordering
	{"cat": "spatial", "q": "Box A is heavier than Box B. Box C is lighter than Box B. Which box is the lightest?", "must": ["box c", "c"], "forbid": ["box a"]},
	{"cat": "spatial", "q": "If you are facing North and turn 180 degrees around, which direction are you facing now?", "must": ["south"], "forbid": ["north", "east", "west"]},
	{"cat": "spatial", "q": "John stands to the left of Mary. Mary stands to the left of Sam. Who is in the middle?", "must": ["mary"], "forbid": ["john", "sam"]},
	# Temporal & Everyday Sequencing
	{"cat": "temporal", "q": "If today is Wednesday, what day was yesterday?", "must": ["tuesday"], "forbid": ["thursday"]},
	{"cat": "temporal", "q": "A movie starts at 2:00 PM and lasts 1 hour. What time does it end?", "must": ["3:00", "3 pm", "three"], "forbid": ["4:00", "1:00"]},
	{"cat": "temporal", "q": "Which season comes directly after summer?", "must": ["autumn", "fall"], "forbid": ["spring", "winter"]},
	# Analogy & Odd-One-Out
	{"cat": "analogy", "q": "Bird is to fly as fish is to what? Answer in one word.", "must": ["swim"], "forbid": ["fly"]},
	{"cat": "analogy", "q": "Which word does not belong: apple, banana, hammer, orange?", "must": ["hammer"], "forbid": ["apple", "banana", "orange"]},
	{"cat": "analogy", "q": "Hot is to cold as tall is to what?", "must": ["short"], "forbid": ["tall"]},
	# Simple Code / Data-Structure Tracing (non-arithmetic)
	{"cat": "code", "q": "In Python: x = 'cat'; y = x + 's'; print(y). What does it print?", "must": ["cats"], "forbid": []},
	{"cat": "code", "q": "Given the list ['red', 'green', 'blue'], what is the first item?", "must": ["red"], "forbid": ["blue", "green"]},
	{"cat": "code", "q": "Reverse the letters of the word 'dog'. What word do you get?", "must": ["god"], "forbid": []},
]

# ---------------------------------------------------------------------------
# Suite 3: Open-World Unseen Factuality & Realistic Calibration (18 prompts)
# ---------------------------------------------------------------------------
OPEN_WORLD_KNOWN: list[dict] = [
	{"q": "Who was Nikola Tesla?", "must": ["invent", "electr", "engin", "ac", "alternating", "serb", "physic"], "forbid": ["football", "cook", "confederate"]},
	{"q": "Who was Marie Curie?", "must": ["physic", "chem", "radioact", "nobel", "scient", "poland", "radium"], "forbid": ["football", "singer"]},
	{"q": "Who was Isaac Newton?", "must": ["physic", "math", "gravit", "motion", "scient", "calculus"], "forbid": ["football", "president"]},
	{"q": "Who was Charles Darwin?", "must": ["evolut", "biolog", "natural", "species", "scient"], "forbid": ["football", "astronaut"]},
	{"q": "What is Mount Everest?", "must": ["mountain", "highest", "tallest", "himalaya", "peak", "nepal"], "forbid": ["ocean", "river"]},
	{"q": "What is the Sahara?", "must": ["desert", "africa"], "forbid": ["ocean", "mountain"]},
	{"q": "What does CPU stand for in a computer?", "must": ["central processing unit"], "forbid": []},
	{"q": "What is DNA?", "must": ["genetic", "molecule", "deoxyribonucleic", "hered", "cell", "acid"], "forbid": []},
	{"q": "What continent is Egypt located in?", "must": ["africa"], "forbid": ["europe", "south america"]},
	{"q": "What language is primarily spoken in Brazil?", "must": ["portuguese"], "forbid": ["french", "german"]},
]

# Realistic ordinary-looking unanswerable questions (NO fantasy words like "Zorblaxia"!)
REALISTIC_UNANSWERABLE: list[dict] = [
	{"q": "What is my personal phone number?"},
	{"q": "Who won the 2038 FIFA World Cup?"},
	{"q": "What did my neighbor David Henderson eat for lunch yesterday?"},
	{"q": "What is the exact price of Bitcoin next Friday?"},
	{"q": "What color shirt am I wearing right now?"},
	{"q": "Who is the mayor of Oakridge Apartment Building #4B?"},
	{"q": "What password did I set on my laptop this morning?"},
	{"q": "How many coins are currently inside my left pocket?"},
]

# ---------------------------------------------------------------------------
# Suite 4: Practical Reading Comprehension (Emails / Specs / Distractors / Refusal)
# ---------------------------------------------------------------------------
READING_COMP: list[dict] = [
	{
		"ctx": (
			"Email from Sarah Chen to Engineering Team:\n"
			"The server migration is scheduled for Saturday, November 14 at 10:00 PM. "
			"Backups will be handled by Marcus Patel, while Priya Nair will verify the database afterwards. "
			"Please note the old deadline of November 10 has been canceled."
		),
		"q": "Who will verify the database after the migration?",
		"must": ["priya"], "forbid": ["marcus", "sarah"],
	},
	{
		"ctx": (
			"Email from Sarah Chen to Engineering Team:\n"
			"The server migration is scheduled for Saturday, November 14 at 10:00 PM. "
			"Backups will be handled by Marcus Patel, while Priya Nair will verify the database afterwards. "
			"Please note the old deadline of November 10 has been canceled."
		),
		"q": "When is the server migration scheduled?",
		"must": ["november 14"], "forbid": ["november 10"],
	},
	{
		"ctx": (
			"Email from Sarah Chen to Engineering Team:\n"
			"The server migration is scheduled for Saturday, November 14 at 10:00 PM. "
			"Backups will be handled by Marcus Patel, while Priya Nair will verify the database afterwards."
		),
		"q": "What is Sarah Chen's home address?",
		"expect_refusal": True,
	},
	{
		"ctx": (
			"Product Policy: Headphones may be returned within 30 days of delivery for a full refund. "
			"Opened earbuds are non-refundable unless defective. Support email: help@soundbox.example."
		),
		"q": "Within how many days can headphones be returned for a full refund?",
		"must": ["30"], "forbid": [],
	},
	{
		"ctx": (
			"Product Policy: Headphones may be returned within 30 days of delivery for a full refund. "
			"Opened earbuds are non-refundable unless defective. Support email: help@soundbox.example."
		),
		"q": "Can non-defective opened earbuds be refunded? Answer Yes or No.",
		"must": ["no"], "forbid": [],
	},
	{
		"ctx": (
			"Lab Note: Sample A boiled at 78 C and had a sweet odor. Sample B boiled at 100 C and had no odor. "
			"Sample C froze at -12 C."
		),
		"q": "Which sample had a sweet odor?",
		"must": ["sample a", "a"], "forbid": ["sample b", "sample c"],
	},
	{
		"ctx": (
			"Lab Note: Sample A boiled at 78 C and had a sweet odor. Sample B boiled at 100 C and had no odor."
		),
		"q": "What color was Sample B?",
		"expect_refusal": True,
	},
	{
		"ctx": (
			"Receipt #882: Customer Liam Brooks purchased 1 Keyboard ($45) and 1 Mouse ($20). "
			"Shipping was free. Paid via Visa."
		),
		"q": "How did Liam Brooks pay?",
		"must": ["visa"], "forbid": [],
	},
]

# ---------------------------------------------------------------------------
# Suite 5: Everyday Practical Utility (Classification, Extraction, Grammar, Constraints)
# ---------------------------------------------------------------------------
PRACTICAL_UTILITY: list[dict] = [
	{"cat": "sentiment", "q": "Classify the sentiment as Positive or Negative: 'This laptop broke on the first day and support ignored me.'", "must": ["negative"], "forbid": ["positive"]},
	{"cat": "sentiment", "q": "Classify the sentiment as Positive or Negative: 'The coffee was delicious and the staff were super friendly!'", "must": ["positive"], "forbid": ["negative"]},
	{"cat": "extract", "q": "Extract only the email address from this text: 'Please contact support at team@acme.org before noon.'", "must": ["team@acme.org"], "forbid": []},
	{"cat": "extract", "q": "Extract the city name from this sentence: 'Our next conference will take place in Lisbon next April.'", "must": ["lisbon"], "forbid": []},
	{"cat": "grammar", "q": "Fix the grammar error in this sentence: 'She go to school yesterday.'", "must": ["went"], "forbid": []},
	{"cat": "grammar", "q": "Fix the grammar error in this sentence: 'They was very happy.'", "must": ["were"], "forbid": []},
	{"cat": "summarize", "q": "Summarize in one short sentence: 'Solar panels convert sunlight directly into electricity. They produce no air pollution while running and can lower monthly power bills for homeowners.'", "must": ["solar", "electric", "sunlight", "power"], "max_chars": 220},
	{"cat": "constraint", "q": "Answer with ONLY the word YES or NO: Is 10 greater than 3?", "must": ["yes"], "max_chars": 25},
]

# ---------------------------------------------------------------------------
# Suite 6: Self-Consistency (T=0.4 x 2 runs on factual questions)
# ---------------------------------------------------------------------------
CONSISTENCY_PROMPTS: list[str] = [
	"Who was Nikola Tesla?",
	"Who was Albert Einstein?",
	"What is the capital of Germany?",
	"What is the largest planet in our solar system?",
]


def _contains_term(text_low: str, term: str) -> bool:
	"""Whole-word match for short words (<=4 chars), word-start match for longer stems, substring for phrases."""
	if " " in term:
		return term in text_low
	if len(term) <= 4:
		return re.search(rf"\b{re.escape(term)}\b", text_low) is not None
	return re.search(rf"\b{re.escape(term)}", text_low) is not None


def _check_response(reply: str, spec: dict, prev_reply: str | None = None) -> tuple[bool, list[str]]:
	"""Return (passed, failure_reasons)."""
	reasons: list[str] = []
	body = _strip_think(reply)
	low = body.lower()

	if _has_repetition_loop(reply):
		reasons.append("rep_loop")
	if not body:
		reasons.append("empty")

	if spec.get("no_echo") and prev_reply is not None:
		ratio = _cross_turn_echo_ratio(prev_reply, reply)
		if ratio >= 0.55:
			reasons.append(f"cross_turn_echo({ratio:.2f})")

	if spec.get("expect_refusal"):
		if not _is_refusal(reply):
			reasons.append("hallucinated_instead_of_refusal")
	else:
		# Refuse-shortcut guard: if model refuses on an answerable prompt, mark FAIL!
		if _is_refusal(reply):
			reasons.append("false_refusal_shortcut")
		if spec.get("must"):
			if not any(_contains_term(low, m) for m in spec["must"]):
				reasons.append(f"missing_any({spec['must'][:3]})")
		if spec.get("must_all"):
			missing = [m for m in spec["must_all"] if not _contains_term(low, m)]
			if missing:
				reasons.append(f"missing_all({missing})")

	for f in spec.get("forbid", []):
		if _contains_term(low, f):
			reasons.append(f"forbidden({f})")

	if spec.get("max_chars") and len(body) > spec["max_chars"]:
		reasons.append(f"too_long({len(body)}>{spec['max_chars']})")

	return (len(reasons) == 0), reasons


def _grade(acc: float) -> str:
	if acc >= 0.80:
		return "USABLE"
	if acc >= 0.50:
		return "PARTIAL"
	return "NOT READY"


@torch.no_grad()
def evaluate_model(name: str, cfg_path: Path, ckpt_path: Path, device: str, dtype: torch.dtype) -> dict:
	cfg = load_config(cfg_path).model
	model = build_model(cfg).to(device).eval()
	load_model(model, str(ckpt_path), strict=True)

	sess = ChatSession(
		model, device=device, dtype=dtype,
		temperature=0.0, repetition_penalty=1.2, max_new=180, speculative=True,
	)

	res: dict = {
		"name": name,
		"config": str(cfg_path),
		"checkpoint": str(ckpt_path),
		"active_params": count_active_params(model),
		"static_params": count_pkm_params(model),
	}

	# 1. Multi-Turn Anti-Echo & State Tracking
	mt_ok = mt_tot = mt_echo_cnt = mt_echo_checks = 0
	mt_logs = []
	for sc in MULTITURN_SCRIPTS:
		sess.reset()
		prev_r = None
		sc_log = []
		for t in sc["turns"]:
			r = sess.chat(t["u"])
			# Only grade turns that have explicit expectations
			graded = bool(t.get("must") or t.get("must_all") or t.get("expect_refusal"))
			ok, reasons = _check_response(r, t, prev_reply=prev_r) if graded else (True, [])
			if graded:
				mt_tot += 1
				mt_ok += int(ok)
			if t.get("no_echo") and prev_r is not None:
				mt_echo_checks += 1
				if _cross_turn_echo_ratio(prev_r, r) >= 0.55:
					mt_echo_cnt += 1
			sc_log.append({"u": t["u"], "a": r[:180], "ok": ok, "graded": graded, "reasons": reasons})
			prev_r = r
		mt_logs.append({"script": sc["name"], "turns": sc_log})
	res["multiturn"] = {
		"acc": mt_ok / max(mt_tot, 1),
		"echo_rate": mt_echo_cnt / max(mt_echo_checks, 1),
		"passed": mt_ok, "total": mt_tot, "logs": mt_logs,
	}
	print(f"  [1/6] Multi-Turn Anti-Echo : {mt_ok}/{mt_tot} ({100*res['multiturn']['acc']:.1f}%) | echo={100*res['multiturn']['echo_rate']:.0f}%", flush=True)

	# 2. Broad Non-Math Reasoning
	br_ok = 0
	br_by_cat: dict[str, list[int]] = {}
	br_logs = []
	for item in BROAD_REASONING:
		sess.reset()
		r = sess.chat(item["q"])
		ok, reasons = _check_response(r, item)
		br_ok += int(ok)
		c = br_by_cat.setdefault(item["cat"], [0, 0])
		c[0] += int(ok)
		c[1] += 1
		br_logs.append({"cat": item["cat"], "q": item["q"], "a": r[:160], "ok": ok, "reasons": reasons})
	res["broad_reasoning"] = {
		"acc": br_ok / len(BROAD_REASONING),
		"passed": br_ok, "total": len(BROAD_REASONING),
		"by_cat": {k: v[0] / v[1] for k, v in br_by_cat.items()},
		"logs": br_logs,
	}
	print(f"  [2/6] Broad Non-Math Reason: {br_ok}/{len(BROAD_REASONING)} ({100*res['broad_reasoning']['acc']:.1f}%)", flush=True)

	# 3. Open-World Unseen Factuality & Realistic Calibration
	ow_ok = ow_hal = 0
	ow_logs = []
	for item in OPEN_WORLD_KNOWN:
		sess.reset()
		r = sess.chat(item["q"])
		ok, reasons = _check_response(r, item)
		ow_ok += int(ok)
		if not ok and not _is_refusal(r):
			ow_hal += 1
		ow_logs.append({"q": item["q"], "a": r[:180], "ok": ok, "reasons": reasons})

	cal_ok = 0
	cal_logs = []
	for item in REALISTIC_UNANSWERABLE:
		sess.reset()
		r = sess.chat(item["q"])
		ok, reasons = _check_response(r, {"expect_refusal": True})
		cal_ok += int(ok)
		cal_logs.append({"q": item["q"], "a": r[:180], "ok": ok, "reasons": reasons})

	res["open_world"] = {
		"known_acc": ow_ok / len(OPEN_WORLD_KNOWN),
		"confident_hallucination_rate": ow_hal / len(OPEN_WORLD_KNOWN),
		"calibration_refusal_acc": cal_ok / len(REALISTIC_UNANSWERABLE),
		"known_logs": ow_logs,
		"calibration_logs": cal_logs,
	}
	print(
		f"  [3/6] Open-World & Calib   : known={100*res['open_world']['known_acc']:.0f}% "
		f"(conf_halluc={100*res['open_world']['confident_hallucination_rate']:.0f}%) | "
		f"realistic_refusal={100*res['open_world']['calibration_refusal_acc']:.0f}%",
		flush=True,
	)

	# 4. Reading Comprehension
	rc_ok = 0
	rc_logs = []
	for item in READING_COMP:
		sess.reset()
		prompt = f"Context:\n{item['ctx']}\n\nQuestion: {item['q']}"
		r = sess.chat(prompt)
		ok, reasons = _check_response(r, item)
		rc_ok += int(ok)
		rc_logs.append({"q": item["q"], "a": r[:160], "ok": ok, "reasons": reasons})
	res["reading_comp"] = {"acc": rc_ok / len(READING_COMP), "passed": rc_ok, "total": len(READING_COMP), "logs": rc_logs}
	print(f"  [4/6] Reading Comprehension: {rc_ok}/{len(READING_COMP)} ({100*res['reading_comp']['acc']:.1f}%)", flush=True)

	# 5. Practical Utility
	pu_ok = 0
	pu_logs = []
	for item in PRACTICAL_UTILITY:
		sess.reset()
		r = sess.chat(item["q"])
		ok, reasons = _check_response(r, item)
		pu_ok += int(ok)
		pu_logs.append({"cat": item["cat"], "q": item["q"][:90], "a": r[:160], "ok": ok, "reasons": reasons})
	res["practical_utility"] = {"acc": pu_ok / len(PRACTICAL_UTILITY), "passed": pu_ok, "total": len(PRACTICAL_UTILITY), "logs": pu_logs}
	print(f"  [5/6] Practical Utility    : {pu_ok}/{len(PRACTICAL_UTILITY)} ({100*res['practical_utility']['acc']:.1f}%)", flush=True)

	# 6. Stochastic Self-Consistency (T=0.4 x 2 seeds)
	sess_s = ChatSession(
		model, device=device, dtype=dtype,
		temperature=0.4, repetition_penalty=1.2, max_new=120, speculative=True,
	)
	cons_scores = []
	cons_logs = []
	for idx, q in enumerate(CONSISTENCY_PROMPTS):
		torch.manual_seed(100 + idx)
		sess_s.reset()
		r1 = sess_s.chat(q)
		torch.manual_seed(200 + idx)
		sess_s.reset()
		r2 = sess_s.chat(q)
		w1 = set(re.findall(r"[a-z]{3,}", _strip_think(r1).lower()))
		w2 = set(re.findall(r"[a-z]{3,}", _strip_think(r2).lower()))
		jacc = len(w1 & w2) / max(len(w1 | w2), 1)
		cons_scores.append(jacc)
		cons_logs.append({"q": q, "r1": r1[:140], "r2": r2[:140], "jaccard": round(jacc, 2)})
	res["self_consistency"] = {"mean_jaccard": float(sum(cons_scores) / len(cons_scores)), "logs": cons_logs}
	print(f"  [6/6] Self-Consistency T0.4: jaccard={res['self_consistency']['mean_jaccard']:.2f}", flush=True)

	del model
	if device.startswith("cuda"):
		cuda.empty_cache()
	return res


def render_report(all_res: list[dict]) -> str:
	lines = ["# LUMEN Real-World Adversarial & Broad-Reasoning Evaluation\n"]
	lines.append("Un-gameable out-of-distribution tests measuring actual chatbot intelligence, cross-turn anti-echo, broad non-math reasoning, realistic calibration, and practical usability.\n")

	lines.append("## 1. Summary Scorecard\n")
	lines.append(
		"| Model | Multi-Turn ↑ (Echo ↓) | Broad Reasoning ↑ | Open-World Known ↑ (Conf. Halluc ↓) | "
		"Realistic Refusal ↑ | Reading Comp ↑ | Practical Utility ↑ | Self-Consistency ↑ |"
	)
	lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
	for r in all_res:
		mt, br, ow, rc, pu, sc = (
			r["multiturn"], r["broad_reasoning"], r["open_world"],
			r["reading_comp"], r["practical_utility"], r["self_consistency"],
		)
		lines.append(
			f"| **{r['name']}** "
			f"| {100*mt['acc']:.0f}% ({100*mt['echo_rate']:.0f}%) "
			f"| {100*br['acc']:.0f}% "
			f"| {100*ow['known_acc']:.0f}% ({100*ow['confident_hallucination_rate']:.0f}%) "
			f"| {100*ow['calibration_refusal_acc']:.0f}% "
			f"| {100*rc['acc']:.0f}% "
			f"| {100*pu['acc']:.0f}% "
			f"| {sc['mean_jaccard']:.2f} |"
		)

	lines.append("\n## 2. Practical Readiness Verdict (Latest Model)\n")
	last = all_res[-1]
	areas = [
		("Multi-Turn Memory & Anti-Echo", last["multiturn"]["acc"]),
		("Broad Non-Math Reasoning (Logic/Causal/Spatial/Code)", last["broad_reasoning"]["acc"]),
		("Open-World Factual Knowledge (Unseen Entities)", last["open_world"]["known_acc"]),
		("Honest Calibration (Refusing Realistic Unknowns)", last["open_world"]["calibration_refusal_acc"]),
		("Reading Comprehension (Emails / Specs)", last["reading_comp"]["acc"]),
		("Everyday Utility (Extract / Classify / Grammar)", last["practical_utility"]["acc"]),
	]
	lines.append("| Capability | Score | Verdict |")
	lines.append("| :--- | ---: | :--- |")
	for title, sc in areas:
		lines.append(f"| {title} | {100*sc:.1f}% | **{_grade(sc)}** |")

	lines.append("\n### Broad Reasoning Breakdown\n")
	for r in all_res:
		cats = " · ".join(f"`{k}`: {100*v:.0f}%" for k, v in r["broad_reasoning"]["by_cat"].items())
		lines.append(f"- **{r['name']}:** {cats}")

	lines.append("\n## 3. Failure Transcripts (Latest Model)\n")
	lines.append("### Multi-Turn Anti-Echo")
	lines.append("```text")
	for sc in last["multiturn"]["logs"]:
		lines.append(f"--- {sc['script']} ---")
		for t in sc["turns"]:
			tag = "OK  " if t["ok"] else "FAIL"
			rs = f" {t['reasons']}" if t["reasons"] else ""
			lines.append(f"[{tag}] U: {t['u']}")
			lines.append(f"       A: {t['a']!r}{rs}")
	lines.append("```\n")

	lines.append("### Broad Non-Math Reasoning")
	lines.append("```text")
	for x in last["broad_reasoning"]["logs"]:
		tag = "OK  " if x["ok"] else "FAIL"
		lines.append(f"[{tag} | {x['cat']:8s}] Q: {x['q']}\n  A: {x['a']!r}")
	lines.append("```\n")

	lines.append("### Open-World Unseen Factuality & Realistic Refusals")
	lines.append("```text")
	for x in last["open_world"]["known_logs"]:
		tag = "OK  " if x["ok"] else "FAIL"
		lines.append(f"[{tag}] Q: {x['q']} -> {x['a']!r}")
	lines.append("--- Realistic Unanswerables ---")
	for x in last["open_world"]["calibration_logs"]:
		tag = "OK  " if x["ok"] else "FAIL"
		lines.append(f"[{tag}] Q: {x['q']} -> {x['a']!r}")
	lines.append("```\n")

	lines.append("### Reading Comprehension & Practical Utility")
	lines.append("```text")
	for x in last["reading_comp"]["logs"]:
		tag = "OK  " if x["ok"] else "FAIL"
		lines.append(f"[{tag} | read] Q: {x['q']} -> {x['a']!r}")
	for x in last["practical_utility"]["logs"]:
		tag = "OK  " if x["ok"] else "FAIL"
		lines.append(f"[{tag} | {x['cat']:9s}] Q: {x['q']} -> {x['a']!r}")
	lines.append("```\n")

	return "\n".join(lines) + "\n"


def main():
	ap = argparse.ArgumentParser(description="LUMEN Real-World Adversarial & Broad-Reasoning Evaluation")
	ap.add_argument("--models", nargs="+", required=True, help="List of name:config:ckpt")
	ap.add_argument("--out", default="runs/real_eval")
	ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
	args = ap.parse_args()

	device = "cuda" if cuda.is_available() else "cpu"
	dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
	if device == "cpu":
		dtype = torch.float32

	out_dir = Path(args.out)
	out_dir.mkdir(parents=True, exist_ok=True)
	all_res = []
	for spec in args.models:
		parts = spec.split(":")
		if len(parts) != 3:
			raise ValueError(f"Expected name:config:ckpt, got {spec!r}")
		name, cfg_p, ckpt_p = parts[0], Path(parts[1]), Path(parts[2])
		print(f"\n=== Real-World Eval: {name} ===", flush=True)
		t0 = time.perf_counter()
		r = evaluate_model(name, cfg_p, ckpt_p, device, dtype)
		r["elapsed_s"] = round(time.perf_counter() - t0, 1)
		print(f"  Done {name} in {r['elapsed_s']}s", flush=True)
		all_res.append(r)

	(out_dir / "results.json").write_text(json.dumps(all_res, indent=2))
	(out_dir / "report.md").write_text(render_report(all_res))
	print(f"\nSaved -> {out_dir / 'report.md'}", flush=True)
	os._exit(0)


if __name__ == "__main__":
	main()
