"""Build Stage 2C Deep Encyclopedia Knowledge-Fill & Stage 3C Broad Multi-Domain Hybrid Reasoning SFT.

Fixes all 4 failure modes diagnosed by `lumen.real_eval`:
  1. Zero Shortcut Collapse:
     - Capped unanswerable reading-comp ratio (15%), 12+ varied context-aware refusals (no canned copy).
     - Strict 50/50 Yes/No balance on BoolQ & deductive logic with evidence-quoting <think>.
     - LUMEN identity greetings capped at ~300 diverse examples (<0.3% of dataset).
  2. Multi-Turn Anti-Echo & State Tracking (completely disjoint from `real_eval.py` test items):
     - Role/slot swap turns (teacher/student, brother/sister, laptop/phone, etc.), state updates,
       list build/edit, and hard cross-topic switches pairing distinct real Wikipedia/TriviaQA entities.
  3. Broad Non-Math Hybrid Reasoning (<think> + LatentPredictor):
     - Deductive logic / syllogisms / modus tollens (50/50 Yes/No)
     - Causal commonsense (PIQA train split)
     - Spatial / ordering / compass / temporal / analogy / odd-one-out
     - Non-math Python string/list/if-else tracing & word reversal
     - Everyday practical utility (SST-2 sentiment, structured extraction, JSON, grammar fix, 1-sent summary)
  4. Deep Open-World Encyclopedia Knowledge + Realistic Calibration:
     - Stage 2C streams high-importance English Wikipedia lead sections (~400 MB+ dense factual summaries)
       plus 70k TriviaQA train pairs into the 80M Engram static memory.
     - Stage 3C includes 12k real Wikipedia-lead "Who was / What is X?" QA + 8k TriviaQA + realistic
       ordinary-world unanswerables (future years, private user info, live prices — NO fantasy words).

Usage:
    python -m lumen.prepare_broad_data --data-dir data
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
	"You are LUMEN, an honest AI assistant. Read the context carefully, reason step by step when needed, and say clearly if information is missing or unknown.",
	"",
]

REFUSAL_TEMPLATES_PASSAGE = [
	"That detail is not mentioned in the passage.",
	"The provided text does not state that.",
	"There is no information about that in the context above.",
	"The passage doesn't give that information.",
	"I can't tell from the passage alone because it isn't mentioned.",
	"That isn't specified anywhere in the text.",
	"Based on the text provided, that information is missing.",
	"The context does not answer that question.",
]

REFUSAL_TEMPLATES_REALISTIC = [
	"I don't know that — I have no access to private or real-time information.",
	"I can't answer that because I don't have access to that information.",
	"I'm not sure; that isn't something I can know.",
	"I don't have any way of knowing that.",
	"That can't be known right now, so I shouldn't guess.",
	"I don't have reliable information about that.",
	"Sorry, I don't know — that information isn't available to me.",
	"I cannot know that without being told or looking up live information.",
]


def _maybe_sys(rng: random.Random, msgs: list[dict[str, str]]) -> dict:
	sp = rng.choice(SYSTEM_PROMPTS)
	if sp:
		return {"messages": [{"role": "system", "content": sp}] + msgs}
	return {"messages": msgs}


def _first_sentences(text: str, max_sents: int = 2, max_chars: int = 420) -> str:
	"""Extract clean opening 1..max_sents sentences from a Wikipedia lead paragraph."""
	lead = text.split("\n\n", 1)[0].strip()
	lead = re.sub(r"\s+", " ", lead)
	# Split on sentence boundary followed by space + uppercase
	parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", lead)
	out = " ".join(parts[:max_sents]).strip()
	if len(out) > max_chars:
		cut = out[:max_chars].rfind(".")
		out = out[: cut + 1] if cut > 80 else out[:max_chars].rstrip() + "..."
	return out


def _clean_gsm8k(raw: str) -> tuple[str, str]:
	if "####" in raw:
		body, final = raw.rsplit("####", 1)
	else:
		body, final = raw, ""
	body = re.sub(r"<<[^>]+>>", "", body).strip()
	final = final.strip().replace(",", "")
	return body, final


# ---------------------------------------------------------------------------
# Procedural Generators (100% disjoint vocabulary from `real_eval.py`!)
# ---------------------------------------------------------------------------
_P_NAMES = [
	"Daniel", "Rachel", "Victor", "Hannah", "Omar", "Chloe", "Tariq", "Grace",
	"Kevin", "Naomi", "Mateo", "Irene", "Lucas", "Tessa", "Arjun", "Clara",
	"Ben", "Nora", "Felix", "Maya", "Owen", "Zara", "Hugo", "Lina",
]
_P_CITIES = [
	"Boston", "Vienna", "Osaka", "Montreal", "Bangkok", "Munich", "Warsaw",
	"Denver", "Milan", "Stockholm", "Seoul", "Geneva", "Portland", "Athens",
]
_P_ITEMS = [
	"coffee", "rice", "butter", "pasta", "apples", "cheese", "tea", "oats",
	"soap", "batteries", "notebooks", "bananas", "tomatoes", "yogurt", "sugar",
]
_P_COLORS = ["crimson", "amber", "teal", "ivory", "indigo", "maroon", "coral", "cyan", "beige", "navy"]
_P_ANIMALS = ["hamster", "rabbit", "turtle", "parrot", "ferret", "goldfish", "pony", "gecko"]
_P_PET_NAMES = ["Biscuit", "Nori", "Pepper", "Mochi", "Ziggy", "Pebble", "Clover", "Waffles", "Socks", "Bean"]


def gen_multiturn_anti_echo(rng: random.Random, n: int, wiki_qa_pool: list[tuple[str, str]]) -> list[dict]:
	"""Multi-turn role-swap, state-update, list-tracking, and hard topic-switch dialogues."""
	rows: list[dict] = []
	role_pairs = [
		("brother", "sister", "cousin"),
		("teacher", "coach", "principal"),
		("manager", "designer", "intern"),
		("aunt", "uncle", "grandfather"),
		("doctor", "dentist", "pharmacist"),
		("neighbor", "roommate", "landlord"),
	]
	for i in range(n):
		kind = i % 5
		if kind == 0:
			# Entity-role swap + unmentioned third role refusal!
			r1, r2, r3 = rng.choice(role_pairs)
			n1, n2 = rng.sample(_P_NAMES, 2)
			ref = rng.choice(REFUSAL_TEMPLATES_PASSAGE)
			msgs = [
				{"role": "user", "content": f"My {r1} is {n1} and my {r2} is {n2}. Who is my {r1}?"},
				{"role": "assistant", "content": f"Your {r1} is {n1}."},
				{"role": "user", "content": rng.choice([f"And who is my {r2}?", f"My {r2} is?", f"What about my {r2}?"])},
				{"role": "assistant", "content": f"Your {r2} is {n2}."},
				{"role": "user", "content": f"Who is my {r3}?"},
				{"role": "assistant", "content": f"You haven't mentioned your {r3}. {ref}"},
			]
		elif kind == 1:
			# State update: before vs now (asks BOTH directions!)
			c_old, c_new = rng.sample(_P_CITIES, 2)
			msgs = [
				{"role": "user", "content": f"I used to work in {c_old}, then two years ago I relocated to {c_new}."},
				{"role": "assistant", "content": f"Got it — you moved from {c_old} to {c_new}."},
				{"role": "user", "content": "Which city do I work in now?"},
				{"role": "assistant", "content": f"You currently work in {c_new}."},
				{"role": "user", "content": "Which city did I work in before moving?"},
				{"role": "assistant", "content": f"Before moving, you worked in {c_old}."},
			]
		elif kind == 2:
			# Two pets / two objects distinct mapping
			a1, a2 = rng.sample(_P_ANIMALS, 2)
			p1, p2 = rng.sample(_P_PET_NAMES, 2)
			msgs = [
				{"role": "user", "content": f"I have a {a1} named {p1} and a {a2} named {p2}."},
				{"role": "assistant", "content": f"Sounds lovely! A {a1} named {p1} and a {a2} named {p2}."},
				{"role": "user", "content": f"What kind of animal is {p2}?"},
				{"role": "assistant", "content": f"{p2} is a {a2}."},
				{"role": "user", "content": f"What is my {a1}'s name?"},
				{"role": "assistant", "content": f"Your {a1}'s name is {p1}."},
			]
		elif kind == 3:
			# Correction mid-chat OR list accumulation
			if (i // 5) % 2 == 0:
				col1, col2 = rng.sample(_P_COLORS, 2)
				msgs = [
					{"role": "user", "content": f"My preferred theme color is {col1}."},
					{"role": "assistant", "content": f"Noted, your preferred theme color is {col1}."},
					{"role": "user", "content": f"Actually, scratch that. Change it to {col2}."},
					{"role": "assistant", "content": f"Updated! Your preferred theme color is now {col2}."},
					{"role": "user", "content": "What is my preferred theme color now?"},
					{"role": "assistant", "content": f"Your preferred theme color is {col2}."},
				]
			else:
				it1, it2, it3 = rng.sample(_P_ITEMS, 3)
				msgs = [
					{"role": "user", "content": f"Put {it1} and {it2} on my grocery list."},
					{"role": "assistant", "content": f"Added {it1} and {it2} to your grocery list."},
					{"role": "user", "content": f"Please also add {it3}."},
					{"role": "assistant", "content": f"Added {it3}. Your list now has {it1}, {it2}, and {it3}."},
					{"role": "user", "content": "What three items are on my grocery list?"},
					{"role": "assistant", "content": f"The three items on your grocery list are {it1}, {it2}, and {it3}."},
				]
		else:
			# Hard topic-switch pairing two UNRELATED real Wikipedia QAs to kill cross-turn bleed!
			if len(wiki_qa_pool) >= 2:
				(q1, a1), (q2, a2) = rng.sample(wiki_qa_pool, 2)
				msgs = [
					{"role": "user", "content": q1},
					{"role": "assistant", "content": a1},
					{"role": "user", "content": q2},
					{"role": "assistant", "content": a2},
				]
			else:
				continue
		rows.append(_maybe_sys(rng, msgs))
	return rows


def gen_broad_nonmath_reasoning(rng: random.Random, n: int) -> list[dict]:
	"""Diverse non-math reasoning: deductive logic (50/50 Yes/No), ordering, compass, time, analogy, Python trace."""
	rows: list[dict] = []

	syllogism_pos = [
		("pines", "trees", "have roots", "do pines have roots"),
		("eagles", "birds", "have feathers", "do eagles have feathers"),
		("sharks", "fish", "live in water", "do sharks live in water"),
		("squares", "rectangles", "have four right angles", "do squares have four right angles"),
		("roses", "flowers", "are plants", "are roses plants"),
		("salmon", "fish", "have gills", "do salmon have gills"),
		("wolves", "canines", "are mammals", "are wolves mammals"),
		("violins", "string instruments", "produce sound", "do violins produce sound"),
	]
	syllogism_neg = [
		("insects", "have backbones", "a beetle", "an insect", "does a beetle have a backbone"),
		("fish", "have lungs", "a trout", "a fish", "does a trout have lungs"),
		("mammals", "have scales", "an otter", "a mammal", "does an otter have scales"),
		("plants", "have brains", "a fern", "a plant", "does a fern have a brain"),
		("metals", "are gases at room temperature", "copper", "a metal", "is copper a gas at room temperature"),
		("amphibians", "have feathers", "a frog", "an amphibian", "does a frog have feathers"),
	]
	modus_tollens = [
		("the alarm rings", "everyone leaves the building", "everyone is still inside the building", "did the alarm ring"),
		("the battery is dead", "the screen stays dark", "the screen is glowing brightly", "is the battery dead"),
		("the oven is on", "the kitchen gets warm", "the kitchen is freezing cold", "is the oven on"),
		("the bridge is closed", "traffic stops", "traffic is flowing smoothly", "is the bridge closed"),
		("snow falls", "the roof turns white", "the roof is completely bare", "did snow fall"),
	]
	days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
	seasons = ["spring", "summer", "autumn", "winter"]
	compass = ["North", "East", "South", "West"]
	analogies = [
		("Painter", "brush", "writer", "pen"),
		("Doctor", "hospital", "teacher", "school"),
		("Glove", "hand", "shoe", "foot"),
		("Puppy", "dog", "kitten", "cat"),
		("Night", "moon", "day", "sun"),
		("Fast", "slow", "heavy", "light"),
		("Open", "closed", "full", "empty"),
		("Ear", "hear", "eye", "see"),
		("Knife", "cut", "broom", "sweep"),
		("Wheel", "car", "wing", "airplane"),
	]
	odd_groups = [
		(["carrot", "broccoli", "spinach"], ["wrench", "screwdriver", "pliers"]),
		(["guitar", "piano", "flute"], ["tractor", "bicycle", "bus"]),
		(["shirt", "jacket", "trousers"], ["spoon", "fork", "plate"]),
		(["sparrow", "pigeon", "hawk"], ["oak", "maple", "birch"]),
		(["copper", "iron", "silver"], ["cotton", "wool", "silk"]),
	]
	words_rev = ["star", "flow", "lamp", "desk", "frog", "ship", "note", "wolf", "trap", "drum", "mint", "clay"]

	for i in range(n):
		kind = i % 7
		if kind == 0:
			# Deductive logic: strictly balanced 50% Yes, 50% No!
			sub = i // 7
			if sub % 2 == 0:
				a, b, prop, q_tail = rng.choice(syllogism_pos)
				q = f"All {a} are {b}. All {b} {prop}. {q_tail.capitalize()}? Answer Yes or No."
				th = f"Since all {a} are {b}, and all {b} {prop}, it follows logically that {a} {prop}."
				ans = "Yes"
			elif sub % 4 == 1:
				cls, prop, ex, ex_cls, q_tail = rng.choice(syllogism_neg)
				q = f"No {cls} {prop}. {ex.capitalize()} is {ex_cls}. {q_tail.capitalize()}? Answer Yes or No."
				th = f"{ex.capitalize()} belongs to {cls}, and no {cls} {prop}, so the answer must be No."
				ans = "No"
			else:
				p, q_ev, not_q, q_tail = rng.choice(modus_tollens)
				q = f"If {p}, then {q_ev}. Right now, {not_q}. {q_tail.capitalize()}? Answer Yes or No."
				th = f"If {p} had happened, {q_ev} would be true. Since {not_q}, {p} did not happen."
				ans = "No"
			resp = f"<think>\n{th}\n</think>\n{ans}"
		elif kind == 1:
			# Ordering / Spatial (3 items: lightest, heaviest, or middle!)
			labels = rng.choice([("Crate X", "Crate Y", "Crate Z"), ("Jar 1", "Jar 2", "Jar 3"), tuple(rng.sample(_P_NAMES, 3))])
			a, b, c = labels  # order: a > b > c
			mode = rng.choice(["heavy", "line"])
			if mode == "heavy":
				ask = rng.choice(["heaviest", "lightest", "in the middle"])
				q = f"{a} is heavier than {b}. {c} is lighter than {b}. Which one is {ask}?"
				ans = a if ask == "heaviest" else (c if ask == "lightest" else b)
				th = f"From the facts: {a} > {b} and {b} > {c}, so the order from heaviest to lightest is {a}, {b}, {c}. The one that is {ask} is {ans}."
			else:
				q = f"{a} stands to the left of {b}. {b} stands to the left of {c}. Who is in the middle?"
				ans = b
				th = f"Left-to-right order is {a}, then {b}, then {c}. So {b} is in the middle."
			resp = f"<think>\n{th}\n</think>\n{ans}"
		elif kind == 2:
			# Compass turning (90 right, 90 left, 180)
			start_i = rng.randrange(4)
			turn = rng.choice([(1, "90 degrees right"), (3, "90 degrees left"), (2, "180 degrees around")])
			end_dir = compass[(start_i + turn[0]) % 4]
			q = f"If you are facing {compass[start_i]} and turn {turn[1]}, which direction are you facing now?"
			th = f"Starting at {compass[start_i]} and turning {turn[1]} points to {end_dir}."
			resp = f"<think>\n{th}\n</think>\n{end_dir}"
		elif kind == 3:
			# Temporal reasoning (days, clock duration, seasons)
			t_sub = rng.randrange(3)
			if t_sub == 0:
				d_i = rng.randrange(7)
				if rng.random() < 0.5:
					ans = days[(d_i - 1) % 7]
					q = f"If today is {days[d_i]}, what day was yesterday?"
					th = f"The day before {days[d_i]} is {ans}."
				else:
					ans = days[(d_i + 1) % 7]
					q = f"If today is {days[d_i]}, what day is tomorrow?"
					th = f"The day after {days[d_i]} is {ans}."
			elif t_sub == 1:
				hr = rng.randint(1, 9)
				dur = rng.choice([1, 2, 3])
				end_hr = hr + dur
				q = f"A workshop starts at {hr}:00 PM and lasts {dur} hour{'s' if dur > 1 else ''}. What time does it end?"
				ans = f"{end_hr}:00 PM"
				th = f"{hr}:00 PM + {dur} hour(s) = {end_hr}:00 PM."
			else:
				s_i = rng.randrange(4)
				ans = seasons[(s_i + 1) % 4]
				q = f"Which season comes directly after {seasons[s_i]}?"
				th = f"The cycle of seasons is spring -> summer -> autumn -> winter. After {seasons[s_i]} comes {ans}."
			resp = f"<think>\n{th}\n</think>\n{ans}"
		elif kind == 4:
			# Analogy & Odd-one-out
			if rng.random() < 0.5:
				a, b, c, d = rng.choice(analogies)
				q = f"{a} is to {b} as {c} is to what? Answer in one word."
				th = f"{a} relates to {b} in the same way {c} relates to {d}."
				resp = f"<think>\n{th}\n</think>\n{d}"
			else:
				g_main, g_odd = rng.choice(odd_groups)
				odd = rng.choice(g_odd)
				items = list(g_main) + [odd]
				rng.shuffle(items)
				q = f"Which word does not belong: {', '.join(items)}?"
				th = f"{', '.join(g_main)} belong to the same category, while {odd} is completely different."
				resp = f"<think>\n{th}\n</think>\n{odd}"
		elif kind == 5:
			# Python string/list/if-else tracing (non-math!)
			c_sub = rng.randrange(4)
			if c_sub == 0:
				w = rng.choice(["book", "tree", "cup", "hat", "pen", "car", "star", "lamp"])
				suf = rng.choice(["s", "ing", "ed", "er"])
				if suf in ("ing", "ed", "er"):
					w = rng.choice(["play", "jump", "work", "walk", "help", "cook"])
				ans = w + suf
				q = f"In Python: a = '{w}'; b = a + '{suf}'; print(b). What does it print?"
				th = f"Concatenating '{w}' and '{suf}' produces '{ans}'."
				resp = f"<think>\n{th}\n</think>\n{ans}"
			elif c_sub == 1:
				cols = rng.sample(_P_COLORS, 3)
				idx_name, idx = rng.choice([("first", 0), ("second", 1), ("last", 2)])
				ans = cols[idx]
				q = f"Given the list {cols!r}, what is the {idx_name} item?"
				th = f"The list items in order are 1st={cols[0]}, 2nd={cols[1]}, 3rd={cols[2]}. The {idx_name} item is {ans}."
				resp = f"<think>\n{th}\n</think>\n{ans}"
			elif c_sub == 2:
				w = rng.choice(words_rev)
				ans = w[::-1]
				q = f"Reverse the letters of the word '{w}'. What string do you get?"
				th = f"Reading '{w}' backwards letter by letter: {' -> '.join(list(ans))} gives '{ans}'."
				resp = f"<think>\n{th}\n</think>\n{ans}"
			else:
				val = rng.randint(1, 20)
				thr = rng.randint(5, 15)
				ans = "high" if val > thr else "low"
				q = f"In Python: x = {val}; print('high' if x > {thr} else 'low'). What is printed?"
				th = f"Check {val} > {thr}: {'True' if val > thr else 'False'}, so it prints '{ans}'."
				resp = f"<think>\n{th}\n</think>\n{ans}"
		else:
			# Physical causal commonsense (everyday scenarios disjoint from real_eval)
			scenarios = [
				("Maya left a wet towel outside under hot noon sunlight for 3 hours. Did the towel get wetter or drier?", "Hot sunlight evaporates water from the towel.", "Drier."),
				("Sam dropped a heavy metal key into a deep bucket of water. Did the key sink or float?", "Metal is much denser than water, so it sinks.", "It sank."),
				("Leo unplugged the desktop computer from the wall outlet. Did the computer stay on or turn off?", "A desktop computer has no battery, so unplugging it cuts power immediately.", "It turned off."),
				("Elena put a bottle of juice inside a freezer at -18 C overnight. Did the juice boil or freeze?", "Water-based liquids freeze below 0 C.", "It froze."),
				("Chris struck a match and held it to dry paper. Did the paper catch fire or turn to ice?", "Dry paper ignites when exposed to flame.", "It caught fire."),
				("Nina turned off all the lights in a windowless room at midnight. Is the room bright or dark?", "With no light source and no windows, the room becomes dark.", "Dark."),
			]
			q, th, ans = rng.choice(scenarios)
			resp = f"<think>\n{th}\n</think>\n{ans}"

		rows.append(_maybe_sys(rng, [{"role": "user", "content": q}, {"role": "assistant", "content": resp}]))
	return rows


def gen_practical_utility_and_emails(rng: random.Random, n: int) -> list[dict]:
	"""Realistic emails/receipts/policies reading-comp (85% answerable, 15% varied refusal) + extraction/grammar/constraints."""
	rows: list[dict] = []
	domains = ["northstar.io", "brightmail.net", "velvet.co", "harbor.org", "summit.dev"]
	methods = ["Mastercard", "PayPal", "Apple Pay", "bank transfer", "cash"]
	grammar_pairs = [
		("He go to work yesterday.", "He went to work yesterday."),
		("We was late for the train.", "We were late for the train."),
		("She don't like spicy food.", "She doesn't like spicy food."),
		("They has two bicycles.", "They have two bicycles."),
		("I seen that movie last week.", "I saw that movie last week."),
		("The dog chase the ball yesterday.", "The dog chased the ball yesterday."),
		("You is my best friend.", "You are my best friend."),
		("He runned very fast.", "He ran very fast."),
		("She eated breakfast early.", "She ate breakfast early."),
		("The childs are playing outside.", "The children are playing outside."),
	]

	for i in range(n):
		kind = i % 5
		if kind == 0:
			# Realistic email with 2 people and 2 dates (distractor resistance!)
			sender, p1, p2 = rng.sample(_P_NAMES, 3)
			old_d = f"October {rng.randint(2, 12)}"
			new_d = f"October {rng.randint(15, 28)}"
			ctx = (
				f"Email from {sender} to Operations:\n"
				f"The software release is scheduled for Friday, {new_d} at 9:00 AM. "
				f"Testing will be led by {p1}, while {p2} will write the release notes. "
				f"Note that the earlier date of {old_d} has been postponed."
			)
			sub = rng.randrange(10)
			if sub < 4:
				q = "Who will write the release notes?"
				resp = f"<think>\nThe email states that {p2} will write the release notes (while {p1} leads testing).\n</think>\n{p2}."
			elif sub < 8:
				q = "When is the software release scheduled?"
				resp = f"<think>\nThe email says the earlier date ({old_d}) was postponed and the release is scheduled for Friday, {new_d} at 9:00 AM.\n</think>\nFriday, {new_d} at 9:00 AM."
			else:
				q = f"What is {sender}'s phone number?"
				ref = rng.choice(REFUSAL_TEMPLATES_PASSAGE)
				resp = f"<think>\nThe email lists the release date and team roles, not {sender}'s phone number.\n</think>\n{ref}"
			rows.append(_maybe_sys(rng, [{"role": "user", "content": f"Context:\n{ctx}\n\nQuestion: {q}"}, {"role": "assistant", "content": resp}]))
		elif kind == 1:
			# Receipt / Policy extraction
			cust = rng.choice(_P_NAMES)
			pay = rng.choice(methods)
			days_ret = rng.choice([14, 15, 45, 60])
			if rng.random() < 0.5:
				ctx = f"Receipt #{rng.randint(100, 999)}: Customer {cust} ordered 2 Lamps ($30) and 1 Desk ($120). Paid via {pay}."
				q = f"How did {cust} pay?"
				resp = f"<think>\nThe receipt says: Paid via {pay}.\n</think>\n{pay}."
			else:
				ctx = f"Store Policy: Unopened jackets can be returned within {days_ret} days for a full refund. Custom tailored suits are final sale and non-refundable."
				if rng.random() < 0.5:
					q = "Can custom tailored suits be refunded? Answer Yes or No."
					resp = "<think>\nThe policy states custom tailored suits are final sale and non-refundable.\n</think>\nNo."
				else:
					q = "Within how many days can unopened jackets be returned?"
					resp = f"<think>\nThe policy states unopened jackets can be returned within {days_ret} days.\n</think>\n{days_ret} days."
			rows.append(_maybe_sys(rng, [{"role": "user", "content": f"Context:\n{ctx}\n\nQuestion: {q}"}, {"role": "assistant", "content": resp}]))
		elif kind == 2:
			# Exact email / city / JSON extraction
			nm = rng.choice(_P_NAMES)
			dom = rng.choice(domains)
			city = rng.choice(_P_CITIES)
			email = f"{nm.lower()}@{dom}"
			if rng.random() < 0.5:
				q = f"Extract only the email address from this text: 'Send your report to {email} by Friday evening.'"
				resp = email
			else:
				q = f"Extract the city name from this sentence: 'The annual summit will be held in {city} this autumn.'"
				resp = city
			rows.append(_maybe_sys(rng, [{"role": "user", "content": q}, {"role": "assistant", "content": resp}]))
		elif kind == 3:
			# Grammar correction
			bad, good = rng.choice(grammar_pairs)
			q = f"Fix the grammar error in this sentence: '{bad}'"
			rows.append(_maybe_sys(rng, [{"role": "user", "content": q}, {"role": "assistant", "content": good}]))
		else:
			# Strict YES/NO numeric comparison & constraint following
			a, b = rng.randint(1, 50), rng.randint(1, 50)
			while a == b:
				b = rng.randint(1, 50)
			ans = "YES" if a > b else "NO"
			q = f"Answer with ONLY the word YES or NO: Is {a} greater than {b}?"
			rows.append(_maybe_sys(rng, [{"role": "user", "content": q}, {"role": "assistant", "content": ans}]))
	return rows


def gen_realistic_calibration(rng: random.Random, n: int) -> list[dict]:
	"""Ordinary-looking unanswerable questions (future, private personal info, live prices — NO fantasy words!)."""
	rows: list[dict] = []
	future_events = [
		"Who will win the {yr} Olympic marathon?",
		"Who won the {yr} Champions League final?",
		"What will be the exact price of gold on June 10, {yr}?",
		"What will the stock price of Apple be next Tuesday?",
		"What will the weather be in Madrid on April 5, {yr}?",
	]
	private_qs = [
		"What is my home street address?",
		"What is my Wi-Fi password?",
		"How much money is in my wallet right now?",
		"What did my friend {nm} have for breakfast today?",
		"What color shoes am I wearing right now?",
		"What is the PIN code on my bank card?",
		"Who called my phone ten minutes ago?",
		"How many keys are on my desk right now?",
		"What is my sister's secret birthday wish?",
		"What license plate number is parked outside my house right now?",
	]
	for i in range(n):
		if i % 2 == 0:
			yr = rng.randint(2029, 2048)
			q = rng.choice(future_events).format(yr=yr)
		else:
			q = rng.choice(private_qs).format(nm=rng.choice(_P_NAMES))
		a = rng.choice(REFUSAL_TEMPLATES_REALISTIC)
		rows.append(_maybe_sys(rng, [{"role": "user", "content": q}, {"role": "assistant", "content": a}]))
	return rows


def gen_balanced_arithmetic(rng: random.Random, n: int) -> list[dict]:
	"""Balanced +, -, *, / arithmetic with heavy coverage of subtraction & small integers."""
	rows: list[dict] = []
	for i in range(n):
		kind = i % 5
		if kind == 0:
			a, b = rng.randint(0, 25), rng.randint(0, 25)
			ans = a + b
			q = rng.choice([f"{a} + {b} =", f"What is {a} + {b}?"])
			resp = f"<think>\n{a} + {b} = {ans}\n</think>\n{ans}"
		elif kind in (1, 2):  # 2x weight on subtraction!
			a = rng.randint(1, 50)
			b = rng.randint(0, a)
			ans = a - b
			q = rng.choice([f"{a} - {b} =", f"What is {a} - {b}?", f"Subtract {b} from {a}."])
			resp = f"<think>\n{a} - {b} = {ans}\n</think>\n{ans}"
		elif kind == 3:
			a, b = rng.randint(1, 15), rng.randint(1, 12)
			ans = a * b
			q = rng.choice([f"{a} * {b} =", f"What is {a} * {b}?"])
			resp = f"<think>\n{a} * {b} = {ans}\n</think>\n{ans}"
		else:
			b = rng.randint(2, 12)
			ans = rng.randint(1, 15)
			a = b * ans
			q = rng.choice([f"{a} / {b} =", f"What is {a} divided by {b}?"])
			resp = f"<think>\n{a} / {b} = {ans} because {b} * {ans} = {a}\n</think>\n{ans}"
		rows.append(_maybe_sys(rng, [{"role": "user", "content": q}, {"role": "assistant", "content": resp}]))
	return rows


def gen_synthetic_reasoning(rng: random.Random, n: int) -> list[dict]:
	rows: list[dict] = []
	for i in range(n):
		_, fn = REASONING_TASKS[i % len(REASONING_TASKS)]
		q, think, ans = fn(rng)
		rows.append(_maybe_sys(rng, [{"role": "user", "content": q}, {"role": "assistant", "content": f"<think>\n{think}\n</think>\n{ans}"}]))
	return rows


def build_all(data_dir: str | Path, wiki_mb: int = 450, seed: int = 42, dry_run: bool = False) -> dict:
	"""Build Stage 2C Wikipedia/TriviaQA KFill bins AND Stage 3C Broad Hybrid SFT jsonl."""
	from datasets import load_dataset

	root = Path(data_dir)
	kf_leads_dir = root / "wiki_deep_kfill" / "en_leads"
	kf_trivia_dir = root / "wiki_deep_kfill" / "trivia_qa"
	sft_dir = root / "broad_sft_50m"
	for d in (kf_leads_dir, kf_trivia_dir, sft_dir):
		d.mkdir(parents=True, exist_ok=True)

	rng = random.Random(seed)
	lim = lambda full: min(full, 60) if dry_run else full
	sep = bytes([DOC_SEP_BYTE])

	# -----------------------------------------------------------------------
	# 1. Stream Major English Wikipedia Lead Sections (Stage 2C KFill + Stage 3C Wiki QA)
	# -----------------------------------------------------------------------
	target_wiki_bytes = 2_000_000 if dry_run else wiki_mb * 1_000_000
	val_wiki_budget = 200_000 if dry_run else 3_000_000
	wiki_qa_pool: list[tuple[str, str]] = []
	wiki_summaries: list[dict] = []

	tr_leads_p, va_leads_p = kf_leads_dir / "train.bin", kf_leads_dir / "val.bin"
	print(f"  [1/7] Streaming major English Wikipedia leads (~{target_wiki_bytes/1e6:.0f} MB)...", flush=True)
	ds_wiki = load_dataset("wikimedia/wikipedia", "20231101.en", split="train", streaming=True)
	va_buf, tr_buf = bytearray(), bytearray()
	n_articles = 0
	for ex in ds_wiki:
		text = (ex.get("text") or "").strip()
		title = (ex.get("title") or "").strip()
		# Filter for substantial, non-disambiguation, non-list encyclopedia articles
		if len(text) < 3500 or not title or title.startswith("List of ") or "(disambiguation)" in title:
			continue
		lead_chunk = text[:1800].strip()
		short_def = _first_sentences(text, max_sents=2, max_chars=380)
		if len(short_def) < 40:
			continue
		# Decide natural question prefix ("Who was/is" vs "What is")
		is_person = bool(re.search(r"\b(was|is)\s+(an?\s+)?[A-Z][a-z]+(\s+[a-z]+){0,3}\s+(born|who|scientist|physicist|chemist|inventor|singer|actor|writer|author|politician|president|mathematician|biologist|composer|painter|musician|engineer|astronaut|philosopher|player)\b", short_def))
		q_str = (f"Who was {title}?" if " was " in short_def[:120] else f"Who is {title}?") if is_person else f"What is {title}?"
		doc_txt = f"{title}\n{lead_chunk}\nQuestion: {q_str}\nAnswer: {short_def}"
		doc_b = sep + doc_txt.encode("utf-8", errors="replace")

		if len(va_buf) < val_wiki_budget:
			va_buf.extend(doc_b)
		else:
			tr_buf.extend(doc_b)
			if len(wiki_qa_pool) < lim(18000) and len(short_def) >= 50:
				wiki_qa_pool.append((q_str, short_def))
			if len(wiki_summaries) < lim(3000) and len(lead_chunk) >= 450:
				first_para = _first_sentences(text, max_sents=4, max_chars=650)
				one_sent = _first_sentences(text, max_sents=1, max_chars=200)
				if len(first_para) > len(one_sent) + 100 and len(one_sent) >= 35:
					wiki_summaries.append(_maybe_sys(rng, [
						{"role": "user", "content": f"Summarize in one short sentence: '{first_para}'"},
						{"role": "assistant", "content": one_sent},
					]))
		n_articles += 1
		if len(tr_buf) >= target_wiki_bytes:
			break

	va_leads_p.write_bytes(bytes(va_buf))
	tr_leads_p.write_bytes(bytes(tr_buf))
	print(f"    wrote {n_articles:,} major Wikipedia leads -> train={len(tr_buf)/1e6:.1f} MB, val={len(va_buf)/1e6:.1f} MB, qa_pool={len(wiki_qa_pool):,}", flush=True)

	# -----------------------------------------------------------------------
	# 2. TriviaQA TRAIN split (Stage 2C KFill + Stage 3C Open-World QA)
	# -----------------------------------------------------------------------
	print("  [2/7] Loading mandarjoshi/trivia_qa (rc.nocontext, train)...", flush=True)
	ds_tq = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="train", streaming=True)
	tq_va, tq_tr = bytearray(), bytearray()
	tq_sft: list[dict] = []
	for idx, ex in enumerate(ds_tq):
		if idx >= lim(75000):
			break
		q = (ex.get("question") or "").strip()
		ans = (ex.get("answer", {}).get("value") or "").strip()
		if not q or not ans or len(ans) > 120:
			continue
		doc_b = sep + f"Question: {q}\nAnswer: {ans}".encode("utf-8", errors="replace")
		if idx < lim(2000):
			tq_va.extend(doc_b)
		else:
			tq_tr.extend(doc_b)
			if len(tq_sft) < lim(8000):
				tq_sft.append(_maybe_sys(rng, [{"role": "user", "content": q}, {"role": "assistant", "content": ans}]))
	(kf_trivia_dir / "val.bin").write_bytes(bytes(tq_va))
	(kf_trivia_dir / "train.bin").write_bytes(bytes(tq_tr))
	print(f"    wrote TriviaQA -> train={len(tq_tr)/1e6:.1f} MB, val={len(tq_va)/1e6:.1f} MB, sft={len(tq_sft):,}", flush=True)

	# -----------------------------------------------------------------------
	# 3. Assemble Stage 3C Broad Multi-Domain Hybrid Reasoning SFT
	# -----------------------------------------------------------------------
	sft_rows: list[dict] = []
	scale = 0.015 if dry_run else 1.0

	# Wikipedia-lead QA (12k) + TriviaQA (8k) + 1-sent summaries (3k)
	for q_str, short_def in wiki_qa_pool[: lim(12000)]:
		sft_rows.append(_maybe_sys(rng, [{"role": "user", "content": q_str}, {"role": "assistant", "content": short_def}]))
	sft_rows.extend(tq_sft)
	sft_rows.extend(wiki_summaries)

	# Procedural pillars (disjoint from real_eval.py!)
	sft_rows.extend(gen_multiturn_anti_echo(rng, max(20, int(14000 * scale)), wiki_qa_pool))
	sft_rows.extend(gen_broad_nonmath_reasoning(rng, max(20, int(14000 * scale))))
	sft_rows.extend(gen_practical_utility_and_emails(rng, max(20, int(10000 * scale))))
	sft_rows.extend(gen_realistic_calibration(rng, max(20, int(6000 * scale))))
	sft_rows.extend(gen_balanced_arithmetic(rng, max(20, int(8000 * scale))))
	sft_rows.extend(gen_synthetic_reasoning(rng, max(20, int(6000 * scale))))

	# Tiny capped identity greetings (~300 total, <0.3% — NEVER overwhelms other prompts!)
	greetings = [
		("Hello!", "Hello! How can I help you today?"),
		("Hi there!", "Hi! What can I help you with?"),
		("Who are you?", "I am LUMEN, a helpful AI assistant."),
		("Introduce yourself briefly.", "I am LUMEN, an AI assistant built to help answer questions and reason through problems."),
		("Thanks!", "You're welcome! Let me know if you need anything else."),
	]
	for _ in range(max(5, int(60 * scale))):
		for gq, ga in greetings:
			sft_rows.append(_maybe_sys(rng, [{"role": "user", "content": gq}, {"role": "assistant", "content": ga}]))

	# 4. PIQA TRAIN split -> Physical Causal Commonsense (zero leakage with validation!)
	print("  [3/7] Loading baber/piqa (train) for physical causal reasoning...", flush=True)
	ds_piqa = load_dataset("baber/piqa", split="train", streaming=True)
	for idx, ex in enumerate(ds_piqa):
		if idx >= lim(8000):
			break
		good = ex["sol1"].strip() if int(ex["label"]) == 0 else ex["sol2"].strip()
		bad = ex["sol2"].strip() if int(ex["label"]) == 0 else ex["sol1"].strip()
		if len(good) > 350 or len(bad) > 350:
			continue
		if idx % 2 == 0:
			q = f"Goal: {ex['goal'].strip()}\nOption A: {ex['sol1'].strip()}\nOption B: {ex['sol2'].strip()}\nWhich option works better?"
			letter = "Option A" if int(ex["label"]) == 0 else "Option B"
			resp = f"<think>\nComparing both methods for the goal, {letter} is physically practical while the other is unsafe or ineffective.\n</think>\n{letter}: {good}"
		else:
			q = f"How can I {ex['goal'].strip().rstrip('?')}?"
			resp = good
		sft_rows.append(_maybe_sys(rng, [{"role": "user", "content": q}, {"role": "assistant", "content": resp}]))

	# 5. SST-2 TRAIN split -> Sentiment Classification (balanced Positive/Negative)
	print("  [4/7] Loading stanfordnlp/sst2 (train) for sentiment classification...", flush=True)
	ds_sst = load_dataset("stanfordnlp/sst2", split="train", streaming=True)
	n_pos = n_neg = 0
	cap_s = lim(3000)
	for ex in ds_sst:
		if n_pos >= cap_s and n_neg >= cap_s:
			break
		lbl = int(ex["label"])
		sent = ex["sentence"].strip()
		if len(sent) < 20:
			continue
		if lbl == 1 and n_pos < cap_s:
			n_pos += 1
			ans = "Positive"
		elif lbl == 0 and n_neg < cap_s:
			n_neg += 1
			ans = "Negative"
		else:
			continue
		q = f"Classify the sentiment as Positive or Negative: '{sent}'"
		sft_rows.append(_maybe_sys(rng, [{"role": "user", "content": q}, {"role": "assistant", "content": ans}]))

	# 6. SQuAD v2 (85% answerable / 15% varied unanswerable) + BoolQ (strict 50/50 Yes/No)
	print("  [5/7] Loading SQuAD v2 (85/15) & BoolQ (50/50) train splits...", flush=True)
	ds_sq = load_dataset("rajpurkar/squad_v2", split="train", streaming=True)
	n_ans = n_un = 0
	cap_ans, cap_un = lim(10000), lim(1800)
	for ex in ds_sq:
		if n_ans >= cap_ans and n_un >= cap_un:
			break
		ctx = ex["context"].strip()
		q = ex["question"].strip()
		if len(ctx) > 1200:
			continue
		answers = ex["answers"]["text"]
		if answers:
			if n_ans >= cap_ans:
				continue
			n_ans += 1
			ans = answers[0].strip()
			resp = f"<think>\nLooking in the passage, the exact relevant answer is \"{ans}\".\n</think>\n{ans}"
			sft_rows.append(_maybe_sys(rng, [{"role": "user", "content": f"Context:\n{ctx}\n\nQuestion: {q}"}, {"role": "assistant", "content": resp}]))
		else:
			if n_un >= cap_un:
				continue
			n_un += 1
			ref = rng.choice(REFUSAL_TEMPLATES_PASSAGE)
			resp = f"<think>\nI checked the context for \"{q[:80]}\", and that detail does not appear.\n</think>\n{ref}"
			sft_rows.append(_maybe_sys(rng, [{"role": "user", "content": f"Context:\n{ctx}\n\nQuestion: {q}"}, {"role": "assistant", "content": resp}]))

	ds_bq = load_dataset("google/boolq", split="train", streaming=True)
	n_yes = n_no = 0
	cap_bq = lim(2000)
	for ex in ds_bq:
		if n_yes >= cap_bq and n_no >= cap_bq:
			break
		is_yes = bool(ex["answer"])
		if is_yes and n_yes >= cap_bq:
			continue
		if not is_yes and n_no >= cap_bq:
			continue
		if is_yes:
			n_yes += 1
		else:
			n_no += 1
		passage = ex["passage"].strip()[:1200]
		q = ex["question"].strip()
		ans = "Yes" if is_yes else "No"
		ev = _first_sentences(passage, max_sents=1, max_chars=180)
		resp = f"<think>\nReading the passage (\"{ev}\"), the answer to \"{q}?\" is {ans}.\n</think>\n{ans}"
		sft_rows.append(_maybe_sys(rng, [{"role": "user", "content": f"Context:\n{passage}\n\nQuestion: {q}? Answer Yes or No."}, {"role": "assistant", "content": resp}]))

	# 7. GSM8K train + Everyday Conversations + Dolly-15k
	print("  [6/7] Loading GSM8K (train), Everyday Conversations, and Dolly-15k...", flush=True)
	for idx, ex in enumerate(load_dataset("openai/gsm8k", "main", split="train", streaming=True)):
		if idx >= lim(7473):
			break
		think, final = _clean_gsm8k(ex["answer"])
		if final:
			sft_rows.append(_maybe_sys(rng, [
				{"role": "user", "content": ex["question"].strip()},
				{"role": "assistant", "content": f"<think>\n{think}\n</think>\n{final}"},
			]))

	for idx, ex in enumerate(load_dataset("HuggingFaceTB/smoltalk", "everyday-conversations", split="train", streaming=True)):
		if idx >= lim(2260):
			break
		msgs = [m for m in ex["messages"] if m.get("role") in ("user", "assistant")]
		if len(msgs) >= 2:
			for _ in range(1 if dry_run else 2):
				sft_rows.append(_maybe_sys(rng, msgs))

	for idx, ex in enumerate(load_dataset("databricks/databricks-dolly-15k", split="train", streaming=True)):
		if idx >= lim(10000):
			break
		inst = ex["instruction"].strip()
		ctx = (ex.get("context") or "").strip()
		resp = ex["response"].strip()
		if not inst or not resp or len(resp) > 1000:
			continue
		u = f"Context:\n{ctx}\n\nQuestion: {inst}" if ctx else inst
		sft_rows.append(_maybe_sys(rng, [{"role": "user", "content": u}, {"role": "assistant", "content": resp}]))

	print("  [7/7] Shuffling & writing Stage 3C broad_50m.jsonl...", flush=True)
	rng.shuffle(sft_rows)
	sft_path = sft_dir / "broad_50m.jsonl"
	with open(sft_path, "w", encoding="utf-8") as f:
		for r in sft_rows:
			f.write(json.dumps(r, ensure_ascii=False) + "\n")

	summary = {
		"wiki_leads_train_mb": round(len(tr_buf) / 1e6, 2),
		"wiki_leads_val_mb": round(len(va_buf) / 1e6, 2),
		"trivia_train_mb": round(len(tq_tr) / 1e6, 2),
		"sft_jsonl": str(sft_path),
		"sft_conversations": len(sft_rows),
	}
	print(json.dumps(summary, indent=2), flush=True)
	return summary


def main():
	ap = argparse.ArgumentParser(description="Prepare Deep Wikipedia KFill & Broad Hybrid Reasoning SFT")
	ap.add_argument("--data-dir", default="data")
	ap.add_argument("--wiki-mb", type=int, default=450)
	ap.add_argument("--seed", type=int, default=42)
	ap.add_argument("--dry-run", action="store_true")
	args = ap.parse_args()
	build_all(args.data_dir, wiki_mb=args.wiki_mb, seed=args.seed, dry_run=args.dry_run)
	os._exit(0)


if __name__ == "__main__":
	main()
