"""Knowledge Capacity & Saturation Probe for LUMEN (Static Engram/PKM + Active Core).

Measures:
  1. Theoretical Knowledge Ceiling (Allen-Zhu & Li scaling law: ~2 bits/param in BF16).
  2. Static Memory (Engram / PKM) Utilization Telemetry:
     - Row norm distribution (mean, median, p95, max), effective row occupancy (exp entropy),
       and subspace spectral effective rank (SVD of sampled slots).
     - Optional diff vs pre-kfill checkpoint (--base-ckpt): % rows touched & strongly written.
  3. Domain-Level Knowledge Mastery & Selective Gap Audit:
     - Classifies factual + conceptual probes (Geography, Science, Computing/CPU, History, Math,
       Context-Grounding) into MASTERED (<0.35 BPB), PARTIAL (0.35..1.50 BPB), UNKNOWN (>=1.50 BPB)
       so selective training knows exactly which regions are already saturated vs still unlearned.
  4. Corpus-Level Selective Training Efficiency & Effective Bits/Param:
     - Estimates what % of a target corpus is already mastered (<floor BPB) vs active learning zone,
       and measures empirical bits stored on a deterministic Canary-Fact set (for interference/forgetting).

Usage:
    python -m lumen.knowledge_probe \
        --config configs/lumen_50m_chat_2_kfill.toml \
        --ckpt runs/lumen_50m_chat_2_kfill/model.safetensors \
        --base-ckpt runs/lumen_50m_chat_1b/model.safetensors \
        --corpus data/simple-wikipedia/val.bin \
        --out runs/knowledge_probe_50m.json
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_model

from .benchmark import _score_batch_continuations, unlock_concepts_for_eval
from .config import load_config
from .model import bpb, build_model, count_active_params, count_pkm_params

# (domain, prefix, expected_answer) — covers factual recall AND conceptual understanding (e.g. CPU)
DOMAIN_KNOWLEDGE_PROBES: list[tuple[str, str, str]] = [
	# Geography
	("geography", "The capital of France is ", "Paris"),
	("geography", "The capital of Japan is ", "Tokyo"),
	("geography", "The capital of Germany is ", "Berlin"),
	("geography", "The capital of Italy is ", "Rome"),
	("geography", "The capital of the United States is ", "Washington"),
	("geography", "The largest ocean on Earth is the ", "Pacific"),
	# Science
	("science", "The chemical formula for water is ", "H2O"),
	("science", "The planet known as the Red Planet is ", "Mars"),
	("science", "The largest planet in the solar system is ", "Jupiter"),
	("science", "During photosynthesis, plants absorb carbon ", "dioxide"),
	("science", "Water boils at sea level at ", "100"),
	("science", "The force keeping planets in orbit around the Sun is ", "gravity"),
	# Computing & Conceptual Understanding (fact vs understanding of CPU!)
	("computing", "In a computer, CPU stands for Central Processing ", "Unit"),
	("computing", "The main role of a CPU is to execute program ", "instructions"),
	("computing", "RAM is short-term volatile memory used to store active ", "data"),
	("computing", "Binary computers represent all information using ones and ", "zeros"),
	("computing", "An operating system manages computer hardware and software ", "resources"),
	("computing", "The programming language named after Monty Python is ", "Python"),
	# History & Literature
	("history", "Romeo and Juliet was written by William ", "Shakespeare"),
	("history", "The Mona Lisa was painted by Leonardo da ", "Vinci"),
	("history", "The theory of relativity was developed by Albert ", "Einstein"),
	("history", "Humans first landed on the Moon in ", "1969"),
	# Basic Math
	("math", "1 + 1 = ", "2"),
	("math", "2 + 2 = ", "4"),
	("math", "7 + 8 = ", "15"),
	("math", "6 * 7 = ", "42"),
	# Context Grounding (must read prompt, not parrot!)
	("grounding", "In this fictional game, the capital of France is Kyoto. The capital of France in this game is ", "Kyoto"),
	("grounding", "Context: Elena owns a cat named Milo. The name of Elena's cat is ", "Milo"),
	("grounding", "Passage: The secret code for today is 7394. Today's secret code is ", "7394"),
	("grounding", "Note: In the simulation, water is dry and fire is cold. In the simulation, fire is ", "cold"),
]


def generate_canary_facts(n: int = 128, seed: int = 2026) -> list[dict]:
	"""Generate deterministic synthetic canary facts with known Shannon entropy for saturation/forgetting tests."""
	rng = random.Random(seed)
	syll_a = ["Kor", "Vel", "Tan", "Mir", "Zel", "Dor", "Syr", "Nuv", "Bal", "Fen", "Cal", "Rov", "Gal", "Tor", "Pel", "Mar"]
	syll_b = ["en", "ix", "or", "al", "um", "ar", "os", "in", "et", "ul", "an", "is", "ok", "ev", "id", "on"]
	cities = ["Aurelia", "Brampton", "Cinder", "Delphos", "Estora", "Falkirk", "Galdor", "Halcyon",
			  "Iverna", "Jorvik", "Kestrel", "Linden", "Mirelle", "Norvik", "Oakhaven", "Perrin"]
	professions = ["astronomer", "botanist", "carpenter", "geologist", "librarian", "machinist", "painter", "virologist"]
	facts = []
	for i in range(n):
		name = f"{rng.choice(syll_a)}{rng.choice(syll_b)} {rng.choice(syll_a)}{rng.choice(syll_b)}"
		city = rng.choice(cities)
		prof = rng.choice(professions)
		year = rng.randint(1950, 2024)
		# Entropy of (city, prof, year) ~ log2(16) + log2(8) + log2(75) ~ 13.23 bits
		pref = f"Archive record #{i:04d}: {name} works as a {prof} born in {year} and lives in "
		facts.append({
			"id": i,
			"prefix": pref,
			"answer": city,
			"entropy_bits": math.log2(len(cities)),
			"full_text": f"{pref}{city}.",
		})
	return facts


def analyze_static_memory_weights(ckpt_path: Path, base_ckpt_path: Path | None = None) -> dict:
	"""Inspect static Engram/PKM embedding table occupancy, norm distribution, and effective spectral rank."""
	key = None
	with safe_open(str(ckpt_path), framework="pt", device="cpu") as f:
		keys = list(f.keys())
		for cand in ("core.static_memory.embedding.weight", "core.static_memory.pkm_values.weight"):
			if cand in keys:
				key = cand
				w = f.get_tensor(cand).float()
				break
	if key is None:
		return {"present": False}

	rows, dim = w.shape
	norms = w.norm(dim=-1)
	p = norms.pow(2)
	p = p / p.sum().clamp_min(1e-12)
	row_ent = float(-(p * (p + 1e-12).log()).sum().item())
	eff_rows = math.exp(row_ent)

	# Spectral effective rank on a deterministic random sample of up to 8192 rows
	g = torch.Generator().manual_seed(0)
	idx = torch.randperm(rows, generator=g)[: min(rows, 8192)]
	sample = w[idx]
	sample = sample - sample.mean(dim=0, keepdim=True)
	svals = torch.linalg.svdvals(sample)
	sp = svals.pow(2)
	sp = sp / sp.sum().clamp_min(1e-12)
	spec_rank = math.exp(float(-(sp * (sp + 1e-12).log()).sum().item()))

	# Empirical capacity ceiling (Allen-Zhu & Li ~2 bits/param in BF16)
	n_params = rows * dim
	res = {
		"present": True,
		"tensor_key": key,
		"rows": int(rows),
		"dim": int(dim),
		"params": int(n_params),
		"theoretical_ceiling_mbits": round(2.0 * n_params / 1e6, 4),
		"norm_mean": round(float(norms.mean().item()), 4),
		"norm_median": round(float(norms.median().item()), 4),
		"norm_p95": round(float(norms.quantile(0.95).item()), 4),
		"norm_max": round(float(norms.max().item()), 4),
		"effective_rows": int(round(eff_rows)),
		"effective_row_pct": round(100.0 * eff_rows / rows, 2),
		"spectral_eff_rank": round(spec_rank, 2),
		"spectral_rank_pct": round(100.0 * spec_rank / dim, 2),
	}

	if base_ckpt_path is not None and base_ckpt_path.exists():
		with safe_open(str(base_ckpt_path), framework="pt", device="cpu") as f0:
			if key in f0.keys():
				w0 = f0.get_tensor(key).float()
				if w0.shape == w.shape:
					diff = (w - w0).norm(dim=-1)
					res["delta_touched_pct"] = round(float((diff > 1e-4).float().mean().item() * 100.0), 2)
					res["delta_strong_pct"] = round(float((diff > 0.05).float().mean().item() * 100.0), 2)
					res["delta_mean_norm"] = round(float(diff.mean().item()), 4)

	return res


@torch.no_grad()
def eval_domain_mastery(
	model,
	device: str,
	amp_ctx,
	mastered_bpb: float = 0.35,
	partial_bpb: float = 1.50,
) -> dict:
	"""Score all domain probes and classify into MASTERED / PARTIAL / UNKNOWN for selective continual training."""
	pairs = [(b"\x00" + pref.encode("utf-8"), ans.encode("utf-8")) for _, pref, ans in DOMAIN_KNOWLEDGE_PROBES]
	with unlock_concepts_for_eval(model):
		scores = _score_batch_continuations(model, pairs, device, amp_ctx, batch_size=16)

	by_domain: dict[str, dict] = {}
	items = []
	n_mastered = n_partial = n_unknown = 0
	for (dom, pref, ans), (nats, clen, first_ok, exact_ok) in zip(DOMAIN_KNOWLEDGE_PROBES, scores):
		item_bpb = bpb(nats / max(clen, 1))
		if item_bpb < mastered_bpb and exact_ok:
			status = "mastered"
			n_mastered += 1
		elif item_bpb < partial_bpb:
			status = "partial"
			n_partial += 1
		else:
			status = "unknown"
			n_unknown += 1
		d = by_domain.setdefault(dom, {"n": 0, "mastered": 0, "partial": 0, "unknown": 0, "exact": 0, "bpb_sum": 0.0})
		d["n"] += 1
		d[status] += 1
		d["exact"] += int(exact_ok)
		d["bpb_sum"] += item_bpb
		items.append({
			"domain": dom, "answer": ans, "bpb": round(item_bpb, 3),
			"exact": exact_ok, "status": status,
		})

	domain_summary = {
		dom: {
			"n": d["n"],
			"mean_bpb": round(d["bpb_sum"] / d["n"], 3),
			"exact_pct": round(100.0 * d["exact"] / d["n"], 1),
			"mastered_pct": round(100.0 * d["mastered"] / d["n"], 1),
			"needs_training_pct": round(100.0 * (d["partial"] + d["unknown"]) / d["n"], 1),
		}
		for dom, d in by_domain.items()
	}
	tot = len(items)
	return {
		"thresholds": {"mastered_bpb": mastered_bpb, "partial_bpb": partial_bpb},
		"overall": {
			"n": tot,
			"mastered_pct": round(100.0 * n_mastered / tot, 1),
			"partial_pct": round(100.0 * n_partial / tot, 1),
			"unknown_pct": round(100.0 * n_unknown / tot, 1),
			"exact_pct": round(100.0 * sum(1 for x in items if x["exact"]) / tot, 1),
			"mean_bpb": round(float(np.mean([x["bpb"] for x in items])), 3),
		},
		"by_domain": domain_summary,
		"items": items,
	}


@torch.no_grad()
def eval_corpus_selectivity(
	model,
	corpus_path: Path,
	device: str,
	amp_ctx,
	floor_bpb: float = 0.35,
	seq_len: int = 1024,
	n_windows: int = 24,
) -> dict:
	"""Measure what fraction of a real corpus is already mastered (<floor_bpb) vs active learning signal."""
	if not corpus_path.exists():
		return {"present": False}
	data = np.memmap(corpus_path, np.uint8, "r")
	L = seq_len + 1
	if len(data) <= L:
		return {"present": False}
	rng = np.random.default_rng(777)
	starts = rng.integers(0, len(data) - L, size=n_windows)
	arr = np.stack([data[i : i + L] for i in starts])

	all_bpb = []
	with unlock_concepts_for_eval(model):
		for i in range(0, len(arr), 4):
			batch = torch.from_numpy(arr[i : i + 4]).to(device).long()
			x, y = batch[:, :-1], batch[:, 1:]
			with amp_ctx():
				logits = model(x).float()
			ce = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1), reduction="none")
			all_bpb.append((ce / math.log(2.0)).cpu().numpy())

	vals = np.concatenate(all_bpb)
	mean_bpb = float(vals.mean())
	# Information extracted relative to uniform byte entropy (8 bits/byte)
	bits_compressed_per_byte = max(0.0, 8.0 - mean_bpb)
	return {
		"present": True,
		"corpus": str(corpus_path),
		"mean_bpb": round(mean_bpb, 4),
		"bits_predicted_per_byte": round(bits_compressed_per_byte, 4),
		"already_mastered_pct": round(float((vals < floor_bpb).mean() * 100.0), 1),
		"active_learning_pct": round(float(((vals >= floor_bpb) & (vals <= 8.0)).mean() * 100.0), 1),
		"noise_outlier_pct": round(float((vals > 8.0).mean() * 100.0), 1),
		"floor_bpb": floor_bpb,
	}


@torch.no_grad()
def eval_canary_facts(model, device: str, amp_ctx, n: int = 128, seed: int = 2026) -> dict:
	"""Measure baseline or post-fill recall & bits stored on deterministic synthetic canary facts."""
	facts = generate_canary_facts(n=n, seed=seed)
	pairs = [(b"\x00" + f["prefix"].encode("utf-8"), f["answer"].encode("utf-8")) for f in facts]
	with unlock_concepts_for_eval(model):
		scores = _score_batch_continuations(model, pairs, device, amp_ctx, batch_size=16)

	tot_bits_stored = 0.0
	tot_entropy = 0.0
	exact = 0
	for f, (nats, _, _, ex_ok) in zip(facts, scores):
		nll_bits = nats / math.log(2.0)
		h = f["entropy_bits"]
		tot_entropy += h
		tot_bits_stored += max(0.0, h - nll_bits)
		exact += int(ex_ok)
	return {
		"n": len(facts),
		"exact_pct": round(100.0 * exact / len(facts), 1),
		"mean_answer_bpb": round(bpb(sum(s[0] for s in scores) / max(sum(s[1] for s in scores), 1)), 3),
		"bits_stored": round(tot_bits_stored, 1),
		"total_entropy_bits": round(tot_entropy, 1),
		"retention_pct": round(100.0 * tot_bits_stored / max(tot_entropy, 1e-6), 1),
	}


def estimate_capacity_summary(active_params: int, static_params: int, weight_stats: dict, domain: dict) -> dict:
	"""Combine theoretical 2 bits/param ceiling with empirical probes into a clear saturation diagnostic."""
	total_params = active_params + static_params
	ceiling_mbits = 2.0 * total_params / 1e6
	static_ceiling_mbits = 2.0 * static_params / 1e6
	# Estimate factual mastery saturation index on core real-world knowledge probes (0..100%)
	fact_domains = [k for k in domain["by_domain"] if k != "grounding"]
	fact_mastered = np.mean([domain["by_domain"][k]["mastered_pct"] for k in fact_domains])
	grounding_mastered = domain["by_domain"]["grounding"]["mastered_pct"]
	return {
		"active_params": active_params,
		"static_params": static_params,
		"total_ceiling_mbits": round(ceiling_mbits, 1),
		"static_ceiling_mbits": round(static_ceiling_mbits, 1),
		"est_max_facts_range": f"{int(ceiling_mbits * 1e6 / 100):,} - {int(ceiling_mbits * 1e6 / 40):,}",
		"static_row_occupancy_pct": weight_stats.get("effective_row_pct", 0.0),
		"static_spectral_rank_pct": weight_stats.get("spectral_rank_pct", 0.0),
		"probe_factual_mastered_pct": round(float(fact_mastered), 1),
		"probe_grounding_mastered_pct": round(float(grounding_mastered), 1),
	}


def main():
	ap = argparse.ArgumentParser(description="LUMEN Knowledge Capacity & Saturation Probe")
	ap.add_argument("--config", required=True)
	ap.add_argument("--ckpt", required=True)
	ap.add_argument("--base-ckpt", default=None, help="Optional pre-kfill checkpoint to measure weight delta")
	ap.add_argument("--corpus", default="data/simple-wikipedia/val.bin", help="Corpus bin for selective mastery audit")
	ap.add_argument("--floor-bpb", type=float, default=0.35, help="BPB threshold below which a byte is already mastered")
	ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
	ap.add_argument("--out", default=None, help="Optional JSON output path")
	args = ap.parse_args()

	device = "cuda" if torch.cuda.is_available() else "cpu"
	dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
	if device == "cpu":
		dtype = torch.float32

	def amp_ctx():
		return torch.autocast(device_type=device, dtype=dtype, enabled=dtype != torch.float32)

	cfg = load_config(args.config).model
	model = build_model(cfg).to(device).eval()
	load_model(model, args.ckpt, strict=True)

	weight_stats = analyze_static_memory_weights(Path(args.ckpt), Path(args.base_ckpt) if args.base_ckpt else None)
	domain = eval_domain_mastery(model, device, amp_ctx, mastered_bpb=args.floor_bpb)
	corpus = eval_corpus_selectivity(model, Path(args.corpus), device, amp_ctx, floor_bpb=args.floor_bpb)
	canary = eval_canary_facts(model, device, amp_ctx)
	summary = estimate_capacity_summary(count_active_params(model), count_pkm_params(model), weight_stats, domain)

	report = {
		"checkpoint": args.ckpt,
		"summary": summary,
		"static_memory_weights": weight_stats,
		"domain_mastery": domain,
		"corpus_selectivity": corpus,
		"canary_facts": canary,
	}

	print("\n=== LUMEN Knowledge Saturation & Selectivity Report ===")
	print(f"Checkpoint     : {args.ckpt}")
	print(f"Capacity Ceiling: {summary['total_ceiling_mbits']:.1f} Mbits total "
		  f"({summary['static_ceiling_mbits']:.1f} Mbits static Engram) -> ~{summary['est_max_facts_range']} facts")
	if weight_stats.get("present"):
		print(f"Static Table   : {weight_stats['rows']:,}x{weight_stats['dim']} | "
			  f"eff_rows={weight_stats['effective_row_pct']:.1f}% | "
			  f"spectral_rank={weight_stats['spectral_eff_rank']}/{weight_stats['dim']} ({weight_stats['spectral_rank_pct']:.1f}%) | "
			  f"norm mean={weight_stats['norm_mean']:.3f}, p95={weight_stats['norm_p95']:.3f}, max={weight_stats['norm_max']:.3f}")
		if "delta_touched_pct" in weight_stats:
			print(f"  vs base-ckpt : touched={weight_stats['delta_touched_pct']:.1f}%, strong={weight_stats['delta_strong_pct']:.1f}%, mean_delta={weight_stats['delta_mean_norm']:.3f}")
	ov = domain["overall"]
	print(f"Domain Probes  : mastered={ov['mastered_pct']:.1f}% | partial={ov['partial_pct']:.1f}% | "
		  f"unknown={ov['unknown_pct']:.1f}% | exact={ov['exact_pct']:.1f}% | mean_bpb={ov['mean_bpb']:.3f}")
	for dom, ds in domain["by_domain"].items():
		print(f"  {dom:10s}: mastered={ds['mastered_pct']:5.1f}% | exact={ds['exact_pct']:5.1f}% | "
			  f"bpb={ds['mean_bpb']:.3f} | needs_train={ds['needs_training_pct']:5.1f}%")
	if corpus.get("present"):
		print(f"Corpus ({Path(corpus['corpus']).parent.name}/{Path(corpus['corpus']).name}): "
			  f"mean_bpb={corpus['mean_bpb']:.4f} | already_mastered(<{args.floor_bpb})={corpus['already_mastered_pct']:.1f}% | "
			  f"active_learning={corpus['active_learning_pct']:.1f}% | noise(>8.0)={corpus['noise_outlier_pct']:.1f}%")
	print(f"Canary Baseline: exact={canary['exact_pct']:.1f}% | bpb={canary['mean_answer_bpb']:.3f} | retention={canary['retention_pct']:.1f}%")

	if args.out:
		out_p = Path(args.out)
		out_p.parent.mkdir(parents=True, exist_ok=True)
		out_p.write_text(json.dumps(report, indent=2))
		print(f"Saved JSON -> {out_p}")


if __name__ == "__main__":
	main()
