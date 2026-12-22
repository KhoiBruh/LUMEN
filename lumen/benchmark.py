"""Comprehensive comparison benchmark for LUMEN vs Dense Baseline models.

Usage:
    python -m lumen.benchmark \
        --models baseline_40m:configs/baseline_40m.toml:runs/baseline_40m/model.safetensors \
                 lumen_40m_ouro:configs/lumen_40m_ouro.toml:runs/lumen_40m_ouro/model.safetensors \
        --out runs/benchmark_40m
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, cuda
import torch.nn.functional as F
from safetensors.torch import load_model

from .config import load_config
from .generate import generate
from .model import BaselineModel, LumenModel, bpb, build_model, count_params, flops_per_byte
from .modules.patcher import EntropyPatcher

BLIMP_PHENOMENA = [
	"anaphor_gender_agreement",
	"determiner_noun_agreement_1",
	"irregular_past_participle_verbs",
	"regular_plural_subject_verb_agreement_1",
	"distractor_agreement_relational_noun",
	"existential_there_subject_raising",
	"passive_1",
	"wh_questions_object_gap",
	"npi_present_1",
	"principle_A_domain_1",
]

QUAL_PROMPTS = [
	("knowledge", "Photosynthesis is the process by which plants"),
	("story", "Once upon a time in a quiet valley, a young inventor"),
	("python", 'def fibonacci(n):\n    """Return the n-th Fibonacci number."""\n'),
]

PASSKEY_FILLER = [
	"The weather report for the northern region indicates mild winds and scattered clouds through Friday.",
	"Several coastal towns expanded their public libraries after receiving annual municipal education grants.",
	"Geologists surveyed the basalt ridge to measure seasonal erosion rates along the eastern canyon wall.",
	"A small orchestra rehearsed three classical movements before the autumn concert series opened downtown.",
	"Local bakers tested new sourdough fermentation schedules to keep crusts crisp during humid afternoons.",
	"Botanists cataloged over forty perennial fern species thriving beside the shaded mountain streams.",
	"Transit planners updated bus timetables to shorten transfer waits between the riverfront and university.",
	"Astronomers calibrated the hilltop observatory mirrors ahead of the clear winter viewing window.",
]


@contextlib.contextmanager
def unlock_concepts_for_eval(model):
	"""Temporarily lift fixed compile-time entropy_max_concepts cap for arbitrary eval seq_lens."""
	if not isinstance(model, LumenModel) or not isinstance(model.patcher, EntropyPatcher):
		yield
		return
	old_cfg = model.cfg.entropy_max_concepts
	old_pt = model.patcher.max_concepts
	model.cfg.entropy_max_concepts = 0
	model.patcher.max_concepts = 0
	try:
		yield
	finally:
		model.cfg.entropy_max_concepts = old_cfg
		model.patcher.max_concepts = old_pt


def _pad_for_model(model, x: Tensor) -> tuple[Tensor, int]:
	"""Right-pad x [B, L] to a multiple of patch_size for fixed-patcher LUMEN."""
	L = x.shape[1]
	if isinstance(model, LumenModel) and model.cfg.patcher == "fixed":
		P = model.cfg.patch_size
		pad = (-L) % P
		if pad:
			x = F.pad(x, (0, pad), value=0)
	return x, L


def _load_val_windows(val_path: Path, seq_len: int, n_windows: int, seed: int = 12345) -> np.ndarray:
	data = np.memmap(val_path, np.uint8, "r")
	L = seq_len + 1
	max_start = len(data) - L
	if max_start <= 0:
		raise ValueError(f"{val_path} too small ({len(data)} bytes) for seq_len={seq_len}")
	rng = np.random.default_rng(seed)
	starts = rng.integers(0, max_start, size=n_windows)
	return np.stack([data[i : i + L] for i in starts])


@torch.no_grad()
def eval_bpb_suite(model, data_dir: Path, device: str, amp_ctx, quick: bool = False) -> dict:
	"""Suite 1: In-domain BPB, OOD BPB, Positional BPB (2048), and Extrapolation BPB (4096)."""
	results = {}
	n_2k = 16 if quick else 64
	n_4k = 8 if quick else 32
	bs = 4

	datasets = [
		("fineweb-edu", data_dir / "fineweb-edu" / "val.bin"),
		("tinystories", data_dir / "tinystories" / "val.bin"),
		("python-code", data_dir / "python-code" / "val.bin"),
	]

	for name, path in datasets:
		if not path.exists():
			continue
		arr = _load_val_windows(path, 2048, n_2k, seed=12345)
		pos_sum = torch.zeros(2048, dtype=torch.float64)
		with unlock_concepts_for_eval(model):
			for i in range(0, len(arr), bs):
				batch = torch.from_numpy(arr[i : i + bs]).to(device).long()
				x, y = batch[:, :-1], batch[:, 1:]
				with amp_ctx():
					logits = model(x).float()
				ce = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1), reduction="none").view_as(y)
				pos_sum += ce.sum(dim=0).double().cpu()

		pos_bpb = (pos_sum / len(arr)) / math.log(2.0)
		entry = {"bpb": float(pos_bpb.mean().item())}
		if name == "fineweb-edu":
			entry["pos_0_512"] = float(pos_bpb[:512].mean().item())
			entry["pos_512_1024"] = float(pos_bpb[512:1024].mean().item())
			entry["pos_1024_1536"] = float(pos_bpb[1024:1536].mean().item())
			entry["pos_1536_2048"] = float(pos_bpb[1536:2048].mean().item())
			entry["context_gain"] = entry["pos_0_512"] - entry["pos_1536_2048"]
		results[name] = entry

	# Length extrapolation at seq_len=4096 on fineweb-edu
	fw_val = data_dir / "fineweb-edu" / "val.bin"
	if fw_val.exists() and model.cfg.max_seq_len >= 4096:
		arr4k = _load_val_windows(fw_val, 4096, n_4k, seed=54321)
		pos_sum = torch.zeros(4096, dtype=torch.float64)
		with unlock_concepts_for_eval(model):
			for i in range(0, len(arr4k), 2):
				batch = torch.from_numpy(arr4k[i : i + 2]).to(device).long()
				x, y = batch[:, :-1], batch[:, 1:]
				with amp_ctx():
					logits = model(x).float()
				ce = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1), reduction="none").view_as(y)
				pos_sum += ce.sum(dim=0).double().cpu()
		pos_bpb = (pos_sum / len(arr4k)) / math.log(2.0)
		results["fineweb-edu-4096"] = {
			"bpb": float(pos_bpb.mean().item()),
			"pos_0_2048": float(pos_bpb[:2048].mean().item()),
			"pos_2048_4096": float(pos_bpb[2048:4096].mean().item()),
		}

	return results


def _ensure_hf_benchmarks(cache_dir: Path, n_blimp_per_phenom: int = 100, n_hellaswag: int = 400, n_lambada: int = 400):
	"""Download and cache small deterministic subsets of BLiMP, HellaSwag, LAMBADA as JSON."""
	from datasets import load_dataset

	cache_dir.mkdir(parents=True, exist_ok=True)
	paths = {
		"blimp": cache_dir / "blimp.json",
		"hellaswag": cache_dir / "hellaswag.json",
		"lambada": cache_dir / "lambada.json",
	}

	if not paths["blimp"].exists():
		items = []
		for phenom in BLIMP_PHENOMENA:
			ds = load_dataset("nyu-mll/blimp", phenom, split="train", streaming=True)
			for idx, ex in enumerate(ds):
				if idx >= n_blimp_per_phenom:
					break
				items.append({
					"phenom": phenom,
					"good": ex["sentence_good"],
					"bad": ex["sentence_bad"],
				})
		paths["blimp"].write_text(json.dumps(items))

	if not paths["hellaswag"].exists():
		ds = load_dataset("Rowan/hellaswag", split="validation", streaming=True)
		items = []
		for idx, ex in enumerate(ds):
			if idx >= n_hellaswag:
				break
			items.append({
				"ctx": ex["ctx"],
				"endings": ex["endings"],
				"label": int(ex["label"]),
			})
		paths["hellaswag"].write_text(json.dumps(items))

	if not paths["lambada"].exists():
		ds = load_dataset("EleutherAI/lambada_openai", "en", split="test", streaming=True)
		items = []
		for idx, ex in enumerate(ds):
			if idx >= n_lambada:
				break
			text = ex["text"].strip()
			if " " not in text:
				continue
			prefix, target = text.rsplit(" ", 1)
			items.append({"prefix": prefix + " ", "target": target})
		paths["lambada"].write_text(json.dumps(items))

	return paths


@torch.no_grad()
def _score_batch_continuations(
	model, pairs: list[tuple[bytes, bytes]], device: str, amp_ctx, batch_size: int = 16
) -> list[tuple[float, int, bool, bool]]:
	"""Score (prefix_bytes, cont_bytes) pairs.

	Returns list of (total_nats, cont_len, first_byte_correct, exact_match).
	"""
	results: list[tuple[float, int, bool, bool]] = []
	max_len = model.cfg.max_seq_len

	for i in range(0, len(pairs), batch_size):
		chunk = pairs[i : i + batch_size]
		seqs = []
		spans = []
		for pref, cont in chunk:
			full = pref + cont
			if len(full) > max_len + 1:
				trim = len(full) - (max_len + 1)
				pref = pref[trim:]
				full = pref + cont
			p_len = len(pref)
			c_len = len(cont)
			seqs.append(list(full))
			spans.append((p_len, c_len))

		max_t = max(len(s) for s in seqs) - 1  # input length
		inp = torch.zeros((len(seqs), max_t), dtype=torch.long, device=device)
		tgt = torch.zeros((len(seqs), max_t), dtype=torch.long, device=device)
		for b_idx, s in enumerate(seqs):
			L = len(s) - 1
			t = torch.tensor(s, dtype=torch.long, device=device)
			inp[b_idx, :L] = t[:-1]
			tgt[b_idx, :L] = t[1:]

		inp_pad, orig_L = _pad_for_model(model, inp)
		with amp_ctx():
			logits = model(inp_pad)[:, :orig_L].float()

		log_probs = F.log_softmax(logits, dim=-1)
		preds = logits.argmax(dim=-1)

		for b_idx, (p_len, c_len) in enumerate(spans):
			# Position p_len - 1 predicts byte at index p_len (first byte of cont).
			start = p_len - 1
			end = start + c_len
			t_slice = tgt[b_idx, start:end]
			lp = log_probs[b_idx, start:end].gather(-1, t_slice.unsqueeze(-1)).squeeze(-1)
			total_nats = float(-lp.sum().item())
			p_slice = preds[b_idx, start:end]
			first_ok = bool((p_slice[0] == t_slice[0]).item()) if c_len > 0 else False
			exact_ok = bool((p_slice == t_slice).all().item()) if c_len > 0 else False
			results.append((total_nats, c_len, first_ok, exact_ok))

	return results


@torch.no_grad()
def eval_zeroshot_suite(model, cache_dir: Path, device: str, amp_ctx, quick: bool = False) -> dict:
	"""Suite 2: BLiMP, HellaSwag, LAMBADA byte-level zero-shot evaluation."""
	paths = _ensure_hf_benchmarks(cache_dir)
	out = {}

	with unlock_concepts_for_eval(model):
		# BLiMP: compare total NLL of good vs bad sentence (conditioned on DOC_SEP \x00).
		blimp = json.loads(paths["blimp"].read_text())
		if quick:
			blimp = blimp[:200]
		pairs = []
		for ex in blimp:
			pairs.append((b"\x00", ex["good"].encode("utf-8")))
			pairs.append((b"\x00", ex["bad"].encode("utf-8")))
		scores = _score_batch_continuations(model, pairs, device, amp_ctx, batch_size=32)
		correct = 0
		bpb_gaps = []
		for idx in range(len(blimp)):
			n_good, l_good, _, _ = scores[2 * idx]
			n_bad, l_bad, _, _ = scores[2 * idx + 1]
			if n_good < n_bad:
				correct += 1
			bpb_gaps.append(bpb(n_bad / max(l_bad, 1)) - bpb(n_good / max(l_good, 1)))
		out["blimp"] = {
			"acc": correct / len(blimp),
			"mean_bpb_gap": float(np.mean(bpb_gaps)),
			"n": len(blimp),
		}

		# HellaSwag: 4-way length-normalized BPB accuracy.
		hs = json.loads(paths["hellaswag"].read_text())
		if quick:
			hs = hs[:80]
		pairs = []
		for ex in hs:
			pref = b"\x00" + (ex["ctx"] + " ").encode("utf-8")
			for end in ex["endings"]:
				pairs.append((pref, end.encode("utf-8")))
		scores = _score_batch_continuations(model, pairs, device, amp_ctx, batch_size=16)
		correct = 0
		for idx, ex in enumerate(hs):
			end_bpbs = []
			for k in range(4):
				nats, clen, _, _ = scores[4 * idx + k]
				end_bpbs.append(nats / max(clen, 1))
			if int(np.argmin(end_bpbs)) == ex["label"]:
				correct += 1
		out["hellaswag"] = {"acc": correct / len(hs), "n": len(hs)}

		# LAMBADA: target-word BPB, first-byte accuracy, exact-word match.
		lam = json.loads(paths["lambada"].read_text())
		if quick:
			lam = lam[:80]
		pairs = [(b"\x00" + ex["prefix"].encode("utf-8"), ex["target"].encode("utf-8")) for ex in lam]
		scores = _score_batch_continuations(model, pairs, device, amp_ctx, batch_size=16)
		tot_nats = sum(s[0] for s in scores)
		tot_bytes = sum(s[1] for s in scores)
		out["lambada"] = {
			"target_bpb": bpb(tot_nats / max(tot_bytes, 1)),
			"first_byte_acc": sum(1 for s in scores if s[2]) / len(lam),
			"exact_acc": sum(1 for s in scores if s[3]) / len(lam),
			"n": len(lam),
		}

	return out


def _make_passkey_trials(target_len: int, n_trials: int, seed: int = 777) -> list[tuple[bytes, bytes, bytes]]:
	"""Returns list of (needle_prefix, control_prefix, passkey_bytes) of ~target_len bytes."""
	rng = random.Random(seed + target_len)
	trials = []
	depths = [0.15, 0.50, 0.85]
	for idx in range(n_trials):
		code = f"{rng.randint(1000, 9999)}"
		needle = f" The secret passkey is {code}."
		query = " What is the secret passkey? The secret passkey is "
		depth = depths[idx % len(depths)]

		# Build filler up to target_len - len(needle) - len(query)
		budget = max(64, target_len - len(needle) - len(query) - 8)
		sents = []
		cur = 0
		while cur < budget:
			s = rng.choice(PASSKEY_FILLER)
			sents.append(s)
			cur += len(s) + 1
		text = " ".join(sents)[:budget]
		# Insert at sentence/word boundary near depth
		ins = int(len(text) * depth)
		sp = text.find(" ", ins)
		if sp != -1:
			ins = sp
		with_needle = ("\x00" + text[:ins] + needle + text[ins:] + query).encode("utf-8")
		without_needle = ("\x00" + text + query).encode("utf-8")
		trials.append((with_needle, without_needle, code.encode("utf-8")))
	return trials


@torch.no_grad()
def eval_probes_suite(model, data_dir: Path, device: str, amp_ctx, quick: bool = False) -> dict:
	"""Suite 3: Passkey/Needle-in-a-Haystack Memory Probe + MoR Router Depth Analysis."""
	out: dict = {"passkey": {}}
	n_trials = 9 if quick else 24

	with unlock_concepts_for_eval(model):
		for length in (512, 1024, 2048, 4096):
			if length > model.cfg.max_seq_len:
				continue
			trials = _make_passkey_trials(length, n_trials)
			needle_pairs = [(p_n, code) for p_n, _, code in trials]
			ctrl_pairs = [(p_c, code) for _, p_c, code in trials]
			bs = 4 if length >= 4096 else 8
			sc_n = _score_batch_continuations(model, needle_pairs, device, amp_ctx, batch_size=bs)
			sc_c = _score_batch_continuations(model, ctrl_pairs, device, amp_ctx, batch_size=bs)

			n_bpb = bpb(sum(s[0] for s in sc_n) / sum(s[1] for s in sc_n))
			c_bpb = bpb(sum(s[0] for s in sc_c) / sum(s[1] for s in sc_c))
			exact = sum(1 for s in sc_n if s[3]) / len(sc_n)
			first_ok = sum(1 for s in sc_n if s[2]) / len(sc_n)
			out["passkey"][str(length)] = {
				"needle_bpb": n_bpb,
				"control_bpb": c_bpb,
				"memory_gain_bpb": c_bpb - n_bpb,
				"first_digit_acc": first_ok,
				"exact_4digit_acc": exact,
			}

		# MoR HaltingRouter analysis (LUMEN with router only)
		rt = getattr(getattr(model, "core", None), "router", None)
		fw_val = data_dir / "fineweb-edu" / "val.bin"
		if rt is not None and fw_val.exists():
			arr = _load_val_windows(fw_val, 2048, 8 if quick else 24, seed=999)
			n_act = getattr(model.core, "active_loops", model.cfg.n_loops)
			all_depths = []
			all_patch_ce = []
			all_patch_len = []
			loop_means = [[] for _ in range(n_act)]

			captured: list[Tensor] = []

			def hook(_, __, output):
				captured.append(output.detach().float().cpu())

			h = rt.register_forward_hook(hook)
			try:
				for i in range(0, len(arr), 4):
					captured.clear()
					batch = torch.from_numpy(arr[i : i + 4]).to(device).long()
					x, y = batch[:, :-1], batch[:, 1:]
					pids = model.patcher.patch_ids(x)
					with amp_ctx():
						logits = model(x).float()
					ce = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1), reduction="none").view_as(y).cpu()

					is_mono = True
					expected = n_act - 1
					if len(captured) == expected:
						if is_mono:
							surv = torch.ones_like(captured[0])
							ws = [surv]
							for p_r in captured:
								surv = surv * p_r
								ws.append(surv)
							p_stack = torch.stack(ws, dim=0)  # [R, B, C]
						else:
							p_stack = torch.stack(captured, dim=0)  # [R, B, C]
						depth = p_stack.sum(dim=0)  # [B, C]
						for r in range(n_act):
							loop_means[r].append(float(p_stack[r].mean().item()))

						pids_cpu = pids.cpu()
						B = x.shape[0]
						for b in range(B):
							pb = pids_cpu if pids_cpu.ndim == 1 else pids_cpu[b]
							n_c = int(pb.max().item()) + 1
							for c_id in range(n_c):
								m_c = pb == c_id
								cnt = int(m_c.sum().item())
								if cnt > 0 and c_id < depth.shape[1]:
									all_depths.append(float(depth[b, c_id].item()))
									all_patch_ce.append(float(ce[b, m_c].mean().item()))
									all_patch_len.append(float(cnt))
			finally:
				h.remove()

			if all_depths:
				d_arr = np.array(all_depths)
				ce_arr = np.array(all_patch_ce)
				len_arr = np.array(all_patch_len)
				corr_ce = float(np.corrcoef(d_arr, ce_arr)[0, 1]) if d_arr.std() > 1e-8 and ce_arr.std() > 1e-8 else 0.0
				corr_len = float(np.corrcoef(d_arr, len_arr)[0, 1]) if d_arr.std() > 1e-8 and len_arr.std() > 1e-8 else 0.0
				out["mor_router"] = {
					"mean_depth": float(d_arr.mean()),
					"std_depth": float(d_arr.std()),
					"n_loops": n_act,
					"per_loop_p": [float(np.mean(lm)) for lm in loop_means],
					"corr_depth_vs_ce": corr_ce,
					"corr_depth_vs_patch_len": corr_len,
					"avg_patch_len": float(len_arr.mean()),
				}

	return out


def _parse_train_log(log_path: Path | None) -> dict | None:
	if log_path is None or not log_path.exists():
		return None
	rows = []
	with open(log_path, "r", newline="") as f:
		for r in csv.DictReader(f):
			rows.append(r)
	if not rows:
		return None

	val_points = []
	last_bytes, last_sec = 0, 0.0
	for r in rows:
		if r.get("bytes"):
			last_bytes = int(float(r["bytes"]))
		if r.get("sec"):
			last_sec = float(r["sec"])
		if r.get("val_bpb"):
			val_points.append({
				"step": int(r["step"]),
				"bytes": last_bytes,
				"sec": last_sec,
				"val_bpb": float(r["val_bpb"]),
			})
	return {
		"total_bytes": last_bytes,
		"total_sec": last_sec,
		"avg_kB_s": (last_bytes / max(last_sec, 1e-9)) / 1e3,
		"final_val_bpb": val_points[-1]["val_bpb"] if val_points else None,
		"val_curve": val_points,
	}


@torch.no_grad()
def eval_speed_vram_suite(model, device: str, amp_ctx, quick: bool = False) -> dict:
	"""Suite 4: Prefill kB/s & Peak VRAM across seq_lens, plus KV-cache Decode B/s."""
	out: dict = {"prefill": {}, "decode": {}}
	is_cuda = device.startswith("cuda")
	n_iters = 3 if quick else 8

	with unlock_concepts_for_eval(model):
		for seq_len in (512, 1024, 2048, 4096):
			if seq_len > model.cfg.max_seq_len:
				continue
			bs = 4 if seq_len <= 2048 else 2
			x = torch.randint(0, 256, (bs, seq_len), device=device)
			if is_cuda:
				cuda.empty_cache()
				cuda.reset_peak_memory_stats()
			# Warmup
			with amp_ctx():
				_ = model(x)
			if is_cuda:
				cuda.synchronize()
				cuda.reset_peak_memory_stats()
			t0 = time.perf_counter()
			for _ in range(n_iters):
				with amp_ctx():
					_ = model(x)
			if is_cuda:
				cuda.synchronize()
			dt = (time.perf_counter() - t0) / n_iters
			peak_mb = cuda.max_memory_allocated() / (1024 ** 2) if is_cuda else 0.0
			out["prefill"][str(seq_len)] = {
				"batch_size": bs,
				"ms": dt * 1000.0,
				"kB_s": (bs * seq_len / max(dt, 1e-9)) / 1e3,
				"peak_vram_mb": peak_mb,
			}

		# Decode B=1 (prompt 512, decode 128/256 bytes): cached vs uncached
		dec_steps = 64 if quick else 200
		prompt = b"The history of science shows that careful observation and measurement " * 8  # ~560 bytes
		with amp_ctx():
			_ = generate(model, prompt[:64], max_new=8, temperature=0.0, stop_byte=None, device=device, use_cache=True)
		if is_cuda:
			cuda.synchronize()

		t0 = time.perf_counter()
		with amp_ctx():
			_ = generate(
				model, prompt, max_new=dec_steps, temperature=0.0, stop_byte=None,
				device=device, use_cache=True, speculative=False
			)
		if is_cuda:
			cuda.synchronize()
		dt_c = time.perf_counter() - t0

		# MTP self-speculative decode (when mtp_steps > 0)
		if getattr(model.cfg, "mtp_steps", 0) > 0:
			spec_stats: dict = {}
			t0 = time.perf_counter()
			with amp_ctx():
				_ = generate(
					model, prompt, max_new=dec_steps, temperature=0.0, stop_byte=None,
					device=device, use_cache=True, speculative=True, stats=spec_stats
				)
			if is_cuda:
				cuda.synchronize()
			dt_s = time.perf_counter() - t0
			out["decode"]["b1_spec_B_s"] = dec_steps / max(dt_s, 1e-9)
			out["decode"]["b1_spec_bytes_per_step"] = spec_stats.get("generated_bytes", 0) / max(spec_stats.get("forward_calls", 1), 1)
			out["decode"]["b1_spec_draft_acc"] = spec_stats.get("accepted_drafts", 0) / max(spec_stats.get("total_drafts", 1), 1)
			out["decode"]["b1_spec_speedup_vs_ar"] = out["decode"]["b1_spec_B_s"] / max(dec_steps / max(dt_c, 1e-9), 1e-9)

		uncached_steps = min(dec_steps, 40 if quick else 80)
		t0 = time.perf_counter()
		with amp_ctx():
			_ = generate(model, prompt, max_new=uncached_steps, temperature=0.0, stop_byte=None, device=device, use_cache=False)
		if is_cuda:
			cuda.synchronize()
		dt_u = time.perf_counter() - t0

		out["decode"]["b1_cached_B_s"] = dec_steps / max(dt_c, 1e-9)
		out["decode"]["b1_uncached_B_s"] = uncached_steps / max(dt_u, 1e-9)
		out["decode"]["b1_speedup"] = out["decode"]["b1_cached_B_s"] / max(out["decode"]["b1_uncached_B_s"], 1e-9)

		# Batched decode B=16 (if supported: Baseline or fixed-patcher LUMEN)
		supports_batched = not (isinstance(model, LumenModel) and isinstance(model.patcher, EntropyPatcher))
		if supports_batched:
			B = 16
			xp = torch.randint(0, 256, (B, 1024), device=device)
			nxt = torch.randint(0, 256, (B, 1), device=device)
			b_steps = 32 if quick else 128
			cache = model.init_cache()
			with amp_ctx():
				_ = model.forward_cached(xp, cache)
			if is_cuda:
				cuda.synchronize()
			t0 = time.perf_counter()
			with amp_ctx():
				for _ in range(b_steps):
					_ = model.forward_cached(nxt, cache)
			if is_cuda:
				cuda.synchronize()
			dt_b = time.perf_counter() - t0
			out["decode"]["b16_cached_B_s"] = (B * b_steps) / max(dt_b, 1e-9)
		else:
			out["decode"]["b16_cached_B_s"] = None

	return out


@torch.no_grad()
def eval_qualitative_suite(model, device: str, amp_ctx, quick: bool = False) -> dict:
	"""Suite 5: Fixed prompt completions (greedy + sampled T=0.7)."""
	max_new = 80 if quick else 220
	samples = {}
	with unlock_concepts_for_eval(model):
		for key, prompt in QUAL_PROMPTS:
			with amp_ctx():
				greedy = generate(
					model, prompt.encode("utf-8"), max_new=max_new,
					temperature=0.0, stop_byte=0, device=device, use_cache=True
				).decode("utf-8", errors="replace")
				torch.manual_seed(42)
				sampled = generate(
					model, prompt.encode("utf-8"), max_new=max_new,
					temperature=0.7, top_k=40, stop_byte=0, device=device, use_cache=True
				).decode("utf-8", errors="replace")
			samples[key] = {"prompt": prompt, "greedy": greedy, "sampled": sampled}
	return samples


def _render_markdown(all_res: list[dict]) -> str:
	lines = ["# LUMEN vs Dense Baseline — Benchmark Report\n"]

	# 1. Overview & Training
	lines.append("## 1. Model Overview & Training Efficiency\n")
	lines.append("| Model | Type | Params | FLOPs/B | Train Bytes | Train Time | Train kB/s | Final Val BPB |")
	lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
	for r in all_res:
		tr = r.get("train_log") or {}
		tb = f"{tr['total_bytes'] / 1e6:.1f}M" if tr else "—"
		ts = f"{tr['total_sec'] / 60:.1f}m" if tr else "—"
		tk = f"{tr['avg_kB_s']:.1f}" if tr else "—"
		fv = f"{tr['final_val_bpb']:.4f}" if tr and tr.get("final_val_bpb") is not None else "—"
		lines.append(
			f"| **{r['name']}** | `{r['model_type']}` | {r['params'] / 1e6:.2f}M | {r['flops_per_byte'] / 1e6:.1f}M "
			f"| {tb} | {ts} | {tk} | {fv} |"
		)

	# 2. BPB & Positional Context
	lines.append("\n## 2. Compression Quality (BPB ↓) — In-Domain, OOD & Long Context\n")
	lines.append("| Model | FineWeb-Edu (2k) | Pos 0–512 | Pos 1536–2048 | Ctx Gain ↑ | FineWeb (4k extrap) | Pos 2k–4k | TinyStories (OOD) | Python Code (OOD) |")
	lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
	for r in all_res:
		b = r["bpb"]
		fw = b.get("fineweb-edu", {})
		fw4 = b.get("fineweb-edu-4096", {})
		ts = b.get("tinystories", {})
		pc = b.get("python-code", {})
		fmt = lambda v: f"{v:.4f}" if isinstance(v, float) else "—"
		lines.append(
			f"| **{r['name']}** | {fmt(fw.get('bpb'))} | {fmt(fw.get('pos_0_512'))} | {fmt(fw.get('pos_1536_2048'))} "
			f"| {fmt(fw.get('context_gain'))} | {fmt(fw4.get('bpb'))} | {fmt(fw4.get('pos_2048_4096'))} "
			f"| {fmt(ts.get('bpb'))} | {fmt(pc.get('bpb'))} |"
		)

	# 3. Zero-Shot Benchmarks
	lines.append("\n## 3. Zero-Shot Language Understanding Benchmarks\n")
	lines.append("| Model | BLiMP Acc ↑ | BLiMP BPB Gap ↑ | HellaSwag Acc ↑ (rand 25%) | LAMBADA Target BPB ↓ | LAMBADA 1st-Byte Acc ↑ | LAMBADA Exact ↑ |")
	lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
	for r in all_res:
		z = r["zeroshot"]
		lines.append(
			f"| **{r['name']}** | {z['blimp']['acc'] * 100:.1f}% | {z['blimp']['mean_bpb_gap']:+.4f} "
			f"| {z['hellaswag']['acc'] * 100:.1f}% | {z['lambada']['target_bpb']:.4f} "
			f"| {z['lambada']['first_byte_acc'] * 100:.1f}% | {z['lambada']['exact_acc'] * 100:.1f}% |"
		)

	# 4. Passkey Memory Probe & MoR Router
	lines.append("\n## 4. Synthetic Memory Probe (Passkey / Needle-in-a-Haystack)\n")
	lines.append("| Model | Len 512 BPB (Gain ↑) | Len 1024 BPB (Gain ↑) | Len 2048 BPB (Gain ↑) | Len 4096 BPB (Gain ↑) | 1st-Digit Acc (2k) | Exact 4-Digit (2k) |")
	lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
	for r in all_res:
		pk = r["probes"]["passkey"]
		def _pk(k):
			return f"{pk[k]['needle_bpb']:.3f} ({pk[k]['memory_gain_bpb']:+.3f})" if k in pk else "—"
		def _pk_acc(k, field):
			return f"{pk[k][field] * 100:.1f}%" if k in pk else "—"
		lines.append(
			f"| **{r['name']}** | {_pk('512')} | {_pk('1024')} | {_pk('2048')} | {_pk('4096')} "
			f"| {_pk_acc('2048', 'first_digit_acc')} | {_pk_acc('2048', 'exact_4digit_acc')} |"
		)

	mor_entries = [(r["name"], r["probes"]["mor_router"]) for r in all_res if "mor_router" in r["probes"]]
	if mor_entries:
		lines.append("\n### MoR HaltingRouter Depth Analysis\n")
		for name, mr in mor_entries:
			lp = ", ".join(f"{v:.2f}" for v in mr["per_loop_p"])
			lines.append(
				f"- **{name}:** `mean_depth = {mr['mean_depth']:.2f} / {mr['n_loops']}` "
				f"(std `{mr['std_depth']:.2f}`), `avg_patch_len = {mr['avg_patch_len']:.2f} B`, "
				f"`corr(depth, patch_CE) = {mr['corr_depth_vs_ce']:+.3f}`, "
				f"`corr(depth, patch_len) = {mr['corr_depth_vs_patch_len']:+.3f}`, "
				f"per-loop `p = [{lp}]`"
			)

	# 5. Speed & VRAM
	has_spec = any("b1_spec_B_s" in r["speed"]["decode"] for r in all_res)
	lines.append("\n## 5. Speed & VRAM Scaling (Prefill & KV-Cache Decode)\n")
	if has_spec:
		lines.append("| Model | Prefill 512 (kB/s / MB) | Prefill 2048 (kB/s / MB) | Prefill 4096 (kB/s / MB) | Decode B=1 Cached | MTP Spec (B/step / Acc) | Uncached | Speedup | Decode B=16 |")
		lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
	else:
		lines.append("| Model | Prefill 512 (kB/s / MB) | Prefill 2048 (kB/s / MB) | Prefill 4096 (kB/s / MB) | Decode B=1 Cached | Uncached | Speedup | Decode B=16 |")
		lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
	for r in all_res:
		pf = r["speed"]["prefill"]
		dc = r["speed"]["decode"]
		def _pf(k):
			return f"{pf[k]['kB_s']:.1f} / {pf[k]['peak_vram_mb']:.0f}" if k in pf else "—"
		b16 = f"{dc['b16_cached_B_s']:.0f} B/s" if dc["b16_cached_B_s"] is not None else "N/A (B=1)"
		if has_spec:
			if "b1_spec_B_s" in dc:
				spec_cell = f"{dc['b1_spec_B_s']:.1f} B/s ({dc['b1_spec_bytes_per_step']:.2f} / {dc['b1_spec_draft_acc'] * 100:.1f}%)"
			else:
				spec_cell = "—"
			lines.append(
				f"| **{r['name']}** | {_pf('512')} | {_pf('2048')} | {_pf('4096')} "
				f"| {dc['b1_cached_B_s']:.1f} B/s | {spec_cell} | {dc['b1_uncached_B_s']:.1f} B/s | {dc['b1_speedup']:.2f}× | {b16} |"
			)
		else:
			lines.append(
				f"| **{r['name']}** | {_pf('512')} | {_pf('2048')} | {_pf('4096')} "
				f"| {dc['b1_cached_B_s']:.1f} B/s | {dc['b1_uncached_B_s']:.1f} B/s | {dc['b1_speedup']:.2f}× | {b16} |"
			)

	# 6. Time-to-BPB comparison (if multiple train logs exist)
	logs = [(r["name"], r["train_log"]) for r in all_res if r.get("train_log") and r["train_log"].get("val_curve")]
	if len(logs) >= 1:
		lines.append("\n## 6. Validation BPB Trajectory (from `log.csv`)\n")
		for name, tr in logs:
			pts = ", ".join(f"step {p['step']} ({p['sec']:.0f}s): {p['val_bpb']:.4f}" for p in tr["val_curve"])
			lines.append(f"- **{name}:** {pts}")

	# 7. Qualitative A/B Samples
	lines.append("\n## 7. Qualitative A/B Generation Samples\n")
	for key, prompt in QUAL_PROMPTS:
		lines.append(f"### Prompt (`{key}`): `{prompt!r}`\n")
		for r in all_res:
			s = r["qualitative"][key]
			lines.append(f"**{r['name']} (T=0.7):**")
			lines.append(f"```text\n{s['prompt']}{s['sampled']}\n```\n")

	return "\n".join(lines) + "\n"


def _parse_model_spec(spec: str) -> tuple[str, Path, Path | None, Path | None]:
	parts = spec.split(":")
	if len(parts) < 2:
		raise ValueError(f"Expected name:config[:ckpt[:log_csv]], got {spec!r}")
	name = parts[0]
	cfg_p = Path(parts[1])
	ckpt_p = Path(parts[2]) if len(parts) >= 3 and parts[2] else None
	if len(parts) >= 4 and parts[3]:
		log_p = Path(parts[3])
	elif ckpt_p is not None and (ckpt_p.parent / "log.csv").exists():
		log_p = ckpt_p.parent / "log.csv"
	else:
		log_p = None
	return name, cfg_p, ckpt_p, log_p


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument("--models", nargs="+", required=True, help="List of name:config[:ckpt[:log_csv]]")
	ap.add_argument("--data-dir", default="data")
	ap.add_argument("--out", default="runs/benchmark")
	ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
	ap.add_argument("--quick", action="store_true", help="Fast smoke-test mode with fewer samples")
	args = ap.parse_args()

	device = "cuda" if cuda.is_available() else "cpu"
	dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
	if device == "cpu" and dtype != torch.float32:
		dtype = torch.float32

	def amp_ctx():
		return torch.autocast(device_type=device, dtype=dtype, enabled=dtype != torch.float32)

	data_dir = Path(args.data_dir)
	bench_cache = data_dir / "benchmarks"
	out_dir = Path(args.out)
	out_dir.mkdir(parents=True, exist_ok=True)

	all_results = []
	for spec in args.models:
		name, cfg_p, ckpt_p, log_p = _parse_model_spec(spec)
		print(f"\n=== Benchmarking {name} ({cfg_p}) ===")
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
			"model_type": cfg.model_type,
			"params": count_params(model),
			"flops_per_byte": flops_per_byte(model),
			"train_log": _parse_train_log(log_p),
		}
		print(f"  params={res['params'] / 1e6:.2f}M flops/B={res['flops_per_byte'] / 1e6:.1f}M")

		print("  [1/5] BPB (in-domain, OOD, positional, 4k extrapolation)...")
		res["bpb"] = eval_bpb_suite(model, data_dir, device, amp_ctx, quick=args.quick)

		print("  [2/5] Zero-shot benchmarks (BLiMP, HellaSwag, LAMBADA)...")
		res["zeroshot"] = eval_zeroshot_suite(model, bench_cache, device, amp_ctx, quick=args.quick)

		print("  [3/5] Probes (Passkey retrieval + MoR router analysis)...")
		res["probes"] = eval_probes_suite(model, data_dir, device, amp_ctx, quick=args.quick)

		print("  [4/5] Speed & VRAM (prefill + KV-cache decode)...")
		res["speed"] = eval_speed_vram_suite(model, device, amp_ctx, quick=args.quick)

		print("  [5/5] Qualitative samples...")
		res["qualitative"] = eval_qualitative_suite(model, device, amp_ctx, quick=args.quick)

		all_results.append(res)
		del model
		if device.startswith("cuda"):
			cuda.empty_cache()

	(out_dir / "results.json").write_text(json.dumps(all_results, indent=2))
	md = _render_markdown(all_results)
	(out_dir / "report.md").write_text(md)
	print(f"\nSaved report -> {out_dir / 'report.md'}")
	print(f"Saved JSON   -> {out_dir / 'results.json'}")


if __name__ == "__main__":
	main()
