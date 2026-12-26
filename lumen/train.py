"""Training loop for Pretrain, Knowledge-Fill, and SFT:
    python -m lumen.train configs/lumen_40m_ouro_space.toml [--resume] [--init-from path] [--steps N]
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import shutil
import time
from pathlib import Path

import torch
from safetensors.torch import load_model, save_model

from .chat_format import EOT_BYTE, format_prompt
from .config import load_config
from .data import PrefetchSampler, SemanticByteSampler, build_samplers
from .generate import generate
from .model import (
	bpb, build_model, count_active_params, count_params, count_pkm_params,
	flops_per_byte, lm_loss,
)
from .modules.semantic import precompute_semantic_targets
from .optim import SparseRowRMS, build_optimizers, clip_dense_grad_norm_


def lr_factor(
	step: int, warmup: int, total: int, min_ratio: float = 0.1, schedule: str = "cosine", cooldown: float = 0.2
) -> float:
	if warmup > 0 and step < warmup:
		return (step + 1) / warmup

	p = (step - warmup) / max(1, total - warmup)
	if schedule == "wsd":
		return 1.0 if p < 1 - cooldown else max(0.0, 1.0 - (p - (1 - cooldown)) / cooldown)

	return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * min(p, 1.0)))


def _unpack_batch(batch):
	if len(batch) == 3:
		extra = batch[2]
		if extra is not None and extra.ndim == 3:
			return batch[0], batch[1], None, extra
		return batch[0], batch[1], extra, None
	return batch[0], batch[1], None, None


def _set_collect_stats(model: torch.nn.Module, on: bool) -> None:
	for mod in model.modules():
		if hasattr(mod, "collect_stats"):
			mod.collect_stats = on


def resolve_freeze_policy(train_mode: str, policy: str, has_pkm: bool) -> str:
	if policy != "auto":
		return policy
	if train_mode == "jepa_pretrain":
		return "jepa_core"
	if train_mode == "knowledge_fill":
		return "kfill_with_head"
	if train_mode == "sft" and has_pkm:
		return "sft_freeze_pkm"
	return "none"


DEFAULT_GDRIVE_BACKUP = Path("/content/drive/MyDrive/KLM_Workspace/runs")


def resolve_backup_dir(backup_dir: str, out: Path) -> Path | None:
	"""Resolve backup root (env LUMEN_BACKUP_DIR, 'auto' Google Drive, or custom path) -> target run folder."""
	spec = (os.environ.get("LUMEN_BACKUP_DIR") or backup_dir or "").strip()
	if not spec:
		return None
	if spec.lower() == "auto":
		if not Path("/content/drive/MyDrive").is_dir():
			return None
		root = DEFAULT_GDRIVE_BACKUP
	else:
		root = Path(spec)
	return root / out.name


def sync_to_backup(out: Path, backup_target: Path | None, include_state: bool = True) -> None:
	"""Copy checkpoint artifacts atomically to backup_target (e.g. Google Drive) without crashing training."""
	if backup_target is None:
		return
	files = ["config.json", "log.csv", "model.safetensors"]
	if include_state:
		files.append("trainer_state.pt")
	try:
		backup_target.mkdir(parents=True, exist_ok=True)
		for fname in files:
			src = out / fname
			if not src.exists():
				continue
			dst = backup_target / fname
			tmp = backup_target / f"{fname}.tmp"
			shutil.copy2(src, tmp)
			os.replace(tmp, dst)
		print(f"[backup] synced {out.name} -> {backup_target}", flush=True)
	except Exception as e:
		print(f"[backup] WARNING: failed syncing to {backup_target}: {e}", flush=True)


def restore_from_backup(out: Path, backup_target: Path | None) -> bool:
	"""If local checkpoint is missing on --resume, restore model + trainer_state from backup_target."""
	if backup_target is None:
		return False
	b_model = backup_target / "model.safetensors"
	b_state = backup_target / "trainer_state.pt"
	if not (b_model.exists() and b_state.exists()):
		return False
	out.mkdir(parents=True, exist_ok=True)
	for fname in ("model.safetensors", "trainer_state.pt", "log.csv", "config.json"):
		src = backup_target / fname
		if src.exists():
			shutil.copy2(src, out / fname)
	print(f"[backup] restored checkpoint from {backup_target} -> {out}", flush=True)
	return True


def save_checkpoint(
	out: Path,
	model: torch.nn.Module,
	opts: list[torch.optim.Optimizer],
	step: int,
	run_ce: float | None,
	elapsed: float,
	backup_target: Path | None = None,
	scaler: torch.amp.GradScaler | None = None,
) -> None:
	"""Atomically save model.safetensors + trainer_state.pt and optionally sync to backup_target."""
	model_tmp = out / "model.safetensors.tmp"
	save_model(model, str(model_tmp))
	os.replace(model_tmp, out / "model.safetensors")

	state = {
		"step": step,
		"optimizers": [o.state_dict() for o in opts],
		"scaler": scaler.state_dict() if (scaler is not None and scaler.is_enabled()) else None,
		"run_ce": run_ce,
		"elapsed": elapsed,
		"rng_torch": torch.get_rng_state(),
		"rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
	}
	state_tmp = out / "trainer_state.pt.tmp"
	torch.save(state, state_tmp)
	os.replace(state_tmp, out / "trainer_state.pt")
	sync_to_backup(out, backup_target)


def load_checkpoint(
	out: Path,
	model: torch.nn.Module,
	opts: list[torch.optim.Optimizer],
	device: str,
	scaler: torch.amp.GradScaler | None = None,
) -> tuple[int, float | None, float]:
	"""Restore model, optimizers, and RNG state from out/trainer_state.pt."""
	model_p = out / "model.safetensors"
	state_p = out / "trainer_state.pt"
	load_model(model, str(model_p), strict=True)
	state = torch.load(state_p, map_location=device, weights_only=False)
	saved_opts = state.get("optimizers", [])
	if len(saved_opts) != len(opts):
		raise ValueError(
			f"Optimizer count mismatch on resume: checkpoint has {len(saved_opts)}, current has {len(opts)}"
		)
	for o, sd in zip(opts, saved_opts):
		o.load_state_dict(sd)
	if scaler is not None and scaler.is_enabled() and state.get("scaler") is not None:
		scaler.load_state_dict(state["scaler"])

	if state.get("rng_torch") is not None:
		torch.set_rng_state(state["rng_torch"].cpu())
	if torch.cuda.is_available() and state.get("rng_cuda") is not None:
		try:
			torch.cuda.set_rng_state_all([s.cpu() for s in state["rng_cuda"]])
		except Exception:
			pass

	return (
		int(state["step"]) + 1,
		state.get("run_ce"),
		float(state.get("elapsed", 0.0)),
	)


@torch.no_grad()
def evaluate(model, sampler, n_batches, device, amp_ctx):
	model.eval()
	tot = None
	for _ in range(n_batches):
		x, y, mask, _ = _unpack_batch(sampler.batch(device))
		with amp_ctx():
			_, ce = lm_loss(model(x), y, loss_mask=mask)
		ce_d = ce.detach()
		tot = ce_d if tot is None else (tot + ce_d)

	model.train()
	return bpb((tot.item() if tot is not None else 0.0) / n_batches)


@torch.no_grad()
def evaluate_jepa(model, ema_encoder, sampler, n_batches, device, amp_ctx):
	model.eval()
	tot = None
	for _ in range(n_batches):
		x, _, _, _ = _unpack_batch(sampler.batch(device))
		with amp_ctx():
			if ema_encoder is not None:
				lp_t, lp_v = model.compute_ema_targets(x, ema_encoder)
				loss = model(x, lp_targets_override=lp_t, lp_valid_override=lp_v, jepa_only=True)
			else:
				loss = model(x, jepa_only=True)
		l_d = loss.detach()
		tot = l_d if tot is None else (tot + l_d)
	model.train()
	return (tot.item() if tot is not None else 0.0) / n_batches


@torch.no_grad()
def _update_ema_encoder(ema_encoder: torch.nn.Module, src_encoder: torch.nn.Module, decay: float) -> None:
	ema_ps = list(ema_encoder.parameters())
	src_ps = list(src_encoder.parameters())
	if ema_ps:
		torch._foreach_lerp_(ema_ps, src_ps, 1.0 - decay)


def resolve_train_dtype(spec: str, device: str) -> torch.dtype:
	"""Resolve configured dtype ('auto'|'bf16'|'fp16'|'fp32') safely for the active hardware."""
	if device != "cuda":
		return torch.float32
	if spec == "auto":
		major, _ = torch.cuda.get_device_capability()
		return torch.bfloat16 if major >= 8 else torch.float16
	if spec not in ("bf16", "fp16", "fp32"):
		raise ValueError(f"Unknown train.dtype {spec!r}; expected 'auto', 'bf16', 'fp16', or 'fp32'")
	dt = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[spec]
	if dt == torch.bfloat16:
		major, _ = torch.cuda.get_device_capability()
		if major < 8:
			print(
				f"[warn] GPU compute capability SM {major}.x lacks native BF16 Tensor Cores; "
				"consider train.dtype='fp16' or 'auto' for better speed."
			)
	return dt


def _step_optimizers(
	model: torch.nn.Module,
	opts: list[torch.optim.Optimizer],
	grad_clip: float,
	scaler: torch.amp.GradScaler,
) -> None:
	"""Unscale (when FP16 GradScaler is active), clip dense grads, and step dense + sparse optimizers."""
	if not scaler.is_enabled():
		clip_dense_grad_norm_(model, grad_clip)
		for o in opts:
			o.step()
		return

	dense_opts = [o for o in opts if not isinstance(o, SparseRowRMS)]
	sparse_opts = [o for o in opts if isinstance(o, SparseRowRMS)]
	for o in dense_opts:
		scaler.unscale_(o)
	dense_norm = clip_dense_grad_norm_(model, grad_clip)

	# Sparse COO grads are unsupported by GradScaler.unscale_(); unscale and finite-check manually.
	sparse_ok = True
	if sparse_opts:
		inv_scale = 1.0 / max(float(scaler.get_scale()), 1e-12)
		for o in sparse_opts:
			for g in o.param_groups:
				for p in g["params"]:
					if p.grad is None:
						continue
					if p.grad.is_sparse:
						p.grad = p.grad.coalesce()
						vals = p.grad._values()
						vals.mul_(inv_scale)
						if not bool(torch.isfinite(vals).all()):
							sparse_ok = False
					else:
						p.grad.mul_(inv_scale)
						if not bool(torch.isfinite(p.grad).all()):
							sparse_ok = False

	if sparse_ok:
		for o in dense_opts:
			scaler.step(o)
		if sparse_opts and bool(torch.isfinite(dense_norm)):
			for o in sparse_opts:
				o.step()
		scaler.update()
	else:
		# Skip all optimizer steps when a sparse table gradient overflows and back off loss scale.
		scaler.update(scaler.get_scale() * scaler.get_backoff_factor())


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument("config")
	ap.add_argument("--steps", type=int, default=None, help="override train.steps")
	ap.add_argument("--out-dir", type=str, default=None, help="override train.out_dir")
	ap.add_argument("--init-from", type=str, default=None, help="override train.init_from checkpoint")
	ap.add_argument("--resume", action="store_true", help="resume from out_dir/trainer_state.pt")
	ap.add_argument("--backup-dir", type=str, default=None, help="override train.backup_dir (e.g. 'auto' or Drive path)")
	args = ap.parse_args()

	cfg = load_config(args.config)
	tc, mc = cfg.train, cfg.model
	if args.steps is not None:
		tc.steps = args.steps
	if args.out_dir is not None:
		tc.out_dir = args.out_dir
	if args.init_from is not None:
		tc.init_from = args.init_from
	if args.resume:
		tc.resume = True
	if args.backup_dir is not None:
		tc.backup_dir = args.backup_dir

	if tc.seq_len > mc.max_seq_len:
		raise ValueError("train.seq_len must be <= model.max_seq_len")

	torch.manual_seed(tc.seed)
	device = "cuda" if torch.cuda.is_available() else "cpu"
	if device == "cuda":
		torch.backends.cuda.matmul.allow_tf32 = True
		torch.backends.cudnn.allow_tf32 = True
		torch.set_float32_matmul_precision("high")
	dtype = resolve_train_dtype(tc.dtype, device)
	scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda" and dtype == torch.float16))

	def amp_ctx():
		return torch.autocast(device_type=device, dtype=dtype, enabled=dtype != torch.float32)

	train_s_raw, val_s = build_samplers(
		tc.train_mode, tc.dataset, tc.data_dir,
		tc.train_bytes, tc.val_bytes, tc.seq_len, tc.batch_size, tc.seed,
	)
	use_sem = (
		mc.model_type == "lumen"
		and getattr(mc, "use_semantic_predictor", False)
		and getattr(mc, "sem_loss_weight", 0.0) > 0.0
		and bool(getattr(tc, "sem_train_path", ""))
		and tc.train_mode != "knowledge_fill"
	)
	val_sem_s = None
	if use_sem:
		sem_tr_p = Path(tc.sem_train_path)
		if not sem_tr_p.exists():
			src_bin = Path(tc.data_dir) / tc.dataset.split(",")[0].split(":")[0].strip() / "train.bin"
			precompute_semantic_targets(
				src_bin, sem_tr_p, model_name=tc.sem_model,
				span_bytes=mc.sem_span_bytes, max_bytes=tc.train_bytes, device=device,
			)
		src_tr_bin = Path(tc.data_dir) / tc.dataset.split(",")[0].split(":")[0].strip() / "train.bin"
		train_s_raw = SemanticByteSampler(
			src_tr_bin, sem_tr_p, tc.seq_len, tc.batch_size,
			span_bytes=mc.sem_span_bytes, sem_dim=mc.sem_dim, seed=tc.seed,
		)
		if getattr(tc, "sem_val_path", ""):
			sem_va_p = Path(tc.sem_val_path)
			src_va_bin = Path(tc.data_dir) / tc.dataset.split(",")[0].split(":")[0].strip() / "val.bin"
			if not sem_va_p.exists():
				precompute_semantic_targets(
					src_va_bin, sem_va_p, model_name=tc.sem_model,
					span_bytes=mc.sem_span_bytes, device=device,
				)
			val_sem_s = SemanticByteSampler(
				src_va_bin, sem_va_p, tc.seq_len, tc.batch_size,
				span_bytes=mc.sem_span_bytes, sem_dim=mc.sem_dim, seed=tc.seed + 1,
			)
	train_s = PrefetchSampler(train_s_raw, pin_memory=(device == "cuda"), prefetch=2) if device == "cuda" else train_s_raw

	model = build_model(mc).to(device)
	out = Path(tc.out_dir)
	out.mkdir(parents=True, exist_ok=True)
	backup_target = resolve_backup_dir(tc.backup_dir, out)
	if backup_target is not None:
		print(f"[backup] enabled -> {backup_target}")

	can_resume = tc.resume and (out / "trainer_state.pt").exists() and (out / "model.safetensors").exists()
	if tc.resume and not can_resume and restore_from_backup(out, backup_target):
		can_resume = True

	if not can_resume and tc.init_from:
		init_p = Path(tc.init_from)
		if not init_p.exists() and backup_target is not None:
			alt_p = backup_target.parent / init_p.parent.name / init_p.name
			if alt_p.exists():
				init_p = alt_p
		if tc.init_strict:
			load_model(model, str(init_p), strict=True)
			print(f"initialized weights from {init_p}")
		else:
			missing, unexpected = load_model(model, str(init_p), strict=False)
			print(
				f"initialized weights (strict=False) from {init_p} "
				f"(missing={len(missing)}, unexpected={len(unexpected)})"
			)
			if missing:
				print(f"  newly initialized keys (first 8): {sorted(missing)[:8]}")
			if unexpected:
				print(f"  ignored checkpoint keys (first 8): {sorted(unexpected)[:8]}")

	has_pkm = getattr(getattr(model, "core", None), "static_memory", None) is not None
	policy = resolve_freeze_policy(tc.train_mode, tc.freeze_policy, has_pkm)
	if hasattr(model, "apply_freeze_policy"):
		model.apply_freeze_policy(policy)

	model.set_grad_ckpt(tc.grad_ckpt)
	if tc.compile and os.name == "nt" and "CC" not in os.environ:
		cl = shutil.which("cl")
		if cl:
			os.environ["CC"] = cl

	opts = build_optimizers(
		model, tc.learn_rate, tc.weight_decay,
		pkm_lr_mult=tc.pkm_lr_mult, pkm_key_lr_mult=tc.pkm_key_lr_mult,
	)

	start_step = 0
	run_ce = None
	elapsed_offset = 0.0
	if can_resume:
		start_step, run_ce, elapsed_offset = load_checkpoint(out, model, opts, device, scaler=scaler)
		print(f"resumed from {out} at step {start_step} (prev elapsed {elapsed_offset:.1f}s)")

	compile_mode = tc.compile_mode if device == "cuda" else "default"
	fwd = torch.compile(model, mode=compile_mode) if tc.compile else model
	if tc.compile and hasattr(getattr(model, "patcher", None), "compile_ent_lm"):
		model.patcher.compile_ent_lm()

	is_jepa_only = tc.train_mode == "jepa_pretrain"
	use_ema_jepa = (
		mc.model_type == "lumen"
		and mc.use_latent_predictor
		and mc.lp_loss_weight > 0.0
		and getattr(mc, "lp_target_mode", "raw") == "ema"
		and tc.train_mode != "knowledge_fill"
	)
	ema_encoder = None
	ema_fwd = None
	if use_ema_jepa:
		ema_encoder = copy.deepcopy(model.encoder).to(device).eval()
		for p in ema_encoder.parameters():
			p.requires_grad_(False)
		ema_fwd = torch.compile(ema_encoder, mode=compile_mode) if tc.compile else ema_encoder

	n_total = count_params(model, include_frozen=True)
	n_train = count_params(model, include_frozen=False)
	n_active = count_active_params(model)
	n_pkm = count_pkm_params(model)
	fpb = flops_per_byte(model)
	sm_tag = "engram" if getattr(mc, "static_memory_type", "pkm") == "engram" and mc.use_static_memory else "pkm"
	(out / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))
	print(
		f"mode={tc.train_mode} policy={policy} model={mc.model_type} "
		f"total={n_total / 1e6:.2f}M active={n_active / 1e6:.2f}M {sm_tag}={n_pkm / 1e6:.2f}M "
		f"trainable={n_train / 1e6:.2f}M flops/byte={fpb / 1e6:.1f}M"
	)

	try:
		from torch.utils.tensorboard import SummaryWriter
		tb = SummaryWriter(out / "tb")
	except Exception:
		tb = None

	log_path = out / "log.csv"
	append_log = can_resume and log_path.exists()
	log_f = open(log_path, "a" if append_log else "w", newline="")
	log = csv.writer(log_f)
	if not append_log:
		log.writerow(["step", "bytes", "flops", "train_bpb", "val_bpb", "lr_mult", "sec"])

	use_mtp = mc.model_type == "lumen" and mc.mtp_steps > 0 and mc.mtp_loss_weight > 0.0 and tc.train_mode != "knowledge_fill"
	use_ouro_aux = (
		mc.model_type == "lumen"
		and mc.use_router
		and not mc.bypass_router
		and getattr(mc, "ouro_aux_weight", 0.0) > 0.0
		and tc.train_mode != "knowledge_fill"
	)
	use_lp = (
		mc.model_type == "lumen"
		and mc.use_latent_predictor
		and mc.lp_loss_weight > 0.0
		and tc.train_mode != "knowledge_fill"
	)
	need_aux = (
		mc.model_type == "lumen"
		and (
			(mc.use_router and not mc.bypass_router)
			or (
				mc.use_static_memory
				and not mc.bypass_static_memory
				and getattr(mc, "static_memory_type", "pkm") == "pkm"
				and mc.pkm_balance_weight > 0.0
			)
			or use_mtp
			or use_lp
			or use_sem
		)
	)
	bytes_per_step = tc.batch_size * tc.grad_accum * tc.seq_len
	_set_collect_stats(model, False)
	t0 = time.time()

	for step in range(start_step, tc.steps + 1):
		f = lr_factor(step, tc.warmup, tc.steps, tc.min_lr_ratio, tc.lr_schedule, tc.cooldown_ratio)
		for o in opts:
			for g in o.param_groups:
				g["lr"] = g["base_lr"] * f

		val = ""
		if step % tc.eval_every == 0 or step == tc.steps:
			if is_jepa_only:
				val = evaluate_jepa(model, ema_encoder, val_s, tc.eval_batches, device, amp_ctx)
				print(f"[eval] step {step} jepa_val_loss {val:.4f}")
			else:
				val = evaluate(fwd, val_s, tc.eval_batches, device, amp_ctx)
				if tc.train_mode == "sft":
					sample_prompt = format_prompt([{"role": "user", "content": "Hello! Who are you?"}])
					sample = generate(model, sample_prompt, 120, device=device, stop_byte=EOT_BYTE)
				else:
					sample = generate(model, b"Once upon a time", 120, device=device)
				print(
					f"[eval] step {step} val_bpb {val:.4f} | "
					f"{sample.decode('utf-8', errors='replace')!r}"
				)

			sm = getattr(getattr(model, "core", None), "static_memory", None)
			cm = getattr(getattr(model, "core", None), "context_memory", None)
			rt = getattr(getattr(model, "core", None), "router", None)
			lp = getattr(getattr(model, "core", None), "latent_predictor", None)
			if getattr(getattr(model, "core", None), "bypass_static_memory", False):
				sm = None
			if getattr(getattr(model, "core", None), "bypass_context_memory", False):
				cm = None
			if getattr(getattr(model, "core", None), "bypass_router", False):
				rt = None
			sp = getattr(model, "sem_predictor", None) if use_sem else None
			pt = getattr(model, "patcher", None)
			has_pt_stats = pt is not None and hasattr(pt, "health_stats")
			if sm is not None or cm is not None or rt is not None or has_pt_stats or lp is not None or sp is not None:
				xv, _, _, sv = _unpack_batch((val_sem_s if (sp is not None and val_sem_s is not None) else val_s).batch(device))
				was_training = model.training
				model.eval()
				_set_collect_stats(model, True)
				try:
					with torch.no_grad(), amp_ctx():
						if is_jepa_only:
							if ema_encoder is not None:
								lp_t, lp_v = model.compute_ema_targets(xv, ema_encoder)
								model(xv, lp_targets_override=lp_t, lp_valid_override=lp_v, jepa_only=True)
							else:
								model(xv, jepa_only=True)
						elif ema_encoder is not None and lp is not None and lp.loss_weight > 0.0:
							lp_t, lp_v = model.compute_ema_targets(xv, ema_encoder)
							model(xv, return_aux=True, lp_targets_override=lp_t, lp_valid_override=lp_v, sem_targets=sv)
						else:
							model(xv, return_aux=(lp is not None and lp.loss_weight > 0.0) or (sv is not None), sem_targets=sv)
				finally:
					_set_collect_stats(model, False)
					model.train(was_training)
			if has_pt_stats:
				ps = pt.health_stats()
				if ps:
					print(
						f"  [patch] avg_len {ps['avg_patch_len']:.2f} "
						f"max_C {ps['max_concepts']:.0f} ent {ps['entropy_mean']:.2f}b"
					)
					if tb:
						for k, v in ps.items():
							tb.add_scalar(f"patch/{k}", v, step)
			if sm is not None:
				st = sm.usage_stats()
				tag = "engram" if getattr(sm, "is_engram", False) else "pkm"
				extra = f" alpha {st['alpha_mean']:.3f}" if "alpha_mean" in st else ""
				print(
					f"  [{tag}] hit_frac {st['hit_frac']:.4f} kl {st['kl']:.3f} "
					f"selections {st['selections']:.0f} gate_rms {st['gate_rms']:.3f}{extra}"
				)
				if tb:
					for k, v in st.items():
						tb.add_scalar(f"{tag}/{k}", v, step)
				sm.reset_stats()
			if cm is not None:
				cs = cm.health_stats()
				if cs:
					print(
						f"  [ctx] state_norm {cs['state_norm']:.3f} alpha {cs['alpha_mean']:.3f} "
						f"beta {cs['beta_mean']:.3f} gate_rms {cs['gate_rms']:.3f}"
					)
					if tb:
						for k, v in cs.items():
							tb.add_scalar(f"ctx/{k}", v, step)
			fm = getattr(getattr(model, "decoder", None), "fast_mem", None)
			if getattr(getattr(model, "decoder", None), "bypass_fast_mem", False):
				fm = None
			if fm is not None:
				fs = fm.health_stats()
				if fs:
					print(
						f"  [dec_mem] state_norm {fs['state_norm']:.3f} alpha {fs['alpha_mean']:.3f} "
						f"beta {fs['beta_mean']:.3f} gate_rms {fs['gate_rms']:.3f}"
					)
					if tb:
						for k, v in fs.items():
							tb.add_scalar(f"dec_mem/{k}", v, step)
			if rt is not None:
				rs = rt.health_stats()
				if rs:
					n_act = getattr(model.core, "active_loops", mc.n_loops)
					print(
						f"  [mor] mean_depth {rs['mean_depth']:.3f}/{n_act} "
						f"std {rs['std_depth']:.3f} p=[{rs['min_p']:.2f},{rs['max_p']:.2f}] "
						f"aux {rs['aux_loss']:.4f}"
					)
					if tb:
						for k, v in rs.items():
							tb.add_scalar(f"mor/{k}", v, step)
			if lp is not None:
				lps = lp.health_stats()
				if lps:
					extra = f" alpha {lps['alpha_mean']:.3f}" if "alpha_mean" in lps and mc.lp_feedback else ""
					print(
						f"  [lp] loss {lps['lp_loss']:.4f} acc@1 {lps['acc_m1'] * 100:.1f}% "
						f"acc@{mc.lp_steps} {lps['acc_mlast'] * 100:.1f}% "
						f"cos@1 {lps['cos_m1']:.3f} gate_rms {lps['gate_rms']:.3f}{extra}"
					)
					if tb:
						for k, v in lps.items():
							tb.add_scalar(f"lp/{k}", v, step)
			if sp is not None:
				sps = sp.health_stats()
				if sps:
					print(
						f"  [sem] loss {sps['sem_loss']:.4f} acc@1 {sps['sem_acc1'] * 100:.1f}% "
						f"cos {sps['sem_cos']:.3f}"
					)
					if tb:
						for k, v in sps.items():
							tb.add_scalar(f"sem/{k}", v, step)

			if tb:
				tb.add_scalar("val/bpb", val, step)

		if step == tc.steps:
			el = elapsed_offset + (time.time() - t0)
			log.writerow([step, step * bytes_per_step, step * bytes_per_step * fpb, bpb(run_ce) if run_ce is not None else "", val, f, round(el, 1)])
			log_f.flush()
			break

		for _ in range(tc.grad_accum):
			x, y, mask, sem_t = _unpack_batch(train_s.batch(device))
			with amp_ctx():
				lp_t, lp_v = (model.compute_ema_targets(x, ema_fwd) if ema_fwd is not None else (None, None))
				if is_jepa_only:
					loss = fwd(x, lp_targets_override=lp_t, lp_valid_override=lp_v, jepa_only=True)
					ce = loss.detach()
				elif need_aux:
					if use_mtp or use_ouro_aux:
						logits, aux = fwd(
							x, return_aux=True, mtp_targets=y, mtp_loss_mask=mask,
							lp_targets_override=lp_t, lp_valid_override=lp_v, sem_targets=sem_t,
						)
					else:
						logits, aux = fwd(
							x, return_aux=True,
							lp_targets_override=lp_t, lp_valid_override=lp_v, sem_targets=sem_t,
						)
					loss, ce = lm_loss(
						logits, y, tc.z_loss, loss_mask=mask,
						selective_bpb_floor=tc.selective_bpb_floor,
						selective_bpb_ceil=tc.selective_bpb_ceil,
						selective_min_weight=tc.selective_min_weight,
					)
					if aux is not None:
						loss = loss + aux
				else:
					loss, ce = lm_loss(
						fwd(x), y, tc.z_loss, loss_mask=mask,
						selective_bpb_floor=tc.selective_bpb_floor,
						selective_bpb_ceil=tc.selective_bpb_ceil,
						selective_min_weight=tc.selective_min_weight,
					)
			scaled_loss = scaler.scale(loss / tc.grad_accum)
			scaled_loss.backward()

		_step_optimizers(model, opts, tc.grad_clip, scaler)
		if ema_encoder is not None:
			_update_ema_encoder(ema_encoder, model.encoder, float(mc.lp_ema_decay))

		model.zero_grad(set_to_none=True)

		ce_v = ce.item() if step % tc.log_every == 0 else None
		if ce_v is not None:
			if not math.isfinite(ce_v):
				raise RuntimeError(f"non-finite loss at step {step}")

			run_ce = ce_v if run_ce is None else 0.9 * run_ce + 0.1 * ce_v
			el_session = max(time.time() - t0, 1e-6)
			el_total = elapsed_offset + el_session
			nb_session = (step - start_step + 1) * bytes_per_step
			nb_total = (step + 1) * bytes_per_step
			metric_v = run_ce if is_jepa_only else bpb(run_ce)
			metric_tag = "jepa_loss" if is_jepa_only else "train_bpb"
			print(
				f"step {step} {metric_tag} {metric_v:.4f} lr×{f:.3f} "
				f"{nb_session / el_session / 1e3:.1f} kB/s"
			)
			log.writerow([step, nb_total, nb_total * fpb, metric_v, val, f, round(el_total, 1)])
			log_f.flush()
			if tb:
				tb.add_scalar(f"train/{metric_tag}", metric_v, step)

		elif val != "":
			log.writerow([step, (step + 1) * bytes_per_step, "", "", val, f, ""])

		if tc.save_every and step and step % tc.save_every == 0:
			save_checkpoint(
				out, model, opts, step, run_ce, elapsed_offset + (time.time() - t0),
				backup_target=backup_target, scaler=scaler,
			)

	save_checkpoint(
		out, model, opts, tc.steps, run_ce, elapsed_offset + (time.time() - t0),
		backup_target=backup_target, scaler=scaler,
	)
	if hasattr(train_s, "close"):
		train_s.close()
	log_f.close()
	print(f"done in {elapsed_offset + (time.time() - t0):.0f}s -> {out}")


if __name__ == "__main__":
	main()
