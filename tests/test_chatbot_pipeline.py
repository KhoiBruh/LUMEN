"""Comprehensive tests for Sparse PKM, Knowledge-Fill, SFT, Resume, ChatSession, and Chat Eval."""
from __future__ import annotations

import contextlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from conftest import tiny_cfg
from lumen.chat import ChatSession
from lumen.chat_eval import (
	eval_factual_probe, eval_live_chat, eval_multiturn_memory_probe, render_chat_report,
)
from lumen.chat_format import (
	AST_BYTE, DOC_SEP_BYTE, EOT_BYTE, SYS_BYTE, USR_BYTE,
	encode_conversation, format_prompt, sanitize_text,
)
from lumen.config import load_config
from lumen.data import (
	ByteSampler, MixedByteSampler, MixedSFTByteSampler, SFTByteSampler,
	parse_dataset_spec, prepare_sft,
)
from lumen.generate import sample_byte, stream_decode_utf8
from lumen.model import (
	LumenModel, count_active_params, count_params, count_pkm_params, lm_loss,
)
from lumen.optim import SparseRowRMS, build_optimizers, clip_dense_grad_norm_
from lumen.train import (
	load_checkpoint, resolve_backup_dir, restore_from_backup, save_checkpoint,
)


def _pkm_tiny_cfg(**over):
	base = dict(
		use_static_memory=True,
		pkm_heads=2,
		pkm_subkeys=8,
		pkm_topk=4,
		pkm_candidates=4,
		pkm_sparse=True,
		pkm_query_noise=0.05,
		pkm_balance_weight=1e-2,
		use_context_memory=True,
		context_chunk_size=4,
		use_router=True,
		dec_layers=2,
		dec_multi_slot_layer=0,
		dec_multi_slot_k=2,
		dec_fast_mem_layer=1,
		dec_fast_mem_heads=2,
		dec_fast_mem_chunk=4,
		n_loops=3,
		max_seq_len=128,
	)
	base.update(over)
	return tiny_cfg(**base)


def test_sparse_pkm_updates_only_touched_slots_and_reduces_loss():
	torch.manual_seed(0)
	m = LumenModel(_pkm_tiny_cfg(pkm_query_noise=0.0))
	opts = build_optimizers(m, 3e-3, pkm_lr_mult=6.0, pkm_key_lr_mult=2.0)
	assert any(isinstance(o, SparseRowRMS) for o in opts)

	pkm_w = m.core.static_memory.pkm_values.weight
	w_before = pkm_w.detach().clone()

	x = torch.randint(0, 256, (2, 32))
	y = torch.roll(x, -1, dims=1)

	# Accumulate over 2 microbatches to verify sparse grad accumulation + coalesce.
	losses = []
	for step in range(4):
		for _ in range(2):
			logits, aux = m(x, return_aux=True)
			loss, ce = lm_loss(logits, y, z_loss=1e-4)
			assert aux is not None and aux.item() >= 0.0
			((loss + aux) / 2).backward()
		assert pkm_w.grad is not None and pkm_w.grad.is_sparse
		touched = pkm_w.grad.coalesce().indices()[0].unique()
		clip_dense_grad_norm_(m, 1.0)
		for o in opts:
			o.step()
		m.zero_grad(set_to_none=True)
		losses.append(ce.item())
		if step == 0:
			diff_rows = (pkm_w.detach() - w_before).abs().sum(dim=-1)
			untouched = torch.ones(pkm_w.shape[0], dtype=torch.bool)
			untouched[touched] = False
			assert untouched.any()
			assert diff_rows[untouched].max().item() == 0.0
			assert diff_rows[touched].max().item() > 0.0

	assert losses[-1] < losses[0]
	st = m.core.static_memory.usage_stats()
	assert st["selections"] > 0 and 0.0 < st["hit_frac"] <= 1.0 and st["gate_rms"] > 0


def test_sparse_pkm_causality_and_grad_ckpt():
	m = LumenModel(_pkm_tiny_cfg(pkm_query_noise=0.0)).eval()
	x = torch.randint(0, 256, (2, 32))
	x2 = x.clone()
	x2[:, 15] = (x2[:, 15] + 1) % 256
	with torch.no_grad():
		a, b = m(x), m(x2)
	assert torch.allclose(a[:, :15], b[:, :15], atol=1e-5)

	# Verify grad_ckpt works cleanly with sparse EmbeddingBag.
	m.train()
	m.set_grad_ckpt(True)
	logits, aux = m(x, return_aux=True)
	loss, _ = lm_loss(logits, x)
	(loss + aux).backward()
	assert m.core.static_memory.pkm_values.weight.grad.is_sparse


def test_knowledge_fill_freeze_policy():
	torch.manual_seed(1)
	m = LumenModel(_pkm_tiny_cfg(pkm_query_noise=0.0))
	m.apply_freeze_policy("kfill_with_head")
	assert m.kfill_no_grad_encoder is True
	assert m.core.kfill_no_grad_before == 3

	enc_before = m.encoder.embed.weight.detach().clone()
	core_before = m.core.layers[0].attn.q.weight.detach().clone()
	pkm_before = m.core.static_memory.pkm_values.weight.detach().clone()

	opts = build_optimizers(m, 2e-3, pkm_lr_mult=8.0, pkm_key_lr_mult=3.0)
	x = torch.randint(0, 256, (2, 32))
	y = torch.roll(x, -1, dims=1)

	logits, aux = m(x, return_aux=True)
	loss, _ = lm_loss(logits, y)
	(loss + aux).backward()
	assert m.encoder.embed.weight.grad is None
	assert m.core.layers[0].attn.q.weight.grad is None
	assert m.core.static_memory.pkm_values.weight.grad is not None
	assert m.decoder.lm_head.weight.grad is not None

	clip_dense_grad_norm_(m, 1.0)
	for o in opts:
		o.step()
	m.zero_grad(set_to_none=True)

	assert torch.equal(m.encoder.embed.weight, enc_before)
	assert torch.equal(m.core.layers[0].attn.q.weight, core_before)
	assert not torch.equal(m.core.static_memory.pkm_values.weight, pkm_before)


def test_sft_freeze_pkm_policy_preserves_static_slots():
	torch.manual_seed(2)
	m = LumenModel(_pkm_tiny_cfg(pkm_query_noise=0.0, pkm_balance_weight=0.0))
	m.apply_freeze_policy("sft_freeze_pkm")
	assert not m.core.static_memory.pkm_values.weight.requires_grad
	assert not m.core.static_memory.pkm_keys1.requires_grad
	assert m.core.static_memory.gated.gate.requires_grad
	assert m.core.layers[0].attn.q.weight.requires_grad

	pkm_before = m.core.static_memory.pkm_values.weight.detach().clone()
	gate_before = m.core.static_memory.gated.gate.detach().clone()
	opts = build_optimizers(m, 3e-3)
	assert not any(isinstance(o, SparseRowRMS) for o in opts)

	x = torch.randint(0, 256, (2, 32))
	loss, _ = lm_loss(m(x), torch.roll(x, -1, dims=1))
	loss.backward()
	clip_dense_grad_norm_(m, 1.0)
	for o in opts:
		o.step()
	m.zero_grad(set_to_none=True)

	assert torch.equal(m.core.static_memory.pkm_values.weight, pkm_before)
	assert not torch.equal(m.core.static_memory.gated.gate, gate_before)


def test_checkpoint_save_and_resume(tmp_path: Path):
	torch.manual_seed(3)
	cfg = _pkm_tiny_cfg(pkm_query_noise=0.0)
	m = LumenModel(cfg)
	opts = build_optimizers(m, 3e-3, pkm_lr_mult=5.0)
	x = torch.randint(0, 256, (2, 32))
	loss, _ = lm_loss(m(x), torch.roll(x, -1, dims=1))
	loss.backward()
	for o in opts:
		o.step()
	m.zero_grad(set_to_none=True)

	ema = {"encoder.embed.weight": m.encoder.embed.weight.detach().clone()}
	save_checkpoint(tmp_path, m, opts, step=7, ema=ema, run_ce=2.5, elapsed=12.3)

	m2 = LumenModel(cfg)
	opts2 = build_optimizers(m2, 3e-3, pkm_lr_mult=5.0)
	next_step, ema2, run_ce2, el2 = load_checkpoint(tmp_path, m2, opts2, "cpu")
	assert next_step == 8
	assert run_ce2 == pytest.approx(2.5)
	assert el2 == pytest.approx(12.3)
	assert torch.equal(m2.core.static_memory.pkm_values.weight, m.core.static_memory.pkm_values.weight)
	assert torch.equal(ema2["encoder.embed.weight"], ema["encoder.embed.weight"])
	# Verify SparseRowRMS state restored
	sp_opt = [o for o in opts2 if isinstance(o, SparseRowRMS)][0]
	sp_state = sp_opt.state[m2.core.static_memory.pkm_values.weight]
	assert sp_state["row_t"].sum().item() > 0


def test_chat_format_and_assistant_only_loss_mask():
	# Control bytes must be sanitized from user content.
	clean = sanitize_text("hi\x00\x01\x02\x03\x04world")
	assert clean == b"hiworld"

	msgs = [
		{"role": "system", "content": "Be brief."},
		{"role": "user", "content": "Hi"},
		{"role": "assistant", "content": "Yo"},
	]
	data_b, mask_b = encode_conversation(msgs, add_doc_sep=True)
	assert len(data_b) == len(mask_b)
	assert data_b[0] == DOC_SEP_BYTE and mask_b[0] == 0
	assert data_b[1] == SYS_BYTE

	# Check exact assistant span: [AST_BYTE, 'Y', 'o', EOT_BYTE] -> mask [0, 1, 1, 1]
	ast_idx = data_b.index(bytes([AST_BYTE]))
	assert data_b[ast_idx:] == bytes([AST_BYTE]) + b"Yo" + bytes([EOT_BYTE])
	assert list(mask_b[: ast_idx + 1]) == [0] * (ast_idx + 1)
	assert list(mask_b[ast_idx + 1 :]) == [1, 1, 1]

	# Masked lm_loss must ignore logits where mask == 0 completely.
	logits = torch.randn(1, len(data_b) - 1, 256, requires_grad=True)
	targets = torch.tensor([list(data_b[1:])], dtype=torch.long)
	mask = torch.tensor([list(mask_b[1:])], dtype=torch.bool)
	loss1, ce1 = lm_loss(logits, targets, z_loss=1e-4, loss_mask=mask)

	logits_perturbed = logits.detach().clone()
	logits_perturbed[~mask] += 50.0  # huge perturbation on masked-out positions
	loss2, ce2 = lm_loss(logits_perturbed, targets, z_loss=1e-4, loss_mask=mask)
	assert torch.allclose(loss1, loss2, atol=1e-6)
	assert torch.allclose(ce1, ce2, atol=1e-6)

	loss1.backward()
	assert logits.grad[~mask].abs().max().item() == 0.0
	assert logits.grad[mask].abs().max().item() > 0.0


def test_sft_jsonl_preparation_packing_and_mixers(tmp_path: Path):
	jsonl_p = tmp_path / "toy_chat.jsonl"
	lines = []
	for i in range(40):
		lines.append(json.dumps({
			"messages": [
				{"role": "user", "content": f"Question number {i}: what is {i} + 1?"},
				{"role": "assistant", "content": f"The answer is {i + 1}."},
			]
		}))
	jsonl_p.write_text("\n".join(lines), encoding="utf-8")

	tb, tm, vb, vm = prepare_sft(f"jsonl:{jsonl_p}", str(tmp_path / "data"), train_bytes=1200, val_bytes=400)
	sft_s = SFTByteSampler(tb, tm, seq_len=64, batch_size=4, seed=0)
	x, y, mask = sft_s.batch("cpu")
	assert x.shape == (4, 64) and y.shape == (4, 64) and mask.shape == (4, 64)
	assert mask.dtype == torch.bool
	assert mask.any() and not mask.all()

	# Test MixedSFTByteSampler and MixedByteSampler + parse_dataset_spec
	assert parse_dataset_spec("wikipedia:0.5,fineweb-edu:0.5") == [("wikipedia", 0.5), ("fineweb-edu", 0.5)]
	mixed_sft = MixedSFTByteSampler([sft_s, sft_s], [0.7, 0.3], batch_size=3, seed=1)
	xm, ym, mm = mixed_sft.batch("cpu")
	assert xm.shape == (3, 64) and mm.shape == (3, 64)

	bin_a = tmp_path / "a.bin"
	bin_b = tmp_path / "b.bin"
	bin_a.write_bytes(bytes(range(256)) * 2)
	bin_b.write_bytes(bytes(reversed(range(256))) * 2)
	mb = MixedByteSampler([ByteSampler(bin_a, 32, 2, 0), ByteSampler(bin_b, 32, 2, 1)], [0.5, 0.5], batch_size=4)
	xb, yb = mb.batch("cpu")
	assert xb.shape == (4, 32) and yb.shape == (4, 32)


def test_utf8_streaming_sampling_and_multiturn_chat_session():
	# Multi-byte UTF-8 streaming (Vietnamese + emoji) must decode cleanly without corruption.
	text = "Xin chào LUMEN 🚀 — trí nhớ tĩnh!"
	decoded = "".join(stream_decode_utf8(iter(text.encode("utf-8"))))
	assert decoded == text

	# N-gram repetition penalty suppresses repeating an 8-byte loop.
	logits = torch.zeros(1, 256)
	logits[0, ord("a")] = 5.0
	hist = list(b"12345678a12345678")
	out = sample_byte(logits, temperature=0.0, repetition_penalty=10.0, history=hist)
	# Penalizing 'a' (5.0 / 10 = 0.5) still leaves it > 0, test stronger contrast:
	logits[0, ord("b")] = 1.0
	out2 = sample_byte(logits, temperature=0.0, repetition_penalty=10.0, history=hist)
	assert int(out2.item()) == ord("b")

	# top_p + min_p sampling produces valid byte IDs.
	logits_rand = torch.randn(1, 256)
	b = int(sample_byte(logits_rand, temperature=0.8, top_k=40, top_p=0.9, min_p=0.05).item())
	assert 0 <= b < 256

	# Stateful multi-turn ChatSession preserves cache and handles rolling window.
	m = LumenModel(_pkm_tiny_cfg(max_seq_len=96, patcher="entropy", entropy_threshold=5.0, max_patch_size=6)).eval()
	session = ChatSession(m, device="cpu", max_new=12, temperature=0.7)
	r1 = session.chat("Hello LUMEN")
	assert isinstance(r1, str)
	pos1 = session.cache.byte_pos
	assert pos1 > len("Hello LUMEN")

	r2 = session.chat("Second turn with enough text to test incremental cache and rolling window " * 2)
	assert isinstance(r2, str)
	assert session.last_stats["turns"] == 2
	assert session.cache.byte_pos <= m.cfg.max_seq_len

	session.reset("New system prompt.")
	assert session.cache.byte_pos == 0 and len(session.messages) == 0


def test_chat_eval_suite_smoke():
	m = LumenModel(_pkm_tiny_cfg(max_seq_len=512, patcher="fixed", patch_size=4)).eval()
	amp_ctx = contextlib.nullcontext
	factual = eval_factual_probe(m, "cpu", amp_ctx)
	mem = eval_multiturn_memory_probe(m, "cpu", amp_ctx)
	live = eval_live_chat(m, "cpu", torch.float32, max_new=12)

	assert factual["raw_completion"]["bpb"] > 0 and factual["chat_format"]["bpb"] > 0
	assert mem["with_fact_bpb"] > 0 and mem["control_bpb"] > 0
	assert 0.0 <= live["eot_rate"] <= 1.0 and live["avg_decode_B_s"] > 0

	md = render_chat_report([{
		"name": "tiny_test",
		"active_params": count_active_params(m),
		"pkm_params": count_pkm_params(m),
		"factual": factual,
		"multiturn_memory": mem,
		"live_chat": live,
	}])
	assert "# LUMEN Chatbot Evaluation Report" in md and "tiny_test" in md


def test_post_core_pkm_kfill_zero_core_backward_and_cache_parity():
	torch.manual_seed(7)
	cfg = _pkm_tiny_cfg(
		patcher="fixed", patch_size=5, n_loops=4, active_loops=4,
		pkm_query_noise=0.0, max_seq_len=60,
	)
	m = LumenModel(cfg).eval()
	x = torch.randint(0, 256, (1, 35))
	# 1. Exact parity between full forward and incremental forward_cached!
	with torch.no_grad():
		full_logits = m(x)
		cache = m.init_cache()
		pref = m.forward_cached(x[:, :23], cache)
		step_logits = [pref]
		for t in range(23, 35):
			step_logits.append(m.forward_cached(x[:, t : t + 1], cache))
		cached_logits = torch.cat(step_logits, dim=1)
	assert torch.allclose(full_logits, cached_logits, atol=1e-4)

	# 2. Causality check
	x2 = x.clone()
	x2[:, 17] = (x2[:, 17] + 1) % 256
	with torch.no_grad():
		a, b = m(x), m(x2)
	assert torch.allclose(a[:, :17], b[:, :17], atol=1e-5)

	# 3. Knowledge-Fill runs ALL Core loops + Encoder under no_grad!
	m.train()
	m.apply_freeze_policy("kfill_with_head")
	assert m.kfill_no_grad_encoder is True
	assert m.core.kfill_no_grad_before == 4
	logits, aux = m(x, return_aux=True)
	loss, _ = lm_loss(logits, torch.roll(x, -1, dims=1))
	(loss + aux).backward()
	assert m.encoder.embed.weight.grad is None
	assert m.core.layers[0].attn.q.weight.grad is None
	assert m.core.static_memory.pkm_values.weight.grad.is_sparse
	assert m.decoder.lm_head.weight.grad is not None


def test_loop_curriculum_and_bypass_strict_transfer():
	torch.manual_seed(9)
	cfg_1a = _pkm_tiny_cfg(
		patcher="fixed", patch_size=5, n_loops=4, active_loops=2,
		pkm_query_noise=0.0,
		bypass_pkm=True, bypass_context_memory=True, bypass_fast_mem=True, bypass_router=True,
		max_seq_len=60,
	)
	m1a = LumenModel(cfg_1a).train()
	m1a.apply_freeze_policy("none")
	assert not m1a.core.static_memory.pkm_values.weight.requires_grad
	assert not m1a.core.context_memory.w_q.weight.requires_grad
	assert not m1a.decoder.fast_mem.w_q.weight.requires_grad
	assert not m1a.core.router.proj.weight.requires_grad

	opts = build_optimizers(m1a, 3e-3)
	assert not any(isinstance(o, SparseRowRMS) for o in opts)
	x = torch.randint(0, 256, (2, 30))
	loss, _ = lm_loss(m1a(x), torch.roll(x, -1, dims=1))
	loss.backward()
	for o in opts:
		o.step()
	m1a.zero_grad(set_to_none=True)

	# Exact strict=True transfer into Stage 1B (active_loops=4, all modules active!)
	cfg_1b = _pkm_tiny_cfg(
		patcher="fixed", patch_size=5, n_loops=4, active_loops=4,
		pkm_query_noise=0.0,
		bypass_pkm=False, bypass_context_memory=False, bypass_fast_mem=False, bypass_router=False,
		max_seq_len=60,
	)
	m1b = LumenModel(cfg_1b).eval()
	m1b.load_state_dict(m1a.state_dict(), strict=True)
	with torch.no_grad():
		y_1b = m1b(x)
	assert y_1b.shape == (2, 30, 256)


def test_backup_sync_and_restore(tmp_path: Path):
	cfg = _pkm_tiny_cfg(pkm_query_noise=0.0)
	m = LumenModel(cfg)
	opts = build_optimizers(m, 3e-3)
	out_dir = tmp_path / "runs" / "demo_run"
	out_dir.mkdir(parents=True)
	(out_dir / "config.json").write_text("{}")
	(out_dir / "log.csv").write_text("step\n0\n")

	backup_root = tmp_path / "gdrive_backup"
	backup_target = resolve_backup_dir(str(backup_root), out_dir)
	assert backup_target == backup_root / "demo_run"

	save_checkpoint(out_dir, m, opts, step=12, ema=None, run_ce=1.5, elapsed=4.2, backup_target=backup_target)
	assert (backup_target / "model.safetensors").exists()
	assert (backup_target / "trainer_state.pt").exists()
	assert (backup_target / "config.json").exists()
	assert (backup_target / "log.csv").exists()

	# Simulate fresh VM without local checkpoint -> restore_from_backup recovers cleanly!
	fresh_out = tmp_path / "fresh_runs" / "demo_run"
	assert restore_from_backup(fresh_out, backup_target) is True
	m2 = LumenModel(cfg)
	opts2 = build_optimizers(m2, 3e-3)
	next_step, _, run_ce2, _ = load_checkpoint(fresh_out, m2, opts2, "cpu")
	assert next_step == 13 and run_ce2 == pytest.approx(1.5)


def test_sparse_row_rms_handles_tiny_gradients():
	# Regression test: old eps=1e-8 crushed 1e-10 sparse PKM grads by ~100x.
	p = torch.nn.Parameter(torch.zeros(8, 16))
	opt = SparseRowRMS([p], lr=1e-2)
	idx = torch.tensor([[1, 3]])
	vals = torch.full((2, 16), 1e-10)
	p.grad = torch.sparse_coo_tensor(idx, vals, p.shape).coalesce()
	opt.step()
	touched_rms = p.detach()[torch.tensor([1, 3])].pow(2).mean().sqrt().item()
	untouched_max = p.detach()[torch.tensor([0, 2, 4, 5, 6, 7])].abs().max().item()
	assert touched_rms > 0.9e-2, f"tiny sparse grad suppressed: rms={touched_rms}"
	assert untouched_max == 0.0

