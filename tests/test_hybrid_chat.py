"""Tests for upgraded repetition penalty, speculative ChatSession, ThinkStreamFilter,
partial init_strict=False LatentPredictor attachment, and hybrid reasoning data generators."""
from __future__ import annotations

import random

import torch
from safetensors.torch import load_model, save_model

from lumen.chat import ChatSession, _ThinkStreamFilter
from lumen.chat_format import encode_conversation
from lumen.config import ModelConfig, load_config
from lumen.generate import _apply_ngram_repetition_penalty
from lumen.model import build_model
from lumen.prepare_hybrid_data import (
	gen_basic_arithmetic,
	gen_counterfactual_grounding,
	gen_multiturn_memory,
	gen_strict_instructions_and_abstention,
	gen_synthetic_reasoning,
)


def _tiny_mtp_lumen(with_lp: bool = False) -> torch.nn.Module:
	cfg = ModelConfig(
		d_lang=32, n_heads_lang=4, enc_layers=1, dec_layers=2,
		local_window=32, patcher="space", max_patch_size=8,
		d_core=64, n_heads_core=4, core_layers=1, n_loops=3,
		use_router=True, use_context_memory=True,
		use_static_memory=True, static_memory_type="engram",
		engram_vocab_size=64, engram_heads=2, engram_head_dim=8,
		mtp_steps=3, max_seq_len=256,
		use_latent_predictor=with_lp, lp_steps=2, lp_feedback=True,
	)
	torch.manual_seed(0)
	return build_model(cfg).eval()


def test_structural_digit_repetition_penalty():
	"""Digit-normalized penalty must strongly suppress counting loops like '1 + 1 = 1\\n2 + 1 = 1\\n3 + 1 = '."""
	loop_text = "1 + 1 = 1\n2 + 1 = 1\n3 + 1 = "
	hist = list(loop_text.encode("utf-8"))
	logits = torch.zeros(1, 256)
	logits[0, ord("1")] = 10.0
	logits[0, ord("4")] = 6.0

	# Penalty == 1.0 must be a pure no-op
	noop = _apply_ngram_repetition_penalty(logits, hist, penalty=1.0)
	assert torch.equal(noop, logits)

	# Penalty == 1.25 should damp '1' strongly relative to untouched '4'
	pen = _apply_ngram_repetition_penalty(logits, hist, penalty=1.25)
	assert pen[0, ord("1")] < logits[0, ord("1")] - 3.0
	assert pen[0, ord("4")] == logits[0, ord("4")]


def test_think_stream_filter():
	f = _ThinkStreamFilter(hide=True)
	chunks = ["<thi", "nk>\n1 + 1 = 2\n</th", "ink>\n2"]
	out = "".join(f.feed(c) for c in chunks) + f.flush()
	assert out == "2"
	assert f.saw_think is True

	f_vis = _ThinkStreamFilter(hide=False)
	vis = "".join(f_vis.feed(c) for c in chunks) + f_vis.flush()
	assert "<think>" in vis and "2" in vis


def test_chat_session_speculative_matches_ar_multiturn():
	"""Lossless MTP speculative ChatSession must match standard AR byte-for-byte across multiple turns."""
	m = _tiny_mtp_lumen(with_lp=True)

	s_ar = ChatSession(m, temperature=0.0, repetition_penalty=1.0, max_new=24, speculative=False)
	s_sp = ChatSession(m, temperature=0.0, repetition_penalty=1.0, max_new=24, speculative=True)

	for prompt in ["Hello!", "1 + 1 =", "What is my name?"]:
		r_ar = s_ar.chat(prompt)
		r_sp = s_sp.chat(prompt)
		assert r_sp == r_ar, f"Mismatch on {prompt!r}: {r_sp!r} != {r_ar!r}"
		assert s_sp.history_bytes == s_ar.history_bytes
		assert s_sp.cache.byte_pos == s_ar.cache.byte_pos
	assert s_sp.last_stats["speculative"] is True
	assert s_sp.last_stats["avg_loops"] > 0


def test_partial_init_attaches_latent_predictor(tmp_path):
	"""Saving a model without LatentPredictor and loading with strict=False into one with LP must work cleanly."""
	m_base = _tiny_mtp_lumen(with_lp=False)
	ckpt = tmp_path / "base.safetensors"
	save_model(m_base, str(ckpt))

	m_hyb = _tiny_mtp_lumen(with_lp=True)
	missing, unexpected = load_model(m_hyb, str(ckpt), strict=False)
	assert len(unexpected) == 0
	assert len(missing) > 0
	assert all("latent_predictor" in k for k in missing)

	# Forward pass + cached pass must run cleanly with newly attached LatentPredictor
	x = torch.randint(32, 120, (1, 32))
	with torch.no_grad():
		logits, aux = m_hyb(x, return_aux=True)
	assert logits.shape == (1, 32, 256)
	assert aux.ndim == 0 and float(aux.item()) > 0.0
	assert "lp_loss" in m_hyb.core.latent_predictor.health_stats()


def test_hybrid_configs_and_synthetic_data_valid():
	c2 = load_config("configs/lumen_50m_hybrid_2b_kfill.toml")
	c3 = load_config("configs/lumen_50m_hybrid_3_sft.toml")
	assert c2.train.train_mode == "knowledge_fill"
	assert c3.model.use_latent_predictor is True
	assert c3.model.lp_feedback is True
	assert c3.train.init_strict is False

	rng = random.Random(123)
	for fn in (
		gen_basic_arithmetic,
		gen_counterfactual_grounding,
		gen_multiturn_memory,
		gen_strict_instructions_and_abstention,
		gen_synthetic_reasoning,
	):
		rows = fn(rng, 12)
		assert len(rows) == 12
		for r in rows:
			data_b, mask_b = encode_conversation(r["messages"])
			assert len(data_b) == len(mask_b) and sum(mask_b) > 0
