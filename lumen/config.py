"""Configuration dataclasses + TOML loading."""
from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields, asdict
from pathlib import Path


@dataclass
class ModelConfig:
	model_type: str = "lumen"  # "lumen" | "baseline"
	vocab_size: int = 256

	# Language I/O
	d_lang: int = 128
	n_heads_lang: int = 4
	enc_layers: int = 2
	dec_layers: int = 2
	local_window: int = 512  # causal sliding window over bytes
	patcher: str = "fixed"  # "fixed" | "entropy" | "space"
	patch_size: int = 4
	# Entropy patcher (legacy v6.1/6.2, BLT-style): split when H(x_t | x_<t) > threshold (bits)
	entropy_threshold: float = 2.0
	entropy_delta: float = 0.0  # optional jump H_t - H_{t-1} > delta (bits); 0 = off
	max_patch_size: int = 16
	entropy_max_concepts: int = 0  # >0: fixed concept buffer C for single-graph torch.compile (0 = dynamic)
	entropy_model_config: str = ""  # TOML path for frozen byte LM; "" = tiny built-in LM
	entropy_model_ckpt: str = ""  # safetensors checkpoint for frozen byte LM
	dec_multi_slot_layer: int = -1  # >=0: add O(T) Multi-Slot Local Cross-Attn (K slots, 0 cross-KV) after this layer
	dec_multi_slot_k: int = 4  # number of unpacked local slots per concept in MultiSlotLocalCross
	dec_fast_mem_layer: int = -1  # >=0: add O(T), O(1)-state Gated DeltaNet FastWeightCrossRead after this layer
	dec_fast_mem_heads: int = 4  # heads for FastWeightCrossRead (d_lang=512, H=4 -> dh=128, 256KB state)
	dec_fast_mem_chunk: int = 64  # concept chunk size for WY/UT parallelization (exact, invariant to chunk size)
	dec_fast_mem_multiscale: bool = False  # True: pin half of heads to long-range decay floors (0.985..0.996/concept)
	dec_global_layer: int = -1  # >=0: use full causal byte attention on this decoder layer (hybrid local:global, 0 extra params)
	mtp_steps: int = 0  # >0: DeepSeek-V3 style sequential Multi-Byte Prediction steps (K extra bytes for lossless self-speculative decode)
	mtp_loss_weight: float = 0.25  # auxiliary CE loss weight for MTP heads during training
	mtp_hidden_mult: float = 1.0  # SwiGLU hidden multiplier inside lightweight MTP transition head
	use_qk_norm: bool = False
	use_flex_attention: bool = False  # compiled sliding masks via FlexAttention (SDPA fallback when eager)
	tie_embeddings: bool = False

	# Reasoning core (residual loop + monotonic MoR + post-core static memory PKM/Engram + loop-0 ContextMemory)
	d_core: int = 256
	n_heads_core: int = 4
	core_layers: int = 2  # layers in the shared block
	n_loops: int = 4  # R (total allocated loop steps in step_emb)
	active_loops: int = 0  # 0 = full n_loops; 1..n_loops = Loop Curriculum (fast early pretrain)
	beta_init: float = 0.1
	ffn_mult: float = 8 / 3
	core_loop_film: bool = False  # True: per-loop AdaRMSNorm-Zero (s1, b1, g1, s2, b2, g2) inside LoopedCore blocks

	# Optional modules
	use_static_memory: bool = False
	static_memory_type: str = "pkm"  # "pkm" | "engram" (post-core static memory slot)
	use_context_memory: bool = False
	use_router: bool = False
	memory_gate_init: float = 0.1
	# Static memory (post-core Sparse PKM): per-head slots = pkm_subkeys^2, read topk by product-key search.
	pkm_heads: int = 4
	pkm_subkeys: int = 64
	pkm_topk: int = 32
	pkm_candidates: int = 16
	pkm_sparse: bool = True  # single flattened EmbeddingBag(sparse=True) for O(touched) VRAM/updates
	pkm_query_noise: float = 0.0  # training-only Gaussian jitter on PKM queries to boost slot coverage
	pkm_balance_weight: float = 0.0  # auxiliary subkey load-balancing loss weight
	# Static memory (post-core DeepSeek-style Engram): byte->patch pseudo-token then hashed n-gram lookup.
	engram_max_ngram_size: int = 3  # orders 2..max_ngram_size (3 -> bigrams + trigrams)
	engram_heads: int = 8  # heads per n-gram order
	engram_head_dim: int = 16  # embedding dim per head -> embed_per_order = engram_heads * engram_head_dim
	engram_vocab_size: int = 8192  # base prime table rows per head (unique prime per order/head)
	engram_sparse: bool = True  # sparse Embedding table (SparseRowRMS, O(touched) grads/updates)
	engram_lowercase: bool = True  # ASCII lowercase bytes before patch hashing
	engram_seed: int = 0  # odd multiplicative-XOR n-gram hash multipliers seed
	engram_kernel_size: int = 4  # causal depthwise short-conv kernel size
	engram_dilation: int = 0  # 0 = engram_max_ngram_size (DeepSeek Engram default)
	# Fast-pretrain stage bypasses (keep weights in checkpoint for strict=True transfer, skip compute)
	bypass_pkm: bool = False
	bypass_context_memory: bool = False
	bypass_fast_mem: bool = False
	bypass_router: bool = False
	# Contextual memory (Fast Weights / Gated DeltaNet, runs at loop 0)
	context_chunk_size: int = 64
	context_heads: int = 0  # 0 = use n_heads_core
	context_intra_chunk: bool = False  # True: exact per-concept Gated DeltaNet with intra-chunk causality (zero blind spot)
	core_window: int = 0  # 0 = full causal attention over concepts; >0 = sliding window in concepts
	# MoR halting router (monotonic survival: loop 0 always runs, survival s^r = s^{r-1} * p^r)
	router_mode: str = "residual"  # "residual" (v6.1 legacy) | "ouro" (PonderNet ST + KL prior + cumulative-survival early-exit)
	router_ponder_weight: float = 1e-3
	router_balance_weight: float = 1e-2
	router_target_depth: float = 0.0  # 0 = auto 0.75 * n_loops
	router_threshold: float = 0.0  # 0 = soft routing in eval; >0 = hard early exit tau in eval/inference
	ouro_kl_weight: float = 1e-2  # PonderNet KL(q || Geometric(1/target_depth)) weight
	ouro_aux_weight: float = 0.25  # Ouro standalone random-loop decoder CE auxiliary loss weight (0 = off)
	ouro_aux_batch_frac: float = 1.0  # fraction of batch items decoded for Ouro aux loss (0 < frac <= 1)
	# LatentPredictor auxiliary reasoning sub-core (multi-concept lookahead in d_core, 0 KV-cache overhead)
	use_latent_predictor: bool = False
	lp_steps: int = 3  # M >= 1 future concepts to predict (i+1 .. i+M)
	lp_loss_weight: float = 0.05  # auxiliary InfoNCE loss weight
	lp_hidden_mult: float = 1.0  # SwiGLU hidden multiplier inside shared rollout cell
	lp_hook_loop: int = 1  # loop index r in 0..n_loops-1 (-1 = post-core after out_norm)
	lp_feedback: bool = True  # True: inject folded foresight onto latent bus; False: aux head only
	lp_detach_feedback: bool = True  # detach rollout preds before folding back so LM-CE trains only fusion/gate
	lp_gate_init: float = 0.05  # quiet initial residual scale on foresight injection
	lp_mask_false_neg: bool = True  # mask duplicate lexical patch tokens in InfoNCE negatives
	lp_temp: float = 0.1  # InfoNCE temperature tau
	lp_decay: float = 0.5  # geometric horizon discount gamma^(m-1) across m=1..M
	lp_infonce_mode: str = "batch"  # "batch" ([B*C, B*C]) | "sample" ([B, C, C] via bmm, ~32x lower VRAM at 40M)
	bypass_latent_predictor: bool = False  # fast-stage bypass keeping weights in checkpoint

	# Baseline (dense causal byte transformer)
	d_model: int = 256
	n_layers: int = 6
	n_heads: int = 4
	baseline_window: int = 0  # 0 = full causal attention; >0 = local sliding window (e.g. 32 for symmetric entropy LM)

	max_seq_len: int = 1024
	rope_base: float = 10000.0


@dataclass
class TrainConfig:
	train_mode: str = "pretrain"  # "pretrain" | "knowledge_fill" | "sft"
	dataset: str = "tinystories"  # single name or weighted mix "wikipedia:0.5,fineweb-edu:0.5"
	data_dir: str = "data"
	train_bytes: int = 200_000_000
	val_bytes: int = 2_000_000
	seq_len: int = 1024
	batch_size: int = 16
	grad_accum: int = 1
	steps: int = 5000
	warmup: int = 200
	learn_rate: float = 3e-3  # base LR for Muon and AdamW
	pkm_lr_mult: float = 5.0  # LR multiplier for sparse PKM value slots
	pkm_key_lr_mult: float = 2.0  # LR multiplier for PKM keys/norms/gate
	min_lr_ratio: float = 0.1  # cosine floor, fraction of peak LR
	ema_decay: float = 0.0  # >0: save EMA weights instead of raw final weights
	lr_schedule: str = "cosine"  # "cosine" | "wsd" (constant, then linear cooldown)
	cooldown_ratio: float = 0.2  # wsd: fraction of training spent cooling down to 0
	weight_decay: float = 0.0
	grad_clip: float = 1.0
	z_loss: float = 1e-4
	grad_ckpt: bool = False
	freeze_policy: str = "auto"  # "auto" | "none" | "kfill" | "kfill_with_head" | "sft_freeze_pkm"
	init_from: str = ""  # optional safetensors checkpoint to initialize weights from
	resume: bool = False  # resume from out_dir/trainer_state.pt when present
	backup_dir: str = ""  # "" = off | "auto" = Google Drive KLM_Workspace/runs if mounted | custom root path
	dtype: str = "bf16"
	eval_every: int = 250
	eval_batches: int = 20
	save_every: int = 1000
	log_every: int = 10
	out_dir: str = "runs/nano"
	seed: int = 0
	compile: bool = False


@dataclass
class Config:
	model: ModelConfig = field(default_factory=ModelConfig)
	train: TrainConfig = field(default_factory=TrainConfig)

	def to_dict(self) -> dict:
		return asdict(self)


def _fill(cls, data: dict):
	known = {f.name for f in fields(cls)}
	unknown = set(data) - known

	if unknown:
		raise ValueError(f"Unknown keys for {cls.__name__}: {sorted(unknown)}")

	return cls(**data)


def load_config(path: str | Path) -> Config:
	with open(path, "rb") as f:
		raw = tomllib.load(f)

	return Config(
		_fill(ModelConfig, raw.get("model", {})),
		_fill(TrainConfig, raw.get("train", {}))
	)
