from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F


def _as_int_tuple(value: Any) -> tuple[int, ...]:
    if value is None or value == "" or value == ():
        return ()
    if isinstance(value, str):
        parts = value.replace("x", ",").replace(" ", ",").split(",")
        return tuple(int(p) for p in parts if p.strip())
    return tuple(int(x) for x in list(value))


@dataclass(frozen=True)
class PairStyleLatentConfig:
    latent_dim: int = 384
    d_model: int = 256
    n_heads: int = 4
    n_layers: int = 4
    ff_mult: int = 4
    dropout: float = 0.0
    z_dim: int = 32
    proj_hidden: int = 256
    max_q_tokens: int = 256
    max_a_tokens: int = 256
    use_cls_token: bool = True
    input_mode: str = "qa_pair"  # qa_pair | answer_only
    num_style_prototypes: int = 0
    sem_dim: int = 0
    sem_proj_hidden: int = 256
    factorized_style_sem: bool = False
    backbone: str = "transformer"  # transformer | dense | text_encoder
    mlp_widths: tuple[int, ...] = ()
    mlp_layerscale_init: float = 0.1
    mlp_layout: str = "bottleneck"  # bottleneck | chain
    encoder_name: str = ""
    max_text_tokens: int = 256
    text_pool: str = "attention"  # attention | cls | mean | mha
    mha_queries: int = 8
    mha_combine: str = "mean"  # mean | concat
    pool_out_dim: int = 0  # 0 = same as encoder hidden; else MHA projects to this width
    z_norm: str = "layer"  # layer | rms — нормировка выхода головы перед L2
    text_gradient_checkpointing: bool = True
    freeze_text_encoder: bool = False

    @classmethod
    def from_mapping(cls, mcfg: Mapping[str, Any] | None = None, **overrides: Any) -> "PairStyleLatentConfig":
        src: dict[str, Any] = dict(mcfg or {})
        src.update(overrides)
        return cls(
            latent_dim=int(src.get("latent_dim", 384)),
            d_model=int(src.get("d_model", 256)),
            n_heads=int(src.get("n_heads", 4)),
            n_layers=int(src.get("n_layers", 4)),
            ff_mult=int(src.get("ff_mult", 4)),
            dropout=float(src.get("dropout", 0.0)),
            z_dim=int(src.get("z_dim", 32)),
            proj_hidden=int(src.get("proj_hidden", 256)),
            max_q_tokens=int(src.get("max_q_tokens", 256)),
            max_a_tokens=int(src.get("max_a_tokens", 256)),
            use_cls_token=bool(src.get("use_cls_token", True)),
            input_mode=str(src.get("input_mode", "qa_pair")),
            num_style_prototypes=int(src.get("num_style_prototypes", 0) or 0),
            sem_dim=int(src.get("sem_dim", 0) or 0),
            sem_proj_hidden=int(src.get("sem_proj_hidden", src.get("proj_hidden", 256))),
            factorized_style_sem=bool(src.get("factorized_style_sem", False)),
            backbone=str(src.get("backbone", "transformer")).strip().lower() or "transformer",
            mlp_widths=_as_int_tuple(src.get("mlp_widths", ())),
            mlp_layerscale_init=float(src.get("mlp_layerscale_init", 0.1)),
            mlp_layout=str(src.get("mlp_layout", "bottleneck")).strip().lower() or "bottleneck",
            encoder_name=str(src.get("encoder_name", "")).strip(),
            max_text_tokens=int(src.get("max_text_tokens", src.get("max_a_tokens", 256))),
            text_pool=str(src.get("text_pool", "attention")).strip().lower() or "attention",
            mha_queries=int(src.get("mha_queries", 8) or 8),
            mha_combine=str(src.get("mha_combine", "mean")).strip().lower() or "mean",
            pool_out_dim=int(src.get("pool_out_dim", 0) or 0),
            z_norm=str(src.get("z_norm", "layer")).strip().lower() or "layer",
            text_gradient_checkpointing=bool(src.get("text_gradient_checkpointing", True)),
            freeze_text_encoder=bool(src.get("freeze_text_encoder", False)),
        )

    @property
    def is_dense(self) -> bool:
        return str(self.backbone).strip().lower() in {"dense", "mlp"}

    @property
    def is_text_encoder(self) -> bool:
        return str(self.backbone).strip().lower() in {"text", "text_encoder", "granite"}


def _bottleneck_specs(widths: tuple[int, ...]) -> list[tuple[int, int, int]]:
    if len(widths) < 3 or (len(widths) - 1) % 2 != 0:
        raise ValueError(
            "dense mlp_widths must be [in, hidden, out, hidden, out, ..., z] "
            f"with an odd length >= 3, got {widths}"
        )
    specs: list[tuple[int, int, int]] = []
    dim_in = int(widths[0])
    idx = 1
    while idx < len(widths):
        hidden = int(widths[idx])
        dim_out = int(widths[idx + 1])
        specs.append((dim_in, hidden, dim_out))
        dim_in = dim_out
        idx += 2
    return specs


class _ResidualBottleneck(nn.Module):
    """Pre-LN bottleneck with a projected skip. The residual branch starts at 0."""

    def __init__(
        self,
        *,
        dim_in: int,
        hidden: int,
        dim_out: int,
        dropout: float,
        layerscale_init: float,
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(int(dim_in), eps=1e-6)
        self.fc1 = nn.Linear(int(dim_in), int(hidden))
        self.fc2 = nn.Linear(int(hidden), int(dim_out))
        self.drop = nn.Dropout(float(dropout))
        self.act = nn.GELU()
        self.skip = (
            nn.Identity()
            if int(dim_in) == int(dim_out)
            else nn.Linear(int(dim_in), int(dim_out), bias=False)
        )
        self.layerscale = nn.Parameter(torch.full((int(dim_out),), float(layerscale_init)))
        nn.init.kaiming_normal_(self.fc1.weight, nonlinearity="relu")
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)
        if isinstance(self.skip, nn.Linear):
            nn.init.kaiming_normal_(self.skip.weight, nonlinearity="linear")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc1(self.norm(x))
        h = self.drop(self.act(h))
        h = self.fc2(h)
        return self.skip(x) + self.layerscale * h


class _ResidualLinearStage(nn.Module):
    """One Pre-LN linear hop with a projected skip. Residual branch starts at 0."""

    def __init__(
        self,
        *,
        dim_in: int,
        dim_out: int,
        dropout: float,
        layerscale_init: float,
        activation: bool,
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(int(dim_in), eps=1e-6)
        self.fc = nn.Linear(int(dim_in), int(dim_out))
        self.drop = nn.Dropout(float(dropout)) if activation else nn.Identity()
        self.act = nn.GELU() if activation else nn.Identity()
        self.skip = (
            nn.Identity()
            if int(dim_in) == int(dim_out)
            else nn.Linear(int(dim_in), int(dim_out), bias=False)
        )
        self.layerscale = nn.Parameter(torch.full((int(dim_out),), float(layerscale_init)))
        nn.init.zeros_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)
        if isinstance(self.skip, nn.Linear):
            nn.init.kaiming_normal_(self.skip.weight, nonlinearity="linear")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(self.act(self.fc(self.norm(x))))
        return self.skip(x) + self.layerscale * h


class ResidualDenseEncoder(nn.Module):
    """
    Residual MLP on a frozen 1024-d embedding.

    bottleneck: grouped as (in, hidden, out) residual FFN hops, e.g.
      1024 → 2048 → 512 → 1024 → 256 → 512 → 128 → 256 → 64
    chain: one residual linear hop per adjacent width, e.g.
      1024 → 4096 → 4096 → 256 → 1024 → 1024 → 64
    """

    def __init__(self, cfg: PairStyleLatentConfig) -> None:
        super().__init__()
        layout = str(cfg.mlp_layout).strip().lower() or "bottleneck"
        widths = cfg.mlp_widths or (
            int(cfg.latent_dim),
            2048,
            512,
            1024,
            256,
            512,
            128,
            256,
            int(cfg.z_dim),
        )
        widths = tuple(int(x) for x in widths)
        if int(widths[0]) != int(cfg.latent_dim):
            raise ValueError(f"mlp_widths[0]={widths[0]} must equal latent_dim={cfg.latent_dim}")
        if int(widths[-1]) != int(cfg.z_dim):
            raise ValueError(f"mlp_widths[-1]={widths[-1]} must equal z_dim={cfg.z_dim}")
        if layout == "chain":
            if len(widths) < 2:
                raise ValueError(f"chain mlp_widths needs at least [in, z], got {widths}")
            blocks: list[nn.Module] = []
            hops: list[tuple[int, int]] = []
            last_idx = len(widths) - 2
            for i in range(len(widths) - 1):
                dim_in, dim_out = int(widths[i]), int(widths[i + 1])
                hops.append((dim_in, dim_out))
                blocks.append(
                    _ResidualLinearStage(
                        dim_in=dim_in,
                        dim_out=dim_out,
                        dropout=float(cfg.dropout),
                        layerscale_init=float(cfg.mlp_layerscale_init),
                        activation=i < last_idx,
                    )
                )
            self.blocks = nn.ModuleList(blocks)
            self.block_specs = tuple(hops)
        elif layout == "bottleneck":
            specs = _bottleneck_specs(widths)
            self.blocks = nn.ModuleList(
                [
                    _ResidualBottleneck(
                        dim_in=dim_in,
                        hidden=hidden,
                        dim_out=dim_out,
                        dropout=float(cfg.dropout),
                        layerscale_init=float(cfg.mlp_layerscale_init),
                    )
                    for dim_in, hidden, dim_out in specs
                ]
            )
            self.block_specs = tuple(specs)
        else:
            raise ValueError(f"unknown mlp_layout={layout!r} (use bottleneck|chain)")
        self.out_norm = (
            RMSNorm(int(cfg.z_dim)) if str(getattr(cfg, "z_norm", "layer")) == "rms"
            else nn.LayerNorm(int(cfg.z_dim), eps=1e-6)
        )
        self.in_to_z = nn.Linear(int(cfg.latent_dim), int(cfg.z_dim), bias=False)
        nn.init.zeros_(self.in_to_z.weight)
        self.widths = widths
        self.layout = layout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for blk in self.blocks:
            h = blk(h)
        h = self.out_norm(h) + self.in_to_z(x)
        return F.normalize(h, p=2, dim=-1)


def dense_adamw_param_groups(model: nn.Module, weight_decay: float) -> list[dict[str, Any]]:
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim <= 1 or name.endswith("layerscale") or ".norm" in name or name.endswith("out_norm.weight"):
            no_decay.append(param)
        else:
            decay.append(param)
    return [
        {"params": decay, "weight_decay": float(weight_decay)},
        {"params": no_decay, "weight_decay": 0.0},
    ]


class AttentionTextPool(nn.Module):
    """Single learned query over token states -> one vector."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(int(dim), eps=1e-6)
        self.query = nn.Parameter(torch.zeros(int(dim)))
        nn.init.normal_(self.query, std=0.02)

    def forward(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = self.norm(h)
        scores = torch.einsum("btd,d->bt", x, self.query)
        pad = ~mask.bool()
        scores = scores.masked_fill(pad, torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=-1)
        weights = weights.masked_fill(pad, 0.0)
        denom = weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        weights = weights / denom
        return (x * weights.unsqueeze(-1)).sum(dim=1)


class MhaTextPool(nn.Module):
    """Multi-query cross-attention pooling over token states (kdim/vdim = encoder hidden).

    combine="mean":   each of `queries` attends at full out_dim; outputs averaged
                      -> [B, out_dim] (информация запросов схлопывается).
    combine="concat": each query attends at out_dim/queries width; outputs are
                      concatenated -> [B, out_dim]. Два (K) независимых взгляда
                      в непересекающихся размерностях — расширение бутылочного
                      горлышка без потери при усреднении.
    """

    def __init__(self, dim: int, out_dim: int, queries: int, dropout: float = 0.1,
                 combine: str = "mean") -> None:
        super().__init__()
        self.combine = str(combine).strip().lower() or "mean"
        self.norm = nn.LayerNorm(int(dim), eps=1e-6)
        # Pooling attention runs with NO dropout: dropout here corrupts the pooled
        # style vector every step (old AttentionTextPool had none).
        if self.combine == "concat":
            if int(out_dim) % int(queries) != 0:
                raise ValueError(f"concat: out_dim={out_dim} must be divisible by queries={queries}")
            per_q = int(out_dim) // int(queries)
            self.queries = nn.Parameter(torch.randn(1, int(queries), per_q) * 0.02)
            self.attn = nn.MultiheadAttention(
                embed_dim=per_q,
                num_heads=max(1, per_q // 128),
                kdim=int(dim),
                vdim=int(dim),
                dropout=0.0,
                batch_first=True,
            )
        else:
            self.queries = nn.Parameter(torch.randn(1, int(queries), int(out_dim)) * 0.02)
            self.attn = nn.MultiheadAttention(
                embed_dim=int(out_dim),
                num_heads=max(1, int(out_dim) // 128),
                kdim=int(dim),
                vdim=int(dim),
                dropout=0.0,
                batch_first=True,
            )
        self.out_norm = nn.LayerNorm(int(out_dim), eps=1e-6)

    def forward(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = self.norm(h).to(self.queries.dtype)
        pad = ~mask.bool()
        q = self.queries.expand(x.size(0), -1, -1)
        out, _ = self.attn(q, x, x, key_padding_mask=pad, need_weights=False)
        if self.combine == "concat":
            return self.out_norm(out.reshape(out.size(0), -1))
        return self.out_norm(out.mean(dim=1))


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(int(dim)))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x * self.weight.float()).to(dtype)


def _mean_pool(h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    w = mask.to(dtype=h.dtype).unsqueeze(-1)
    return (h * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)


def text_encoder_adamw_param_groups(
    model: nn.Module,
    *,
    encoder_lr: float,
    head_lr: float,
    weight_decay: float,
    include_encoder: bool = True,
    include_head: bool = True,
) -> list[dict[str, Any]]:
    enc_decay: list[nn.Parameter] = []
    enc_no: list[nn.Parameter] = []
    head_decay: list[nn.Parameter] = []
    head_no: list[nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_enc = name.startswith("text_backbone.")
        if is_enc and not include_encoder:
            continue
        if (not is_enc) and not include_head:
            continue
        no_wd = param.ndim <= 1 or "bias" in name or ".norm" in name or "LayerNorm" in name or name.endswith("layerscale")
        bucket = (enc_no if is_enc else head_no) if no_wd else (enc_decay if is_enc else head_decay)
        bucket.append(param)
    groups = []
    if enc_decay:
        groups.append(
            {
                "params": enc_decay,
                "lr": float(encoder_lr),
                "base_lr": float(encoder_lr),
                "weight_decay": float(weight_decay),
                "group_name": "encoder",
            }
        )
    if enc_no:
        groups.append(
            {
                "params": enc_no,
                "lr": float(encoder_lr),
                "base_lr": float(encoder_lr),
                "weight_decay": 0.0,
                "group_name": "encoder",
            }
        )
    if head_decay:
        groups.append(
            {
                "params": head_decay,
                "lr": float(head_lr),
                "base_lr": float(head_lr),
                "weight_decay": float(weight_decay),
                "group_name": "head",
            }
        )
    if head_no:
        groups.append(
            {
                "params": head_no,
                "lr": float(head_lr),
                "base_lr": float(head_lr),
                "weight_decay": 0.0,
                "group_name": "head",
            }
        )
    return groups


def _masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.to(dtype=x.dtype).unsqueeze(-1)
    return (x * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)


class _TransformerBlock(nn.Module):
    def __init__(self, cfg: PairStyleLatentConfig) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(int(cfg.d_model))
        self.attn = nn.MultiheadAttention(
            embed_dim=int(cfg.d_model),
            num_heads=int(cfg.n_heads),
            dropout=float(cfg.dropout),
            batch_first=True,
        )
        self.ln2 = nn.LayerNorm(int(cfg.d_model))
        ff_dim = int(cfg.d_model) * int(cfg.ff_mult)
        self.ff = nn.Sequential(
            nn.Linear(int(cfg.d_model), ff_dim),
            nn.GELU(),
            nn.Dropout(float(cfg.dropout)),
            nn.Linear(ff_dim, int(cfg.d_model)),
        )
        self.dropout = nn.Dropout(float(cfg.dropout))

    def forward(self, x: torch.Tensor, *, key_padding_mask: torch.Tensor | None) -> torch.Tensor:
        y = self.ln1(x)
        y, _ = self.attn(y, y, y, key_padding_mask=key_padding_mask, need_weights=False)
        x = x + self.dropout(y)
        x = x + self.dropout(self.ff(self.ln2(x)))
        return x


class PairStyleLatentModel(nn.Module):
    """
    A compact encoder that maps a whole Q/A pair (represented as latent segments)
    into a single normalized style/variant latent z.
    """

    def __init__(self, cfg: PairStyleLatentConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.text_backbone = None
        self.text_pool_mod = None
        self.tokenizer = None
        if bool(cfg.is_text_encoder):
            from transformers import AutoModel, AutoTokenizer

            enc_name = str(cfg.encoder_name).strip()
            if not enc_name:
                raise ValueError("model.encoder_name is required for backbone=text_encoder")
            self.tokenizer = AutoTokenizer.from_pretrained(enc_name, trust_remote_code=True)
            try:
                self.text_backbone = AutoModel.from_pretrained(enc_name, trust_remote_code=True)
            except (OSError, EnvironmentError, ValueError):
                # Inference-from-checkpoint setups (portable bundles) ship only the
                # tokenizer/config: weights arrive via load_state_dict afterwards.
                from transformers import AutoConfig

                enc_cfg = AutoConfig.from_pretrained(enc_name, trust_remote_code=True)
                self.text_backbone = AutoModel.from_config(enc_cfg)
            hidden = int(getattr(self.text_backbone.config, "hidden_size", cfg.latent_dim))
            pool_kind = str(cfg.text_pool).strip().lower()
            pool_out = int(cfg.pool_out_dim) if int(cfg.pool_out_dim) > 0 else hidden
            if pool_kind != "mha" and int(cfg.latent_dim) != hidden:
                raise ValueError(f"latent_dim={cfg.latent_dim} must match encoder hidden_size={hidden}")
            if pool_kind == "mha" and int(cfg.latent_dim) != pool_out:
                raise ValueError(
                    f"latent_dim={cfg.latent_dim} must equal pool_out_dim={pool_out} for text_pool=mha")
            freeze_enc = bool(cfg.freeze_text_encoder)
            self.freeze_text_encoder = freeze_enc
            if freeze_enc:
                self.text_backbone.eval()
                for param in self.text_backbone.parameters():
                    param.requires_grad = False
            elif bool(cfg.text_gradient_checkpointing) and hasattr(self.text_backbone, "gradient_checkpointing_enable"):
                self.text_backbone.gradient_checkpointing_enable()
            self.text_pool_kind = pool_kind
            if pool_kind == "mha":
                self.text_pool_mod = MhaTextPool(
                    dim=hidden, out_dim=pool_out,
                    queries=int(cfg.mha_queries), dropout=float(cfg.dropout),
                    combine=str(getattr(cfg, "mha_combine", "mean")))
            elif pool_kind == "attention":
                self.text_pool_mod = AttentionTextPool(hidden)
            else:
                self.text_pool_mod = None
            self.dense = ResidualDenseEncoder(cfg)
            self.input_proj = None
            self.q_type = None
            self.a_type = None
            self.sep_token = None
            self.cls_token = None
            self.q_pos = None
            self.a_pos = None
            self.blocks = None
            self.norm = None
            self.style_out = None
        else:
            self.dense = ResidualDenseEncoder(cfg) if bool(cfg.is_dense) else None
            d_model = int(cfg.d_model)
            latent_dim = int(cfg.latent_dim)
            if self.dense is None:
                self.input_proj = nn.Linear(latent_dim, d_model, bias=False)
                self.q_type = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
                self.a_type = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
                self.sep_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
                self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02) if bool(cfg.use_cls_token) else None
                self.q_pos = nn.Parameter(torch.randn(1, int(cfg.max_q_tokens), d_model) * 0.02)
                self.a_pos = nn.Parameter(torch.randn(1, int(cfg.max_a_tokens), d_model) * 0.02)
                self.blocks = nn.ModuleList([_TransformerBlock(cfg) for _ in range(int(cfg.n_layers))])
                self.norm = nn.LayerNorm(d_model)
                proj_hidden = max(int(cfg.proj_hidden), int(cfg.z_dim))
                self.style_out = nn.Sequential(
                    nn.Linear(d_model, proj_hidden),
                    nn.GELU(),
                    nn.Linear(proj_hidden, int(cfg.z_dim)),
                )
            else:
                self.input_proj = None
                self.q_type = None
                self.a_type = None
                self.sep_token = None
                self.cls_token = None
                self.q_pos = None
                self.a_pos = None
                self.blocks = None
                self.norm = None
                self.style_out = None
        sem_dim = int(cfg.sem_dim)
        self.use_factorized_style_sem = bool(cfg.factorized_style_sem) and sem_dim > 0
        if self.use_factorized_style_sem:
            if self.dense is not None:
                raise ValueError("dense backbone does not support factorized_style_sem")
            sem_hidden = max(int(cfg.sem_proj_hidden), sem_dim)
            self.sem_out = nn.Sequential(
                nn.Linear(d_model, sem_hidden),
                nn.GELU(),
                nn.Linear(sem_hidden, sem_dim),
            )
            self.sem_reconstructor = nn.Sequential(
                nn.Linear(sem_dim, sem_hidden),
                nn.GELU(),
                nn.Linear(sem_hidden, latent_dim),
            )
        else:
            self.sem_out = None
            self.sem_reconstructor = None
        self.style_prototypes = (
            nn.Parameter(torch.randn(int(cfg.num_style_prototypes), int(cfg.z_dim)) * 0.02)
            if int(cfg.num_style_prototypes) > 0
            else None
        )

    def unfreeze_text_encoder(self) -> None:
        if self.text_backbone is None:
            return
        self.freeze_text_encoder = False
        for param in self.text_backbone.parameters():
            param.requires_grad = True
        self.text_backbone.train()
        if bool(self.cfg.text_gradient_checkpointing) and hasattr(self.text_backbone, "gradient_checkpointing_enable"):
            self.text_backbone.gradient_checkpointing_enable()

    def _encode_dense(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if self.dense is None:
            raise RuntimeError("dense backbone is not constructed")
        return self.dense(_masked_mean(x, mask))

    def pooled_text_repr(self, *, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Granite backbone + pooling WITHOUT the dense head (pre-head encoder vector).

        This is the exact tensor the style head consumes (``encode_texts`` feeds it
        into ``self.dense``). Gradient to the pooling module is preserved; the
        backbone itself stays no-grad while frozen.
        """
        if self.text_backbone is None:
            raise RuntimeError("text encoder backbone is not constructed")
        mask_bool = attention_mask if attention_mask.dtype == torch.bool else attention_mask > 0
        kw = {"input_ids": input_ids, "attention_mask": mask_bool.long()}
        freeze_enc = bool(getattr(self, "freeze_text_encoder", getattr(self.cfg, "freeze_text_encoder", False)))
        if freeze_enc:
            self.text_backbone.eval()
        def _fwd() -> torch.Tensor:
            try:
                outputs = self.text_backbone(**kw, use_cache=False)
            except TypeError:
                outputs = self.text_backbone(**kw)
            return outputs.last_hidden_state
        if freeze_enc:
            with torch.no_grad():
                h = _fwd()
            h = h.detach()
        else:
            h = _fwd()
        kind = str(getattr(self, "text_pool_kind", "attention"))
        if kind == "cls":
            pooled = h[:, 0, :]
        elif kind == "mean":
            pooled = _mean_pool(h, mask_bool)
        else:
            if self.text_pool_mod is None:
                raise RuntimeError("text pool is not constructed")
            pooled = self.text_pool_mod(h, mask_bool)
        return pooled

    def encode_texts(self, *, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        if self.text_backbone is None or self.dense is None:
            raise RuntimeError("text encoder backbone is not constructed")
        return self.dense(self.pooled_text_repr(input_ids=input_ids, attention_mask=attention_mask))

    def _pool_projected(self, *, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, d_model = h.shape
        parts = []
        masks = []
        if self.cls_token is not None:
            parts.append(self.cls_token.expand(bsz, 1, d_model))
            masks.append(torch.ones((bsz, 1), dtype=torch.bool, device=h.device))
        parts.append(h)
        masks.append(mask.bool())
        x = torch.cat(parts, dim=1)
        m = torch.cat(masks, dim=1)
        key_padding_mask = ~m
        for blk in self.blocks:
            x = blk(x, key_padding_mask=key_padding_mask)
        x = self.norm(x)
        if self.cls_token is not None:
            return x[:, 0, :]
        w = m.to(dtype=x.dtype).unsqueeze(-1)
        return (x * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)

    def _project_style_sem(self, pooled: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        z_style = F.normalize(self.style_out(pooled), p=2, dim=-1)
        if not self.use_factorized_style_sem or self.sem_out is None:
            return z_style, None
        z_sem = F.normalize(self.sem_out(pooled), p=2, dim=-1)
        return z_style, z_sem

    def _encode_projected(self, *, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        pooled = self._pool_projected(h=h, mask=mask)
        z_style, _z_sem = self._project_style_sem(pooled)
        return z_style

    def encode_single(
        self,
        *,
        x: torch.Tensor,
        mask: torch.Tensor,
        side: str = "a",
    ) -> torch.Tensor:
        if self.text_backbone is not None:
            ids = x.long()
            if ids.dim() == 3:
                ids = ids.squeeze(-1)
            return self.encode_texts(input_ids=ids, attention_mask=mask)
        if self.dense is not None:
            return self._encode_dense(x, mask)
        side = str(side).strip().lower()
        _, seq_len, _ = x.shape
        h = self.input_proj(x)
        if side == "q":
            h = h + self.q_type + self.q_pos[:, :seq_len, :]
        else:
            h = h + self.a_type + self.a_pos[:, :seq_len, :]
        return self._encode_projected(h=h, mask=mask)

    def encode_single_with_sem(
        self,
        *,
        x: torch.Tensor,
        mask: torch.Tensor,
        side: str = "a",
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Style vector plus the detached pre-head encoder vector (single backbone pass).

        The second element is the semantic reference for the anti-topic term:
        value only (detached, no gradient — the encoder is frozen). It is None
        for non-text backbones, where no pre-head encoder vector exists.
        """
        if self.text_backbone is not None:
            if self.dense is None:
                raise RuntimeError("text encoder backbone is not constructed")
            ids = x.long()
            if ids.dim() == 3:
                ids = ids.squeeze(-1)
            pooled = self.pooled_text_repr(input_ids=ids, attention_mask=mask)
            z = self.dense(pooled)
            return z, pooled.detach()
        return self.encode_single(x=x, mask=mask, side=side), None

    def encode_single_factorized(
        self,
        *,
        x: torch.Tensor,
        mask: torch.Tensor,
        side: str = "a",
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.text_backbone is not None:
            ids = x.long()
            if ids.dim() == 3:
                ids = ids.squeeze(-1)
            return self.encode_texts(input_ids=ids, attention_mask=mask), None
        if self.dense is not None:
            return self._encode_dense(x, mask), None
        side = str(side).strip().lower()
        _, seq_len, _ = x.shape
        h = self.input_proj(x)
        if side == "q":
            h = h + self.q_type + self.q_pos[:, :seq_len, :]
        else:
            h = h + self.a_type + self.a_pos[:, :seq_len, :]
        pooled = self._pool_projected(h=h, mask=mask)
        return self._project_style_sem(pooled)

    def _build_sequence(
        self,
        *,
        q: torch.Tensor,
        q_mask: torch.Tensor,
        a: torch.Tensor,
        a_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, q_len, _ = q.shape
        a_len = int(a.size(1))
        d_model = int(self.cfg.d_model)

        qh = self.input_proj(q) + self.q_type
        ah = self.input_proj(a) + self.a_type
        qh = qh + self.q_pos[:, :q_len, :]
        ah = ah + self.a_pos[:, :a_len, :]

        parts = []
        masks = []
        if self.cls_token is not None:
            parts.append(self.cls_token.expand(bsz, 1, d_model))
            masks.append(torch.ones((bsz, 1), dtype=torch.bool, device=q.device))
        parts.append(qh)
        masks.append(q_mask.bool())
        parts.append(self.sep_token.expand(bsz, 1, d_model))
        masks.append(torch.ones((bsz, 1), dtype=torch.bool, device=q.device))
        parts.append(ah)
        masks.append(a_mask.bool())

        x = torch.cat(parts, dim=1)
        m = torch.cat(masks, dim=1)
        return x, m

    def forward(
        self,
        *,
        q: torch.Tensor,
        q_mask: torch.Tensor,
        a: torch.Tensor,
        a_mask: torch.Tensor,
    ) -> torch.Tensor:
        if str(self.cfg.input_mode).strip().lower() == "answer_only":
            return self.encode_single(x=a, mask=a_mask, side="a")
        if self.dense is not None:
            x = torch.cat([q, a], dim=1)
            m = torch.cat([q_mask, a_mask], dim=1)
            return self._encode_dense(x, m)
        x, m = self._build_sequence(q=q, q_mask=q_mask, a=a, a_mask=a_mask)
        return self._encode_projected(h=x, mask=m)

    def forward_factorized(
        self,
        *,
        q: torch.Tensor,
        q_mask: torch.Tensor,
        a: torch.Tensor,
        a_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if str(self.cfg.input_mode).strip().lower() == "answer_only":
            return self.encode_single_factorized(x=a, mask=a_mask, side="a")
        if self.dense is not None:
            x = torch.cat([q, a], dim=1)
            m = torch.cat([q_mask, a_mask], dim=1)
            return self._encode_dense(x, m), None
        x, m = self._build_sequence(q=q, q_mask=q_mask, a=a, a_mask=a_mask)
        pooled = self._pool_projected(h=x, mask=m)
        return self._project_style_sem(pooled)

    def reconstruct_semantic(self, z_sem: torch.Tensor) -> torch.Tensor:
        if self.sem_reconstructor is None:
            raise RuntimeError("This model was constructed without a semantic channel.")
        return F.normalize(self.sem_reconstructor(z_sem.float()), p=2, dim=-1)

    def prototype_logits(self, z: torch.Tensor, *, temperature: float = 1.0) -> torch.Tensor:
        if self.style_prototypes is None:
            raise RuntimeError("This model was constructed without style prototypes.")
        t = float(max(1e-6, temperature))
        protos = F.normalize(self.style_prototypes.float(), p=2, dim=-1)
        return torch.matmul(z.float(), protos.transpose(0, 1)) / t
