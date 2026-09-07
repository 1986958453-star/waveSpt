#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


PROJECT_ROOT = Path("/data1/experiment/liuyujie")
MOMENT_HELPER = PROJECT_ROOT / "moment+unilora" / "load_moment.py"


def ensure_odd_positive(k: int) -> int:
    k = int(k)
    if k <= 0:
        raise ValueError(f"Kernel/support size must be > 0, got {k}")
    return k if k % 2 == 1 else k + 1


def _get_first_attr(obj: Any, names: list[str], default: Any = None) -> Any:
    for name in names:
        if isinstance(obj, dict) and name in obj and obj[name] is not None:
            return obj[name]
        if hasattr(obj, name):
            value = getattr(obj, name)
            if value is not None:
                return value
    return default


def _infer_hidden_dim(model: nn.Module) -> int:
    config = getattr(model, "config", None)
    value = _get_first_attr(
        config,
        ["d_model", "hidden_size", "n_embd", "embed_dim", "model_dim", "dim"],
        default=None,
    )
    if value is None:
        raise RuntimeError("Unable to infer hidden dimension from MOMENT model config.")
    return int(value)


def _import_moment_loader():
    if not MOMENT_HELPER.exists():
        raise FileNotFoundError(f"Missing MOMENT helper: {MOMENT_HELPER}")

    spec = importlib.util.spec_from_file_location("wavespt_load_moment", str(MOMENT_HELPER))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to import MOMENT helper: {MOMENT_HELPER}")

    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_official_moment_small_for_har(
    *,
    n_channels: int,
    num_classes: int,
    pretrained_source: str | None,
    reduction: str,
    head_dropout: float,
):
    mod = _import_moment_loader()
    source = pretrained_source
    if source is None:
        source = getattr(
            mod,
            "_resolve_pretrained_source",
            lambda: getattr(mod, "OFFICIAL_REPO_ID", "AutonLab/MOMENT-1-small"),
        )()
    model = mod.load_official_moment_small(
        n_channels=int(n_channels),
        num_classes=int(num_classes),
        pretrained_source=str(source),
        reduction=str(reduction),
        head_dropout=float(head_dropout),
    )
    return model, str(source)


class LearnableWaveletBranch(nn.Module):
    """
    Lightweight learnable wavelet-like branch.
    It generates a temporal kernel:
        exp(-alpha * t^2) * cos(beta * pi * t + gamma * pi * t^2 + phase)
    then applies it independently to each feature column along the time axis.
    A tiny post-conv is added to improve task adaptation.
    """

    def __init__(self, support_size: int, init_omega: float, post_kernel_size: int = 3):
        super().__init__()
        self.support_size = ensure_odd_positive(support_size)
        self.post_kernel_size = ensure_odd_positive(post_kernel_size)

        self.raw_alpha = nn.Parameter(torch.tensor(1.5))
        self.beta = nn.Parameter(torch.tensor(float(init_omega)))
        self.gamma = nn.Parameter(torch.tensor(0.0))
        self.phase = nn.Parameter(torch.tensor(0.0))
        self.gain = nn.Parameter(torch.tensor(1.0))
        self.bias = nn.Parameter(torch.tensor(0.0))

        self.post = nn.Sequential(
            nn.Conv1d(1, 1, kernel_size=self.post_kernel_size, padding=self.post_kernel_size // 2, bias=True),
            nn.GELU(),
        )

    def _build_kernel(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        t = torch.linspace(-1.0, 1.0, steps=self.support_size, device=device, dtype=dtype)
        alpha = F.softplus(self.raw_alpha) + 1e-4

        envelope = torch.exp(-alpha * (t ** 2))
        carrier = torch.cos(self.beta * math.pi * t + self.gamma * math.pi * (t ** 2) + self.phase)
        kernel = envelope * carrier

        kernel = kernel - kernel.mean()
        kernel = kernel / (kernel.norm(p=2) + 1e-6)
        kernel = kernel * self.gain
        return kernel.view(1, 1, self.support_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"Expected WaveletBranch input [B,1,T,W], got {tuple(x.shape)}")

        b, c, t, w = x.shape
        if c != 1:
            raise ValueError(f"WaveletBranch expects channel dim=1, got {c}")

        kernel = self._build_kernel(x.device, x.dtype)

        x_flat = x.squeeze(1).transpose(1, 2).reshape(b * w, 1, t)
        y = F.conv1d(x_flat, kernel, bias=None, padding=self.support_size // 2)
        y = self.post(y)
        y = y.reshape(b, w, t).transpose(1, 2).unsqueeze(1)
        return y + self.bias


class ChannelMixer(nn.Module):
    """Lightweight mixer across the last feature/channel dimension."""

    def __init__(self, feature_dim: int, hidden_ratio: float = 0.5, dropout: float = 0.0):
        super().__init__()
        feature_dim = int(feature_dim)
        hidden_dim = max(4, int(round(feature_dim * float(hidden_ratio))))
        self.norm = nn.LayerNorm(feature_dim)
        self.fc1 = nn.Linear(feature_dim, hidden_dim)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(float(dropout))
        self.fc2 = nn.Linear(hidden_dim, feature_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"Expected ChannelMixer input [B,1,T,C], got {tuple(x.shape)}")
        y = x.squeeze(1)
        y = self.norm(y)
        y = self.fc2(self.dropout(self.act(self.fc1(y))))
        return y.unsqueeze(1)


class WaveSPT(nn.Module):
    """
    Learnable wavelet front-end with branch weighting and residual scaling.
    """

    def __init__(
        self,
        cfg: argparse.Namespace,
        in_channels: int,
        out_channels: int,
        kernel_sizes: list[int],
        feature_dim: int,
        routing_type: str = "soft",
    ):
        super().__init__()
        if int(in_channels) != 1 or int(out_channels) != 1:
            raise ValueError("WaveSPT is implemented for in_channels=out_channels=1 to match the current HAR runner.")

        self.cfg = cfg
        self.feature_dim = int(feature_dim)
        self.kernel_sizes = [ensure_odd_positive(k) for k in kernel_sizes]
        self.routing_type = str(routing_type)

        num_branches = len(self.kernel_sizes)
        if num_branches <= 0:
            raise ValueError("WaveSPT requires at least one support size.")
        self.top_k = num_branches

        def _init_omega(idx: int) -> float:
            if num_branches == 1:
                return 3.0
            ratio = idx / float(num_branches - 1)
            return 5.0 - 3.5 * ratio

        self.branches = nn.ModuleList(
            [
                LearnableWaveletBranch(
                    support_size=k,
                    init_omega=_init_omega(i),
                    post_kernel_size=int(self.cfg.wavelet_post_kernel),
                )
                for i, k in enumerate(self.kernel_sizes)
            ]
        )

        if self.cfg.attention:
            if self.cfg.attention_source == "input":
                self.attention = nn.Sequential(
                    nn.AdaptiveAvgPool2d(1),
                    nn.Conv2d(in_channels, num_branches, 1),
                    nn.Softmax(dim=1),
                )
                self.branch_gate = None
            else:
                hidden = max(4, num_branches * 2)
                self.attention = None
                self.branch_gate = nn.Sequential(
                    nn.Conv2d(num_branches, hidden, 1, bias=True),
                    nn.GELU(),
                    nn.Conv2d(hidden, num_branches, 1, bias=True),
                    nn.Softmax(dim=1),
                )
        else:
            self.attention = None
            self.branch_gate = None

        if self.cfg.ratio:
            self.attention_ratio = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(in_channels, 1, 1),
                nn.Sigmoid(),
            )
        else:
            self.attention_ratio = None

        self.use_channel_mixer = bool(self.cfg.use_channel_mixer)
        if self.use_channel_mixer:
            self.channel_mixer = ChannelMixer(
                feature_dim=self.feature_dim,
                hidden_ratio=float(self.cfg.channel_mixer_hidden_ratio),
                dropout=float(self.cfg.channel_mixer_dropout),
            )
        else:
            self.channel_mixer = nn.Identity()

        self.res_scale = nn.Parameter(torch.tensor(float(self.cfg.res_scale_init)))

    def _compute_attention_from_branches(self, branch_outputs: list[torch.Tensor]) -> torch.Tensor:
        if self.branch_gate is None:
            raise RuntimeError("branch_gate is not initialized for branch-response attention.")

        stats = torch.cat(
            [out.abs().mean(dim=(2, 3), keepdim=True) for out in branch_outputs],
            dim=1,
        )
        return self.branch_gate(stats)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"Expected WaveSPT input [B,C,H,W], got {tuple(x.shape)}")

        branch_outputs = [branch(x) for branch in self.branches]

        if self.cfg.attention:
            if self.cfg.attention_source == "input":
                attention_weights = self.attention(x).view(x.size(0), -1, 1, 1)
            else:
                attention_weights = self._compute_attention_from_branches(branch_outputs).view(x.size(0), -1, 1, 1)
        else:
            attention_weights = None

        ratio = self.attention_ratio(x) if self.cfg.ratio else None

        if self.routing_type == "hard" and attention_weights is not None:
            scores = attention_weights[:, :, 0, 0].mean(dim=0)
            _, top_k_indices = scores.topk(min(self.top_k, len(self.branches)))
            weighted_sum = sum(
                branch_outputs[int(i)] * attention_weights[:, int(i) : int(i) + 1, :, :]
                for i in top_k_indices
            )
        else:
            if self.cfg.attention and attention_weights is not None:
                weighted_sum = sum(
                    out * attention_weights[:, i : i + 1, :, :]
                    for i, out in enumerate(branch_outputs)
                )
            else:
                weighted_sum = sum(branch_outputs)

        if self.use_channel_mixer:
            weighted_sum = self.channel_mixer(weighted_sum)

        enhanced = self.res_scale * weighted_sum

        if ratio is not None:
            return enhanced * (1 - ratio) + x * ratio
        return x + enhanced


class ModelHAR(nn.Module):
    def __init__(self, cfg: argparse.Namespace, *, n_channels: int, num_classes: int):
        super().__init__()
        self.cfg = cfg

        self.feature_model, self.pretrained_source = load_official_moment_small_for_har(
            n_channels=int(n_channels),
            num_classes=int(num_classes),
            pretrained_source=cfg.pretrained_source,
            reduction=cfg.reduction,
            head_dropout=cfg.head_dropout,
        )
        self.input_feature_dim = int(n_channels)

        self._set_backbone_trainability()

        self.input_adapter: nn.Module | None = None
        if self.cfg.finetune_type == "WaveSPT":
            self.input_adapter = WaveSPT(
                cfg=self.cfg,
                in_channels=1,
                out_channels=1,
                kernel_sizes=self.cfg.kernel_sizes,
                feature_dim=self.input_feature_dim,
                routing_type=self.cfg.routing_type,
            )

    def _set_backbone_trainability(self) -> None:
        if self.cfg.finetune_type == "Finetune_Full":
            for param in self.feature_model.parameters():
                param.requires_grad = True
            return

        for param in self.feature_model.parameters():
            param.requires_grad = False

        if hasattr(self.feature_model, "head") and self.feature_model.head is not None:
            for param in self.feature_model.head.parameters():
                param.requires_grad = True

    def forward(self, x: torch.Tensor, return_embeddings: bool = False):
        if x.ndim != 3:
            raise ValueError(f"Expected input [B,T,C], got {tuple(x.shape)}")

        if self.input_adapter is not None:
            x = x.reshape(x.shape[0], 1, x.shape[1], x.shape[2])
            x = self.input_adapter(x)
            x = x.squeeze(1)

        x = x.permute(0, 2, 1).contiguous()
        outputs = self.feature_model(x_enc=x)
        if return_embeddings:
            return outputs.logits, outputs.embeddings
        return outputs.logits


def build_model(args: argparse.Namespace, *, n_channels: int, num_classes: int) -> ModelHAR:
    return ModelHAR(args, n_channels=int(n_channels), num_classes=int(num_classes))


if __name__ == "__main__":
    raise SystemExit("sunv2.py now only defines the WaveSPT model. Run sun/v2run.py for training and evaluation.")
