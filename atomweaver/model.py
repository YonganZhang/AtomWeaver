"""
AtomWeaver V5-Ultra: Pure-PyTorch Physics-Guided Foundation Model for Electron Microscopy.

Self-contained implementation of the AtomWeaver V5-Ultra architecture:
  - Pure-PyTorch ResNet34-UNet backbone (100% state-dict compatible with smp.Unet('resnet34'))
  - EMPhysicsSensor12D (zero-parameter 12-D electron-scattering physics descriptor)
  - PRMoEBlock (parallel 4-expert physics-routed mixture-of-experts: Null, Crisp Local,
    Meso-Context & Low-Pass, and Polar (r, theta) 8x8 Wedge Fourier expert)
  - ConvexLocalDCHead (zero-degradation local-DC residual restoration head)
  - One-line frozen weight loader pulling from Hugging Face Hub (ZhangYA9989/AtomWeaver-V5-Ultra)
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Pure-PyTorch ResNet34-UNet (bit-identical keys to smp.Unet("resnet34"))
# ---------------------------------------------------------------------------

class _ResNetBasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes: int, planes: int, stride: int = 1, downsample: nn.Module | None = None):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)


class _ResNet34Encoder(nn.Module):
    """ResNet34 multi-scale encoder matching torchvision / smp state-dict keys."""

    def __init__(self, in_channels: int = 1):
        super().__init__()
        self.inplanes = 64
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(64, 3, stride=1)
        self.layer2 = self._make_layer(128, 4, stride=2)
        self.layer3 = self._make_layer(256, 6, stride=2)
        self.layer4 = self._make_layer(512, 3, stride=2)

    def _make_layer(self, planes: int, blocks: int, stride: int = 1) -> nn.Sequential:
        downsample = None
        if stride != 1 or self.inplanes != planes:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes),
            )
        layers = [_ResNetBasicBlock(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes
        for _ in range(1, blocks):
            layers.append(_ResNetBasicBlock(self.inplanes, planes))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        f0 = x
        x1 = self.relu(self.bn1(self.conv1(x)))
        x2 = self.layer1(self.maxpool(x1))
        x3 = self.layer2(x2)
        x4 = self.layer3(x3)
        x5 = self.layer4(x4)
        return [f0, x1, x2, x3, x4, x5]


class _Conv2dReLU(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class _UnetDecoderBlock(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.conv1 = _Conv2dReLU(in_channels + skip_channels, out_channels)
        self.conv2 = _Conv2dReLU(out_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor | None = None) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        if skip is not None:
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode="nearest")
            x = torch.cat([x, skip], dim=1)
        x = self.conv1(x)
        x = self.conv2(x)
        return x


class _UnetDecoder(nn.Module):
    def __init__(
        self,
        encoder_channels: tuple[int, ...] = (1, 64, 64, 128, 256, 512),
        decoder_channels: tuple[int, ...] = (256, 128, 64, 32, 16),
    ):
        super().__init__()
        enc_ch = encoder_channels[1:][::-1]  # (512, 256, 128, 64, 64)
        head_ch = enc_ch[0]
        in_chs = [head_ch] + list(decoder_channels[:-1])
        skip_chs = list(enc_ch[1:]) + [0]
        self.blocks = nn.ModuleList(
            [_UnetDecoderBlock(ic, sc, oc) for ic, sc, oc in zip(in_chs, skip_chs, decoder_channels)]
        )

    def forward(self, features: list[torch.Tensor]) -> torch.Tensor:
        feats = features[1:][::-1]
        x = feats[0]
        skips = feats[1:]
        for i, block in enumerate(self.blocks):
            skip = skips[i] if i < len(skips) else None
            x = block(x, skip)
        return x


class _ResNet34Unet(nn.Module):
    def __init__(self, in_channels: int = 1, classes: int = 1):
        super().__init__()
        self.encoder = _ResNet34Encoder(in_channels=in_channels)
        self.decoder = _UnetDecoder(
            encoder_channels=(in_channels, 64, 64, 128, 256, 512),
            decoder_channels=(256, 128, 64, 32, 16),
        )
        self.segmentation_head = nn.Sequential(
            nn.Conv2d(16, classes, kernel_size=3, padding=1),
        )


# ---------------------------------------------------------------------------
# AtomWeaver V5 Physics-Guided MoE Components
# ---------------------------------------------------------------------------

class LayerNorm2d(nn.Module):
    """FP32-safe channel-wise LayerNorm for [B, C, H, W] feature maps."""

    def __init__(self, num_channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        u = xf.mean(1, keepdim=True)
        s = (xf - u).pow(2).mean(1, keepdim=True)
        xn = (xf - u) / torch.sqrt(s + self.eps)
        out = self.weight[:, None, None].float() * xn + self.bias[:, None, None].float()
        return out.to(dtype=x.dtype)


def _init_with_isolated_rng(fn, seed_offset: int = 20269991):
    cpu_state = torch.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        torch.manual_seed(seed_offset)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed_offset)
        return fn()
    finally:
        torch.set_rng_state(cpu_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


def _load_ssl_encoder(encoder: nn.Module, ssl_ckpt_path: str) -> None:
    sd = torch.load(ssl_ckpt_path, map_location="cpu", weights_only=True)
    if isinstance(sd, dict) and "encoder" in sd:
        sd = sd["encoder"]
    elif isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    encoder.load_state_dict(sd, strict=False)


def _make_gaussian_kernel_5x5(sigma: float = 1.0) -> torch.Tensor:
    coords = torch.arange(5, dtype=torch.float32) - 2.0
    g1d = torch.exp(-0.5 * (coords / sigma) ** 2)
    g2d = torch.outer(g1d, g1d)
    g2d = g2d / g2d.sum()
    return g2d.view(1, 1, 5, 5)


class EMPhysicsSensor12D(nn.Module):
    """
    Zero-parameter 12-D electron-scattering physics descriptor computed per micrograph:
      [sigma_mad, kappa_bragg, eta_aniso, sobel_q50, sobel_q95, intensity_std,
       intensity_skew, freq_low, freq_mid, freq_high, edge_to_noise, log_n_train]
    """

    DESCRIPTOR_NAMES = (
        "sigma_mad",
        "kappa_bragg",
        "eta_aniso",
        "sobel_q50",
        "sobel_q95",
        "intensity_std",
        "intensity_skew",
        "freq_low_ratio",
        "freq_mid_ratio",
        "freq_high_ratio",
        "edge_to_noise",
        "log_n_train",
    )

    def __init__(self, n_wedges: int = 8):
        super().__init__()
        self.n_wedges = n_wedges
        hp = torch.tensor([[1.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 1.0]], dtype=torch.float32) / 6.0
        sx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32) / 8.0
        sy = sx.t().contiguous()
        self.register_buffer("_hp_kernel", hp.view(1, 1, 3, 3), persistent=False)
        self.register_buffer("_sobel_x", sx.view(1, 1, 3, 3), persistent=False)
        self.register_buffer("_sobel_y", sy.view(1, 1, 3, 3), persistent=False)
        self._fft_cache: dict[tuple[int, int, torch.device], tuple[torch.Tensor, torch.Tensor]] = {}

    def _fft_polar_grid(self, h: int, w: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        key = (h, w, device)
        if key not in self._fft_cache:
            fy = torch.fft.fftfreq(h, device=device, dtype=torch.float32)[:, None]
            fx = torch.fft.rfftfreq(w, device=device, dtype=torch.float32)[None, :]
            rad = torch.sqrt(fy * fy + fx * fx) / math.sqrt(0.5)
            ang = torch.remainder(torch.atan2(fy, fx), math.pi)
            self._fft_cache[key] = (rad, ang)
        return self._fft_cache[key]

    @torch.no_grad()
    def forward(self, x: torch.Tensor, log_n_train: float = 0.0) -> torch.Tensor:
        orig_dtype = x.dtype
        device = x.device
        with torch.amp.autocast(device.type, enabled=False):
            xf = x.float()
            if xf.shape[1] > 1:
                xf = xf.mean(dim=1, keepdim=True)
            xf = torch.nan_to_num(xf, nan=0.0, posinf=1e3, neginf=-1e3)
            bsz, _, h, w = xf.shape

            hp = F.conv2d(F.pad(xf, (1, 1, 1, 1), mode="reflect"), self._hp_kernel)
            sigma_mad = hp.abs().flatten(1).median(dim=1).values / 0.6745

            xp = F.pad(xf, (1, 1, 1, 1), mode="reflect")
            gx = F.conv2d(xp, self._sobel_x)
            gy = F.conv2d(xp, self._sobel_y)
            edge_mag = torch.sqrt(gx * gx + gy * gy + 1e-12).flatten(1)
            sobel_q50 = torch.quantile(edge_mag, 0.50, dim=1)
            sobel_q95 = torch.quantile(edge_mag, 0.95, dim=1)

            flat = xf.flatten(1)
            mu = flat.mean(dim=1, keepdim=True)
            centered = flat - mu
            std = centered.pow(2).mean(dim=1).clamp_min(1e-12).sqrt()
            skew = (centered / (std[:, None] + 1e-6)).pow(3).mean(dim=1).clamp(-10.0, 10.0)

            xc = xf - mu.view(bsz, 1, 1, 1)
            spec = torch.fft.rfft2(xc, norm="ortho")
            psd_2d = (spec.real.pow(2) + spec.imag.pow(2))[:, 0]
            rad, ang = self._fft_polar_grid(h, w, device)

            ac_mask = rad > 1e-6
            if ac_mask.any():
                ac_vals = psd_2d[:, ac_mask]
                p995 = torch.quantile(ac_vals, 0.995, dim=1)
                med = ac_vals.median(dim=1).values
                kappa_bragg = torch.log1p(p995 / (med + 1e-8)).clamp(0.0, 20.0)
            else:
                kappa_bragg = torch.zeros(bsz, device=device)

            log_psd = torch.log1p(psd_2d)
            wedge_idx = torch.clamp((ang / math.pi * self.n_wedges).long(), 0, self.n_wedges - 1)
            wedge_energies = []
            for k in range(self.n_wedges):
                m = ac_mask & (wedge_idx == k)
                wedge_energies.append(log_psd[:, m].mean(dim=1) if m.any() else torch.zeros(bsz, device=device))
            wedge_stack = torch.stack(wedge_energies, dim=1)
            eta_aniso = (wedge_stack.std(dim=1) / (wedge_stack.mean(dim=1).abs() + 1e-6)).clamp(0.0, 10.0)

            total_e = psd_2d[:, ac_mask].sum(dim=1).clamp_min(1e-8) if ac_mask.any() else torch.ones(bsz, device=device)
            m_low = ac_mask & (rad <= 0.25)
            m_mid = (rad > 0.25) & (rad <= 0.55)
            m_high = rad > 0.55
            e_low = psd_2d[:, m_low].sum(dim=1) / total_e if m_low.any() else torch.zeros(bsz, device=device)
            e_mid = psd_2d[:, m_mid].sum(dim=1) / total_e if m_mid.any() else torch.zeros(bsz, device=device)
            e_high = psd_2d[:, m_high].sum(dim=1) / total_e if m_high.any() else torch.zeros(bsz, device=device)

            edge_to_noise = torch.log1p(sobel_q95 / (sigma_mad + 1e-4)).clamp(0.0, 20.0)
            log_n = torch.full((bsz,), float(log_n_train), device=device, dtype=torch.float32)

            desc = torch.stack(
                [
                    sigma_mad.clamp(0.0, 1e3),
                    kappa_bragg,
                    eta_aniso,
                    sobel_q50.clamp(0.0, 1e3),
                    sobel_q95.clamp(0.0, 1e3),
                    std.clamp(0.0, 1e3),
                    skew,
                    e_low.clamp(0.0, 1.0),
                    e_mid.clamp(0.0, 1.0),
                    e_high.clamp(0.0, 1.0),
                    edge_to_noise,
                    log_n,
                ],
                dim=1,
            )
            desc = torch.nan_to_num(desc, nan=0.0, posinf=10.0, neginf=-10.0)
        return desc.to(dtype=orig_dtype)


class CrispLocalExpert(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.dw = nn.Conv2d(channels, channels, 3, padding=1, groups=channels, padding_mode="replicate", bias=False)
        self.act = nn.GELU()
        self.pw = nn.Conv2d(channels, channels, 1, bias=False)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.pw(self.act(self.dw(h)))


class MesoContextExpert(nn.Module):
    def __init__(self, channels: int, mode: str = "seg", bottleneck_ratio: float = 0.25):
        super().__init__()
        self.mode = mode
        mid = max(16, int(round(channels * bottleneck_ratio)))
        self.down = nn.Conv2d(channels, mid, 1, bias=False)
        self.dw1 = nn.Conv2d(mid, mid, 3, padding=1, dilation=1, groups=mid, padding_mode="replicate", bias=False)
        self.dw2 = nn.Conv2d(mid, mid, 3, padding=2, dilation=2, groups=mid, padding_mode="replicate", bias=False)
        self.dw4 = nn.Conv2d(mid, mid, 3, padding=4, dilation=4, groups=mid, padding_mode="replicate", bias=False)
        self.act = nn.GELU()
        self.up = nn.Conv2d(mid, channels, 1, bias=False)
        self.spatial_gate = nn.Conv2d(channels, 1, 1, bias=True)
        nn.init.zeros_(self.spatial_gate.weight)
        nn.init.zeros_(self.spatial_gate.bias)

        if mode == "restore":
            self.register_buffer("_gauss5", _make_gaussian_kernel_5x5(sigma=1.0), persistent=False)
            self.lp_proj = nn.Conv2d(1, channels, 1, bias=False)
            self.sigma_gate = nn.Linear(1, channels, bias=True)
            nn.init.zeros_(self.sigma_gate.weight)
            nn.init.zeros_(self.sigma_gate.bias)

    def forward(self, h: torch.Tensor, x: torch.Tensor | None = None, sigma_mad: torch.Tensor | None = None) -> torch.Tensor:
        z = self.down(h)
        z = self.act(self.dw1(z) + self.dw2(z) + self.dw4(z))
        out = self.up(z) * (2.0 * torch.sigmoid(self.spatial_gate(h)))
        if self.mode == "restore" and x is not None:
            x_gray = x.mean(dim=1, keepdim=True) if x.shape[1] > 1 else x
            lp = F.conv2d(F.pad(x_gray, (2, 2, 2, 2), mode="reflect"), self._gauss5.to(dtype=x.dtype, device=x.device))
            if lp.shape[-2:] != h.shape[-2:]:
                lp = F.interpolate(lp, size=h.shape[-2:], mode="bilinear", align_corners=False)
            lp_feat = self.lp_proj(lp)
            if sigma_mad is not None:
                g = torch.sigmoid(self.sigma_gate(sigma_mad[:, None].to(dtype=h.dtype)))[:, :, None, None]
                lp_feat = lp_feat * g
            out = out + lp_feat
        return out


class PolarWedgeFourierExpert(nn.Module):
    def __init__(self, channels: int, n_r: int = 8, n_theta: int = 8, rot_invariant: bool = False, use_spatial_gate: bool = False):
        super().__init__()
        self.n_r = n_r
        self.n_theta = n_theta
        self.rot_invariant = rot_invariant
        in_dim = (2 * n_r) if rot_invariant else (n_r * n_theta)
        hidden = max(32, min(128, channels))
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, channels),
        )
        self.feat_mix = nn.Conv2d(channels, channels, 1, bias=False)
        if use_spatial_gate:
            self.spatial_gate = nn.Conv2d(channels, 1, 1, bias=True)
            nn.init.zeros_(self.spatial_gate.weight)
            nn.init.zeros_(self.spatial_gate.bias)
        else:
            self.spatial_gate = None
        self._bin_cache: dict[tuple[int, int, torch.device], torch.Tensor] = {}

    def _polar_bin_indices(self, h: int, w: int, device: torch.device) -> torch.Tensor:
        key = (h, w, device)
        if key not in self._bin_cache:
            fy = torch.fft.fftfreq(h, device=device, dtype=torch.float32)[:, None]
            fx = torch.fft.rfftfreq(w, device=device, dtype=torch.float32)[None, :]
            rad = torch.sqrt(fy * fy + fx * fx) / math.sqrt(0.5)
            ang = torch.remainder(torch.atan2(fy, fx), math.pi)
            r_idx = torch.clamp((rad * self.n_r).long(), 0, self.n_r - 1)
            t_idx = torch.clamp((ang / math.pi * self.n_theta).long(), 0, self.n_theta - 1)
            self._bin_cache[key] = (r_idx * self.n_theta + t_idx).reshape(-1)
        return self._bin_cache[key]

    def _polar_descriptor(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        device = x.device
        with torch.amp.autocast(device.type, enabled=False):
            xf = x.float()
            if xf.shape[1] > 1:
                xf = xf.mean(dim=1, keepdim=True)
            xf = torch.nan_to_num(xf, nan=0.0, posinf=1e3, neginf=-1e3)
            xf = xf - xf.mean(dim=(-2, -1), keepdim=True)
            bsz, _, h, w = xf.shape
            spec = torch.fft.rfft2(xf, norm="ortho")
            log_mag = torch.log1p(torch.sqrt(spec.real.pow(2) + spec.imag.pow(2) + 1e-12))[:, 0]
            flat_mag = log_mag.reshape(bsz, -1)
            flat_idx = self._polar_bin_indices(h, w, device)
            n_bins = self.n_r * self.n_theta
            sums = torch.zeros((bsz, n_bins), device=device, dtype=torch.float32)
            counts = torch.zeros((n_bins,), device=device, dtype=torch.float32)
            sums.scatter_add_(1, flat_idx.unsqueeze(0).expand(bsz, -1), flat_mag)
            counts.scatter_add_(0, flat_idx, torch.ones_like(flat_idx, dtype=torch.float32))
            polar = (sums / counts.clamp_min(1.0).unsqueeze(0)).view(bsz, self.n_r, self.n_theta)
            desc = torch.cat([polar.mean(dim=2), polar.std(dim=2)], dim=1) if self.rot_invariant else polar.reshape(bsz, n_bins)
        return desc.to(dtype=orig_dtype)

    def forward(self, h: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        w_spec = self.mlp(self._polar_descriptor(x))[:, :, None, None]
        if self.spatial_gate is not None:
            return self.feat_mix(h) * (1.0 + torch.tanh(w_spec)) + w_spec * torch.sigmoid(self.spatial_gate(h))
        return self.feat_mix(h) * (1.0 + torch.tanh(w_spec)) + w_spec


class PRMoEBlock(nn.Module):
    """Decoupled parallel 4-expert physics-routed MoE block."""

    def __init__(
        self,
        channels: int,
        mode: str = "seg",
        rot_invariant: bool = False,
        branch_drop_p: float = 0.25,
        alpha_init: float = 0.05,
        gamma: float = 1.0,
    ):
        super().__init__()
        self.channels = channels
        self.mode = mode
        self.rot_invariant = rot_invariant
        self.branch_drop_p = float(branch_drop_p)
        self.gamma = float(gamma)

        self.sensor = EMPhysicsSensor12D()
        self.phys_norm = nn.LayerNorm(12)
        self.vis_norm = nn.LayerNorm(channels)
        self.router = nn.Linear(12 + channels, 4, bias=True)
        nn.init.zeros_(self.router.weight)
        with torch.no_grad():
            self.router.bias.copy_(torch.tensor([2.0, 0.0, 0.0, 0.0]))

        self.e1 = CrispLocalExpert(channels)
        self.e2 = MesoContextExpert(channels, mode=mode)
        self.e3 = PolarWedgeFourierExpert(
            channels,
            n_r=8,
            n_theta=8,
            rot_invariant=rot_invariant,
            use_spatial_gate=(mode in ("seg", "loc", "restore")),
        )
        self.ln1 = LayerNorm2d(channels)
        self.ln2 = LayerNorm2d(channels)
        self.ln3 = LayerNorm2d(channels)
        self.alpha = nn.Parameter(torch.full((3, channels, 1, 1), float(alpha_init)))
        self.last_routing_probs: torch.Tensor | None = None
        self.last_physics_desc: torch.Tensor | None = None

    def forward(self, h_0: torch.Tensor, x: torch.Tensor, log_n_train: float = 0.0, gamma: float | None = None) -> torch.Tensor:
        eff_gamma = self.gamma if gamma is None else float(gamma)
        if eff_gamma == 0.0:
            return h_0
        if self.training and gamma is None and self.branch_drop_p > 0.0:
            if torch.rand((), device=h_0.device).item() < self.branch_drop_p:
                return h_0

        d = self.sensor(x, log_n_train=log_n_train)
        gap = h_0.mean(dim=(-2, -1))
        logits = self.router(torch.cat([self.phys_norm(d), self.vis_norm(gap)], dim=1))
        probs = F.softmax(logits, dim=1)
        self.last_routing_probs = probs.detach()
        self.last_physics_desc = d.detach()

        o1 = self.ln1(self.e1(h_0))
        o2 = self.ln2(self.e2(h_0, x=x, sigma_mad=d[:, 0]))
        o3 = self.ln3(self.e3(h_0, x=x))

        a = torch.tanh(self.alpha)
        delta = (
            probs[:, 1, None, None, None] * a[0] * o1
            + probs[:, 2, None, None, None] * a[1] * o2
            + probs[:, 3, None, None, None] * a[2] * o3
        )
        return h_0 + eff_gamma * delta


class ConvexLocalDCHead(nn.Module):
    def __init__(self, in_channels: int, out_channels: int = 1, sigma: float = 5.0):
        super().__init__()
        radius = max(1, int(math.ceil(2.0 * sigma)))
        coords = torch.arange(-radius, radius + 1, dtype=torch.float32)
        g1d = torch.exp(-0.5 * (coords / sigma) ** 2)
        g1d = g1d / g1d.sum()
        self.radius = radius
        self.register_buffer("_g_h", g1d.view(1, 1, -1, 1), persistent=False)
        self.register_buffer("_g_w", g1d.view(1, 1, 1, -1), persistent=False)
        self.res_head = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        nn.init.zeros_(self.res_head.weight)
        nn.init.zeros_(self.res_head.bias)
        self.dc_gate_logit = nn.Parameter(torch.zeros(1))

    def _blur(self, z: torch.Tensor) -> torch.Tensor:
        c = z.shape[1]
        r = self.radius
        kh = self._g_h.to(device=z.device, dtype=z.dtype).expand(c, 1, -1, 1)
        kw = self._g_w.to(device=z.device, dtype=z.dtype).expand(c, 1, 1, -1)
        z = F.conv2d(F.pad(z, (0, 0, r, r), mode="reflect"), kh, groups=c)
        return F.conv2d(F.pad(z, (r, r, 0, 0), mode="reflect"), kw, groups=c)

    def compute_local_dc(self, x: torch.Tensor) -> torch.Tensor:
        m = (x.abs() > 1e-4).to(dtype=x.dtype)
        return self._blur(m * x) / (self._blur(m) + 1e-5)

    def forward(self, x: torch.Tensor, h_dec: torch.Tensor, logits: torch.Tensor, gamma: float) -> torch.Tensor:
        x_lp = self.compute_local_dc(x)
        if x_lp.shape[-2:] != logits.shape[-2:]:
            x_lp = F.interpolate(x_lp, size=logits.shape[-2:], mode="bilinear", align_corners=False)
        if x_lp.shape[1] != logits.shape[1]:
            x_lp = x_lp.mean(dim=1, keepdim=True).expand_as(logits)
        w_dc = gamma * torch.sigmoid(self.dc_gate_logit)
        return (1.0 - w_dc) * torch.sigmoid(logits) + w_dc * torch.clamp(x_lp + torch.tanh(self.res_head(h_dec)), 0.0, 1.0)


class AtomWeaverV5Dense(nn.Module):
    """Unified Dense Model (seg / loc / restore) with ResNet34-UNet backbone + PRMoEBlock."""

    def __init__(
        self,
        num_classes: int = 1,
        dual: bool = True,
        mode: str = "seg",
        encoder_name: str = "resnet34",
        ssl_ckpt_path: str | None = None,
        rot_invariant: bool = False,
        branch_drop_p: float = 0.25,
        n_train: int = 0,
        adapter_seed: int = 20269991,
    ):
        super().__init__()
        assert mode in ("seg", "loc", "restore")
        assert encoder_name == "resnet34", "Standalone pure-PyTorch build supports resnet34."
        self.dual = dual
        self.mode = mode
        self.ssl_loaded = ssl_ckpt_path is not None
        self.log_n_train = math.log1p(max(0.0, float(n_train)))
        self.gamma = 1.0

        self.net = _ResNet34Unet(in_channels=1, classes=num_classes)
        if ssl_ckpt_path is not None:
            _load_ssl_encoder(self.net.encoder, ssl_ckpt_path)

        self.dc_head = None
        if dual:
            dec_ch = self.net.segmentation_head[0].in_channels
            self.pr_moe = _init_with_isolated_rng(
                lambda: PRMoEBlock(
                    channels=dec_ch,
                    mode=mode,
                    rot_invariant=rot_invariant,
                    branch_drop_p=branch_drop_p,
                    gamma=self.gamma,
                ),
                adapter_seed,
            )
            if mode == "restore":
                self.dc_head = _init_with_isolated_rng(
                    lambda: ConvexLocalDCHead(dec_ch, num_classes, sigma=5.0),
                    adapter_seed + 1,
                )

    def set_gamma(self, gamma: float) -> None:
        self.gamma = float(gamma)
        if self.dual:
            self.pr_moe.gamma = float(gamma)

    def forward(self, x: torch.Tensor, gamma: float | None = None) -> torch.Tensor:
        orig_hw = x.shape[-2:]
        pad_h = (32 - orig_hw[0] % 32) % 32
        pad_w = (32 - orig_hw[1] % 32) % 32
        x_in = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect") if (pad_h or pad_w) else x

        feats = self.net.encoder(x_in)
        h_0 = self.net.decoder(feats)
        h_v5 = self.pr_moe(h_0, x_in, log_n_train=self.log_n_train, gamma=gamma) if self.dual else h_0
        logits = self.net.segmentation_head(h_v5)
        if self.dual and self.mode == "restore" and self.dc_head is not None:
            eff_gamma = self.gamma if gamma is None else float(gamma)
            if eff_gamma != 0.0:
                y_hat = self.dc_head(x_in, h_v5, logits, eff_gamma)
                logits = torch.logit(y_hat.clamp(1e-6, 1.0 - 1e-6))
        if pad_h or pad_w:
            logits = logits[..., : orig_hw[0], : orig_hw[1]]
        return logits


class AtomWeaverV5Cls(nn.Module):
    """Unified Classification / Regression Model with ResNet34 backbone + PRMoEBlock."""

    def __init__(
        self,
        num_classes: int,
        dual: bool = True,
        ssl_ckpt_path: str | None = None,
        rot_invariant: bool = False,
        branch_drop_p: float = 0.25,
        n_train: int = 0,
        adapter_seed: int = 20269992,
    ):
        super().__init__()
        self.dual = dual
        self.ssl_loaded = ssl_ckpt_path is not None
        self.log_n_train = math.log1p(max(0.0, float(n_train)))
        self.gamma = 1.0
        self.backbone = _ResNet34Encoder(in_channels=1)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.head = nn.Linear(512, num_classes)
        if ssl_ckpt_path is not None:
            _load_ssl_encoder(self.backbone, ssl_ckpt_path)
        if dual:
            self.pr_moe = _init_with_isolated_rng(
                lambda: PRMoEBlock(channels=512, mode="seg", rot_invariant=rot_invariant, branch_drop_p=branch_drop_p, gamma=self.gamma),
                adapter_seed,
            )

    def set_gamma(self, gamma: float) -> None:
        self.gamma = float(gamma)
        if self.dual:
            self.pr_moe.gamma = float(gamma)

    def forward(self, x: torch.Tensor, gamma: float | None = None) -> torch.Tensor:
        h_0 = self.backbone(x)[-1]
        h_v5 = self.pr_moe(h_0, x, log_n_train=self.log_n_train, gamma=gamma) if self.dual else h_0
        return self.head(torch.flatten(self.avgpool(h_v5), 1))


class AtomWeaverV5Tabular(nn.Module):
    """Unified Tabular MLP with parallel 4-expert gated router."""

    def __init__(self, in_dim: int, out_dim: int, hidden: int = 128, dual: bool = True, branch_drop_p: float = 0.25, alpha_init: float = 0.05, adapter_seed: int = 20269993):
        super().__init__()
        self.dual = dual
        self.ssl_loaded = False
        self.branch_drop_p = float(branch_drop_p)
        self.gamma = 1.0
        self.stem = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(),
        )
        self.head = nn.Linear(hidden, out_dim)
        if dual:
            def _build():
                r_norm = nn.LayerNorm(in_dim + hidden)
                router = nn.Linear(in_dim + hidden, 4, bias=True)
                nn.init.zeros_(router.weight)
                with torch.no_grad():
                    router.bias.copy_(torch.tensor([2.0, 0.0, 0.0, 0.0]))
                e1 = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Linear(hidden, hidden))
                fourier = nn.Linear(in_dim, hidden // 4, bias=False)
                e2 = nn.Sequential(nn.Linear(hidden // 2, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Linear(hidden, hidden))
                e3 = nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Linear(hidden, hidden))
                lns = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(3)])
                return r_norm, router, e1, fourier, e2, e3, lns
            self.router_norm, self.router, self.e1, self.fourier, self.e2, self.e3, self.expert_lns = _init_with_isolated_rng(_build, adapter_seed)
            self.alpha = nn.Parameter(torch.full((3, hidden), float(alpha_init)))

    def set_gamma(self, gamma: float) -> None:
        self.gamma = float(gamma)

    def forward(self, x: torch.Tensor, gamma: float | None = None) -> torch.Tensor:
        h_0 = self.stem(x)
        if not self.dual:
            return self.head(h_0)
        eff_gamma = self.gamma if gamma is None else float(gamma)
        if eff_gamma == 0.0:
            return self.head(h_0)
        xs = torch.tanh(x / 3.0)
        probs = F.softmax(self.router(self.router_norm(torch.cat([xs, h_0], dim=-1))), dim=-1)
        o1 = self.expert_lns[0](self.e1(xs * xs))
        f = self.fourier(xs)
        o2 = self.expert_lns[1](self.e2(torch.cat([torch.sin(f), torch.cos(f)], dim=-1)))
        o3 = self.expert_lns[2](self.e3(h_0))
        a = torch.tanh(self.alpha)
        delta = probs[:, 1:2] * a[0] * o1 + probs[:, 2:3] * a[1] * o2 + probs[:, 3:4] * a[2] * o3
        return self.head(h_0 + eff_gamma * delta)


NO_DECAY_KEYS = ("bias", "norm", "bn", "gn", "ln", "alpha", "beta", "gate", "film")


def build_v5_param_groups(model: nn.Module, lr: float = 3e-4, weight_decay: float = 1e-4, encoder_lr_mult: float | None = None) -> list[dict]:
    if encoder_lr_mult is None:
        encoder_lr_mult = 0.25 if getattr(model, "ssl_loaded", False) else 1.0
    groups = {
        "enc_decay": {"params": [], "lr": lr * encoder_lr_mult, "weight_decay": weight_decay},
        "enc_nodecay": {"params": [], "lr": lr * encoder_lr_mult, "weight_decay": 0.0},
        "head_decay": {"params": [], "lr": lr, "weight_decay": weight_decay},
        "head_nodecay": {"params": [], "lr": lr, "weight_decay": 0.0},
    }
    seen: set[int] = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        is_enc = name.startswith(("net.encoder.", "backbone."))
        is_nd = (p.ndim < 2) or any(k in name.lower() for k in NO_DECAY_KEYS)
        groups[("enc_" if is_enc else "head_") + ("nodecay" if is_nd else "decay")]["params"].append(p)
    return [g for g in groups.values() if g["params"]]


@torch.no_grad()
def select_val_gamma(model: nn.Module, val_loader: Iterable, metric_fn: Callable[[torch.Tensor, torch.Tensor], float], gammas: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0), device: torch.device | str | None = None) -> tuple[float, dict[float, float]]:
    was_training = model.training
    model.eval()
    if device is None:
        device = next(model.parameters()).device
    scores: dict[float, float] = {}
    best_gamma, best_score = float(gammas[0]), -float("inf")
    for g in gammas:
        g_f = float(g)
        if hasattr(model, "set_gamma"):
            model.set_gamma(g_f)
        preds_list, tgts_list = [], []
        for batch in val_loader:
            x, y = batch[0].to(device), batch[1].to(device)
            preds_list.append(model(x, gamma=g_f).detach().cpu())
            tgts_list.append(y.detach().cpu())
        score = float(metric_fn(torch.cat(preds_list, dim=0), torch.cat(tgts_list, dim=0)))
        scores[g_f] = score
        if score > best_score:
            best_score, best_gamma = score, g_f
    if hasattr(model, "set_gamma"):
        model.set_gamma(best_gamma)
    if was_training:
        model.train()
    return best_gamma, scores


# ---------------------------------------------------------------------------
# Frozen Task Registry & One-Click Inference API
# ---------------------------------------------------------------------------

HF_MODEL_REPO = "ZhangYA9989/AtomWeaver-V5-Ultra"

TASK_REGISTRY: dict[str, dict[str, Any]] = {
    "hrtem_denoise": {
        "benchmark_id": "BM180",
        "title": "HRTEM Denoising (Pt/CeO2)",
        "mode": "restore",
        "num_classes": 1,
        "rot_invariant": True,
        "hf_filename": "checkpoints/bm180_hrtem_denoise.pt",
        "local_rel": "shardB/BM180/atomweaver_v5pro_restore_seed20261207_best.pt",
        "sample_key": "bm180_noisy",
    },
    "pacbed_restore": {
        "benchmark_id": "BM070",
        "title": "4D-STEM PACBED Restoration",
        "mode": "restore",
        "num_classes": 1,
        "rot_invariant": True,
        "hf_filename": "checkpoints/bm070_pacbed_restore.pt",
        "local_rel": "shardA/BM070/atomweaver_v5pro_restore_s20261207_best.pt",
        "sample_key": "bm070_noisy",
    },
    "catalyst_seg": {
        "benchmark_id": "BM204",
        "title": "3-Class Catalyst Segmentation (Pt/Al2O3)",
        "mode": "seg",
        "num_classes": 3,
        "rot_invariant": True,
        "hf_filename": "checkpoints/bm204_catalyst_seg.pt",
        "local_rel": "shardB/BM204/atomweaver_v5pro_seg_seed20261208_best.pt",
        "sample_key": "bm204_img",
    },
    "atomic_loc": {
        "benchmark_id": "BM007",
        "title": "Multi-Crystal Atomic Localization (HAADF-STEM)",
        "mode": "loc",
        "num_classes": 1,
        "rot_invariant": True,
        "hf_filename": "checkpoints/bm007_atomic_loc.pt",
        "local_rel": "shardA/BM007/atomweaver_v5_loc_s20261210_best.pt",
        "sample_key": "bm007_img",
    },
}


def load_task_model(
    task: str,
    ckpt_path: str | Path | None = None,
    hf_repo: str = HF_MODEL_REPO,
    device: str | torch.device | None = None,
) -> tuple[AtomWeaverV5Dense, dict[str, Any]]:
    """Load a frozen AtomWeaver V5-Ultra task checkpoint (local path or auto-downloaded from HF Hub)."""
    if task not in TASK_REGISTRY:
        raise ValueError(f"Unknown task '{task}'. Choose from: {list(TASK_REGISTRY.keys())}")
    cfg = dict(TASK_REGISTRY[task])
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)

    resolved_path: Path | None = None
    if ckpt_path is not None and Path(ckpt_path).is_file():
        resolved_path = Path(ckpt_path)
    else:
        local_root = os.environ.get("ATOMWEAVER_CKPT_DIR", "")
        if local_root:
            cand1 = Path(local_root) / cfg["local_rel"]
            cand2 = Path(local_root) / Path(cfg["hf_filename"]).name
            for c in (cand1, cand2):
                if c.is_file():
                    resolved_path = c
                    break
        if resolved_path is None:
            from huggingface_hub import hf_hub_download

            resolved_path = Path(hf_hub_download(repo_id=hf_repo, filename=cfg["hf_filename"]))

    sd = torch.load(resolved_path, map_location="cpu", weights_only=True)
    e3_in = sd["pr_moe.e3.mlp.0.weight"].shape[1]
    rot_inv = bool(e3_in == 16)
    model = AtomWeaverV5Dense(
        num_classes=cfg["num_classes"],
        dual=True,
        mode=cfg["mode"],
        rot_invariant=rot_inv,
    )
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()
    cfg["resolved_ckpt"] = str(resolved_path)
    cfg["rot_invariant"] = rot_inv
    return model, cfg


def detect_atomic_peaks(prob_map: np.ndarray, threshold: float = 0.40, min_distance: int = 5) -> np.ndarray:
    """Extract sub-pixel-refined atomic column centroids (x, y) using pure PyTorch max pooling."""
    size = 2 * min_distance + 1
    t = torch.from_numpy(np.asarray(prob_map, dtype=np.float32))[None, None]
    pooled = F.max_pool2d(t, kernel_size=size, stride=1, padding=min_distance)[0, 0].numpy()
    local_max = (prob_map == pooled) & (prob_map >= threshold)
    ys, xs = np.nonzero(local_max)
    if len(xs) == 0:
        return np.zeros((0, 2), dtype=np.float32)
    h, w = prob_map.shape
    refined = []
    for y, x in zip(ys, xs):
        y0, y1 = max(0, y - 1), min(h, y + 2)
        x0, x1 = max(0, x - 1), min(w, x + 2)
        patch = prob_map[y0:y1, x0:x1]
        yy, xx = np.mgrid[y0:y1, x0:x1]
        s = float(patch.sum()) + 1e-8
        refined.append((float((patch * xx).sum() / s), float((patch * yy).sum() / s)))
    return np.asarray(refined, dtype=np.float32)


@torch.no_grad()
def run_task_inference(
    model: AtomWeaverV5Dense,
    image_2d: np.ndarray,
    task: str,
    threshold: float = 0.40,
) -> dict[str, Any]:
    """Run deterministic frozen-weight forward inference on any 2D grayscale micrograph."""
    arr = np.asarray(image_2d, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr.mean(axis=-1)
    lo, hi = float(np.nanmin(arr)), float(np.nanmax(arr))
    if hi > 1.001 or lo < -0.001:
        arr = (arr - lo) / (hi - lo + 1e-8)
    arr = np.clip(arr, 0.0, 1.0)

    device = next(model.parameters()).device
    x = torch.from_numpy(arr)[None, None].to(device)
    logits = model(x)

    routing = model.pr_moe.last_routing_probs[0].cpu().numpy().tolist() if model.dual and model.pr_moe.last_routing_probs is not None else [1.0, 0.0, 0.0, 0.0]
    phys_raw = model.pr_moe.last_physics_desc[0].cpu().numpy().tolist() if model.dual and model.pr_moe.last_physics_desc is not None else [0.0] * 12
    physics_descriptor = dict(zip(EMPhysicsSensor12D.DESCRIPTOR_NAMES, [round(float(v), 5) for v in phys_raw]))
    expert_weights = {
        "E0_null_identity": round(float(routing[0]), 5),
        "E1_crisp_local": round(float(routing[1]), 5),
        "E2_meso_lowpass": round(float(routing[2]), 5),
        "E3_polar_fourier": round(float(routing[3]), 5),
    }

    mode = TASK_REGISTRY[task]["mode"]
    out: dict[str, Any] = {
        "task": task,
        "mode": mode,
        "input_shape": list(arr.shape),
        "input_mean": round(float(arr.mean()), 6),
        "input_std": round(float(arr.std()), 6),
        "expert_routing_probs": expert_weights,
        "physics_descriptor_12d": physics_descriptor,
    }
    if mode == "restore":
        pred = torch.sigmoid(logits)[0, 0].cpu().numpy().astype(np.float32)
        out["prediction"] = pred
        out["output_mean"] = round(float(pred.mean()), 6)
        out["output_std"] = round(float(pred.std()), 6)
        out["l1_delta_vs_input"] = round(float(np.abs(pred - arr).mean()), 6)
    elif mode == "seg":
        probs = F.softmax(logits, dim=1)[0].cpu().numpy().astype(np.float32)
        mask = probs.argmax(axis=0).astype(np.uint8)
        out["prediction"] = mask
        out["class_probs"] = probs
        total = float(mask.size)
        out["class_fractions"] = {
            f"class_{c}": round(float((mask == c).sum() / total), 6) for c in range(probs.shape[0])
        }
        out["mean_confidence"] = round(float(probs.max(axis=0).mean()), 6)
    else:
        prob = torch.sigmoid(logits)[0, 0].cpu().numpy().astype(np.float32)
        peaks = detect_atomic_peaks(prob, threshold=threshold, min_distance=5)
        out["prediction"] = prob
        out["peaks_xy"] = peaks
        out["n_detected_atoms"] = int(len(peaks))
        out["prob_max"] = round(float(prob.max()), 6)
        out["prob_mean"] = round(float(prob.mean()), 6)
    return out
