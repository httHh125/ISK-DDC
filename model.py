"""Element-specific ISK-DDC correction network (Eqs. 2–19)."""

from typing import NamedTuple, Optional

import torch
from torch import Tensor, nn
from torch.nn import functional as F

if __package__:
    from .config import ISKDDCConfig
else:
    from config import ISKDDCConfig


class Correction(NamedTuple):
    """Point-level states [B, T, C] and day-level scalars [B, D]."""

    x_r: Tensor
    x_corr: Tensor
    L_K: Tensor
    delta_hat_d: Tensor
    c_d: Tensor


class SoftSplit(nn.Module):
    def __init__(self, cfg: ISKDDCConfig):
        super().__init__()
        self.window = cfg.window
        self.eps = cfg.eps
        self.w1 = nn.Parameter(torch.tensor(1.0))
        self.w2 = nn.Parameter(torch.tensor(1.0))
        self.w3 = nn.Parameter(torch.tensor(1.0))
        self.b = nn.Parameter(torch.tensor(0.0))

    def _standardize(self, feature: Tensor) -> Tensor:
        return (feature - feature.mean(dim=1, keepdim=True)) / (
            feature.std(dim=1, keepdim=True) + self.eps
        )

    def forward(self, x_raw: Tensor):
        radius = self.window // 2
        padded = F.pad(x_raw.transpose(1, 2), (radius, radius), mode="reflect")
        local = padded.unfold(-1, self.window, 1)
        v, mu = torch.var_mean(local, dim=-1, unbiased=False)
        delta_x = F.pad(x_raw.diff(dim=1).abs(), (0, 0, 1, 0))
        a = torch.sigmoid(
            self.w1 * self._standardize(mu.transpose(1, 2))
            - self.w2 * self._standardize(v.transpose(1, 2))
            - self.w3 * self._standardize(delta_x)
            + self.b
        )
        return a * x_raw, (1 - a) * x_raw


class MultiScaleConv(nn.Module):
    def __init__(self, cfg: ISKDDCConfig):
        super().__init__()
        width = cfg.H // len(cfg.kernels)
        widths = [width] * (len(cfg.kernels) - 1)
        widths.append(cfg.H - sum(widths))
        self.branches = nn.ModuleList(
            nn.Conv1d(cfg.C, channels, kernel, padding=kernel // 2)
            for kernel, channels in zip(cfg.kernels, widths)
        )

    def forward(self, x: Tensor) -> Tensor:
        return torch.cat([F.relu(branch(x)) for branch in self.branches], dim=1)


def _amplitude_factor(reference: Tensor, candidate: Tensor, scale: Tensor, eps: float):
    reference_amp = reference.abs().mean(dim=-1, keepdim=True)
    candidate_amp = candidate.abs().mean(dim=-1, keepdim=True)
    return (scale * (reference_amp + eps) / (candidate_amp + eps)).clamp(max=1.0)


class UpdateGate(nn.Module):
    def __init__(self, cfg: ISKDDCConfig):
        super().__init__()
        self.eps = cfg.eps
        self.gamma1 = nn.Parameter(torch.tensor(1.0))
        self.gamma2 = nn.Parameter(torch.tensor(1.0))
        self.gamma3 = nn.Parameter(torch.tensor(0.0))
        self.lambda_amp = nn.Parameter(torch.tensor(1.0))
        self.proj_g = nn.Linear(cfg.C, cfg.H)
        self.conv = nn.Conv1d(cfg.C, cfg.H, kernel_size=3, padding=1)
        self.Pi_U = nn.Conv1d(cfg.H, cfg.C, kernel_size=1)

    def forward(self, H: Tensor, L: Tensor) -> Tensor:
        dH = H.diff(dim=1)
        abs_dH = F.pad(dH.abs(), (0, 0, 1, 0))
        abs_d2H = F.pad(dH.diff(dim=1).abs(), (0, 0, 2, 0))
        S = (1 + abs_dH + abs_d2H).reciprocal()
        R = (H - H.mean(dim=1, keepdim=True)) * (L - L.mean(dim=1, keepdim=True))
        G = torch.sigmoid(self.proj_g(self.gamma1 * S + self.gamma2 * R + self.gamma3))
        V_U = torch.tanh(self.conv(H.transpose(1, 2)).transpose(1, 2)) * G
        A_U = _amplitude_factor(L, V_U, self.lambda_amp, self.eps)
        return self.Pi_U((A_U * V_U).transpose(1, 2)).transpose(1, 2)


class PredictionGate(nn.Module):
    def __init__(self, cfg: ISKDDCConfig):
        super().__init__()
        self.eps = cfg.eps
        self.M_P = MultiScaleConv(cfg)
        self.projection = nn.Conv1d(cfg.H, cfg.C, kernel_size=1)
        self.eta = nn.Parameter(torch.tensor(1.0))

    def forward(self, L: Tensor, H: Tensor) -> Tensor:
        candidate = self.projection(self.M_P(L.transpose(1, 2))).transpose(1, 2)
        A_P = _amplitude_factor(H, candidate, self.eta, self.eps)
        return A_P * candidate


class BaselineCorrection(nn.Module):
    """Measurement-level baseline states L and H (Eqs. 3–14)."""

    def __init__(self, cfg: ISKDDCConfig):
        super().__init__()
        self.soft_split = SoftSplit(cfg)
        self.U = nn.ModuleList(UpdateGate(cfg) for _ in range(cfg.K))
        self.P = nn.ModuleList(PredictionGate(cfg) for _ in range(cfg.K))

    def forward(self, x_raw: Tensor):
        L, H = self.soft_split(x_raw)
        for U_k, P_k in zip(self.U, self.P):
            L = L + U_k(H, L)
            H = H - P_k(L, H)
        return L, H


class DayCompensation(nn.Module):
    """One shared correction per steel and day (Eqs. 15–19)."""

    def __init__(self, cfg: ISKDDCConfig):
        super().__init__()
        self.M = cfg.M
        self.eps = cfg.eps
        self.feature_extractor = MultiScaleConv(cfg)
        self.norm = nn.LayerNorm(cfg.H)
        mid = max(8, cfg.H // 2)
        self.Phi = nn.Sequential(
            nn.Conv1d(cfg.H, cfg.H, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(cfg.H, mid, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(mid, 1, kernel_size=1),
        )

    def forward(self, x_r: Tensor):
        features = self.norm(self.feature_extractor(x_r.transpose(1, 2)).transpose(1, 2))
        B, T, H = features.shape
        f_dm = features.reshape(B, T // self.M, self.M, H)
        f_bar_d = f_dm.mean(dim=2)
        z_d = (f_dm - f_bar_d.unsqueeze(2)).square().sum(dim=-1).mean(dim=2)
        c_d = torch.sigmoid(z_d / (z_d.mean(dim=1, keepdim=True) + self.eps))
        delta_hat_d = c_d * self.Phi(f_bar_d.transpose(1, 2)).squeeze(1)
        return delta_hat_d, c_d


class ISKDDC(nn.Module):
    """Input x_raw[B, T, C] contains log(I + eps) for one analyte and six Fe lines.
    Each steel sequence contains complete days in chronological order from one partition.
    """

    def __init__(self, cfg: Optional[ISKDDCConfig] = None):
        super().__init__()
        self.cfg = cfg if cfg is not None else ISKDDCConfig()
        self.F_L = BaselineCorrection(self.cfg)
        self.F_delta = DayCompensation(self.cfg)

    def forward(self, x_raw: Tensor) -> Correction:
        if x_raw.ndim != 3 or x_raw.shape[-1] != self.cfg.C:
            raise ValueError(f"x_raw must have shape [B, T, {self.cfg.C}].")
        B, T, _ = x_raw.shape
        if B < 1 or T < 1 or T % self.cfg.M:
            raise ValueError(f"Each sample must contain complete days of {self.cfg.M} measurements.")
        if T <= self.cfg.window // 2 or T < 2:
            raise ValueError("The sequence is too short for the reflected soft-split window.")
        if not x_raw.is_floating_point():
            raise TypeError("x_raw must contain floating-point log-intensities.")
        if not torch.isfinite(x_raw).all():
            raise ValueError("x_raw must contain only finite, cleaned log-intensities.")

        L_K, _ = self.F_L(x_raw)
        x_r = x_raw - L_K
        delta_hat_d, c_d = self.F_delta(x_r)
        delta_dm = delta_hat_d.repeat_interleave(self.cfg.M, dim=1).unsqueeze(-1)
        x_corr = x_r + delta_dm
        return Correction(x_r, x_corr, L_K, delta_hat_d, c_d)
