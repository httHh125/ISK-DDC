"""Internal-standard calibration and training objective (Eqs. 20–26).

Optional Boolean masks [sample, time] select points for calibration and loss
calculation. Network inputs must still contain complete days.
"""

from copy import deepcopy
from dataclasses import dataclass
from math import isfinite
from typing import NamedTuple, Optional, Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

if __package__:
    from .config import GenTest, ISKDDCConfig, SpectralBatch, Split, TimeTest, TimeTrain, TimeVal
    from .model import Correction, ISKDDC
else:
    from config import GenTest, ISKDDCConfig, SpectralBatch, Split, TimeTest, TimeTrain, TimeVal
    from model import Correction, ISKDDC


def _intensity_ratio(x_e: Tensor, x_fe: Tensor, eps: float) -> Tensor:
    I_e = (x_e.exp() - eps).clamp_min(0)
    return I_e / x_fe.exp()


def _mask_for(ratio: Tensor, valid_mask: Optional[Tensor]) -> Tensor:
    if valid_mask is None:
        return torch.ones_like(ratio, dtype=torch.bool)
    if valid_mask.dtype != torch.bool or valid_mask.shape != ratio.shape:
        raise ValueError("valid_mask must be Boolean with shape [samples, time].")
    valid_mask = valid_mask.to(ratio.device)
    if not valid_mask.any(dim=1).all():
        raise ValueError("Each steel needs at least one valid measurement.")
    return valid_mask


def _sample_means(values: Tensor, mask: Tensor) -> Tensor:
    return values.masked_fill(~mask, 0).sum(dim=1) / mask.sum(dim=1)


def _concentration_ratios(P_e_s: Tensor, reference: Tensor) -> Tensor:
    samples = reference.shape[0]
    if P_e_s.shape not in ((samples,), (samples, 1)):
        raise ValueError("P_e_s must contain one known concentration ratio per steel.")
    P_e_s = P_e_s.detach().to(reference).reshape(samples)
    if not torch.isfinite(P_e_s).all() or (P_e_s < 0).any():
        raise ValueError("Concentration ratios must be finite and nonnegative.")
    return P_e_s


@dataclass(frozen=True)
class FixedCalibration:
    """Element-specific mapping P = a_e R + b_e, fixed after TimeTrain."""

    element: str
    a_e: float
    b_e: float
    cfg: ISKDDCConfig

    def __post_init__(self):
        self.cfg.fe_index(self.element)
        if not isfinite(self.a_e) or not isfinite(self.b_e) or self.a_e == 0:
            raise ValueError("The calibration requires finite coefficients and a nonzero slope.")

    @classmethod
    @torch.no_grad()
    def fit(cls, x_raw_train: Tensor, P_e_s: Tensor, element: str,
            sample_ids: Sequence[int], days: Sequence[int], cfg: ISKDDCConfig,
            valid_mask: Optional[Tensor] = None) -> "FixedCalibration":
        """Fit a single line to the sample-mean ratio and concentration ratio of each steel."""
        TimeTrain.check(sample_ids, days)
        shape = (len(TimeTrain.sample_ids), len(TimeTrain.days) * cfg.M, cfg.C)
        if x_raw_train.shape != shape or not x_raw_train.is_floating_point():
            raise ValueError(f"x_raw_train must contain floating-point log intensities with shape {shape}.")
        if not torch.isfinite(x_raw_train).all():
            raise ValueError("Calibration inputs must be finite.")
        R = _intensity_ratio(
            x_raw_train[..., 0], x_raw_train[..., cfg.fe_index(element)], cfg.eps
        )
        R = R.to(torch.float64)
        R_bar = _sample_means(R, _mask_for(R, valid_mask))
        P = _concentration_ratios(P_e_s, R_bar)
        roundoff = torch.finfo(R.dtype).eps * R_bar.abs().max() * R_bar.numel()
        if R_bar.max() - R_bar.min() <= roundoff:
            raise ValueError("TimeTrain must span distinct sample-mean intensity ratios.")
        if P.max() == P.min():
            raise ValueError("TimeTrain must span distinct known concentration ratios.")
        centered = R_bar - R_bar.mean()
        a_e = (centered * (P - P.mean())).sum() / centered.square().sum()
        b_e = P.mean() - a_e * R_bar.mean()
        return cls(element, a_e.item(), b_e.item(), cfg)

    def f_e(self, R: Tensor) -> Tensor:
        return self.a_e * R + self.b_e

    def f_e_inverse(self, P_e_s: Tensor) -> Tensor:
        return (P_e_s - self.b_e) / self.a_e

    def corrected_ratio(self, correction: Correction, x_raw: Tensor) -> Tensor:
        """Divide corrected analyte intensity by its paired raw Fe intensity."""
        if x_raw.ndim != 3 or x_raw.shape != correction.x_corr.shape or x_raw.size(-1) != self.cfg.C:
            raise ValueError("x_raw and x_corr must have matching [samples, time, channels] shapes.")
        x_fe = x_raw[..., self.cfg.fe_index(self.element)]
        return _intensity_ratio(correction.x_corr[..., 0], x_fe, self.cfg.eps)

    def predict(self, correction: Correction, x_raw: Tensor) -> Tensor:
        """Return the predicted concentration ratio at each measurement."""
        return self.f_e(self.corrected_ratio(correction, x_raw))


class LossTerms(NamedTuple):
    L_total: Tensor
    L_mean: Tensor
    L_phy: Tensor
    L_intra: Tensor


class ISKDDCLoss(nn.Module):
    """Return the weighted total loss and the three unweighted terms."""

    def __init__(self, calibration: FixedCalibration):
        super().__init__()
        self.calibration = calibration

    def forward(self, correction: Correction, x_raw: Tensor, P_e_s: Tensor,
                valid_mask: Optional[Tensor] = None) -> LossTerms:
        cfg = self.calibration.cfg
        R_tilde = self.calibration.corrected_ratio(correction, x_raw)
        mask = _mask_for(R_tilde, valid_mask)
        R_std = self.calibration.f_e_inverse(_concentration_ratios(P_e_s, R_tilde))

        # Equal weight per steel, including when valid point counts differ.
        L_phy = _sample_means((R_tilde - R_std[:, None]).square(), mask).mean()
        L_mean = (_sample_means(R_tilde, mask) - R_std).square().mean()

        # Eq. 20 uses x_r before the shared daily compensation.
        B, T = R_tilde.shape
        if T == 0 or T % cfg.M or correction.c_d.shape != (B, T // cfg.M):
            raise ValueError("Expected complete days and one c_d per steel and day.")
        if correction.x_r.shape != x_raw.shape:
            raise ValueError("x_r and x_raw must have matching shapes.")
        x_r = correction.x_r[..., 0].reshape(B, -1, cfg.M)
        day_mask = mask.reshape_as(x_r)
        count_d = day_mask.sum(dim=-1, keepdim=True)
        x_bar_r_d = x_r.masked_fill(~day_mask, 0).sum(dim=-1, keepdim=True) / count_d.clamp_min(1)
        deviation = x_r - x_bar_r_d
        penalty = F.smooth_l1_loss(deviation, torch.zeros_like(deviation), reduction="none", beta=1.0)
        sum_d = penalty.masked_fill(~day_mask, 0).sum(dim=-1)
        L_intra = (correction.c_d * sum_d).sum(dim=1).mean()

        L_total = cfg.lambda_mean * L_mean + cfg.lambda_phy * L_phy + cfg.lambda_intra * L_intra
        return LossTerms(L_total, L_mean, L_phy, L_intra)


def _check_batch(batch: SpectralBatch, split: Split, cfg: ISKDDCConfig):
    split.check(batch.sample_ids, batch.days)
    shape = (len(split.sample_ids), len(split.days) * cfg.M, cfg.C)
    if batch.x_raw.shape != shape:
        raise ValueError(f"{split.name} requires log-intensities of shape {shape}.")
    if not batch.x_raw.is_floating_point():
        raise TypeError(f"{split.name} requires floating-point log intensities.")


@dataclass(frozen=True)
class FittedElement:
    model: ISKDDC
    calibration: FixedCalibration
    best_epoch: int
    best_val_loss: float

    @torch.inference_mode()
    def predict_test(self, split: Split, batch: SpectralBatch) -> Tensor:
        """Return pointwise concentration ratios for TimeTest or GenTest."""
        if split not in (TimeTest, GenTest):
            raise ValueError("predict_test expects TimeTest or GenTest.")
        _check_batch(batch, split, self.calibration.cfg)
        x_raw = batch.x_raw.to(next(self.model.parameters()))
        return self.calibration.predict(self.model(x_raw), x_raw)


def fit_element(calibration: FixedCalibration, train: SpectralBatch, val: SpectralBatch,
                P_e_s: Tensor, *, seed: int, train_mask: Optional[Tensor] = None,
                val_mask: Optional[Tensor] = None) -> FittedElement:
    """Fit on TimeTrain and restore the weights with the lowest TimeVal L_total.

    P_e_s contains analyte/Fe concentration ratios in train.sample_ids order.
    Use the same train_mask for calibration and training.
    """
    cfg = calibration.cfg
    _check_batch(train, TimeTrain, cfg)
    _check_batch(val, TimeVal, cfg)
    x_train = train.x_raw.detach()
    x_val = val.x_raw.detach().to(x_train)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = ISKDDC(cfg)
    model.to(x_train)
    objective = ISKDDCLoss(calibration)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=cfg.lr_factor, patience=cfg.lr_patience, min_lr=cfg.min_lr
    )
    best_loss = float("inf")
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        L_train = objective(model(x_train), x_train, P_e_s, train_mask).L_total
        if not torch.isfinite(L_train):
            raise FloatingPointError(f"Nonfinite TimeTrain loss at epoch {epoch}.")
        L_train.backward()
        nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip, error_if_nonfinite=True)
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = objective(model(x_val), x_val, P_e_s, val_mask).L_total.item()
        if not isfinite(val_loss):
            raise FloatingPointError(f"Nonfinite TimeVal loss at epoch {epoch}.")
        scheduler.step(val_loss)
        if val_loss < best_loss:
            best_epoch, best_loss = epoch, val_loss
            best_state = deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    optimizer.zero_grad(set_to_none=True)
    model.eval().requires_grad_(False)
    return FittedElement(model, calibration, best_epoch, best_loss)
