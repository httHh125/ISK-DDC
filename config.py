"""ISK-DDC settings and partitions. Sample and day IDs are one-based."""

from dataclasses import dataclass
from typing import NamedTuple, Sequence

import torch
from torch import Tensor


# Input channels: analyte at index 0, followed by these six Fe lines.
FE_LINES_NM = (229.00, 288.00, 260.71, 232.74, 268.476, 275.57)
# Element -> (analyte wavelength in nm, paired Fe channel index).
ANALYTE_LINES = {"C": (229.69, 1), "Ni": (227.02, 4),
                 "Cr": (267.716, 5), "Mn": (257.55, 3)}


@dataclass(frozen=True)
class ISKDDCConfig:
    C: int = 7
    H: int = 32  # hidden channels
    K: int = 3   # U/P units
    M: int = 20  # measurements per day
    window: int = 5
    kernels: tuple = (3, 5, 7)
    eps: float = 1e-6
    lambda_mean: float = 1.0
    lambda_phy: float = 10.0
    lambda_intra: float = 0.1
    epochs: int = 100
    lr: float = 3e-4
    weight_decay: float = 1e-3
    grad_clip: float = 1.0
    lr_patience: int = 20
    lr_factor: float = 0.5
    min_lr: float = 1e-6

    def __post_init__(self):
        if self.C != 7 or self.K < 1 or self.M < 1 or self.eps <= 0:
            raise ValueError("Expected seven spectral channels and positive K, M and eps.")
        if not self.kernels or self.H < len(self.kernels):
            raise ValueError("Each convolution branch needs at least one hidden channel.")
        if any(k < 1 or k % 2 == 0 for k in (*self.kernels, self.window)):
            raise ValueError("Temporal kernels and the soft-split window must be positive and odd.")
        if self.epochs < 1:
            raise ValueError("epochs must be positive.")

    @staticmethod
    def fe_index(element: str) -> int:
        if element not in ANALYTE_LINES:
            raise ValueError(f"Unknown element {element!r}. Expected one of {tuple(ANALYTE_LINES)}.")
        return ANALYTE_LINES[element][1]


class SpectralBatch(NamedTuple):
    """Log-intensities for one element, shaped [samples, days * M, C]."""

    x_raw: Tensor
    sample_ids: Sequence[int]
    days: Sequence[int]


@dataclass(frozen=True)
class Split:
    name: str
    sample_ids: tuple
    days: tuple

    def check(self, sample_ids: Sequence[int], days: Sequence[int]):
        if tuple(sample_ids) != self.sample_ids or tuple(days) != self.days:
            raise ValueError(f"{self.name} expects samples {self.sample_ids} in order "
                             f"and consecutive days {self.days[0]} through {self.days[-1]}.")

    def select(self, x_log: Tensor, sample_ids: Sequence[int],
               days: Sequence[int]) -> SpectralBatch:
        """Select from [sample, day, measurement, channel] in the split's ID order."""
        sample_ids, days = tuple(sample_ids), tuple(days)
        if x_log.ndim != 4 or x_log.shape[:2] != (len(sample_ids), len(days)):
            raise ValueError("x_log must have shape [len(sample_ids), len(days), M, C].")
        if len(set(sample_ids)) != len(sample_ids) or len(set(days)) != len(days):
            raise ValueError("Sample and day IDs must be unique along their respective axes.")
        rows = [sample_ids.index(s) for s in self.sample_ids]
        dates = [days.index(d) for d in self.days]
        rows = torch.tensor(rows, device=x_log.device)[:, None]
        dates = torch.tensor(dates, device=x_log.device)[None, :]
        return SpectralBatch(x_log[rows, dates].flatten(1, 2), self.sample_ids, self.days)


DEVELOPMENT_SAMPLES = (2, 3, 4, 6, 7, 8, 10)
TimeTrain = Split("TimeTrain", DEVELOPMENT_SAMPLES, tuple(range(1, 58)))
TimeVal = Split("TimeVal", DEVELOPMENT_SAMPLES, tuple(range(58, 72)))
TimeTest = Split("TimeTest", DEVELOPMENT_SAMPLES, tuple(range(72, 95)))
GenTest = Split("GenTest", (1, 5, 9), tuple(range(1, 95)))
