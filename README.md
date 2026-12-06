# ISK-DDC for long-term LIBS drift correction

ISK-DDC trains a separate correction network for each analyte (C, Ni, Cr and Mn). It removes a measurement-level baseline from the log intensity and adds one compensation value shared by all measurements of the same steel on the same day. A fixed internal-standard calibration maps the corrected analyte-to-Fe intensity ratio to a concentration ratio.

The experimental dataset is subject to a confidentiality agreement. The example below runs with synthetic spectra and labels.

## Files

| File | Contents |
| --- | --- |
| [config.py](config.py) | Spectral channels, model settings and sample/day partitions |
| [model.py](model.py) | Baseline correction `F_L`, day-level compensation `F_delta` and the element-specific `ISKDDC` network |
| [loss.py](loss.py) | Fixed calibration, three loss terms, checkpoint selection and test inference |

## Input and output

For one element, supply cleaned, nonnegative intensities with shape `[steel, day, measurement, channel]`. Each day contains 20 measurements in acquisition order. Channel 0 is the analyte. Channels 1–6 are Fe lines at 229.00, 288.00, 260.71, 232.74, 268.476 and 275.57 nm, respectively. The paired Fe channel is 1 for C, 4 for Ni, 5 for Cr and 3 for Mn.

Apply `x_log = torch.log(I + cfg.eps)` once. Each partition's `select` method uses the supplied steel and day IDs to return a tensor of shape `[steel, days × 20, 7]`. During training, supply one known analyte/Fe **concentration ratio** per steel, in `train.sample_ids` order.

For a selected batch, `fitted.model(batch.x_raw).x_corr[..., 0]` gives the corrected analyte **log intensity**. Quantification uses the paired **raw Fe intensity** as the denominator. `fitted.predict_test(split, batch)` returns one predicted **concentration ratio** per measurement.

## Training and evaluation

| Partition | Steel IDs | Days (inclusive) | Use |
| --- | --- | --- | --- |
| TimeTrain | 2, 3, 4, 6, 7, 8, 10 | 1–57 | Fit the element's calibration and train its network |
| TimeVal | 2, 3, 4, 6, 7, 8, 10 | 58–71 | Select the epoch with the lowest total validation loss |
| TimeTest | 2, 3, 4, 6, 7, 8, 10 | 72–94 | Evaluate later measurements of the development steels |
| GenTest | 1, 5, 9 | 1–94 | Evaluate previously unseen steels |

Fit the calibration once per element using the seven TimeTrain sample means. The default training objective is `L_mean + 10 * L_phy + 0.1 * L_intra`. Both test sets use the TimeVal-selected network and the TimeTrain calibration directly. Test inference requires only spectra and their sample/day IDs.

## Runnable example

Tested with Python 3.10 and PyTorch 2.6.0. Run the block from the directory containing the three Python files. It trains a C network for one epoch on CPU. The default configuration uses 100 epochs.

```python
import torch
from config import GenTest, ISKDDCConfig, TimeTest, TimeTrain, TimeVal
from loss import FixedCalibration, fit_element

cfg = ISKDDCConfig(epochs=1)
sample_ids = list(range(1, 11))
days = list(range(1, 95))
generator = torch.Generator().manual_seed(0)
I = 1 + torch.rand(10, 94, cfg.M, cfg.C, generator=generator)
I[..., 0] += 0.2 * torch.tensor(sample_ids)[:, None, None]
x_log = torch.log(I + cfg.eps)

train = TimeTrain.select(x_log, sample_ids, days)
val = TimeVal.select(x_log, sample_ids, days)
P_train = 0.01 * torch.tensor(train.sample_ids)  # synthetic concentration ratios
cal = FixedCalibration.fit(train.x_raw, P_train, "C", train.sample_ids, train.days, cfg)
fitted = fit_element(cal, train, val, P_train, seed=0)

for split in (TimeTest, GenTest):
    batch = split.select(x_log, sample_ids, days)
    P_hat = fitted.predict_test(split, batch)
    print(split.name, tuple(P_hat.shape))
```

Expected output shapes are `TimeTest (7, 460)` and `GenTest (3, 1880)`.
