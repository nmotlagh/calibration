# Neural Network Calibration

Temperature scaling, histogram binning, and calibration metrics (ECE) for deep neural networks.

> For the original flat-script version, see the [`v1.0.0`](https://github.com/osu-cvl/calibration/releases/tag/v1.0.0) tag.

This review branch provides the installable version 2 API. Use imports from `calibration`; replace the legacy `histogram_binning_calibration` class with `HistogramBinning`. `ModelWithTemperature`, `ECE`, and `PerClassECE` are exported from `calibration`; the old flat-module import paths are not retained.

## Installation

```bash
pip install git+https://github.com/nmotlagh/calibration.git@codex/modernize-calibration-20260830
```

For plotting support (reliability diagrams, histogram mapping visualization):

```bash
pip install "calibration[plot] @ git+https://github.com/nmotlagh/calibration.git@codex/modernize-calibration-20260830"
```

For running the CIFAR-10 example scripts (requires `torchvision`):

```bash
pip install "calibration[examples] @ git+https://github.com/nmotlagh/calibration.git@codex/modernize-calibration-20260830"
```

## Quick Start

### Temperature Scaling (model wrapper)

The before/after ECE values below use the calibration-fit data. Use a separate held-out loader to assess generalization.

```python
import torch
from calibration import ModelWithTemperature, ECE

device = "cuda" if torch.cuda.is_available() else "cpu"
base_model = load_model(...).eval().to(device)  # your trained classifier
n_bins = 15

# Compute ECE before calibration
ece_criterion = ECE(n_bins=n_bins, device=device)
before_ece = ece_criterion.compute_ece(base_model, val_loader)
print(f"Before ECE: {before_ece.item():.4f}")

# Grid search for optimal temperature (per-class)
model_temp = ModelWithTemperature(
    model=base_model, n_bins=n_bins,
    strategy="grid", per_class=True, device=device,
)
temps = torch.linspace(0.25, 4.0, 100)
temperature = model_temp.set_temperature(val_loader, t_vals=list(temps))

after_ece = ece_criterion.compute_ece(model_temp, val_loader)
print(f"After ECE: {after_ece.item():.4f}")
```

### Temperature Scaling (logits-only functional API)

```python
import torch
from calibration import find_temperature, temperature_scale, compute_ece

# all_logits: (N, C) tensor, all_labels: (N,) tensor
opt_temp = find_temperature(all_logits, all_labels, strategy="grid",
                            t_vals=list(torch.linspace(0.25, 4.0, 100)))
scaled_logits = temperature_scale(all_logits, opt_temp)
ece = compute_ece(scaled_logits, all_labels)
```

For per-predicted-class temperatures, use `per_class=True` for both calls:

```python
class_temps = find_temperature(all_logits, all_labels, per_class=True,
                               t_vals=list(torch.linspace(0.25, 4.0, 100)))
scaled_logits = temperature_scale(all_logits, class_temps, per_class=True)
```

Each row is divided by the temperature of its original predicted class. The default functional call accepts only a scalar temperature; it rejects class vectors instead of silently scaling columns.

### Histogram Binning (model wrapper)

```python
from calibration import HistogramBinning

hist_est = HistogramBinning(model=base_model, n_bins=15, device=device)
hist_est.histogram_binning(val_loader)         # learn from validation set
for test_input, _ in test_loader:
    sm_calib, flags, preds = hist_est(test_input)  # calibrate test batch
    break
```

### Histogram Binning (logits-only functional API)

```python
from calibration import histogram_binning_calibrate

sm_calib, flags, preds = histogram_binning_calibrate(
    test_logits, val_logits, val_labels, n_bins=15,
)
```

## Visualization

```python
# Reliability diagram + bin counts
ece_criterion.reliability_diagram_and_bin_count()

# Histogram binning mapping function
hist_est.viz_of_mapping_function()
```

![reliability diagram](assets/reliability_diagram.png)
![histogram mapping](assets/histogram_mapping_viz.png)

## References

- Chuan Guo, Geoff Pleiss, Yu Sun, Kilian Q. Weinberger, "On Calibration of Modern Neural Networks," In ICML, pp. 2130-2143, 2017. [arXiv:1706.04599](https://arxiv.org/abs/1706.04599v2)
- Bianca Zadrozny, Charles Elkan, "Obtaining Calibrated Probability Estimates from Decision Trees and Naive Bayesian Classifiers," In ICML, pp. 609-616, 2001. [PDF](https://cseweb.ucsd.edu/~elkan/calibrated.pdf)
- Naeini, Mahdi Pakdaman, Gregory F. Cooper, and Milos Hauskrecht, "Obtaining Well Calibrated Probabilities Using Bayesian Binning," AAAI, 2015.

## Authors

Nicholas Kashani Motlagh, Tong Liang, Aswathnarayan Radhakrishnan, Jim Davis
Computer Vision Lab, Ohio State University
