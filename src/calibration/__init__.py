"""calibration -- Temperature scaling, histogram binning, and ECE metrics."""

from .histogram_binning import HistogramBinning, histogram_binning_calibrate
from .metrics import ECE, PerClassECE, compute_ece
from .temperature_scaling import (
    ModelWithTemperature,
    find_temperature,
    temperature_scale,
)

__all__ = [
    "ECE",
    "PerClassECE",
    "HistogramBinning",
    "ModelWithTemperature",
    "compute_ece",
    "find_temperature",
    "histogram_binning_calibrate",
    "temperature_scale",
]
