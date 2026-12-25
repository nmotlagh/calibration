"""
Histogram binning for neural network calibration.

Authors: Tong Liang, Jim Davis
Affiliation: Computer Vision Lab, Ohio State University

References:
    Bianca Zadrozny, Charles Elkan, "Obtaining Calibrated Probability Estimates
    from Decision Trees and Naive Bayesian Classifiers," In ICML, pp. 609-616, 2001.
    Available: https://cseweb.ucsd.edu/~elkan/calibrated.pdf
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class HistogramBinning(nn.Module):
    """Histogram binning calibration with linear softmax rescaling.

    Learns a histogram mapping from validation data, then calibrates new
    predictions by replacing the argmax softmax score with the bin precision
    and linearly rescaling the remaining scores so that they sum to 1.

    Args:
        model: A ``nn.Module`` whose forward pass returns logits.
            If ``None``, an ``nn.Identity`` is used (logits-only mode).
        n_bins: Number of histogram bins.
        device: Device for computation.
    """

    def __init__(
        self,
        model: nn.Module | None = None,
        n_bins: int = 15,
        device: str = "cpu",
    ) -> None:
        super().__init__()
        self.base_model = (model if model is not None else nn.Identity()).eval().to(device)
        self.n_bins = n_bins
        self.device = device

    def forward(self, input: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Run the base model on *input* and apply histogram-binning calibration.

        :meth:`histogram_binning` must be called first to learn the histogram.

        Args:
            input: Input tensor for the base model.

        Returns:
            ``(sm_calib, valid_flag, predictions)`` -- calibrated softmax vectors,
            validity flags, and raw argmax predictions.
        """
        input = input.to(self.device)
        logits = self.base_model(input)
        softmax_output = F.softmax(logits, dim=1)
        return self.get_calibrated_softmax_vector(softmax_output)

    def histogram_binning(
        self,
        val_loader: torch.utils.data.DataLoader,
        verbose: bool = False,
    ) -> None:
        """Learn the histogram from a validation set.

        Args:
            val_loader: Validation-set data loader.
            verbose: Print progress messages.
        """
        bin_edges = torch.linspace(0, 1, self.n_bins + 1, device=self.device)
        self.bin_lowers = bin_edges[:-1]
        self.bin_uppers = bin_edges[1:]
        self.histogram = -1.0 * torch.ones([self.n_bins], device=self.device)

        logits_list: list[Tensor] = []
        labels_list: list[Tensor] = []
        with torch.no_grad():
            for i, (input, label) in enumerate(val_loader):
                input = input.to(self.device)
                logits = self.base_model(input)
                logits_list.append(logits)
                labels_list.append(label)
                if verbose:
                    print(f"extracting validation logits {i + 1}/{len(val_loader)} batches")
            logits = torch.cat(logits_list).to(self.device)
            labels = torch.cat(labels_list).to(self.device)

            softmaxes = F.softmax(logits, dim=1)
            confidences, predictions = torch.max(softmaxes, 1)
            accuracies = predictions.eq(labels)

            for i, (bin_lower, bin_upper) in enumerate(zip(self.bin_lowers, self.bin_uppers)):
                in_bin = confidences.gt(bin_lower.item()) * confidences.le(bin_upper.item())
                prop_in_bin = in_bin.float().mean()
                if prop_in_bin.item() > 0:
                    self.histogram[i] = accuracies[in_bin].float().mean().squeeze()
                if verbose:
                    print(f"estimating {i + 1}/{self.n_bins} bin of the histogram")

    def histogram_binning_from_logits(self, logits: Tensor, labels: Tensor) -> None:
        """Learn the histogram directly from pre-computed logits and labels.

        Args:
            logits: ``(N, C)`` validation logits.
            labels: ``(N,)`` validation labels.
        """
        logits = logits.to(self.device)
        labels = labels.to(self.device)
        bin_edges = torch.linspace(0, 1, self.n_bins + 1, device=self.device)
        self.bin_lowers = bin_edges[:-1]
        self.bin_uppers = bin_edges[1:]
        self.histogram = -1.0 * torch.ones([self.n_bins], device=self.device)

        softmaxes = F.softmax(logits, dim=1)
        confidences, predictions = torch.max(softmaxes, 1)
        accuracies = predictions.eq(labels)

        for i, (bin_lower, bin_upper) in enumerate(zip(self.bin_lowers, self.bin_uppers)):
            in_bin = confidences.gt(bin_lower.item()) * confidences.le(bin_upper.item())
            prop_in_bin = in_bin.float().mean()
            if prop_in_bin.item() > 0:
                self.histogram[i] = accuracies[in_bin].float().mean().squeeze()

    def get_posterior(self, sm_query: Tensor) -> tuple[Tensor, int]:
        """Look up the calibrated posterior for a single softmax score.

        Args:
            sm_query: Scalar softmax score in ``[0, 1]``.

        Returns:
            ``(estimated_posterior, valid_flag)`` where *valid_flag* is 1 if the
            corresponding bin had training data, 0 otherwise.

        Raises:
            ValueError: If *sm_query* is outside ``[0, 1]``.
        """
        query_value = float(sm_query.detach().item())
        if query_value < 0.0 or query_value > 1.0:
            raise ValueError(f"incorrect softmax query input: {query_value:.2f} exceeding range of (0,1)")

        hist_query = torch.histc(sm_query, bins=self.n_bins, min=0.0, max=1.0)
        idx = torch.where(hist_query != 0)[0]
        res = self.histogram[idx][0]

        if float(res.detach().item()) == -1.0:
            return (sm_query, 0)
        else:
            return (res, 1)

    def get_calibrated_softmax_vector(self, sm: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Calibrate a batch of softmax vectors.

        Replaces the argmax score with the histogram-binning estimate and
        linearly rescales the remaining scores so they sum to 1.

        Args:
            sm: ``(N, C)`` softmax vectors with ``C >= 2``. When all
                nonwinning scores are zero, their residual calibrated mass
                is distributed uniformly over the nonwinning classes.

        Returns:
            ``(sm_calib, valid_flag, predictions)`` -- calibrated softmax,
            per-example validity flags, and raw argmax predictions.
        """
        with torch.no_grad():
            n_examples, n_classes = sm.shape
            if n_classes < 2:
                raise ValueError("histogram calibration requires at least two classes")
            sm_argmax, predictions = torch.max(sm, dim=1)

            sm_calib = sm.new_empty((n_examples, n_classes))
            valid_flag = sm.new_empty((n_examples,))
            for i, (sm_pred, pred) in enumerate(zip(sm_argmax, predictions)):
                est_posterior, cnt = self.get_posterior(sm_pred)
                valid_flag[i] = cnt
                mask = torch.ones_like(sm[i])
                mask[pred] = 0
                remain_norm = 1.0 - est_posterior
                rescaled_sm = sm[i] * mask
                remaining_mass = torch.sum(rescaled_sm)
                if remaining_mass == 0:
                    # No relative weights remain; distribute residual uniformly.
                    rescaled_sm = remain_norm * mask / (n_classes - 1)
                else:
                    rescaled_sm = remain_norm * (rescaled_sm / remaining_mass)
                rescaled_sm[pred] = est_posterior
                sm_calib[i] = rescaled_sm / torch.sum(rescaled_sm)

            return sm_calib, valid_flag, predictions

    def viz_of_mapping_function(self) -> None:
        """Visualize the histogram-binning mapping function."""
        import matplotlib.pyplot as plt

        sm_q = torch.linspace(0, 1, 1000)
        sm_calib = torch.empty([len(sm_q)], dtype=float)
        for i, sm in enumerate(sm_q):
            sm_calib[i], _ = self.get_posterior(sm)

        sm_q_np = sm_q.numpy()
        sm_calib_np = sm_calib.cpu().numpy()

        plt.figure()
        plt.plot(sm_q_np, sm_calib_np, "-.", label=f"mapping ({self.n_bins} bins)")
        plt.plot(sm_q_np, sm_q_np, label="y=x (ideal)")
        plt.xlabel("input (argmax-selected) softmax")
        plt.ylabel("estimated posterior")
        plt.legend()
        plt.title("mapping between raw softmax and posterior with histogram binning")
        plt.show()


# ---------------------------------------------------------------------------
# Functional API
# ---------------------------------------------------------------------------

def histogram_binning_calibrate(
    logits: Tensor,
    val_logits: Tensor,
    val_labels: Tensor,
    n_bins: int = 15,
) -> tuple[Tensor, Tensor, Tensor]:
    """Calibrate *logits* using histogram binning learned from validation data.

    This is a convenience function that creates a :class:`HistogramBinning`
    instance, learns the histogram from ``(val_logits, val_labels)``, and
    applies it to *logits*.

    Args:
        logits: ``(N, C)`` test logits to calibrate.
        val_logits: ``(M, C)`` validation logits used to learn the histogram.
        val_labels: ``(M,)`` validation labels.
        n_bins: Number of histogram bins.

    Returns:
        ``(sm_calib, valid_flag, predictions)`` -- calibrated softmax vectors,
        per-example validity flags, and raw argmax predictions.
    """
    hb = HistogramBinning(model=None, n_bins=n_bins, device=str(logits.device))
    hb.histogram_binning_from_logits(val_logits, val_labels)
    softmaxes = F.softmax(logits, dim=1)
    return hb.get_calibrated_softmax_vector(softmaxes)
