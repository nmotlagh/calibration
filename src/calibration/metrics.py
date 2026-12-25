"""
Calibration metrics: Expected Calibration Error (ECE) and Per-Class ECE.

Adapted from: https://github.com/gpleiss/temperature_scaling

Authors: Nicholas Kashani Motlagh, Aswathnarayan Radhakrishnan, Jim Davis
Affiliation: Ohio State University

References:
    Naeini, Mahdi Pakdaman, Gregory F. Cooper, and Milos Hauskrecht.
    "Obtaining Well Calibrated Probabilities Using Bayesian Binning." AAAI, 2015.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


class ECE(nn.Module):
    """Expected Calibration Error.

    Divides confidence outputs into equally-spaced interval bins and computes
    the weighted average of ``|avg_confidence_in_bin - accuracy_in_bin|``.

    The input should be **logits**, not softmax scores (softmax is applied
    internally).  Pass ``sm=True`` to :meth:`forward` if you provide softmax
    scores directly.
    """

    def __init__(self, n_bins: int = 15, device: str = "cpu") -> None:
        super().__init__()
        bin_boundaries = torch.linspace(0, 1, n_bins + 1)
        self.bin_lowers = bin_boundaries[:-1]
        self.bin_uppers = bin_boundaries[1:]
        self.n_bins = n_bins
        self.device = device

    def compute_ece(self, model: nn.Module, val_loader: torch.utils.data.DataLoader) -> Tensor:
        """Compute ECE by running *model* over *val_loader*.

        Args:
            model: A model whose output is classification logits.
            val_loader: Validation-set data loader.

        Returns:
            Scalar ECE tensor.
        """
        logits_list: list[Tensor] = []
        labels_list: list[Tensor] = []
        with torch.no_grad():
            for input, label in val_loader:
                input = input.to(self.device)
                labels_list.append(label)
                logits_list.append(model(input))
            logits = torch.cat(logits_list).to(self.device)
            labels = torch.cat(labels_list).to(self.device)
        return self.forward(logits, labels)

    def forward(self, logits: Tensor, labels: Tensor, sm: bool = False) -> Tensor:
        """Compute ECE from logits and labels.

        Args:
            logits: ``(N, C)`` tensor of logits (or softmax scores if *sm* is True).
            labels: ``(N,)`` tensor of ground-truth class indices.
            sm: If True, treat *logits* as pre-computed softmax scores.

        Returns:
            Scalar ECE tensor.
        """
        if sm:
            self.sms = logits
        else:
            self.sms = torch.softmax(logits, dim=1)
        self.targets = labels

        confidences, predictions = torch.max(self.sms, 1)
        accuracies = predictions.eq(labels.int())

        ece = torch.zeros(1, device=logits.device)
        for bin_lower, bin_upper in zip(self.bin_lowers, self.bin_uppers):
            in_bin = confidences.gt(bin_lower.item()) * confidences.le(bin_upper.item())
            prop_in_bin = in_bin.float().mean()
            if prop_in_bin.item() > 0:
                accuracy_in_bin = accuracies[in_bin].float().mean()
                avg_confidence_in_bin = confidences[in_bin].mean()
                ece += torch.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin

        return ece

    def reliability_diagram_and_bin_count(
        self,
        logits: Tensor | None = None,
        targets: Tensor | None = None,
        sm: bool = False,
        title: str = "",
    ) -> None:
        """Plot reliability diagram and bin-count histogram.

        Args:
            logits: Optional logits to plot (uses saved values from last forward if None).
            targets: Optional targets (uses saved values from last forward if None).
            sm: If True, treat *logits* as pre-computed softmax scores.
            title: Title prefix for the figure.
        """
        import matplotlib.pyplot as plt

        if logits is not None:
            self.sms = logits if sm else torch.softmax(logits, dim=1)
        if targets is not None:
            self.targets = targets

        bin_precision, count_in_bin = self.get_full_range_bin_precision()
        n_bin = len(bin_precision)
        bin_width = 1.0 / n_bin
        bin_center = torch.linspace(0.0 + 0.5 * bin_width, 1.0 + 0.5 * bin_width, n_bin + 1)[:-1]

        fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(12, 5))
        if title != "":
            title = title + " "
        fig.suptitle(title + "Reliability Diagram and Bin Counts")

        ax0.bar(bin_center, bin_precision, align="center", width=bin_width * 0.7, label="Bin precision", color="orange")
        ax0.set_xlim(0, 1)
        ax0.set_ylim(0, 1)
        ax0.plot(bin_center, bin_center, label="ideal case", color="blue", linestyle="-.")
        ax0.set_xlabel("Estimated label posterior")
        ax0.set_ylabel("Actual precision")
        ax0.legend()

        ax1.bar(bin_center, count_in_bin, align="center", width=bin_width * 0.7, label="Bin counts", color="blue")
        for k, c in enumerate(count_in_bin):
            ax1.text(bin_center[k] - 0.005, count_in_bin[k] + 0.1, str(int(c)), color="black", fontsize="small", fontweight="bold")
        ax1.set_xlim(0, 1)
        ax1.set_xlabel("Estimated label posterior")
        ax1.set_ylabel("Example counts in bin")
        ax1.legend()
        plt.show()

    def get_full_range_bin_precision(self) -> tuple[Tensor, Tensor]:
        conf, preds = torch.max(self.sms, dim=1)
        acc = preds == self.targets

        bin_precision = torch.zeros(self.n_bins)
        prop_in_bin = torch.zeros(self.n_bins)
        count_in_bin = torch.zeros(self.n_bins)
        for i, (bin_lower, bin_upper) in enumerate(zip(self.bin_lowers, self.bin_uppers)):
            in_bin = conf.gt(bin_lower.item()) & conf.le(bin_upper.item())
            prop_in_bin[i] = in_bin.float().mean()
            count_in_bin[i] = in_bin.sum()
            if prop_in_bin[i] > 0:
                bin_precision[i] = (1.0 * acc[in_bin]).mean()
        return bin_precision, count_in_bin


class PerClassECE(nn.Module):
    """Per-class Expected Calibration Error.

    Computes ECE independently for each predicted class, returning a vector
    of per-class ECE values.
    """

    def __init__(self, n_bins: int = 15, device: str = "cpu") -> None:
        super().__init__()
        bin_boundaries = torch.linspace(0, 1, n_bins + 1)
        self.bin_lowers = bin_boundaries[:-1]
        self.bin_uppers = bin_boundaries[1:]
        self.n_bins = n_bins
        self.device = device

    def compute_ece(self, model: nn.Module, val_loader: torch.utils.data.DataLoader) -> Tensor:
        """Compute per-class ECE by running *model* over *val_loader*.

        Args:
            model: A model whose output is classification logits.
            val_loader: Validation-set data loader.

        Returns:
            ``(C,)`` tensor of per-class ECE values.
        """
        logits_list: list[Tensor] = []
        labels_list: list[Tensor] = []
        with torch.no_grad():
            for input, label in val_loader:
                input = input.to(self.device)
                labels_list.append(label)
                logits_list.append(model(input))
            logits = torch.cat(logits_list).to(self.device)
            labels = torch.cat(labels_list).to(self.device)
        return self.forward(logits, labels)

    def forward(self, logits: Tensor, labels: Tensor, sm: bool = False) -> Tensor:
        """Compute per-class ECE from logits and labels.

        Args:
            logits: ``(N, C)`` tensor of logits (or softmax scores if *sm* is True).
            labels: ``(N,)`` tensor of ground-truth class indices.
            sm: If True, treat *logits* as pre-computed softmax scores.

        Returns:
            ``(C,)`` tensor of per-class ECE values.
        """
        self.num_classes = logits.shape[1]
        if sm:
            self.sms = logits
        else:
            self.sms = torch.softmax(logits, dim=1)
        self.targets = labels

        confidences, predictions = torch.max(self.sms, dim=1)
        accuracies = predictions.eq(labels)

        ece = torch.zeros(self.num_classes).to(self.device)
        self.bin_accuracy = torch.zeros((self.num_classes, self.n_bins))
        self.prop_in_bin = torch.zeros((self.num_classes, self.n_bins))
        self.count_in_bin = torch.zeros((self.num_classes, self.n_bins))

        for c in range(self.num_classes):
            class_idx = torch.where(predictions == c)[0]
            if class_idx.numel() == 0:
                continue
            class_confidences = confidences[class_idx]
            class_accuracies = accuracies[class_idx]

            for i, (bin_lower, bin_upper) in enumerate(zip(self.bin_lowers, self.bin_uppers)):
                in_bin = class_confidences.gt(bin_lower.item()) * class_confidences.le(bin_upper.item())
                self.count_in_bin[c, i] = in_bin.sum()
                self.prop_in_bin[c, i] = in_bin.float().mean()
                if self.count_in_bin[c, i].item() > 0:
                    self.bin_accuracy[c, i] = class_accuracies[in_bin].float().mean()
                    avg_confidence_in_bin = class_confidences[in_bin].float().mean()
                    ece[c] += torch.abs(avg_confidence_in_bin - self.bin_accuracy[c, i]) * self.prop_in_bin[c, i]

        return ece

    def reliability_diagram_and_bin_count(
        self,
        logits: Tensor | None = None,
        targets: Tensor | None = None,
        sm: bool = False,
    ) -> None:
        """Plot per-class reliability diagrams and bin-count histograms.

        Args:
            logits: Optional logits to plot (uses saved values from last forward if None).
            targets: Optional targets (uses saved values from last forward if None).
            sm: If True, treat *logits* as pre-computed softmax scores.
        """
        import matplotlib.pyplot as plt

        if logits is not None:
            self.sms = logits if sm else torch.softmax(logits, dim=1)
        if targets is not None:
            self.targets = targets
        self.num_classes = self.sms.shape[1]

        for c_idx in range(self.num_classes):
            bin_precision, count_in_bin = self.get_full_range_bin_precision(c_idx)
            n_bin = len(bin_precision)
            bin_width = 1.0 / n_bin
            bin_center = torch.linspace(0.0 + 0.5 * bin_width, 1.0 + 0.5 * bin_width, n_bin + 1)[:-1]

            fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(12, 5))
            title = f"Class-{c_idx} "
            fig.suptitle(title + "Reliability Diagram and Bin Counts")

            ax0.bar(bin_center, bin_precision, align="center", width=bin_width * 0.7, label="Bin precision", color="orange")
            ax0.set_xlim(0, 1)
            ax0.set_ylim(0, 1)
            ax0.plot(bin_center, bin_center, label="ideal case", color="blue", linestyle="-.")
            ax0.set_xlabel("Estimated label posterior")
            ax0.set_ylabel("Actual precision")
            ax0.legend()

            ax1.bar(bin_center, count_in_bin, align="center", width=bin_width * 0.7, label="Bin counts", color="blue")
            for k, c in enumerate(count_in_bin):
                ax1.text(bin_center[k] - 0.005, count_in_bin[k] + 0.1, str(int(c)), color="black", fontsize="small", fontweight="bold")
            ax1.set_xlim(0, 1)
            ax1.set_xlabel("Estimated label posterior")
            ax1.set_ylabel("Example counts in bin")
            ax1.legend()
            plt.show()

    def get_full_range_bin_precision(self, c_idx: int) -> tuple[Tensor, Tensor]:
        conf, preds = torch.max(self.sms, dim=1)
        class_idx = torch.where(preds == c_idx)[0]
        bin_precision = torch.zeros(self.n_bins)
        prop_in_bin = torch.zeros(self.n_bins)
        count_in_bin = torch.zeros(self.n_bins)
        if class_idx.numel() == 0:
            return bin_precision, count_in_bin

        acc = preds[class_idx] == self.targets[class_idx]
        for i, (bin_lower, bin_upper) in enumerate(zip(self.bin_lowers, self.bin_uppers)):
            in_bin = conf[class_idx].gt(bin_lower.item()) & conf[class_idx].le(bin_upper.item())
            prop_in_bin[i] = in_bin.float().mean()
            count_in_bin[i] = in_bin.sum()
            if prop_in_bin[i] > 0:
                bin_precision[i] = acc[in_bin].float().mean()
        return bin_precision, count_in_bin


def compute_ece(logits: Tensor, labels: Tensor, n_bins: int = 15) -> Tensor:
    """Functional shortcut: compute ECE from logits and labels.

    Args:
        logits: ``(N, C)`` tensor of logits.
        labels: ``(N,)`` tensor of ground-truth class indices.
        n_bins: Number of confidence interval bins.

    Returns:
        Scalar ECE tensor.
    """
    return ECE(n_bins=n_bins, device=logits.device).forward(logits, labels)
