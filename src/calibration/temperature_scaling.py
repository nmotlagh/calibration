"""
Temperature scaling for neural network calibration.

Authors: Nicholas Kashani Motlagh, Aswathnarayan Radhakrishnan, Jim Davis
Affiliation: Ohio State University

References:
    Chuan Guo, Geoff Pleiss, Yu Sun, Kilian Q. Weinberger,
    "On Calibration of Modern Neural Networks," In ICML, pp. 2130-2143, 2017.
    Available: https://arxiv.org/abs/1706.04599v2.
"""

from __future__ import annotations

from typing import Literal

import torch
from torch import Tensor, nn, optim

from .metrics import ECE


class ModelWithTemperature(nn.Module):
    """Wraps a model with temperature scaling.

    The wrapped model's output must be classification **logits**
    (not softmax / log-softmax).

    Args:
        model: A ``nn.Module`` whose forward pass returns logits.
            If ``None``, an ``nn.Identity`` is used (logits-only mode).
        n_bins: Number of bins for ECE computation.
        strategy: ``"learn"`` (LBFGS on NLL) or ``"grid"`` (grid search on ECE).
        per_class: If ``True``, find a separate temperature per predicted class.
        device: Device for computation.
        verbose: Print progress messages.
    """

    def __init__(
        self,
        model: nn.Module | None = None,
        n_bins: int = 15,
        strategy: Literal["learn", "grid"] = "learn",
        per_class: bool = False,
        device: str = "cpu",
        verbose: bool = False,
    ) -> None:
        super().__init__()
        self.model = (model if model is not None else nn.Identity()).eval().to(device)
        self.strategy = strategy
        self.device = device
        self.per_class = per_class
        self.verbose = verbose
        self.n_bins = n_bins
        self.ece_criterion = ECE(n_bins=n_bins, device=device)
        # Default to identity scaling so inference works before set_temperature().
        self.register_buffer("temperature", torch.ones(1, device=device))

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        temperature = state_dict.get(prefix + "temperature")
        if (
            self.per_class
            and isinstance(temperature, Tensor)
            and temperature.ndim == 1
            and temperature.numel() > 0
            and self.temperature.shape != temperature.shape
        ):
            # The class count is known at fitting/loading time, not construction.
            self.temperature = self.temperature.new_empty(temperature.shape)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def forward(self, input: Tensor) -> Tensor:
        """Run the wrapped model and apply temperature scaling.

        Args:
            input: Input tensor for the wrapped model.

        Returns:
            Temperature-scaled logits.
        """
        logits = self.model(input)
        return self.temperature_scale(logits)

    def temperature_scale(self, logits: Tensor) -> Tensor:
        """Apply the stored temperature to *logits*.

        Args:
            logits: ``(N, C)`` tensor of logits.

        Returns:
            ``(N, C)`` temperature-scaled logits.
        """
        return temperature_scale(
            logits, self.temperature,
            per_class=self.per_class and self.temperature.numel() != 1,
        )

    def global_temperature_scale(self, logits: Tensor, temp: Tensor) -> Tensor:
        """Scale *logits* by a single scalar temperature *temp*.

        Args:
            logits: ``(N, C)`` tensor of logits.
            temp: Scalar temperature tensor.

        Returns:
            ``(N, C)`` scaled logits.
        """
        return logits / temp.expand(logits.size(0), logits.size(1))

    def set_temperature(
        self,
        valid_loader: torch.utils.data.DataLoader,
        t_vals: list[float] | None = None,
        lrs: list[float] | None = None,
        num_iters: list[int] | None = None,
    ) -> Tensor:
        """Find and store the optimal temperature using the validation set.

        Uses NLL for the ``"learn"`` strategy and ECE for ``"grid"``.

        Args:
            valid_loader: Validation-set data loader.
            t_vals: Temperature values for grid search.
            lrs: Learning rates for learned temperature scaling.
            num_iters: Max iterations for learned temperature scaling.

        Returns:
            The optimal temperature (scalar or per-class tensor).
        """
        if t_vals is None:
            t_vals = [1.0]
        if lrs is None:
            lrs = [0.01]
        if num_iters is None:
            num_iters = [50]

        self.nll_criterion = nn.CrossEntropyLoss().to(self.device)

        logits_list: list[Tensor] = []
        labels_list: list[Tensor] = []
        with torch.no_grad():
            for input, label in valid_loader:
                input = input.to(self.device)
                labels_list.append(label)
                logits_list.append(self.model(input))
            logits = torch.cat(logits_list).to(self.device)
            labels = torch.cat(labels_list).to(self.device)

        self.logits = logits
        self.targets = labels
        self.num_classes = logits.shape[1]

        if self.strategy == "grid":
            return self.set_temperature_grid(logits, labels, t_vals=t_vals)
        else:
            return self.set_temperature_learn(logits, labels, lrs=lrs, num_iters=num_iters)

    def set_temperature_learn(
        self,
        all_logits: Tensor,
        all_labels: Tensor,
        lrs: list[float] | None = None,
        num_iters: list[int] | None = None,
    ) -> Tensor:
        """Find the optimal temperature via LBFGS on NLL.

        Args:
            all_logits: ``(N, C)`` validation logits.
            all_labels: ``(N,)`` validation labels.
            lrs: Learning rates to search over.
            num_iters: Max-iteration counts to search over.

        Returns:
            Optimal temperature (scalar or per-class tensor).
        """
        if lrs is None:
            lrs = [0.01]
        if num_iters is None:
            num_iters = [50]

        if self.per_class:
            optim_temps: list[Tensor] = []
            preds = torch.argmax(all_logits, dim=1)

            for class_idx in range(self.num_classes):
                if self.verbose:
                    print(f"Searching optimal temperature for class {class_idx}")
                optim_temps.append(torch.ones((1), device=self.device))

                logits = all_logits[preds == class_idx]
                labels = all_labels[preds == class_idx]
                if labels.shape[0] == 0:
                    continue

                before_temperature_nll = self.nll_criterion(logits, labels).item()
                before_temperature_ece = self.ece_criterion(logits, labels).item()
                if self.verbose:
                    print("Before temperature - NLL: %.3f, ECE: %.3f" % (before_temperature_nll, before_temperature_ece))

                best_ece = before_temperature_ece
                best_nll = before_temperature_nll

                for lr in lrs:
                    for num_iter in num_iters:
                        temperature = nn.Parameter(torch.ones((1), device=self.device, requires_grad=True) * 1.0)

                        def eval(temperature=temperature, logits=logits, labels=labels):
                            optimizer.zero_grad()
                            loss = self.nll_criterion(self.global_temperature_scale(logits, temperature), labels)
                            loss.backward()
                            return loss

                        optimizer = optim.LBFGS([temperature], lr=lr, max_iter=num_iter)
                        optimizer.step(eval)

                        after_temperature_nll = self.nll_criterion(self.global_temperature_scale(logits, temperature), labels).item()
                        after_temperature_ece = self.ece_criterion(self.global_temperature_scale(logits, temperature), labels).item()

                        if after_temperature_ece < best_ece:
                            if self.verbose:
                                print(f"New Optimal temperature: {temperature.data.item():.3f}")
                                print("After temperature - NLL: %.3f, ECE: %.3f" % (after_temperature_nll, after_temperature_ece))
                            optim_temps[class_idx] = temperature
                            best_ece = after_temperature_ece
                            best_nll = after_temperature_nll

                if self.verbose:
                    print(f"Optimal temperature: {optim_temps[-1].data.item():.3f}")
                    print("After temperature - NLL: %.3f, ECE: %.3f" % (best_nll, best_ece))

            self.temperature = torch.tensor(optim_temps).data.to(self.device)

        else:
            optim_temp = nn.Parameter(torch.ones((1), device=self.device, requires_grad=True) * 1.0)

            before_temperature_nll = self.nll_criterion(all_logits, all_labels).item()
            before_temperature_ece = self.ece_criterion(all_logits, all_labels).item()
            if self.verbose:
                print("Before temperature - NLL: %.3f, ECE: %.3f" % (before_temperature_nll, before_temperature_ece))

            best_ece = before_temperature_ece
            best_nll = before_temperature_nll

            for lr in lrs:
                for num_iter in num_iters:
                    temperature = nn.Parameter(torch.ones((1), device=self.device, requires_grad=True) * 1.0)

                    def eval(temperature=temperature):
                        optimizer.zero_grad()
                        loss = self.nll_criterion(self.global_temperature_scale(all_logits, temperature), all_labels)
                        loss.backward()
                        return loss

                    optimizer = optim.LBFGS([temperature], lr=lr, max_iter=num_iter)
                    optimizer.step(eval)

                    after_temperature_nll = self.nll_criterion(self.global_temperature_scale(all_logits, temperature), all_labels).item()
                    after_temperature_ece = self.ece_criterion(self.global_temperature_scale(all_logits, temperature), all_labels).item()

                    if after_temperature_ece < best_ece:
                        if self.verbose:
                            print(f"Optimal temperature: {temperature.data.item():.3f}")
                        optim_temp = temperature
                        best_ece = after_temperature_ece
                        best_nll = after_temperature_nll

            self.temperature = optim_temp.data
            if self.verbose:
                print(f"Optimal temperature: {optim_temp.data.item():.3f}")
                print("After temperature - NLL: %.3f, ECE: %.3f" % (best_nll, best_ece))

        return self.temperature

    def set_temperature_grid(
        self,
        all_logits: Tensor,
        all_labels: Tensor,
        t_vals: list[float] | None = None,
    ) -> Tensor:
        """Find the optimal temperature via grid search on ECE.

        Args:
            all_logits: ``(N, C)`` validation logits.
            all_labels: ``(N,)`` validation labels.
            t_vals: Temperature values to try.

        Returns:
            Optimal temperature (scalar or per-class tensor).
        """
        if t_vals is None:
            t_vals = [0.5, 1.0, 2.0]

        if self.per_class:
            preds = torch.argmax(all_logits, dim=1)
            optim_temps: list[Tensor] = []

            for class_idx in range(self.num_classes):
                optim_temps.append(torch.ones((1, 1)).to(self.device))
                if self.verbose:
                    print(f"Searching optimal temperature for label class: {class_idx}")

                c_idx = torch.where(preds == class_idx)[0]
                logits = all_logits[c_idx]
                labels = all_labels[c_idx]

                if labels.shape[0] == 0:
                    continue

                before_temperature_nll = self.nll_criterion(logits, labels).item()
                before_temperature_ece = self.ece_criterion(logits, labels).item()
                if self.verbose:
                    print("\tBefore temperature - NLL: %.3f, ECE: %.3f" % (before_temperature_nll, before_temperature_ece))
                best_ece = before_temperature_ece
                optim_temp = optim_temps[-1]

                for t in t_vals:
                    temp = torch.ones((1, 1)).to(self.device) * t
                    if self.verbose:
                        print(f"\t\tTemperature values: {t}")
                    after_temperature_ece = self.ece_criterion(self.global_temperature_scale(logits, temp), labels).item()
                    if self.verbose:
                        print(f"\t\tAfter temperature - ECE: {after_temperature_ece:.3f}")
                    if after_temperature_ece < best_ece:
                        best_ece = after_temperature_ece
                        optim_temp = temp
                        if self.verbose:
                            print(f"\t\tCurrent best ECE: {best_ece}")
                            print(f"\t\tCurrent optimum T: {optim_temp.item()}")

                if self.verbose:
                    print(f"\tFinal best ECE for label class {class_idx}: {best_ece}")
                    print(f"\tFinal optimum T for label class {class_idx}: {optim_temp.item()}")
                optim_temps[-1] = optim_temp

            self.temperature = torch.tensor(optim_temps).data.to(self.device)
        else:
            if self.verbose:
                print("Searching optimal global temperature")
            logits = all_logits
            labels = all_labels

            before_temperature_ece = self.ece_criterion(logits, labels).item()
            if self.verbose:
                print(f"Before temperature - ECE: {before_temperature_ece:.3f}")
            best_ece = before_temperature_ece
            optim_temp = torch.ones((1, 1)).to(self.device)

            for t in t_vals:
                if self.verbose:
                    print(f"\tTemperature values: {t}")
                temp = torch.ones((1, 1)).to(self.device) * t
                after_temperature_ece = self.ece_criterion(self.global_temperature_scale(logits, temp), labels).item()
                if self.verbose:
                    print(f"\tAfter temperature - ECE: {after_temperature_ece:.3f}")
                if after_temperature_ece < best_ece:
                    best_ece = after_temperature_ece
                    optim_temp = temp
                    if self.verbose:
                        print(f"\tCurrent best ECE: {best_ece}")
                        print(f"\tCurrent optimum T: {optim_temp.item()}")

            if self.verbose:
                print(f"Final best ECE: {best_ece}")
                print(f"Final optimum T: {optim_temp.item()}")
            self.temperature = optim_temp.data.reshape(1)

        return self.temperature

    def reliability_diagram_and_bin_count(self) -> None:
        """Plot reliability diagrams for the stored logits."""
        if self.per_class:
            preds = torch.argmax(self.logits, dim=1)
            for c_idx in range(self.num_classes):
                class_logits = self.logits[preds == c_idx]
                class_targets = self.targets[preds == c_idx]
                self.ece_criterion.reliability_diagram_and_bin_count(
                    logits=class_logits, targets=class_targets, title=f"Class-{c_idx}",
                )
        else:
            self.ece_criterion.reliability_diagram_and_bin_count(logits=self.logits, targets=self.targets)


# ---------------------------------------------------------------------------
# Functional API
# ---------------------------------------------------------------------------

def temperature_scale(
    logits: Tensor, temperature: Tensor | float, *, per_class: bool = False
) -> Tensor:
    """Apply temperature scaling to logits.

    Args:
        logits: ``(N, C)`` tensor of logits.
        temperature: Scalar temperature, or a ``(C,)`` tensor when *per_class* is True.
        per_class: Select each row's temperature by its original predicted class,
            matching :func:`find_temperature` with ``per_class=True``.

    Returns:
        ``(N, C)`` scaled logits.
    """
    temperature = torch.as_tensor(temperature, dtype=logits.dtype, device=logits.device)
    if not per_class:
        if temperature.numel() != 1:
            raise ValueError("temperature must be scalar unless per_class=True")
        return logits / temperature.reshape(1)
    if temperature.ndim != 1 or temperature.numel() != logits.shape[1]:
        raise ValueError("per_class temperature must have one value per class")
    predictions = logits.argmax(dim=1)
    return logits / temperature[predictions].unsqueeze(1)


def find_temperature(
    logits: Tensor,
    labels: Tensor,
    strategy: Literal["learn", "grid"] = "grid",
    per_class: bool = False,
    t_vals: list[float] | None = None,
    lrs: list[float] | None = None,
    num_iters: list[int] | None = None,
    n_bins: int = 15,
    verbose: bool = False,
) -> Tensor:
    """Find the optimal temperature for a set of logits and labels.

    This is a convenience wrapper around :class:`ModelWithTemperature` that
    operates directly on pre-computed logits without needing a data loader.

    Args:
        logits: ``(N, C)`` tensor of validation logits.
        labels: ``(N,)`` tensor of ground-truth class indices.
        strategy: ``"learn"`` or ``"grid"``.
        per_class: Find a temperature per predicted class. Apply the returned
            vector with :func:`temperature_scale` using ``per_class=True``.
        t_vals: Temperature values for grid search.
        lrs: Learning rates for learned temperature scaling.
        num_iters: Max iterations for learned temperature scaling.
        n_bins: Number of bins for ECE.
        verbose: Print progress.

    Returns:
        Optimal temperature (scalar tensor or per-class tensor).
    """
    device = str(logits.device)
    wrapper = ModelWithTemperature(
        model=None, n_bins=n_bins, strategy=strategy,
        per_class=per_class, device=device, verbose=verbose,
    )
    wrapper.nll_criterion = nn.CrossEntropyLoss().to(device)
    wrapper.logits = logits
    wrapper.targets = labels
    wrapper.num_classes = logits.shape[1]

    if strategy == "grid":
        return wrapper.set_temperature_grid(logits, labels, t_vals=t_vals)
    else:
        return wrapper.set_temperature_learn(logits, labels, lrs=lrs, num_iters=num_iters)
