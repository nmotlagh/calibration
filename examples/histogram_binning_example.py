"""Histogram binning example using CIFAR-10.

Demonstrates both the model-wrapper and logits-only (functional) APIs.

NOTE: ``load_model()`` is a placeholder -- replace it with code that returns
a trained PyTorch classifier for CIFAR-10.
"""

import torch
import torchvision
import torchvision.transforms as transforms

from calibration import HistogramBinning, histogram_binning_calibrate


def load_model(path: str) -> torch.nn.Module:
    """Replace this with your own model-loading code."""
    raise NotImplementedError("Implement load_model() to return a trained CIFAR-10 classifier")


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Fail before any dataset download until the model placeholder is replaced.
    base_model = load_model("model_path").eval().to(device)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    batch_size = 32

    valset = torchvision.datasets.CIFAR10(root="./data", train=True, download=True, transform=transform)
    val_loader = torch.utils.data.DataLoader(valset, batch_size=batch_size, shuffle=False, num_workers=2)

    testset = torchvision.datasets.CIFAR10(root="./data", train=False, download=True, transform=transform)
    test_loader = torch.utils.data.DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=2)

    n_bins = 15

    # ------------------------------------------------------------------
    # Model-wrapper API
    # ------------------------------------------------------------------
    hist_est = HistogramBinning(model=base_model, n_bins=n_bins, device=device)

    # Learn histogram from validation set
    hist_est.histogram_binning(val_loader, verbose=True)
    print(f"Learned histogram:\n{hist_est.histogram.cpu().numpy()}")

    # Visualize the mapping function (requires matplotlib)
    hist_est.viz_of_mapping_function()

    # Apply calibration to test set
    for images, labels in test_loader:
        sm_calib, flags, preds = hist_est(images)
        print(f"Batch -- calibrated softmax shape: {sm_calib.shape}, "
              f"valid: {flags.sum().int().item()}/{len(flags)}")
        break  # just show first batch

    # ------------------------------------------------------------------
    # Functional API: logits-only
    # ------------------------------------------------------------------
    # Collect validation and test logits
    val_logits_list, val_labels_list = [], []
    with torch.no_grad():
        for images, labels in val_loader:
            val_logits_list.append(base_model(images.to(device)))
            val_labels_list.append(labels)
    val_logits = torch.cat(val_logits_list).to(device)
    val_labels = torch.cat(val_labels_list).to(device)

    test_logits_list, test_labels_list = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            test_logits_list.append(base_model(images.to(device)))
            test_labels_list.append(labels)
    test_logits = torch.cat(test_logits_list).to(device)

    # Calibrate test logits directly
    sm_calib, valid_flags, predictions = histogram_binning_calibrate(
        test_logits, val_logits, val_labels, n_bins=n_bins,
    )
    print(f"Functional API -- calibrated shape: {sm_calib.shape}, "
          f"valid: {valid_flags.sum().int().item()}/{len(valid_flags)}")


if __name__ == "__main__":
    main()
