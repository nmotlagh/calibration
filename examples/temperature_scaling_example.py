"""Temperature scaling example using CIFAR-10.

Demonstrates both the model-wrapper and logits-only (functional) APIs.
The printed ECE values are in-sample calibration-fit diagnostics; use a separate
held-out loader to assess generalization.

NOTE: ``load_model()`` is a placeholder -- replace it with code that returns
a trained PyTorch classifier for CIFAR-10.
"""

import torch
import torchvision
import torchvision.transforms as transforms

from calibration import ECE, ModelWithTemperature, PerClassECE, find_temperature, temperature_scale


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
    testset = torchvision.datasets.CIFAR10(root="./data", train=False, download=True, transform=transform)
    testloader = torch.utils.data.DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=2)

    n_bins = 15

    # ------------------------------------------------------------------
    # Compute ECE before temperature scaling
    # ------------------------------------------------------------------
    ece_criterion = ECE(n_bins=n_bins, device=device)
    pece_criterion = PerClassECE(n_bins=n_bins, device=device)

    ece = ece_criterion.compute_ece(base_model, testloader)
    print(f"Before fit -- in-sample ECE: {ece.item():.4f}")

    pece = pece_criterion.compute_ece(base_model, testloader)
    print(f"Before fit -- in-sample per-class ECE: {pece.mean():.4f} +/- {pece.std():.4f}")

    # ------------------------------------------------------------------
    # Model-wrapper API: grid search, per-class
    # ------------------------------------------------------------------
    model_temp = ModelWithTemperature(
        model=base_model, n_bins=n_bins, strategy="grid",
        per_class=True, device=device,
    )
    temps = torch.linspace(0.25, 4.0, 100)
    temperature = model_temp.set_temperature(testloader, t_vals=list(temps))
    print(f"Temperature (per-class): {temperature}")

    ece_after = ece_criterion.compute_ece(model_temp, testloader)
    print(f"After fit -- in-sample ECE: {ece_after.item():.4f}")

    # ------------------------------------------------------------------
    # Functional API: logits-only
    # ------------------------------------------------------------------
    # Collect logits
    logits_list, labels_list = [], []
    with torch.no_grad():
        for images, labels in testloader:
            logits_list.append(base_model(images.to(device)))
            labels_list.append(labels)
    all_logits = torch.cat(logits_list).to(device)
    all_labels = torch.cat(labels_list).to(device)

    # Find optimal temperature from logits directly
    opt_temp = find_temperature(all_logits, all_labels, strategy="grid",
                                t_vals=list(temps), n_bins=n_bins)
    print(f"Functional API temperature: {opt_temp}")

    # Apply temperature scaling
    scaled_logits = temperature_scale(all_logits, opt_temp)
    print(f"Scaled logits shape: {scaled_logits.shape}")


if __name__ == "__main__":
    main()
